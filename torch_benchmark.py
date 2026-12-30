"""
torch_benchmark — what THIS device achieves under PyTorch, measured, so the AI units (resources.custom.ai_units:
ATU / AFTU / AIU) can stop leaning on published or prior efficiencies. Short, capped, one run at a time.

  run(t, accelerator, seconds=..., size=...)  ->  {ok, device, dtype, memory_gb, matmul, copy, decode, train, finetune,
                                                   notes}  (memory_gb: the accelerator's total; None on the CPU)

  matmul    square GEMMs (bf16 on a GPU, fp32 on a CPU): 2 n^3 FLOPs each -> the achieved matrix TFLOP/s
  copy      y.copy_(x) of a large buffer: 2 x its bytes each (read + write) -> GB/s
  decode    a weight matrix times one vector: its bytes read each time, the memory-bound shape of decoding one
            token (Pope et al. 2022, sec. 2) -> the GB/s decoding gets (AIU = 1e15 parameter-tokens at int4)
  train     an MLP stack (Linear d->4d, GELU, Linear 4d->d, x L) with AdamW, optimiser step included:
            6 x params FLOPs a token (Kaplan et al. 2020) -> tokens/s, achieved TFLOP/s, ATU an hour
  finetune  the same stack FROZEN, gradients flowing to the input only: forward + the activation half of backward,
            4 of the 6 FLOPs - the compute of LoRA/QLoRA, whose adapters are tiny -> base-parameter-tokens/s,
            AFTU an hour (QLoRA's 4-bit dequantisation is not included: this is the LoRA-shaped upper bound)

MLP-only: no attention, so the result is the matrix path at this width; attention at long context costs more.
Every timed region ends with a synchronize: a GPU runs asynchronously, so time the work, not the launch.
"""
import time

ATU_PARAM_TOKENS = 1e18
AFTU_PARAM_TOKENS = 1e18
AIU_PARAM_TOKENS = 1e15
INT4_BYTES_PER_PARAM = 0.5625

# per size: matmul n, copy MB, decode matrix k, MLP width d, layers L, tokens a step
SIZES = {
    'small': {'gpu': (2048, 128, 4096, 512, 2, 4096), 'cpu': (512, 32, 2048, 128, 2, 512)},
    'medium': {'gpu': (4096, 512, 8192, 1024, 4, 8192), 'cpu': (1024, 128, 4096, 256, 2, 1024)},
}
MAX_SECONDS = 120.0


def _sync(t, dev):
    if dev != 'cpu':
        t.accelerator.synchronize()


def _timed(t, dev, fn, seconds, warmup=2):
    """Run fn until `seconds` have passed (at least 3 times, after `warmup`); (count, elapsed)."""
    for _ in range(warmup):
        fn()
    _sync(t, dev)
    n, t0 = 0, time.perf_counter()
    while True:
        fn()
        n += 1
        if n >= 3:
            _sync(t, dev)
            el = time.perf_counter() - t0
            if el >= seconds:
                return n, el


def _mlp(t, d, layers, dev, dt):
    blocks = []
    for _ in range(layers):
        blocks += [t.nn.Linear(d, 4 * d), t.nn.GELU(), t.nn.Linear(4 * d, d)]
    return t.nn.Sequential(*blocks).to(device=dev, dtype=dt)


def _memory_gb(t, dev):
    """The accelerator's total memory, GB (what bounds the model it holds), or None when torch cannot say."""
    try:
        return round(getattr(t, dev).get_device_properties(0).total_memory / 1e9, 2)
    except Exception:
        return None


def _params(model):
    return sum(p.numel() for p in model.parameters())


def run(t, accelerator=None, seconds=20.0, size='small'):
    """The benchmark. `accelerator` is the worker's {type, torchDevice, ...} or None (then the CPU). `seconds` is the
    whole run's budget, split over the five measurements; capped at MAX_SECONDS."""
    if size not in SIZES:
        return {'ok': False, 'error': 'size must be one of %s' % ', '.join(SIZES)}
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return {'ok': False, 'error': 'seconds is not a number'}
    if not 0 < seconds <= MAX_SECONDS:
        return {'ok': False, 'error': 'seconds must be in (0, %g]' % MAX_SECONDS}
    dev = accelerator['torchDevice'] if accelerator else 'cpu'
    kind = 'gpu' if accelerator else 'cpu'
    dt = t.bfloat16 if accelerator else t.float32
    dtype = 'bfloat16' if accelerator else 'float32'
    n, copy_mb, k, d, layers, step_tokens = SIZES[size][kind]
    each = seconds / 5.0
    out = {'ok': True, 'device': dev, 'accelerator': accelerator, 'dtype': dtype, 'size': size,
           'budget_s': seconds, 'notes': []}
    out['memory_gb'] = _memory_gb(t, dev) if accelerator else None
    t0 = time.perf_counter()
    with t.no_grad():
        a, b = t.randn(n, n, device=dev, dtype=dt), t.randn(n, n, device=dev, dtype=dt)
        c, el = _timed(t, dev, lambda: t.matmul(a, b), each)
        out['matmul'] = {'n': n, 'runs': c, 'tflops': round(2.0 * n ** 3 * c / el / 1e12, 3)}
        del a, b
        elems = int(copy_mb * 1024 * 1024 / 4)
        x, y = t.empty(elems, device=dev, dtype=t.float32), t.empty(elems, device=dev, dtype=t.float32)
        c, el = _timed(t, dev, lambda: y.copy_(x), each)
        out['copy'] = {'mb': copy_mb, 'runs': c, 'gbps': round(2.0 * elems * 4 * c / el / 1e9, 2)}
        del x, y
        w, v = t.randn(k, k, device=dev, dtype=dt), t.randn(k, device=dev, dtype=dt)
        c, el = _timed(t, dev, lambda: t.mv(w, v), each)
        wbytes = k * k * (2 if accelerator else 4)
        gbps = wbytes * c / el / 1e9
        out['decode'] = {'k': k, 'runs': c, 'gbps': round(gbps, 2),
                         'aiu_per_hour': round(gbps * 1e9 / INT4_BYTES_PER_PARAM * 3600 / AIU_PARAM_TOKENS, 4)}
        del w, v
    # train: weights, gradients and AdamW
    model = _mlp(t, d, layers, dev, dt)
    p = _params(model)
    opt = t.optim.AdamW(model.parameters(), lr=1e-4)
    xb = t.randn(step_tokens, d, device=dev, dtype=dt)

    def step():
        opt.zero_grad(set_to_none=True)
        model(xb).float().pow(2).mean().backward()
        opt.step()
    c, el = _timed(t, dev, step, each, warmup=1)
    tps = step_tokens * c / el
    out['train'] = {'params': p, 'width': d, 'layers': layers, 'step_tokens': step_tokens, 'steps': c,
                    'tokens_per_s': round(tps, 1), 'achieved_tflops': round(6.0 * p * tps / 1e12, 3),
                    'atu_per_hour': round(p * tps * 3600 / ATU_PARAM_TOKENS, 6)}
    # fine-tune shape: base frozen, gradients to the input only
    for q in model.parameters():
        q.requires_grad_(False)
    del opt
    xf = t.randn(step_tokens, d, device=dev, dtype=dt).requires_grad_(True)

    def fstep():
        xf.grad = None
        model(xf).float().pow(2).mean().backward()
    c, el = _timed(t, dev, fstep, each, warmup=1)
    ftps = step_tokens * c / el
    out['finetune'] = {'params': p, 'tokens_per_s': round(ftps, 1), 'achieved_tflops': round(4.0 * p * ftps / 1e12, 3),
                       'aftu_per_hour': round(p * ftps * 3600 / AFTU_PARAM_TOKENS, 6),
                       'aftu_per_atu': round(ftps / tps, 3) if tps else None}
    mm = out['matmul']['tflops']
    out['train']['efficiency_vs_matmul'] = round(out['train']['achieved_tflops'] / mm, 3) if mm else None
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    out['notes'] += ['MLP-only (no attention): the matrix path at width %d' % d,
                     'fine-tune is LoRA-shaped (frozen %s base, no 4-bit dequantisation): an upper bound for QLoRA'
                     % dtype]
    if not accelerator:
        out['notes'].append('CPU: fp32 (bf16 on older CPUs has no fast path)')
    return out


def collective(t, rank, world, master, port, mb=64, seconds=10.0, timeout_s=60.0):
    """A gloo all-reduce between `world` workers (this one is `rank`), the collective a cross-vendor cluster must use
    (NCCL, RCCL and oneCCL do not talk to each other; gloo goes through host memory over TCP). Every worker is
    asked at about the same time with the same master, port and size. Returns the bus bandwidth, the figure the
    cluster model's link efficiency stands for: busbw = algbw x 2(n-1)/n (a ring all-reduce moves that much a member).
    """
    import datetime
    try:
        rank, world, port, mb, seconds = int(rank), int(world), int(port), float(mb), float(seconds)
    except (TypeError, ValueError):
        return {'ok': False, 'error': 'rank, world, port, mb and seconds must be numbers'}
    if not (world >= 2 and 0 <= rank < world and 1024 <= port <= 65535 and 0 < mb <= 512 and 0 < seconds <= MAX_SECONDS):
        return {'ok': False, 'error': 'world >= 2, 0 <= rank < world, port 1024-65535, mb in (0, 512], seconds in (0, %g]'
                                      % MAX_SECONDS}
    if not str(master or '').strip():
        return {'ok': False, 'error': 'master (the address of rank 0) is required'}
    dist = t.distributed
    dist.init_process_group('gloo', init_method='tcp://%s:%d' % (master, port), rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=timeout_s))
    try:
        x = t.ones(int(mb * 1024 * 1024 / 4), dtype=t.float32)
        for _ in range(2):
            dist.all_reduce(x)
        # every rank must run the same number of all-reduces: rank 0 decides how many fit in `seconds`, and says so
        t0 = time.perf_counter()
        dist.all_reduce(x)
        one = max(time.perf_counter() - t0, 1e-6)
        n = t.tensor([max(3, int(seconds / one))], dtype=t.int64)
        dist.broadcast(n, src=0)
        runs = int(n.item())
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(runs):
            dist.all_reduce(x)
        el = time.perf_counter() - t0
    finally:
        dist.destroy_process_group()
    nbytes = mb * 1024 * 1024
    algbw = nbytes * runs / el
    return {'ok': True, 'backend': 'gloo', 'rank': rank, 'world': world, 'mb': mb, 'runs': runs,
            'elapsed_s': round(el, 3), 'algbw_gbps': round(algbw * 8 / 1e9, 3),
            'busbw_gbps': round(algbw * 2 * (world - 1) / world * 8 / 1e9, 3),
            'note': 'busbw in Gb/s: compare with the link rate for the efficiency the cluster model assumes (0.9)'}
