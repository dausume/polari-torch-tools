"""
benchmark_selftest — torch_benchmark.run against a stand-in torch (no wheel needed): the arithmetic, the shapes, the
caps and the refusals. It proves the plumbing, not a speed: the live proof is a run in a real image.

  python3 benchmark_selftest.py
"""
import contextlib
import os
import types

import torch_benchmark as tb

_results = []


def check(label, cond, extra=''):
    _results.append(bool(cond))
    print('%s: %s%s' % ('PASS' if cond else 'FAIL', label, '' if cond else ' — %s' % (extra,)))


class T:
    """The few tensor methods the benchmark uses; every op is instant."""
    def __init__(self, *shape):
        self.shape, self.grad = shape, None

    def numel(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def copy_(self, other): return self
    def float(self): return self
    def pow(self, k): return self
    def mean(self): return self
    def backward(self): FAKE.calls['backward'] += 1
    def requires_grad_(self, flag=True): self.requires_grad = flag; return self


class Linear:
    def __init__(self, i, o): self.w, self.b = T(o, i), T(o)
    def parameters(self): return [self.w, self.b]


class GELU:
    def parameters(self): return []


class Sequential:
    def __init__(self, *mods): self.mods = mods
    def to(self, device=None, dtype=None): FAKE.calls['to'] = (device, dtype); return self
    def parameters(self): return [p for m in self.mods for p in m.parameters()]
    def __call__(self, x): return T(*x.shape)


class AdamW:
    def __init__(self, params, lr): self.params = list(params)
    def zero_grad(self, set_to_none=True): pass
    def step(self): FAKE.calls['step'] += 1


FAKE = types.SimpleNamespace(
    bfloat16='bf16', float32='f32', calls={'backward': 0, 'step': 0, 'sync': 0},
    no_grad=contextlib.nullcontext, randn=lambda *s, **k: T(*s), empty=lambda *s, **k: T(*s),
    matmul=lambda a, b: T(a.shape[0], b.shape[1]), mv=lambda w, v: T(w.shape[0]),
    nn=types.SimpleNamespace(Linear=Linear, GELU=GELU, Sequential=Sequential),
    optim=types.SimpleNamespace(AdamW=AdamW))
FAKE.cuda = types.SimpleNamespace(get_device_properties=lambda i: types.SimpleNamespace(total_memory=24e9))
FAKE.accelerator = types.SimpleNamespace(synchronize=lambda: FAKE.calls.__setitem__('sync', FAKE.calls['sync'] + 1))

# ---- on the CPU (no accelerator): fp32, the small CPU sizes
r = tb.run(FAKE, None, seconds=0.05)
check('cpu: ok, on the CPU, fp32', r['ok'] and r['device'] == 'cpu' and r['dtype'] == 'float32', r)
check('cpu: the model moved to cpu in fp32', FAKE.calls['to'] == ('cpu', 'f32'), FAKE.calls)
check('cpu: no GPU synchronize on the CPU', FAKE.calls['sync'] == 0, FAKE.calls)
d, L = 128, 2
check('train: params of the MLP = L x (8 d^2 + 5 d) = 263,424 at d 128, 2 layers',
      r['train']['params'] == L * (8 * d * d + 5 * d) == 263424, r['train'])
tr, ft = r['train'], r['finetune']
check('train: achieved TFLOP/s = 6 x params x tokens/s',
      abs(tr['achieved_tflops'] - 6 * tr['params'] * tr['tokens_per_s'] / 1e12) <= max(1e-3, 1e-3 * tr['achieved_tflops']), tr)
check('train: ATU an hour = params x tokens/s x 3600 / 1e18',
      abs(tr['atu_per_hour'] - tr['params'] * tr['tokens_per_s'] * 3600 / 1e18) <= 1e-6 + 1e-3 * tr['atu_per_hour'], tr)
check('finetune: 4 FLOPs a parameter-token (forward + activation gradients)',
      abs(ft['achieved_tflops'] - 4 * ft['params'] * ft['tokens_per_s'] / 1e12) <= max(1e-3, 1e-3 * ft['achieved_tflops']), ft)
check('finetune: AFTU an hour = base params x tokens/s x 3600 / 1e18, and its ratio to ATU is reported',
      abs(ft['aftu_per_hour'] - ft['params'] * ft['tokens_per_s'] * 3600 / 1e18) <= 1e-6 + 1e-3 * ft['aftu_per_hour']
      and ft['aftu_per_atu'] is not None, ft)
check('the optimiser stepped in train only; backward in both', FAKE.calls['step'] >= 3 and FAKE.calls['backward'] > FAKE.calls['step'],
      FAKE.calls)
check('decode: AIU an hour = GB/s / 0.5625 bytes a param x 3600 / 1e15',
      abs(r['decode']['aiu_per_hour'] - r['decode']['gbps'] * 1e9 / 0.5625 * 3600 / 1e15) <= 1e-3 * r['decode']['aiu_per_hour'] + 1e-4,
      r['decode'])
check('matmul: 2 n^3 a run, n 512 on a small CPU run', r['matmul']['n'] == 512 and r['matmul']['tflops'] > 0, r['matmul'])
check('train efficiency is against the matmul measured here', r['train']['efficiency_vs_matmul'] ==
      round(tr['achieved_tflops'] / r['matmul']['tflops'], 3), r['train'])
check('notes: MLP-only, LoRA-shaped upper bound, CPU fp32', len(r['notes']) == 3 and 'MLP-only' in r['notes'][0])

# ---- on an accelerator: bf16, GPU sizes, synchronized
FAKE.calls.update(sync=0)
g = tb.run(FAKE, {'type': 'cuda', 'torchDevice': 'cuda', 'count': 1, 'name': 'x'}, seconds=0.05, size='medium')
check('gpu: bf16 on the torch device, medium sizes (n 4096, d 1024 x 4)', g['ok'] and g['device'] == 'cuda'
      and g['dtype'] == 'bfloat16' and g['matmul']['n'] == 4096 and g['train']['width'] == 1024 and g['train']['layers'] == 4, g)
check('gpu: the accelerator memory is reported (24 GB); none on the CPU', g['memory_gb'] == 24.0 and r['memory_gb'] is None,
      (g['memory_gb'], r['memory_gb']))
check('gpu: every timed region synchronizes', FAKE.calls['sync'] >= 10, FAKE.calls)
check('gpu: medium MLP = 4 x (8 x 1024^2 + 5 x 1024) = 33.6M params', g['train']['params'] == 4 * (8 * 1024 ** 2 + 5 * 1024))

# ---- caps and refusals
check('refused: a budget over the cap', not tb.run(FAKE, None, seconds=1000)['ok'])
check('refused: a zero budget', not tb.run(FAKE, None, seconds=0)['ok'])
check('refused: an unknown size', not tb.run(FAKE, None, seconds=1, size='huge')['ok'])
check('refused: seconds not a number', not tb.run(FAKE, None, seconds='x')['ok'])

# ---- the route, through falcon's test client, with the stand-in as `torch`
try:
    import sys
    import falcon.testing
    FAKE.__version__ = '0.0-fake'
    FAKE.get_num_threads = lambda: 4
    FAKE.use_deterministic_algorithms = lambda flag: None
    FAKE.accelerator.is_available = lambda: False
    FAKE.version = types.SimpleNamespace(hip=None)
    sys.modules['torch'] = FAKE
    import torch_engines_service as svc
    cl = falcon.testing.TestClient(svc.app)
    res = cl.simulate_post('/benchmark', json={'device': 'cpu', 'seconds': 0.05})
    check('route: POST /benchmark on the cpu answers 200 with the run and the torch it ran on',
          res.status_code == 200 and res.json['ok'] and res.json['torch']['version'] == '0.0-fake', res.text[:300])
    res = cl.simulate_post('/benchmark', json={'seconds': 0.05})
    check('route: asking for the accelerator where none is visible is 409, never a silent CPU run',
          res.status_code == 409 and 'no accelerator' in res.json['error'], res.text[:300])
    svc._BENCH_LOCK.acquire()
    res = cl.simulate_post('/benchmark', json={'device': 'cpu', 'seconds': 0.05})
    svc._BENCH_LOCK.release()
    check('route: one run at a time (409 while one runs)', res.status_code == 409 and 'already running' in res.json['error'])
    res = cl.simulate_post('/benchmark', json={'device': 'cpu', 'seconds': 500})
    check('route: a refused budget is 422', res.status_code == 422, res.text[:200])
    check('route: the worker niced itself to at least 10', os.nice(0) >= 10, os.nice(0))
    res = cl.simulate_post('/collective', json={'rank': 0, 'world': 2, 'master': 'peer'})
    check('collective: off by default (403), it opens TCP to a peer', res.status_code == 403 and 'TORCH_ALLOW_COLLECTIVE' in res.json['error'])
    svc.ALLOW_COLLECTIVE = True
    res = cl.simulate_post('/collective', json={'rank': 5, 'world': 2, 'master': 'peer'})
    check('collective: a rank outside the world is refused (422)', res.status_code == 422, res.text[:200])
    res = cl.simulate_post('/collective', json={'rank': 0, 'world': 2})
    check('collective: no master is refused (422)', res.status_code == 422 and 'master' in res.json['error'], res.text[:200])
    svc.ALLOW_COLLECTIVE = False
except ImportError:
    print('SKIP: falcon is not installed here (the route checks run in the image)')

print('%d/%d checks passed' % (sum(_results), len(_results)))
raise SystemExit(0 if all(_results) else 1)
