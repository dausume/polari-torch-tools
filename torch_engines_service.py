"""
torch-engines — the PyTorch engine WORKER (the Polari engines pattern: eda-engines / proof-engines / cnt-engines): a
pinned CPU PyTorch behind one JSON API (:9820), so tensormath's `stress-from-strain/torch` ComputeImplementation runs on
whatever device the topology assigns (`pol allocate tensormath.engines <instance>`) while the core keeps the rows. The
backend resolves through polari-framework/modules/tensormath/custom/torch_engine.py — TORCH_ENGINES_URL knob wins; else
`import torch` in the framework process; else the topology's provider; else an honest refusal.

  GET  /capability   {worker, engines: {torch: {available, version, backend, device, accelerator, threads, deterministic}}}
                     backend = what the image was built for (TORCH_BACKEND: cu130 | cu126 | rocm | xpu | cpu);
                     accelerator = what torch sees here now ({type, count, name} or null: a GPU image on a host
                     that passed no GPU in says so instead of pretending)
  GET  /system-info  res-1 shape (cpu/mem) like the other workers
  POST /evaluate     {"einsum": "ijkl,nkl->ijn", "operands": [nested lists...], "dtype": "float64"}
                     optional "device": "cpu" (default: the deterministic reference) | "accelerator"
                     (the image's GPU; refused when none is visible, never a silent fall back to CPU)
                     -> {ok, values, elapsed_s (the einsum alone), torch: {version, device, threads, dtype}}
                     einsum ONLY — no arbitrary code; operand size is capped (MAX_ELEMENTS) so a request cannot exhaust the worker.
  POST /benchmark    {"seconds": 20 (budget, <= 120), "size": "small" | "medium", "device": "accelerator" | "cpu"}
                     what this device ACHIEVES (torch_benchmark.py): matmul TFLOP/s, copy and decode GB/s, a training
                     step (ATU an hour) and the fine-tune shape (AFTU an hour), each measured here. One run at a time
                     (409 while one runs); the run is niced so it never starves the device's other work.
  POST /collective   {"rank": 0, "world": 2, "master": "<rank 0's address>", "port": 29500, "mb": 64, "seconds": 10}
                     a gloo all-reduce between workers (ask every one at once): the bus bandwidth a cross-vendor
                     cluster gets. OFF unless TORCH_ALLOW_COLLECTIVE=1 (it opens TCP to the named peer).
"""
import json
import os
import threading
import time

import falcon

MAX_ELEMENTS = int(os.environ.get('TORCH_MAX_ELEMENTS', '5000000'))
BACKEND = os.environ.get('TORCH_BACKEND', 'cpu')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # CUDA's condition for use_deterministic_algorithms


def _torch():
    import torch
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass
    return torch


def _process_block():
    """res-3 contract: this worker process's resident / peak RSS from /proc/self/status (residentMb, peakMb)."""
    out = {}
    try:
        for line in open('/proc/self/status'):
            if line.startswith('VmRSS:'):
                out['residentMb'] = round(int(line.split()[1]) / 1024.0, 1)
            elif line.startswith('VmHWM:'):
                out['peakMb'] = round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return out


def _accelerator(t):
    """{type, count, name} of the GPU torch can use here, or None. torch.accelerator (2.6+) covers cuda (also ROCm,
    which answers as cuda), xpu and mps alike."""
    try:
        acc = t.accelerator.current_accelerator() if t.accelerator.is_available() else None
        if acc is None:
            return None
        kind = acc.type
        mod = getattr(t, kind, None)
        name = mod.get_device_name(0) if mod is not None and hasattr(mod, 'get_device_name') else ''
        if kind == 'cuda' and getattr(t.version, 'hip', None):
            kind = 'rocm'
        return {'type': kind, 'torchDevice': acc.type, 'count': int(t.accelerator.device_count()), 'name': name}
    except Exception:
        return None


def _count(x):
    if isinstance(x, list):
        return sum(_count(v) for v in x) if x and isinstance(x[0], list) else len(x)
    return 1


class Capability:
    def on_get(self, req, resp):
        try:
            t = _torch()
            acc = _accelerator(t)
            resp.media = {'worker': 'torch-engines', 'engines': {'torch': {'available': True, 'version': str(t.__version__), 'backend': BACKEND, 'device': 'cpu',
                                                                          'accelerator': acc, 'threads': int(t.get_num_threads()), 'deterministic': True,
                                                                          'note': 'einsum only; %s wheel; CPU unless a call asks for the accelerator; use_deterministic_algorithms(True)' % BACKEND}},
                          'resources': {'ramMb': 400, 'minThreads': 1, 'threadCeiling': int(t.get_num_threads()), 'cpuBenefit': 'sublinear', 'imageMb': 1010, 'fidelity': 'declared', 'note': 'res-2 block (rc-1)'}}
        except Exception as exc:
            resp.media = {'worker': 'torch-engines', 'engines': {'torch': {'available': False, 'error': str(exc)}}}


class SystemInfo:
    def on_get(self, req, resp):
        try:
            import psutil
            vm = psutil.virtual_memory()
            resp.media = {'ok': True, 'cpu_count': os.cpu_count(), 'cpu_percent': psutil.cpu_percent(interval=0.1), 'mem_total_bytes': vm.total, 'mem_available_bytes': vm.available, 'worker': 'torch-engines', 'process': _process_block()}
        except Exception:
            resp.media = {'ok': True, 'cpu_count': os.cpu_count(), 'worker': 'torch-engines', 'process': _process_block()}


class Evaluate:
    def on_post(self, req, resp):
        body = req.media if isinstance(req.media, dict) else {}
        spec = str(body.get('einsum', '') or ''); ops = body.get('operands') or []; dtype = str(body.get('dtype', 'float64') or 'float64')
        if not spec or '->' not in spec or not isinstance(ops, list) or not ops:
            resp.status = falcon.HTTP_422; resp.media = {'ok': False, 'error': 'einsum (with ->) and a non-empty operands list are required'}; return
        want = str(body.get('device', 'cpu') or 'cpu')
        if want not in ('cpu', 'accelerator'):
            resp.status = falcon.HTTP_422; resp.media = {'ok': False, 'error': 'device must be cpu or accelerator'}; return
        if dtype not in ('float64', 'float32'):
            resp.status = falcon.HTTP_422; resp.media = {'ok': False, 'error': 'dtype must be float64 or float32'}; return
        n = sum(_count(o) for o in ops)
        if n > MAX_ELEMENTS:
            resp.status = falcon.HTTP_413; resp.media = {'ok': False, 'error': 'operands hold %d elements > TORCH_MAX_ELEMENTS %d' % (n, MAX_ELEMENTS)}; return
        try:
            t = _torch()
            dt = getattr(t, dtype)
            dev = 'cpu'
            if want == 'accelerator':
                acc = _accelerator(t)
                if acc is None:
                    resp.status = falcon.HTTP_409; resp.media = {'ok': False, 'error': 'no accelerator visible to this %s worker (was the GPU passed into the container? pol resources accelerators names the flags)' % BACKEND}; return
                dev = acc['torchDevice']
            ts = [t.tensor(o, dtype=dt, device=dev) for o in ops]
            t0 = time.perf_counter()
            r = t.einsum(spec, *ts)
            if dev != 'cpu':
                t.accelerator.synchronize()          # the GPU runs asynchronously: time the work, not the launch
            el = time.perf_counter() - t0
            import resource as _res
            _ru = _res.getrusage(_res.RUSAGE_SELF)
            resp.media = {'ok': True, 'values': r.tolist(), 'shape': list(r.shape), 'elapsed_s': round(el, 6),
                          'cost': {'wall_s': round(el, 6), 'peak_rss_mb': round(_ru.ru_maxrss / 1024.0, 1), 'source': 'worker rusage(RUSAGE_SELF): the worker process\'s lifetime peak RSS (torch runs in-process)'},
                          'torch': {'version': str(t.__version__), 'backend': BACKEND, 'device': str(r.device), 'threads': int(t.get_num_threads()), 'dtype': dtype, 'deterministic': True}}
        except Exception as exc:
            resp.status = falcon.HTTP_422; resp.media = {'ok': False, 'error': 'torch.einsum failed: %s' % exc}


_BENCH_LOCK = threading.Lock()
ALLOW_COLLECTIVE = os.environ.get('TORCH_ALLOW_COLLECTIVE', '') == '1'   # off by default: it opens TCP to a peer


class Collective:
    def on_post(self, req, resp):
        if not ALLOW_COLLECTIVE:
            resp.status = falcon.HTTP_403; resp.media = {'ok': False, 'error': 'collective probes are off on this worker (TORCH_ALLOW_COLLECTIVE=1 turns them on)'}; return
        body = req.media if isinstance(req.media, dict) else {}
        if not _BENCH_LOCK.acquire(blocking=False):
            resp.status = falcon.HTTP_409; resp.media = {'ok': False, 'error': 'a benchmark is already running here'}; return
        try:
            import torch_benchmark as tb
            t = _torch()
            out = tb.collective(t, body.get('rank'), body.get('world', 2), body.get('master'), body.get('port', 29500),
                                mb=body.get('mb', 64), seconds=body.get('seconds', 10))
            if not out.get('ok'):
                resp.status = falcon.HTTP_422
            resp.media = out
        except Exception as exc:
            resp.status = falcon.HTTP_500; resp.media = {'ok': False, 'error': 'collective failed: %s' % exc}
        finally:
            _BENCH_LOCK.release()


class Benchmark:
    def on_post(self, req, resp):
        body = req.media if isinstance(req.media, dict) else {}
        want = str(body.get('device', 'accelerator') or 'accelerator')
        if want not in ('cpu', 'accelerator'):
            resp.status = falcon.HTTP_422; resp.media = {'ok': False, 'error': 'device must be cpu or accelerator'}; return
        if not _BENCH_LOCK.acquire(blocking=False):
            resp.status = falcon.HTTP_409; resp.media = {'ok': False, 'error': 'a benchmark is already running here'}; return
        try:
            import torch_benchmark as tb
            t = _torch()
            try:
                t.use_deterministic_algorithms(False)     # a speed measurement, not a reference result
            except Exception:
                pass
            try:
                os.nice(max(0, 10 - os.nice(0)))          # niced to 10 once: the device's other work comes first
            except Exception:
                pass
            acc = _accelerator(t) if want == 'accelerator' else None
            if want == 'accelerator' and acc is None:
                resp.status = falcon.HTTP_409; resp.media = {'ok': False, 'error': 'no accelerator visible to this %s worker (ask for device cpu, or pass the GPU in: pol resources accelerators names the flags)' % BACKEND}; return
            out = tb.run(t, acc, seconds=body.get('seconds', 20), size=str(body.get('size', 'small') or 'small'))
            if not out.get('ok'):
                resp.status = falcon.HTTP_422
            out['torch'] = {'version': str(t.__version__), 'backend': BACKEND, 'threads': int(t.get_num_threads())}
            resp.media = out
        except Exception as exc:
            resp.status = falcon.HTTP_500; resp.media = {'ok': False, 'error': 'benchmark failed: %s' % exc}
        finally:
            _BENCH_LOCK.release()


app = falcon.App()
app.add_route('/capability', Capability())
app.add_route('/system-info', SystemInfo())
app.add_route('/evaluate', Evaluate())
app.add_route('/benchmark', Benchmark())
app.add_route('/collective', Collective())
