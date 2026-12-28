# polari-torch-tools

Polari's PyTorch engine image (a pinned CPU wheel) and the `torch-engines` WORKER behind one JSON API (:9820) — the way the
`tensormath` module's third `ComputeImplementation` (`stress-from-strain/torch`, D5) runs on whatever device the topology
assigns while the core keeps the rows. A submodule of `polari-rf-node`, in the same shape as `polari-eda-tools` and
`polari-proof-tools`: a separate process, nothing linked into Polari (GPL-3.0-or-later); licences in `LICENSES.md`.

    docker build -t polari-torch-tools:bookworm .            # ARG TORCH_VERSION pins the wheel (2.14.0+cpu)
    docker run --rm -p 9820:9820 polari-torch-tools:bookworm
    curl -s localhost:9820/capability
    # from polari-rf-node: docker compose -p torch-engines -f docker-compose.torch-engines.yml up -d --build

The framework resolves torch through `polari-framework/modules/tensormath/custom/torch_engine.py`: `TORCH_ENGINES_URL` knob
(always, or refusal) → `import torch` in the framework process (never on the Alpine node image — no musl wheel) → the
topology's provider `tensormath.engines` (`pol allocate tensormath.engines <instance>`) → an honest refusal.

API: `GET /capability`, `GET /system-info`, `POST /evaluate {"einsum", "operands", "dtype"}` — einsum ONLY (no arbitrary
code), operand size capped by `TORCH_MAX_ELEMENTS`, `torch.use_deterministic_algorithms(True)`.

`POST /benchmark {"seconds": 20, "size": "small"|"medium", "device": "accelerator"|"cpu"}` (`torch_benchmark.py`): what
this device ACHIEVES under PyTorch — matmul TFLOP/s, copy and decode GB/s, a training step (ATU an hour) and the
fine-tune shape (AFTU an hour), measured; one run at a time, niced, budget capped at 120 s. Selftest without a wheel:
`python3 benchmark_selftest.py` (a stand-in torch: the arithmetic and the route, not a speed).

Proved live 2026-12-27 on pol-core (image `polari-torch-tools:cpu`, torch 2.14.0+cpu, `--cpus 2 --memory 3g`, bound to
127.0.0.1): `pol resources benchmark --device cpu --size medium` gave matmul 0.146 TFLOP/s, copy 11.2 GB/s, decode
10.0 GB/s, a training step at 0.555 of the matmul (the CPU prior is 0.5), fine-tune 1.7 AFTU per ATU (the prior 1.5).

`POST /collective` (off unless `TORCH_ALLOW_COLLECTIVE=1`): a gloo all-reduce between workers, the collective a
cross-vendor cluster must use. Proved live 2026-12-27: two workers on pol-core (1 CPU each, one docker network),
64 MB, 10.0 Gb/s bus bandwidth: gloo's ceiling on one host, not a NIC's.
