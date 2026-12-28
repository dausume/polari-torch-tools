# torch-engines — the PyTorch engine WORKER (D5, 2026-09-26): ONE pinned torch behind one JSON API, built for ONE backend.
# glibc base on purpose: PyTorch publishes no musl wheel, so the Alpine framework image cannot carry it (as with z3) —
# the worker IS the way torch runs on the node stack. Licences: LICENSES.md (PyTorch BSD-3-Clause).
#
# The backend (backends.json: cu130 | cu126 | rocm | xpu | cpu) picks the wheel index; a wheel carries exactly one.
# Which one a device can run: `pol resources accelerators` (it prints this build line and the docker run flags).
#
#   docker build --build-arg TORCH_BACKEND=cpu -t polari-torch-tools:cpu .
#   docker run --rm -p 9820:9820 polari-torch-tools:cpu                 (+ the backend's `run` flags for a GPU)
FROM python:3.12-slim-bookworm
ARG TORCH_VERSION=2.14.0
ARG TORCH_BACKEND=cpu
COPY backends.json /srv/backends.json
# The index comes from the table, never typed here; an id the table lacks, or a wheel the index lacks, fails the build.
RUN INDEX=$(python3 -c "import json,sys; print(json.load(open('/srv/backends.json'))['backends'][sys.argv[1]]['index'])" "$TORCH_BACKEND") \
    && pip install --no-cache-dir --index-url "$INDEX" "torch==${TORCH_VERSION}" \
    && pip install --no-cache-dir falcon gunicorn psutil \
    && python3 -c "import torch; print('torch', torch.__version__)"
ENV TORCH_BACKEND=${TORCH_BACKEND}
LABEL org.polari.torch.backend=${TORCH_BACKEND} org.polari.torch.version=${TORCH_VERSION}
COPY torch_engines_service.py /srv/torch_engines_service.py
COPY torch_benchmark.py /srv/torch_benchmark.py
RUN useradd -m -u 1000 worker
USER worker
WORKDIR /srv
EXPOSE 9820
CMD ["gunicorn", "-b", "0.0.0.0:9820", "-w", "1", "-t", "300", "--chdir", "/srv", "torch_engines_service:app"]
