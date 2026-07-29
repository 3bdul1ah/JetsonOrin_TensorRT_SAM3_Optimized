# syntax=docker/dockerfile:1.7
FROM --platform=linux/arm64 nvcr.io/nvidia/l4t-tensorrt:r10.3.0-runtime

ARG ORT_WHEEL_URL=https://pypi.jetson-ai-lab.io/jp6/cu126/+f/d98/0b934b9a29c1a/onnxruntime_gpu-1.24.0-cp310-cp310-linux_aarch64.whl
ARG ORT_WHEEL_SHA256=d980b934b9a29c1a9d6f39751edd7662b69fadd75556a10ff363773a58ce0950
ARG CUDNN_DEB_URL=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/libcudnn9-cuda-12_9.3.0.75-1_arm64.deb
ARG CUDNN_DEB_SHA256=9b32928e24c93a5ea3d751aeb96381c0fdf7a81d9e680c0cf148815c4f67d164
ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/model_runtime \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/usr/lib/aarch64-linux-gnu/tegra:/usr/local/cuda/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libglib2.0-0 \
        libgomp1 \
        python3 \
        python3-pip \
        python3-venv \
        tini \
    && curl --fail --location --retry 5 --output /tmp/libcudnn9.deb "${CUDNN_DEB_URL}" \
    && echo "${CUDNN_DEB_SHA256}  /tmp/libcudnn9.deb" | sha256sum --check --strict \
    && apt-get install -y --no-install-recommends /tmp/libcudnn9.deb \
    && rm -f /tmp/libcudnn9.deb \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv --system-site-packages /opt/venv \
    && curl --fail --location --retry 5 --output /tmp/onnxruntime_gpu.whl "${ORT_WHEEL_URL}" \
    && echo "${ORT_WHEEL_SHA256}  /tmp/onnxruntime_gpu.whl" | sha256sum --check --strict \
    && pip install --no-cache-dir --requirement /tmp/requirements.txt \
    && pip install --no-cache-dir --no-deps /tmp/onnxruntime_gpu.whl \
    && pip check \
    && python -c "import importlib.util; assert importlib.util.find_spec('torch') is None, 'PyTorch must not be installed'" \
    && rm -f /tmp/onnxruntime_gpu.whl /tmp/requirements.txt

COPY *.py entrypoint.sh /app/
COPY config /app/config
COPY model_runtime/esam3_onnx.py model_runtime/esam3_tokenizer.py /app/model_runtime/
COPY input/sample.jpg /input/sample.jpg

RUN chmod 0555 /app/entrypoint.sh \
    && mkdir -p /models /engines /input /output /calibration \
    && chown 1000:1000 /engines /output /calibration \
    && python -m compileall -q /app

USER 1000:1000

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=20m --retries=3 \
    CMD ["python", "/app/healthcheck.py"]

ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]
CMD ["serve"]
