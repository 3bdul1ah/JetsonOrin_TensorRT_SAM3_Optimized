<<<<<<< HEAD
# EfficientSAM3 on Jetson Orin

Standalone ARM64 deployment for EfficientSAM3 using ONNX Runtime and the
TensorRT Execution Provider. It contains no PyTorch or training dependencies.

## Target

- Jetson Orin Nano, Orin NX, or AGX Orin
- JetPack 6.x / L4T 36.4.x
- CUDA 12.6 and TensorRT 10.3
- Batch size 1
- FP32, FP16, or calibrated INT8

The original Jetson Nano 2 GB/4 GB is not supported.

## Standalone contents

```text
docker_jetson/
├── models/
│   ├── esam3_encoder.onnx
│   ├── esam3_text.onnx
│   ├── esam3_grounding.onnx
│   ├── esam3_grounding.onnx.data
│   └── bpe_simple_vocab_16e6.txt.gz
├── model_runtime/
│   ├── esam3_onnx.py
│   └── esam3_tokenizer.py
├── input/sample.jpg
├── output/
├── scripts/
│   ├── health.sh
│   ├── detect.sh
│   └── export_image.sh
├── calibration/images/
├── cache/
├── Dockerfile
├── docker-compose.yml
├── runtime.env
└── service and engine-generation scripts
```

Only this directory is required on the Jetson. Models are mounted read-only
from `models/`; generated TensorRT engines are stored in `cache/`.

## Deploy

The Jetson must have Docker Engine and the NVIDIA Container Runtime installed.

Copy the folder to the Jetson:

```bash
rsync -av docker_jetson/ jetson:~/docker_jetson/
```

On the Jetson:

```bash
cd ~/docker_jetson

export APP_UID="$(id -u)"
export APP_GID="$(id -g)"

docker compose build
docker compose run --rm efficientsam3 doctor
docker compose up -d
docker compose logs -f efficientsam3
```

The first startup builds TensorRT engines and can take several minutes. Later
starts reuse the cached engines.

Check readiness:

```bash
curl http://localhost:8080/health/ready
```

Swagger API documentation is available at `http://localhost:8080/docs`.

## Access from another computer

The API is published on all Jetson network interfaces. Find the Jetson IP:

```bash
hostname -I
```

From another computer on the same network, replace `JETSON_IP` below:

```bash
curl http://JETSON_IP:8080/health/ready
```

The API documentation is available at `http://JETSON_IP:8080/docs`.

If the Jetson firewall is enabled, allow the port:

```bash
sudo ufw allow 8080/tcp
```

This API has no authentication or TLS, so expose it only on a trusted local
network.

## Inference: masks and boxes

```bash
curl -X POST http://localhost:8080/v1/segment \
  -F 'image=@input/sample.jpg' \
  -F 'prompt=dog' \
  -F 'confidence=0.5' \
  -F 'include_masks=true' \
  -o output/result.json
```

The response includes:

- `scores`: confidence score for every detection
- `boxes_xyxy`: pixel coordinates `[x_min, y_min, x_max, y_max]`
- `masks_png_base64`: base64-encoded source images with colored mask overlays
- `timing_ms`: inference timing

Values at the same array index belong to the same detection:

```text
scores[0] <-> boxes_xyxy[0] <-> masks_png_base64[0]
```

The helper scripts perform the health check, detection, and overlay export:

```bash
./scripts/health.sh
./scripts/detect.sh
./scripts/export_image.sh
```

`detect.sh` defaults to `input/sample.jpg`, prompt `dog`, confidence `0.5`, and writes
`output/result.json`. `export_image.sh [RESULT_JSON] [PNG_NAME] [DETECTION_INDEX]` always
writes inside `output/` and overwrites an existing PNG with the same name.

Set `include_masks=false` when only scores and boxes are needed.

## Command-line inference

```bash
docker compose run --rm efficientsam3 \
  infer /input/sample.jpg "dog" --confidence 0.5
```

## Precision

Edit `runtime.env`:

```dotenv
ESAM3_PRECISION=fp16
```

Supported values:

| Value | Use |
|---|---|
| `fp32` | Accuracy baseline; highest memory use |
| `fp16` | Recommended default on Orin |
| `int8` | Lowest precision; requires calibration |

After changing precision:

```bash
docker compose up -d --force-recreate
```

Each precision uses a separate engine cache.

## INT8 calibration

Place representative images in `calibration/images/`, then pass representative
prompts directly to the command:

```bash
docker compose run --rm \
  -e ESAM3_PRECISION=int8 \
  efficientsam3 calibrate-int8 \
  --images /calibration/images \
  --samples 50 \
  --prompt person \
  --prompt vehicle \
  --prompt dog
```

Build the INT8 engines:

```bash
docker compose run --rm \
  -e ESAM3_PRECISION=int8 \
  efficientsam3 build-engines
```

Set `ESAM3_PRECISION=int8` in `runtime.env`, then recreate the service.

Calibration images and prompts must represent real production inputs. Compare
INT8 masks, boxes, and scores against FP32 before deployment.

## Runtime settings

Important settings in `runtime.env`:

| Variable | Default | Description |
|---|---:|---|
| `ESAM3_PRECISION` | `fp16` | `fp32`, `fp16`, or `int8` |
| `AUTO_BUILD_ENGINES` | `1` | Build missing or stale engines at startup |
| `AUTO_CALIBRATE_INT8` | `0` | Calibrate missing/stale INT8 models at startup |
| `TRT_MAX_WORKSPACE_SIZE` | `1073741824` | TensorRT workspace bytes |
| `TRT_BUILDER_OPTIMIZATION_LEVEL` | `3` | TensorRT build effort, 0-5 |
| `ALLOW_CPU_FALLBACK` | `1` | Allow unsupported individual operators on CPU |
| `REQUIRE_TENSORRT` | `1` | Fail if TensorRT is unavailable |
| `MAX_UPLOAD_MB` | `20` | Maximum HTTP upload size |

To expose another host port:

```bash
HOST_PORT=9090 docker compose up -d
```

The container always listens on port 8080 internally.

## Service lifecycle

```bash
docker compose ps                 # status
docker compose logs -f            # logs
docker compose stop               # stop, keep container
docker compose start              # start again
docker compose down               # remove container
```

`restart: unless-stopped` keeps the service running and restarts it after a
Jetson reboot. `docker compose down` does not delete `cache/`.

## Troubleshooting

**`exec format error`:** The ARM64 image was started on an x86 laptop. Build
and run it on the Orin.

**`TensorrtExecutionProvider is unavailable`:** Run
`docker compose run --rm efficientsam3 doctor` and verify the NVIDIA Container
Runtime and JetPack installation.

**Permission denied under `/engines`:** Set `APP_UID` and `APP_GID` to the
current Jetson user's numeric IDs and make sure `cache/` is writable.

**Engine build is killed:** Stop other workloads, lower
`TRT_MAX_WORKSPACE_SIZE`, and use NVMe-backed swap when necessary.

**Cache fails after JetPack or model updates:** Stop the service and remove only
the affected cache directory, such as `cache/fp16/`, then start the service to
rebuild it.

## References

- [JetPack 6.2 release notes](https://docs.nvidia.com/jetson/jetpack/6.2/release-notes/index.html)
- [ONNX Runtime TensorRT EP](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)
=======
>>>>>>> b4a00a4dc6249f0f0fd07240f1eb7a1e289c32af
# JetsonOrin_TensorRT_SAM3_Optimized
