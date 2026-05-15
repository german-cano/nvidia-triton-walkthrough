# 07 — Starting the Triton Server

## Prerequisites

Before starting the server:
- [ ] `model_repository/mobilenet_trt/1/model.onnx` exists (produced by `export_onnx.py`)
- [ ] `model_repository/mobilenet_trt/1/model.plan` exists (produced by the `model-exporter` service)
- [ ] Docker is running with the NVIDIA Container Toolkit configured (see [01-prerequisites.md](01-prerequisites.md))

---

## The Startup Workflow

This project separates engine building from serving into two distinct steps:

```
bash exec/run.sh
       │
       ├─ Step 1: docker compose run --rm model-exporter
       │          └─ nvcr.io/nvidia/tensorrt:24.08-py3 container
       │          └─ runs export_models.sh
       │          └─ builds model.plan for any model that has .onnx but no .plan
       │          └─ container exits when done
       │
       └─ Step 2: docker compose up triton-server
                  └─ nvcr.io/nvidia/tritonserver:24.08-py3 container
                  └─ loads all models from model_repository/
                  └─ stays running, serving requests
```

---

## Option A — Run script (recommended)

```bash
# Foreground (see server logs directly)
bash exec/run.sh

# Background
bash exec/run.sh --detach
```

---

## Option B — Manual steps

```bash
# Step 1: Build TensorRT engines
docker compose run --rm model-exporter

# Step 2: Start the server
docker compose up triton-server

# Or in the background:
docker compose up -d triton-server
```

---

## What happens on startup

Triton scans `model_repository/` and loads every model.  With `--model-control-mode=explicit --load-model=*`, it explicitly loads all models on startup (explicit mode gives finer control for production hot-reload scenarios).

Startup logs:

```
I ... loading: preprocessing:1
I ... loading: mobilenet_trt:1
I ... loading: ensemble_pipeline:1
I ... successfully loaded 'preprocessing' version 1
I ... successfully loaded 'mobilenet_trt' version 1
I ... successfully loaded 'ensemble_pipeline' version 1
I ... Started HTTPService at 0.0.0.0:8000
I ... Started GRPCInferenceService at 0.0.0.0:8001
```

Wait until all three models report `successfully loaded`.

---

## Health checks

```bash
# Server process alive?
curl http://localhost:8000/v2/health/live

# All models loaded?
curl http://localhost:8000/v2/health/ready

# Individual model ready?
curl http://localhost:8000/v2/models/preprocessing/ready
curl http://localhost:8000/v2/models/mobilenet_trt/ready
curl http://localhost:8000/v2/models/ensemble_pipeline/ready

# List all loaded models
curl http://localhost:8000/v2/models | python3 -m json.tool

# Get model metadata (input/output shapes)
curl http://localhost:8000/v2/models/ensemble_pipeline | python3 -m json.tool
```

---

## Ports

| Port | Protocol | Purpose |
|---|---|---|
| 8000 | HTTP | KServe v2 REST API |
| 8001 | gRPC | KServe v2 gRPC API |

Override in `.env`:
```
TRITON_HTTP_PORT=8000
TRITON_GRPC_PORT=8001
```

---

## Reading server logs

| Log pattern | Meaning |
|---|---|
| `successfully loaded 'X' version N` | Model is ready |
| `failed to load 'X'` | Check the lines above for the error |
| `tensor 'X' not found` | Tensor name mismatch in ensemble config |
| `Engine deserialization failed` | `.plan` built on different GPU — rebuild |
| `dynamic library not found` | Python backend missing dependency |

---

## Stopping the server

```bash
docker compose down
```

---

## Hot-reload a model without restarting

With `--model-control-mode=explicit`, Triton does not auto-reload on file change.  Use the REST API:

```bash
# Reload a specific model (e.g., after updating model.plan)
curl -X POST http://localhost:8000/v2/repository/models/mobilenet_trt/load

# Unload a model
curl -X POST http://localhost:8000/v2/repository/models/mobilenet_trt/unload
```

---

## Next Step

→ [08-http-and-grpc-clients.md](08-http-and-grpc-clients.md)
