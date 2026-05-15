# 03 — Build TensorRT Engine

## What is TensorRT?

TensorRT is NVIDIA's inference optimisation library.  It takes an ONNX graph and produces a GPU-specific binary called an **engine** (or **plan**) that runs as fast as possible on *your specific hardware*.

### What TRT does under the hood

1. **Layer fusion** — merges adjacent operations (Conv → BatchNorm → ReLU) into a single CUDA kernel to reduce memory round-trips
2. **Kernel auto-selection** — benchmarks multiple CUDA kernel implementations and keeps the fastest one
3. **Precision calibration** — optionally converts FP32 weights to FP16 or INT8, halving or quartering memory bandwidth
4. **Memory planning** — reuses GPU memory buffers where possible

The build process is slow (2–10 min for MobileNetV3) because TRT actually runs candidate kernels on the GPU.  The resulting `.plan` file is reused for every inference request at essentially no overhead.

---

## Key Concepts

### Optimisation Profiles (dynamic shapes)

Because the ONNX export used `dynamic_axes` (batch dimension is symbolic), TRT needs to know the range of batch sizes at build time.

`trtexec` expresses this via `--minShapes`, `--optShapes`, `--maxShapes`:

| Flag | Meaning |
|---|---|
| `--minShapes` | Smallest shape TRT must handle correctly |
| `--optShapes` | Shape TRT optimises kernels for — pick your most common batch size |
| `--maxShapes` | Largest shape TRT must handle correctly |

### FP16 precision

`--fp16` allows TRT to use half-precision kernels.  For ImageNet classification this loses < 0.1% accuracy while roughly doubling throughput.  No calibration data required.

### Engine portability

A `.plan` built on an A100 will **not** load on a T4.  Always build on the same GPU that will run inference.  This is why `.plan` files are gitignored and generated at deployment time.

---

## How the build works in this project

The engine is built using **`trtexec`** — NVIDIA's command-line TRT tool — rather than a Python script.  This mirrors how your team does it in production.

### Per-model script: `export_to_tensor.sh`

Each model that needs a TRT engine ships an `export_to_tensor.sh` file inside its model directory:

```
model_repository/
└── mobilenet_trt/
    ├── config.pbtxt
    ├── export_to_tensor.sh    ← trtexec command lives here
    └── 1/
        ├── model.onnx         ← produced by export_onnx.py
        └── model.plan         ← produced by export_to_tensor.sh (gitignored)
```

Contents of `model_repository/mobilenet_trt/export_to_tensor.sh`:

```bash
trtexec \
    --onnx=/var/app/models/mobilenet_trt/1/model.onnx \
    --saveEngine=/var/app/models/mobilenet_trt/1/model.plan \
    --minShapes=input:1x3x224x224 \
    --optShapes=input:8x3x224x224 \
    --maxShapes=input:32x3x224x224 \
    --fp16 \
    --skipInference \
    --memPoolSize=workspace:2048
```

`--skipInference` skips the post-build timing run (faster for deployment).  Remove it if you want a build-time latency report.

### Orchestrator: `services/exporter/scripts/export_models.sh`

This script scans the entire `model_repository/` and automatically:
- **Skips** ensemble models (only `.gitkeep` in version dir)
- **Skips** Python-only models (only `.py` files)
- **Skips** models that already have `model.plan`
- **Calls** `export_to_tensor.sh` for any model with `.onnx` but no `.plan`

This means adding a new model is as simple as dropping its `.onnx` + `export_to_tensor.sh` into the model directory — no changes to the orchestrator needed.

---

## Running the build

### Option A — Automatic (recommended)

```bash
# Runs the exporter first, then starts the server
bash exec/run.sh
```

### Option B — Manual (via Docker Compose)

```bash
docker compose run --rm model-exporter
```

### Option C — Manual (bare docker, for debugging)

```bash
docker run --rm --gpus all \
    -v $(pwd)/model_repository:/var/app/models \
    -v $(pwd)/services/exporter/scripts:/var/app/exporter/scripts \
    nvcr.io/nvidia/tensorrt:24.08-py3 \
    bash /var/app/exporter/scripts/export_models.sh
```

Expected output:

```
Searching for ONNX models to export to TensorRT...
  [ensemble]  /var/app/models/ensemble_pipeline/ — skipping
  [python]    /var/app/models/preprocessing/ — skipping
  [building]  /var/app/models/mobilenet_trt/ ...
&&&& PASSED TensorRT.trtexec # ... (build log)
  [done]      /var/app/models/mobilenet_trt/ — model.plan created
Export finished.
```

---

## Verify the engine

```bash
ls -lh model_repository/mobilenet_trt/1/
# -rw-r--r--  model.onnx   (produced by export_onnx.py)
# -rw-r--r--  model.plan   (produced by export_to_tensor.sh)
```

If you run the build again after a `.plan` already exists, the orchestrator skips it:

```
  [ready]     /var/app/models/mobilenet_trt/ — model.plan exists, skipping
```

---

## Common pitfalls

| Problem | Cause | Fix |
|---|---|---|
| `Error: model.onnx not found` | `export_onnx.py` was not run yet | Run Step 1 first |
| `[TRT] Could not find any supported ONNX opset` | Opset > what TRT supports | Lower `opset_version` in `export_onnx.py` to 13 or 16 |
| `Engine deserialization failed` at Triton load | `.plan` built on different GPU | Delete `model.plan` and rebuild on the deployment GPU |
| Build hangs > 30 min | GPU OOM during kernel timing | Reduce `--maxShapes` batch size or `--memPoolSize` |
| `CUDA driver version is insufficient` | Driver too old for CUDA 12 | Upgrade to driver ≥ 525 |

---

## Next Step

→ [04-model-repository-layout.md](04-model-repository-layout.md)
