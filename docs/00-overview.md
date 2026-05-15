# 00 — Overview: The Full Stack at a Glance

This document explains *why* each piece of the pipeline exists before you touch any code.  Read it once; refer back whenever a later step feels disconnected from the big picture.

---

## The Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            DEVELOPMENT (your machine)                       │
│                                                                             │
│   torchvision                                                               │
│   MobileNetV3-Small ──► export_onnx.py ──► mobilenet_v3.onnx               │
│   (pretrained)                                                              │
│                                    │                                        │
│                                    ▼                                        │
│                           build_engine.py ──► mobilenet_v3.plan             │
│                                    │                                        │
└────────────────────────────────────┼────────────────────────────────────────┘
                                     │
                             copy to model_repository/
                                     │
┌────────────────────────────────────▼────────────────────────────────────────┐
│                         TRITON SERVER (Docker container)                    │
│                                                                             │
│   model_repository/                                                         │
│   ├── preprocessing/        ← Python backend (resize + normalise)          │
│   ├── mobilenet_trt/        ← TensorRT plan backend                        │
│   └── ensemble_pipeline/    ← routes raw image → preprocessing → TRT       │
│                                                                             │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     │  HTTP :8000 / gRPC :8001
                                     ▼
                              client_http.py
                              client_grpc.py
                              test_pipeline.py
```

---

## What Each Layer Adds

### PyTorch model (starting point)

MobileNetV3-Small is a lightweight convolutional network trained on ImageNet 1K.  We use the pretrained weights from `torchvision` — no training needed.

**Why not serve PyTorch directly?**  You can (with Triton's PyTorch backend), but a raw PyTorch model runs every op in Python and cannot fuse layers.  Going through ONNX → TensorRT typically gives **2–5× lower latency** and **2–4× higher throughput** on NVIDIA GPUs.

---

### ONNX (Open Neural Network Exchange)

ONNX is a framework-agnostic intermediate representation.  `torch.onnx.export` traces the model's compute graph and saves it as a `.onnx` file that any ONNX-compatible runtime can load.

Think of it like compiling source code to bytecode: PyTorch is the source, ONNX is the bytecode, TensorRT is the native binary.

**What you gain:**
- A portable, inspectable checkpoint (open in [Netron](https://netron.app))
- Stable input point for TensorRT's ONNX parser
- Easy verification with ONNXRuntime before the long TRT build

---

### TensorRT

TensorRT analyses the ONNX graph and:

1. **Layer fusion** — merges e.g. Conv + BatchNorm + ReLU into a single GPU kernel
2. **Kernel auto-selection** — benchmarks multiple CUDA implementations and picks the fastest for *your specific GPU*
3. **Precision reduction** — optionally converts weights to FP16 (or INT8), halving memory bandwidth

The result is a `.plan` file — a GPU-specific binary.  **It is not portable across different GPU architectures.**  You must regenerate it on the deployment GPU.

**Build time is slow (2–10 min) but inference is fast.**  The build happens once at deployment; the compiled engine is reused for every request.

---

### Triton Inference Server

Triton is NVIDIA's production-grade model serving platform.  It:

- Serves multiple models simultaneously from a single process
- Handles HTTP and gRPC via the [KServe v2 inference protocol](https://kserve.github.io/website/0.10/modelserving/data_plane/v2_protocol/)
- **Dynamic batching** — groups concurrent requests into a single GPU call automatically
- **Model ensembles** — chains models together server-side with zero network hops between steps

---

### Ensemble pipeline

Instead of making the client do two requests (preprocessing, then inference), the ensemble is a routing table that tells Triton: *"when you receive a request for `ensemble_pipeline`, pass the raw image through `preprocessing` first, then send the result to `mobilenet_trt`, and return the final output to the client."*

The client sends one request and gets one response.  Tensors flow between models in GPU memory — no serialisation or network hops between steps.

---

## Next Steps

1. [01-prerequisites.md](01-prerequisites.md) — set up Docker, NVIDIA drivers, and Python
2. [02-export-to-onnx.md](02-export-to-onnx.md) — export the model
