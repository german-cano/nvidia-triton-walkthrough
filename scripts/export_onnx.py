"""
export_onnx.py — Step 1: Export MobileNetV3-Small from PyTorch to ONNX.

What this script does
---------------------
1. Loads the MobileNetV3-Small state_dict saved by download_model.py.
2. Exports the model to ONNX format with a *dynamic batch dimension*, so Triton
   can process requests of any batch size at inference time.
3. Verifies the exported file with the ONNX checker and runs a quick forward
   pass through ONNXRuntime to confirm correctness.

What is ONNX?
-------------
ONNX (Open Neural Network Exchange) is a framework-agnostic intermediate
representation for neural networks.  Think of it as a compiled bytecode that
captures the model's compute graph in a standardised format that multiple
runtimes (ONNXRuntime, TensorRT, OpenVINO, CoreML, …) can consume.

Why export to ONNX first instead of going PyTorch → TensorRT directly?
-----------------------------------------------------------------------
TensorRT's ONNX parser is the most stable and well-supported ingestion path.
Going through ONNX gives you a clean, inspectable checkpoint that you can
verify in tools like Netron (https://netron.app) before committing to the
TRT build, which can take several minutes.

Usage
-----
    python3 scripts/download_model.py   # must run first
    python3 scripts/export_onnx.py

Output
------
    model_repository/mobilenet_trt/1/model.onnx
"""

import pathlib
import sys
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision.models as models

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = pathlib.Path(__file__).resolve().parent.parent
PT_PATH    = ROOT / "model_repository" / "mobilenet_trt" / "mobilenet_v3_small.pt"
ONNX_PATH  = ROOT / "model_repository" / "mobilenet_trt" / "1" / "model.onnx"

# dynamo=False uses the legacy TorchScript-based exporter, which is more
# TRT-compatible than the new dynamo exporter for standard vision models.
# Suppress the deprecation warning since we are intentionally using it.
warnings.filterwarnings("ignore", category=DeprecationWarning, module="torch.onnx")

if not PT_PATH.exists():
    print(f"ERROR: {PT_PATH} not found.")
    print("Run  python3 scripts/download_model.py  first.")
    sys.exit(1)

# ── Model ─────────────────────────────────────────────────────────────────────
print(f"Loading weights from {PT_PATH} …")

# Instantiate the architecture and load the saved state_dict.
model = models.mobilenet_v3_small()
model.load_state_dict(torch.load(PT_PATH, map_location="cpu"))

# eval() disables dropout and batch-norm training mode, which is mandatory
# before export — otherwise the graph contains non-deterministic nodes.
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters : {total_params:,}")

# ── Dummy input ───────────────────────────────────────────────────────────────
# The exporter traces the model with this tensor to record the compute graph.
# Shape: [batch=1, channels=3, height=224, width=224]  — standard ImageNet input.
dummy_input = torch.randn(1, 3, 224, 224)

# ── Export ────────────────────────────────────────────────────────────────────
print(f"\nExporting to ONNX → {ONNX_PATH}")

torch.onnx.export(
    model,
    dummy_input,
    str(ONNX_PATH),
    # Use the legacy tracing-based exporter (dynamo=False).
    # It is better tested with TensorRT's ONNX parser and produces cleaner
    # graphs than the newer dynamo exporter for standard vision models.
    dynamo=False,
    # opset 18 is fully supported by TensorRT 10.x and ONNXRuntime 1.18+.
    opset_version=18,
    # These names become the tensor identifiers used everywhere: in the
    # TensorRT build, in config.pbtxt, and in the Triton client requests.
    # They MUST be kept consistent across all files in this project.
    input_names=["input"],
    output_names=["output"],
    # dynamic_axes tells the exporter that dimension 0 (batch size) can vary
    # at runtime.  Without this, the exported graph is locked to batch=1.
    dynamic_axes={
        "input":  {0: "batch_size"},
        "output": {0: "batch_size"},
    },
    do_constant_folding=True,
)

print("  Export complete.")

# ── Structural verification ────────────────────────────────────────────────────
print("\nRunning ONNX structural checker …")
onnx_model = onnx.load(str(ONNX_PATH))
onnx.checker.check_model(onnx_model)
print("  ONNX graph is valid.")

# Print I/O shape info so it's easy to confirm the names match config.pbtxt.
for inp in onnx_model.graph.input:
    shape = [d.dim_value if d.dim_value > 0 else "dyn"
             for d in inp.type.tensor_type.shape.dim]
    print(f"  Input  '{inp.name}': {shape}")
for out in onnx_model.graph.output:
    shape = [d.dim_value if d.dim_value > 0 else "dyn"
             for d in out.type.tensor_type.shape.dim]
    print(f"  Output '{out.name}': {shape}")

# ── Runtime verification ───────────────────────────────────────────────────────
print("\nRunning ONNXRuntime forward pass …")
session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

dummy_np = np.random.randn(1, 3, 224, 224).astype(np.float32)
outputs  = session.run(["output"], {"input": dummy_np})
logits   = outputs[0]   # shape: (1, 1000)

print(f"  Output shape : {logits.shape}")
print(f"  Top-1 class  : {logits.argmax()}")
print(f"  Min / Max    : {logits.min():.4f} / {logits.max():.4f}")
print("\nDone.  Artifact saved to:", ONNX_PATH)
