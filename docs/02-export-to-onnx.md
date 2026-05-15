# 02 — Export PyTorch Model to ONNX

## What is ONNX?

ONNX (Open Neural Network Exchange) is a portable, framework-agnostic format for representing neural network compute graphs.  When you export a PyTorch model to ONNX, you are recording the sequence of mathematical operations (Conv2d, BatchNorm, ReLU, …) along with the trained weights in a standardised binary file.

The key insight: once you have the `.onnx` file, you are no longer tied to PyTorch.  Any runtime that speaks ONNX — TensorRT, ONNXRuntime, OpenVINO, CoreML — can load and execute it.

### ONNX Operator Sets (opsets)

ONNX evolves over time.  Each version adds new operators or changes existing ones.  When you export you pin an `opset_version`.  We use **opset 18** because:
- TensorRT 10.x supports it fully
- ONNXRuntime 1.18+ supports it
- It is the default output of the PyTorch 2.x tracing exporter

---

## What `export_onnx.py` does

1. Loads `MobileNetV3-Small` with pretrained ImageNet weights from `torchvision`
2. Calls `model.eval()` — disables dropout and batch-norm training mode
3. Calls `torch.onnx.export()` with `dynamic_axes` so the batch dimension is flexible
4. Verifies the exported file with `onnx.checker.check_model()`
5. Runs a forward pass through ONNXRuntime to confirm the output shape

### Why `model.eval()` is mandatory

In training mode, batch normalisation computes statistics from the current batch.  In eval mode, it uses the stored running mean/variance.  If you export in training mode, the graph contains extra nodes that TensorRT cannot parse and the output will be non-deterministic.

### Why `dynamic_axes`?

By default, `torch.onnx.export` fixes every dimension at the value of the dummy input (batch=1).  With `dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}` we tell the exporter that dimension 0 is symbolic.  TensorRT and Triton can then handle any batch size up to the `max` defined in the optimisation profile.

---

## Run the script

```bash
# Option A — locally (requires torch, onnx, onnxruntime installed)
python3 scripts/export_onnx.py

# Option B — inside the NGC container
docker run --rm --gpus all \
    -v $(pwd):/workspace \
    -w /workspace \
    nvcr.io/nvidia/tritonserver:24.08-py3 \
    python3 scripts/export_onnx.py
```

Expected output:

```
Loading MobileNetV3-Small with ImageNet pretrained weights …
  Parameters : 2,542,856

Exporting to ONNX → artifacts/mobilenet_v3.onnx
  Export complete.

Running ONNX structural checker …
  ONNX graph is valid.
  Input  'input':  ['dyn', 3, 224, 224]
  Output 'output': ['dyn', 1000]

Running ONNXRuntime forward pass …
  Output shape : (1, 1000)
  Top-1 class  : 281
  Min / Max    : -3.4521 / 6.1234

Done.  Artifact saved to: artifacts/mobilenet_v3.onnx
```

---

## Verify with Netron (optional)

[Netron](https://netron.app) is a free browser-based graph visualiser.  Drag `artifacts/mobilenet_v3.onnx` onto the page to inspect every layer, its shapes, and operator types.  This is useful for debugging TensorRT parse errors — if TRT fails to parse an op, you can find it visually in Netron and trace back to the PyTorch layer that produced it.

---

## Common pitfalls

| Problem | Cause | Fix |
|---|---|---|
| `Unsupported ONNX opset version` | TRT version is older than opset 18 | Lower `opset_version` to 17 or 16 |
| `Expected all tensors to be on same device` | Model is on GPU, dummy input is on CPU | Add `dummy_input = dummy_input.cuda()` |
| `RuntimeError: Export of HardSwish is not supported` | Old PyTorch version | Upgrade to torch ≥ 2.0 |
| Output shape shows fixed batch size | `dynamic_axes` was not set | Add the `dynamic_axes` argument |
| ONNX checker fails with `Type Error` | Some op uses an unsupported data type | Check the error message for the node name; inspect in Netron |

---

## Next Step

→ [03-build-tensorrt-engine.md](03-build-tensorrt-engine.md)
