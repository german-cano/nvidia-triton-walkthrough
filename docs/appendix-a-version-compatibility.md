# Appendix A — Version Compatibility Table

This walkthrough is tested with the following pinned versions.  When upgrading any component, consult the NVIDIA compatibility matrix linked at the bottom of this page.

---

## Pinned Versions

| Component | Version used | Notes |
|---|---|---|
| NVIDIA Driver | ≥ 525.xx | Required for CUDA 12.x |
| CUDA | 12.2 | Bundled in NGC containers |
| cuDNN | 8.9 | Bundled in NGC containers |
| TensorRT | 10.0 | Bundled in `tritonserver:24.08-py3` |
| ONNX opset | 17 | Set in `export_onnx.py` |
| Triton Inference Server | 24.08 | NGC tag `24.08-py3` |
| Triton SDK (client tools) | 24.08 | NGC tag `24.08-py3-sdk` |
| PyTorch | 2.3.x | For `export_onnx.py` |
| torchvision | 0.18.x | For MobileNetV3 weights |
| onnx (Python) | 1.16.x | For structural verification |
| onnxruntime | 1.18.x | For runtime verification |
| tritonclient | 2.47.x | HTTP + gRPC client |
| numpy (inside Triton container) | 1.26.x | **Must stay on 1.x.** `pip install opencv-python-headless` will upgrade to numpy 2.x unless you pin `"numpy<2"`. numpy 2.x breaks `pb_utils.Tensor`'s C++ buffer protocol in Triton 24.08. |
| numpy (client scripts) | 2.x | Client-side numpy has no constraint. |
| Pillow | 10.3.x | |
| opencv-python-headless | 4.9.x | Used inside model.py |

---

## NGC Container Tags

NGC containers follow the format `YY.MM-py3`.  The `24.08` tag corresponds to August 2024 software stack.

```bash
# Check TRT version inside the container
docker run --rm nvcr.io/nvidia/tritonserver:24.08-py3 \
    python3 -c "import tensorrt; print(tensorrt.__version__)"

# Check Triton version
docker run --rm nvcr.io/nvidia/tritonserver:24.08-py3 \
    tritonserver --version
```

---

## ONNX Opset ↔ TensorRT Compatibility

| ONNX Opset | Minimum TRT version |
|---|---|
| 13 | TRT 8.0 |
| 15 | TRT 8.4 |
| 16 | TRT 8.5 |
| 17 | TRT 8.6 / 10.0 |
| 18 | TRT 10.0+ |
| 19–20 | TRT 10.3+ |

If you get `Unsupported ONNX opset version` during the TRT build, lower the `opset_version` in `export_onnx.py`.

---

## Python Backend API Version

The `triton_python_backend_utils` API is versioned separately.  Check the version inside the container:

```bash
docker run --rm nvcr.io/nvidia/tritonserver:24.08-py3 \
    python3 -c "import triton_python_backend_utils as pb; print(pb.__version__)"
```

The `get_input_tensor_by_name` / `InferenceResponse` / `Tensor` API used in this walkthrough is stable since Triton 21.08.

---

## Official Compatibility Resources

- [NVIDIA TensorRT Support Matrix](https://docs.nvidia.com/deeplearning/tensorrt/support-matrix/index.html)
- [Triton Inference Server Release Notes](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/index.html)
- [ONNX Operator Status in TensorRT](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)
- [NGC Catalog — tritonserver](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver)
