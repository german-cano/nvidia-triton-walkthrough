# Appendix B — Glossary

Terms are listed alphabetically.

---

**Backend**
A Triton plugin that handles a specific model format.  Examples: `python`, `tensorrt`, `onnxruntime`, `pytorch`.  Specified with the `backend:` field in config.pbtxt.

**Builder (TensorRT)**
The `trt.Builder` object that orchestrates the TRT engine compilation process.  Takes a Network and BuilderConfig and produces a serialised engine.

**BuilderConfig (TensorRT)**
Compilation flags passed to the Builder: workspace size, precision flags (FP16, INT8), optimisation profiles.

**Calibration (TensorRT INT8)**
The process of running a small representative dataset through the model to compute per-layer quantisation scales for INT8 precision.  Not required for FP16.

**CHW**
Channels-first memory layout: `[channels, height, width]`.  Used by PyTorch, TensorRT, and most CUDA kernels.  Contrast with HWC (used by OpenCV and PIL by default).

**config.pbtxt**
Protocol Buffers text-format configuration file that every Triton model requires.  Defines the model name, backend, input/output tensor shapes and dtypes, batching settings, and instance group.

**Dynamic Batching**
Triton feature that automatically groups multiple incoming requests into a single batched inference call.  Configured via the `dynamic_batching {}` block in config.pbtxt.

**Ensemble**
A Triton model type (specified with `platform: "ensemble"`) that routes tensors between real models server-side.  No neural network weights; just a routing DAG.

**Engine / Plan (TensorRT)**
The compiled, GPU-specific binary produced by TensorRT.  The `.plan` file is loaded by Triton's TensorRT backend.  Not portable across different GPU architectures.

**FP16**
Half-precision floating point (16-bit).  TensorRT can execute kernels in FP16 when `BuilderFlag.FP16` is set, halving memory bandwidth at minimal accuracy cost for most classification models.

**HWC**
Height-Width-Channels memory layout: `[height, width, channels]`.  The default for PIL, OpenCV, and camera frame buffers.  Must be transposed to CHW before feeding into a PyTorch/TRT model.

**ImageNet**
A large image classification dataset with 1.28 million training images across 1000 classes.  The standard benchmark for image classification models.  ImageNet normalisation constants (mean/std) are applied in preprocessing.

**instance_group**
config.pbtxt field that controls how many parallel model instances Triton creates and on which devices.

**KServe v2 Inference Protocol**
Open REST + gRPC API standard implemented by Triton, BentoML, Seldon, and other serving frameworks.  Defines the `/v2/models/<name>/infer` endpoint contract.

**Layer Fusion (TensorRT)**
TRT optimization that merges adjacent operations (Conv + BatchNorm + ReLU → single kernel), reducing GPU memory round-trips.

**MobileNetV3**
A lightweight convolutional neural network architecture from Google, designed for mobile/edge inference.  MobileNetV3-Small has ~2.5M parameters.

**Model Repository**
The directory Triton reads models from (`--model-repository` flag).  Each subdirectory is one model, with integer subdirectories for versions.

**NGC (NVIDIA GPU Cloud)**
NVIDIA's container registry and software hub.  Provides official Triton container images at `nvcr.io/nvidia/tritonserver`.

**ONNX (Open Neural Network Exchange)**
Framework-agnostic intermediate representation for neural network compute graphs.  Acts as the bridge between PyTorch and TensorRT.

**ONNX Opset**
ONNX versioning scheme for the operator set.  Higher opsets support newer operators.  Set via `opset_version` in `torch.onnx.export`.

**OnnxParser (TensorRT)**
TRT class that reads an ONNX file and populates a `Network` object for compilation.

**Optimisation Profile (TensorRT)**
Defines min/opt/max shapes for dynamic dimensions.  Required when the ONNX graph has dynamic axes.  TRT generates kernels optimised for the `opt` shape.

**pb_utils (`triton_python_backend_utils`)**
Python module injected by Triton's Python backend at runtime.  Provides `Tensor`, `InferenceResponse`, `get_input_tensor_by_name`, and other utilities for Python backend models.

**Plan**
See **Engine**.

**Platform**
config.pbtxt field used instead of `backend` for ensemble models.  `platform: "ensemble"` is the only valid value.

**TritonPythonModel**
The class interface that Python backend `model.py` files must implement: `initialize`, `execute`, `finalize`.

**Version Policy**
config.pbtxt field controlling which numeric version directories Triton serves: `LATEST` (default), `ALL`, or `SPECIFIC`.
