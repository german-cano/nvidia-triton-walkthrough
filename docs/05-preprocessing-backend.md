# 05 — Python Backend: Preprocessing Model

## Why this model uses `max_batch_size: 0`

The preprocessing model sets `max_batch_size: 0` (batching disabled) rather than `max_batch_size: 32`.  Reason: the input has two dynamic spatial dimensions `[-1, -1, 3]` (any image resolution).  In Triton 24.08, when `max_batch_size > 0` is combined with a Python backend that has multi-dimensional dynamic inputs, the HTTP response path fails to validate output tensor shapes correctly — the output data arrives with 0 bytes even though the shape metadata is correct.

Setting `max_batch_size: 0` bypasses Triton's batch management entirely.  The client passes the batch dimension explicitly (`[1, H, W, 3]`) and the backend returns it explicitly (`[1, 3, 224, 224]`).  The downstream `mobilenet_trt` model still uses `max_batch_size: 32` because TensorRT handles batching natively and Triton's built-in TRT backend does not have this issue.

---

## Configuring preprocessing via config.pbtxt parameters

All tunable settings are exposed as `parameters` in `config.pbtxt` — no code changes needed:

```protobuf
parameters: { key: "RESIZED_SIZE"    value: { string_value: "224x224" } }
parameters: { key: "MEAN"            value: { string_value: "0.485,0.456,0.406" } }
parameters: { key: "STD"             value: { string_value: "0.229,0.224,0.225" } }
parameters: { key: "CONVERT_BGR2RGB" value: { string_value: "0" } }
```

`model.py` reads these in `initialize()` via `json.loads(args["model_config"])`.  This pattern lets you reuse the same `model.py` for different models by just changing the config.

---

## Why preprocess inside Triton?

You could preprocess the image on the client side before sending it.  The reasons to do it server-side instead:

1. **Client simplicity** — the client sends raw pixels; no library dependencies, no normalisation logic to maintain in every language you call from
2. **Consistency** — one canonical preprocessing implementation; no risk of subtle differences between Python, Java, and C++ clients
3. **Batching** — Triton's dynamic batching aggregates images from multiple clients and passes them to `execute()` together; preprocessing benefits from this vectorisation
4. **Ensemble efficiency** — when chained in an ensemble, the output tensor stays in GPU/CPU memory and is never serialised or sent over the network

---

## Python Backend Basics

The Python backend executes a `model.py` file located in the model version directory.  Triton manages the Python subprocess lifecycle.

### TritonPythonModel interface

You must implement exactly these three methods:

```python
class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        """
        Called once when Triton loads the model.
        Load heavy resources here: model weights, vocabularies, CUDA buffers.
        args keys: model_config, model_name, model_version, model_repository,
                   triton_version, model_instance_name, model_instance_kind,
                   model_instance_device_id
        """

    def execute(self, requests: list) -> list:
        """
        Called for each batch of requests.
        Must return a list of pb_utils.InferenceResponse of the same length.
        Never raise exceptions here — return error responses instead.
        """

    def finalize(self) -> None:
        """Called once when Triton unloads the model. Release resources."""
```

### pb_utils — the Triton Python utilities module

`triton_python_backend_utils` (aliased as `pb_utils`) is injected by Triton at runtime.  It is **not pip-installable** — only available inside the Triton container.

Key classes:

| Class / Function | Purpose |
|---|---|
| `pb_utils.get_input_tensor_by_name(request, "NAME")` | Read an input tensor from a request |
| `tensor.as_numpy()` | Convert to numpy array |
| `pb_utils.Tensor("NAME", np_array)` | Create an output tensor |
| `pb_utils.InferenceResponse(output_tensors=[…])` | Successful response |
| `pb_utils.InferenceResponse(error=pb_utils.TritonError("msg"))` | Error response |
| `pb_utils.triton_string_to_numpy(dtype_str)` | Convert Triton dtype string to numpy dtype |

---

## What our `model.py` does

```
Input:  RAW_IMAGE — UINT8 tensor [H, W, 3]  (any resolution)
Output: PREPROCESSED — FP32 tensor [3, 224, 224]
```

Step-by-step:

```
1. as_numpy()  →  uint8 [H, W, 3]
2. cv2.resize  →  uint8 [224, 224, 3]
3. / 255.0     →  float32 [224, 224, 3]  (scale to 0-1)
4. - mean      →  float32 [224, 224, 3]  (ImageNet mean per channel)
5. / std       →  float32 [224, 224, 3]  (ImageNet std per channel)
6. transpose   →  float32 [3, 224, 224]  (HWC → CHW)
```

### ImageNet normalisation constants

These values come from the statistics of the ImageNet training set.  Using the wrong values (e.g., scaling to [−1, 1] instead of ImageNet stats) will degrade accuracy significantly even though the shapes match.

```python
mean = [0.485, 0.456, 0.406]  # per-channel mean (RGB)
std  = [0.229, 0.224, 0.225]  # per-channel std  (RGB)
```

---

## Handling multiple requests in `execute()`

When dynamic batching is enabled, Triton may pass multiple requests to `execute()` in a single call.  Our implementation loops over them:

```python
def execute(self, requests):
    responses = []
    for request in requests:
        image = pb_utils.get_input_tensor_by_name(request, "RAW_IMAGE").as_numpy()
        result = _preprocess(image)
        responses.append(pb_utils.InferenceResponse(
            output_tensors=[pb_utils.Tensor("PREPROCESSED", result)]
        ))
    return responses
```

**The return list must have the same length as `requests`.**  If you raise an unhandled exception, Triton marks the entire batch as failed.  Always catch exceptions and return error responses for individual items instead.

---

## Test preprocessing in isolation

Before testing the full ensemble, confirm the preprocessing model alone works:

```bash
# From inside the client container or with tritonclient installed locally
python3 scripts/test_pipeline.py --url localhost:8000
# Stage 2 will run and report PASS for output shape [1, 3, 224, 224] float32
```

Or with curl (raw HTTP for debugging):

```bash
curl -X POST http://localhost:8000/v2/models/preprocessing/ready
# {"ready":true}
```

---

## Next Step

→ [06-ensemble-pipeline.md](06-ensemble-pipeline.md)
