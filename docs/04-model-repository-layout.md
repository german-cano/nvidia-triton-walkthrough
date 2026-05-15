# 04 — Model Repository Layout & config.pbtxt Reference

## The Model Repository

Triton's `--model-repository` flag points to a directory with a specific layout.  Every model lives in its own subdirectory, versioned by number:

```
model_repository/
├── preprocessing/          ← model name (must match config.pbtxt "name" field)
│   ├── config.pbtxt        ← model configuration
│   └── 1/                  ← version 1 (integer directory name)
│       └── model.py        ← Python backend entry point
│
├── mobilenet_trt/
│   ├── config.pbtxt
│   └── 1/
│       └── model.plan      ← TensorRT serialised engine
│
└── ensemble_pipeline/
    ├── config.pbtxt
    └── 1/
        └── .gitkeep        ← no model file needed for ensembles
```

### Why versioning?

The integer subdirectory is the **version**.  You can deploy `1/` and `2/` simultaneously.  Triton supports version policies:

- `ALL` — serve all versions
- `LATEST` — serve only the newest version (default)
- `SPECIFIC` — serve a pinned list of versions

This lets you do A/B testing or canary rollouts without restarting the server.

---

## config.pbtxt — Complete Field Reference

Every model needs a `config.pbtxt` (Protocol Buffers text format).  With `--strict-model-config=false` (our docker-compose default) Triton can auto-generate minimal configs for TRT and ONNX models, but we write them explicitly for clarity and control.

### Top-level fields

```protobuf
name: "my_model"
```
Must match the directory name exactly.  Triton raises a load error if they differ.

---

```protobuf
backend: "python"      # for Python models
backend: "tensorrt"    # for TRT plan models
backend: "onnxruntime" # for ONNX models
platform: "ensemble"   # for ensemble models (uses platform, NOT backend)
```
Selects which Triton backend runtime loads this model.  `backend` and `platform` are mutually exclusive; use `platform` only for ensembles.

---

```protobuf
max_batch_size: 32
```
Maximum number of samples Triton may group into a single inference call.

| Value | Meaning | `dims` convention | Client sends |
|---|---|---|---|
| `0` | Batching disabled | `dims` **includes** the batch dim, e.g. `[-1, -1, -1, 3]` | `[B, H, W, C]` |
| `> 0` | Triton manages batching | `dims` **excludes** the batch dim, e.g. `[3, 224, 224]` | `[B, C, H, W]` — Triton strips/adds dim 0 |

**This project uses both:**
- `preprocessing` — `max_batch_size: 0` (batch explicit in dims and in every tensor shape sent/received)
- `mobilenet_trt` — `max_batch_size: 32` (Triton handles the batch dim; dims declare per-sample shape)

**Why not `max_batch_size: 32` for preprocessing?**  In Triton 24.08, the Python backend's C++ stub validates output tensor shapes strictly.  For models with dynamic-resolution inputs (dims `[-1, -1, 3]`), the extra dynamic dim causes a shape check failure in the HTTP response path.  Using `max_batch_size: 0` with explicit batch dims avoids this entirely and is simpler to reason about for preprocessing stages.

---

### Input / Output fields

```protobuf
input [
  {
    name:      "my_input"
    data_type: TYPE_FP32
    dims:      [ 3, 224, 224 ]
  }
]
```

| Field | Description |
|---|---|
| `name` | Must exactly match what the model code or engine expects |
| `data_type` | `TYPE_FP32`, `TYPE_UINT8`, `TYPE_INT32`, `TYPE_BYTES`, … — see [Triton data type table](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html) |
| `dims` | Shape of ONE sample.  `-1` = dynamic dimension.  Batch dim is excluded when `max_batch_size > 0` |
| `reshape` | Optional: reshape tensor between client shape and model shape |
| `allow_ragged_batch` | For variable-length inputs (NLP); rarely needed for vision |

---

### Dynamic batching

```protobuf
dynamic_batching {
  preferred_batch_size:        [ 4, 8 ]
  max_queue_delay_microseconds: 100
}
```

| Field | Meaning |
|---|---|
| `preferred_batch_size` | Hint sizes.  Triton tries to fill requests up to these sizes before dispatching.  Pick values that match your TRT optimisation profile `opt` shape. |
| `max_queue_delay_microseconds` | How long to wait to accumulate a full preferred batch.  Higher value → better GPU utilisation, higher latency.  100 µs is conservative; try 1000–5000 µs for throughput-oriented workloads. |

Without `dynamic_batching`, Triton dispatches each request immediately as a batch of 1.

---

### Instance group

```protobuf
instance_group [
  {
    kind:  KIND_GPU
    gpus:  [ 0 ]
    count: 1
  }
]
```

| Field | Meaning |
|---|---|
| `kind` | `KIND_GPU`, `KIND_CPU`, `KIND_MODEL` (auto), `KIND_AUTO` |
| `gpus` | List of GPU device indices.  Ignored for `KIND_CPU`. |
| `count` | Number of model instances to create on each device.  Multiple instances increase concurrency at the cost of GPU memory. |

For TensorRT models: each instance holds its own TRT execution context, which is not thread-safe.  `count: 2` allows two concurrent inference calls.

---

### Versioning policy (optional)

```protobuf
version_policy {
  latest { num_versions: 1 }  # default: serve only the latest version
}

version_policy {
  all {}                       # serve all versions
}

version_policy {
  specific { versions: [1, 3] } # serve exactly these versions
}
```

---

## Next Step

→ [05-preprocessing-backend.md](05-preprocessing-backend.md)
