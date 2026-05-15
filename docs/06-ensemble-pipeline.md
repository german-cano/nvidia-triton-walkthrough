# 06 — Ensemble Pipeline

## What is a Triton Ensemble?

A Triton ensemble is a model that has no neural network weights of its own.  Instead, it is a **routing table** that describes how tensors should flow between real models.

When a client sends a request to `ensemble_pipeline`, Triton:
1. Routes the input to `preprocessing`
2. Takes `preprocessing`'s output and routes it to `mobilenet_trt`
3. Returns `mobilenet_trt`'s output back to the client

From the client's perspective this looks like a single model call.  Internally, tensors pass directly between models in server memory — no serialisation, no network round-trips between steps.

---

## Why Use an Ensemble vs. Sequential Client Calls?

| | Ensemble | Client-side chaining |
|---|---|---|
| **Network round-trips** | 1 | 2+ |
| **Tensor serialisation between steps** | None (memory copy) | Full JSON/binary per step |
| **Client complexity** | Simple — one call | Client must know the pipeline |
| **Latency** | Lower | Higher |
| **Flexibility** | Less (config-driven) | More (client can branch) |
| **Debugging** | Harder (one opaque call) | Easier (inspect each step) |

Use ensembles for fixed, production pipelines.  Use sequential client calls during development or when the client needs to inspect intermediate results.

---

## Ensemble config.pbtxt — Field-by-Field

```protobuf
name: "ensemble_pipeline"
platform: "ensemble"         # always "ensemble", never "backend"
max_batch_size: 32
```

### `ensemble_scheduling`

The core of the ensemble config.  It defines a list of `step` entries, one per model in the pipeline.

```protobuf
ensemble_scheduling {
  step [
    {
      model_name:    "preprocessing"
      model_version: -1             # -1 = latest version

      input_map  { key: "RAW_IMAGE"    value: "ENSEMBLE_INPUT_IMAGE" }
      output_map { key: "PREPROCESSED" value: "preprocessed_tensor"  }
    },
    {
      model_name:    "mobilenet_trt"
      model_version: -1

      input_map  { key: "input"  value: "preprocessed_tensor"      }
      output_map { key: "output" value: "ENSEMBLE_OUTPUT_LOGITS"   }
    }
  ]
}
```

### Tensor name mapping

Triton uses a **tensor name space** to route data.  Every tensor in the pipeline has a name.  The `input_map` and `output_map` translate between model-internal names and pipeline names.

```
Client sends:  "ENSEMBLE_INPUT_IMAGE"    (defined in ensemble input[])
                        │
              input_map { key: "RAW_IMAGE", value: "ENSEMBLE_INPUT_IMAGE" }
                        │
              preprocessing receives: "RAW_IMAGE"
              preprocessing returns:  "PREPROCESSED"
                        │
              output_map { key: "PREPROCESSED", value: "preprocessed_tensor" }
                        │
              pipeline tensor: "preprocessed_tensor"
                        │
              input_map { key: "input", value: "preprocessed_tensor" }
                        │
              mobilenet_trt receives: "input"
              mobilenet_trt returns:  "output"
                        │
              output_map { key: "output", value: "ENSEMBLE_OUTPUT_LOGITS" }
                        │
Client receives: "ENSEMBLE_OUTPUT_LOGITS"    (defined in ensemble output[])
```

### Critical naming rules

1. `input_map.key` must match the **downstream model's** input `name` in its `config.pbtxt`
2. `output_map.key` must match the **downstream model's** output `name` in its `config.pbtxt`
3. `input_map.value` from step N must **exactly** match `output_map.value` from the step that produces that tensor
4. The ensemble's `input[]` names must appear as `input_map.value` in exactly one step
5. The ensemble's `output[]` names must appear as `output_map.value` in exactly one step

**A single character mismatch causes a silent load error** — Triton will log "ensemble step input tensor not found" and refuse to load the ensemble.

---

## Execution order and parallelism

Triton resolves the execution order by following data dependencies.  Steps whose inputs are all available will run in parallel.  In our two-step pipeline, step 2 cannot start until step 1 finishes (it depends on `preprocessed_tensor`), so they run sequentially.

If you had two independent preprocessing branches, Triton would run them concurrently.

---

## Inspecting the ensemble from the outside

```bash
# Check the ensemble is loaded and ready
curl http://localhost:8000/v2/models/ensemble_pipeline/ready
# {"ready":true}

# Get the model metadata (input/output shapes)
curl http://localhost:8000/v2/models/ensemble_pipeline
```

---

## Next Step

→ [07-start-triton-server.md](07-start-triton-server.md)
