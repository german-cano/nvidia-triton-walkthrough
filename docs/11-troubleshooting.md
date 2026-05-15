# 11 — Troubleshooting

This document covers the most common failure modes, how to diagnose them, and how to fix them.

---

## Triton Won't Start / Model Not Loaded

### "failed to load model 'X'"

Check the server logs immediately above this line:

```bash
docker compose logs triton-server | grep -A 5 "failed to load"
```

**Cause A: config.pbtxt `name` doesn't match directory name**

```
Error: model configuration name 'mobilenet_trt' does not match directory name 'mobilenet-trt'
```
Fix: rename the directory or fix the `name` field to match exactly.

**Cause B: model file missing**

```
Error: unable to find 'model.plan' for model 'mobilenet_trt'
```
Fix: run `bash exec/run.sh` (or `docker compose run --rm model-exporter`) and confirm `model_repository/mobilenet_trt/1/model.plan` exists.

**Cause C: wrong `backend` or `platform` field**

Ensemble must use `platform: "ensemble"`, not `backend: "ensemble"`.  Other models use `backend`.

---

## Shape / Tensor Name Errors

### "unexpected argument 'INPUT_NAME': tensor not found"

The tensor name in the request doesn't match the `name` field in `config.pbtxt`.

Checklist:
- Client sends `"ENSEMBLE_INPUT_IMAGE"` — does the ensemble `input[].name` say exactly that?
- Does `preprocessing/config.pbtxt` `input[].name` say `"RAW_IMAGE"`?
- Does the ensemble `input_map.key` for step 1 say `"RAW_IMAGE"`?

**All names are case-sensitive and must be byte-for-byte identical.**

### "ensemble step input tensor 'X' not found"

A step's `input_map.value` refers to a tensor that no prior step produced.

Trace the flow:
1. What does the ensemble `input[]` define? (available from the start)
2. What does step 1's `output_map.value` produce?
3. Does step 2's `input_map.value` reference exactly that string?

---

## Batch Dimension Errors

### "inference request batch-size must be <= N" or "unexpected shape"

This is the most common source of confusion.  The rule differs by `max_batch_size` value:

| `max_batch_size` | What client must send | What Triton does |
|---|---|---|
| `> 0` (e.g. `32`) | Shape WITHOUT leading batch dim, e.g. `[3, 224, 224]` | Triton adds/strips batch dim automatically |
| `0` | Shape WITH explicit batch dim, e.g. `[1, 3, 224, 224]` | Triton passes tensor as-is |

**Symptom A:** You send `[H, W, 3]` to a model with `max_batch_size: 32`.  Triton reads the first dimension `H` as the batch size (e.g. 480) which exceeds `max_batch_size`.

```
[400] inference request batch-size must be <= 32 for 'preprocessing'
```

Fix: always wrap single images with `np.expand_dims(img, 0)` before sending so the batch dimension is explicit.

**Symptom B:** You send `[1, 3, 224, 224]` to a model with `max_batch_size: 32` whose config declares `dims: [3, 224, 224]`.

```
[400] unexpected shape for input 'input'. Expected [-1,3,224,224], got [1,3,224,224]
```

Wait — this error means `Expected [-1,3,224,224]` which already includes the batch dim as dim 0.  Triton prepends `-1` to the declared `dims` when `max_batch_size > 0`, so the full expected shape is `[batch, 3, 224, 224]`.  Sending `[1, 3, 224, 224]` IS correct; if you see this error the declared `dims` or your send shape has a different mismatch.

**In this project:**  the `preprocessing` model uses `max_batch_size: 0` with explicit batch dims `[-1, -1, -1, 3]`; `mobilenet_trt` uses `max_batch_size: 32` with per-sample dims `[3, 224, 224]`.  Both expect the client to send `[1, H, W, C]` and `[1, 3, 224, 224]` respectively.

---

## TensorRT Engine Errors

### "[TRT] Engine deserialization failed" / serialization version mismatch

Two distinct causes:

**Cause A: built on a different GPU architecture.**
A `.plan` built on an A100 will not load on a T4.  Delete `model.plan` and rebuild on the deployment GPU.

**Cause B: TRT exporter container version doesn't match Triton server version.**

```
IRuntime::deserializeCudaEngine: Error Code 1: Serialization (Version tag does not match)
```

The `model-exporter` container must use the **same NGC tag** as `triton-server`.  Both are set by `TRITON_IMAGE_TAG` in `.env` (default `24.08-py3`).

```bash
# Verify both use the same tag
grep "image:" docker-compose.yml
```

Delete the stale `.plan` and rebuild:
```bash
rm model_repository/mobilenet_trt/1/model.plan
docker compose run --rm model-exporter
```

### "Input binding index is out of range"

The input/output count in `config.pbtxt` doesn't match the engine.  The engine was likely rebuilt but the config wasn't updated.

Fix: confirm the number of `input[]` and `output[]` blocks in `config.pbtxt` matches what the ONNX / engine exposes.

### Build hangs for more than 30 minutes

- GPU out of memory during kernel timing → reduce `--maxShapes` batch size in `export_to_tensor.sh`
- First-ever TRT build triggers the full kernel timing suite → wait

```bash
watch nvidia-smi   # monitor GPU memory during the build
```

---

## Python Backend Errors

### Python backend returns 0 bytes / empty output tensor

**Symptom:** inference completes without error, model logs show correct output shape, but `as_numpy()` raises:
```
ValueError: cannot reshape array of size 0 into shape (1,3,224,224)
```

**Cause: numpy 2.x installed in the Triton container.**  Triton 24.08's Python backend stub (`libtriton_python.so`) was compiled against numpy 1.x.  If `pip install` upgrades numpy to 2.x (which commonly happens when installing `opencv-python-headless`), the C++ buffer protocol that `pb_utils.Tensor` uses to copy tensor data to shared memory silently fails — the tensor shape metadata is correct but the data bytes are 0.

**Fix:** pin `numpy<2` when installing Python packages for the Triton container:
```yaml
# docker-compose.yml
command:
  - bash
  - -c
  - >-
    pip install -q "opencv-python-headless" "numpy<2" &&
    tritonserver ...
```

Verify inside the container after startup:
```bash
docker exec triton-server python3 -c "import numpy; print(numpy.__version__)"
# Must print 1.x.x, not 2.x.x
```

### "ImportError: No module named 'cv2'"

OpenCV is not installed in the base Triton container.  It is installed by the startup command in `docker-compose.yml`.  If you see this error the startup `pip install` step failed — check the container logs:

```bash
docker compose logs triton-server | grep "pip\|cv2\|ImportError"
```

### "TritonError: Input tensor 'RAW_IMAGE' not found in request"

The request doesn't include a tensor named `RAW_IMAGE`.  Either:
- The client is sending to `mobilenet_trt` directly with wrong tensor names
- The ensemble `input_map.key` is wrong

### model.py syntax error crashes the backend

Python backend errors appear in the Triton server log:

```bash
docker compose logs triton-server | grep "ERROR\|Traceback"
```

The client-side error will say "Failed to process the request(s) for model instance 'preprocessing_0'".

---

## Memory Errors

### "CUDA out of memory"

Reduce `max_batch_size` in `mobilenet_trt/config.pbtxt` and rebuild the TRT engine with a smaller `--maxShapes` in `export_to_tensor.sh`, or reduce `instance_group.count`.

```bash
nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

### "Bus error" or container OOM-killed

Triton requires `shm_size: '256mb'` in `docker-compose.yml` for its shared-memory transport.  If you removed or reduced it, add it back.

---

## Client Errors

### "Connection refused" on port 8000

The server isn't started or hasn't finished loading.  Check:

```bash
docker compose ps
docker compose logs triton-server | tail -20
curl http://localhost:8000/v2/health/live
```

### Output logits are all zeros or very large numbers

Likely a normalisation mismatch.  The client sends raw `UINT8` pixels — if you accidentally send float32 values in `[0,1]` the preprocessing model divides by 255 again, producing near-zero output.

---

## Ensemble-Specific Errors

### Ensemble loads but returns wrong results

Run `test_pipeline.py` to test each step in isolation:
- Stage 2 fails → bug in `model.py` or `preprocessing/config.pbtxt`
- Stage 3 fails → `mobilenet_trt/config.pbtxt` or `model.plan` issue
- Stages 2 and 3 pass but Stage 4 fails → ensemble tensor routing error in `ensemble_pipeline/config.pbtxt`

Add `--log-verbose=2` to the Triton server command to see per-tensor routing logs.

### "model_version: -1 resolved to version 0" warning

Harmless — disappears once a numbered version directory exists.

---

## Getting More Debug Information

```bash
# Check which models are loaded and their status
curl http://localhost:8000/v2/models | python3 -m json.tool

# See Triton's view of a specific model's config (useful to confirm dims)
curl http://localhost:8000/v2/models/preprocessing/config | python3 -m json.tool
curl http://localhost:8000/v2/models/mobilenet_trt/config | python3 -m json.tool
curl http://localhost:8000/v2/models/ensemble_pipeline/config | python3 -m json.tool

# Check numpy version inside the running container
docker exec triton-server python3 -c "import numpy; print(numpy.__version__)"
```

---

## Back to Overview

→ [00-overview.md](00-overview.md)
→ [appendix-a-version-compatibility.md](appendix-a-version-compatibility.md)
→ [appendix-b-glossary.md](appendix-b-glossary.md)
