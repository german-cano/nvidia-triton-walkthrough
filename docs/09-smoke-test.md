# 09 — End-to-End Smoke Test

## Purpose

`test_pipeline.py` is a four-stage test that validates each component of the pipeline independently before testing them together.  Run it after every change to a config, model file, or preprocessing logic.

---

## Run the Test

```bash
# Option A — locally
python3 scripts/test_pipeline.py --url localhost:8000 --image assets/test_image.jpg

# Option B — inside the client container
docker compose run --rm client \
    python3 /workspace/scripts/test_pipeline.py \
        --url triton-server:8000 \
        --image /workspace/assets/test_image.jpg
```

---

## Expected Output (passing)

```
[Stage 1] Server and model readiness
  PASS  server is live
  PASS  server is ready
  PASS  preprocessing ready
  PASS  mobilenet_trt ready
  PASS  ensemble_pipeline ready

[Stage 2] preprocessing model (Python backend)
  PASS  output shape: (1, 3, 224, 224)
  PASS  output dtype: float32
  PASS  no NaN values
  PASS  value range plausible

[Stage 3] mobilenet_trt model (TensorRT backend)
  PASS  output shape: (1, 1000)
  PASS  output dtype: float32
  PASS  no NaN values

[Stage 4] ensemble_pipeline (end-to-end)
  PASS  output shape: (1, 1000)
  PASS  output dtype: float32
  PASS  no NaN values
  PASS  softmax sums to ~1

  Top-1 class index : 281  (confidence: 34.21%)

All tests passed.
```

Exit code 0 = all assertions passed.  Exit code 1 = at least one failed.

---

## Why test each stage individually?

When the ensemble returns wrong output it's not obvious where the bug is.  By isolating stages:

- **Stage 1 fails** → server/Docker problem; check `docker compose logs triton-server`
- **Stage 2 fails** → `model.py` bug or `preprocessing/config.pbtxt` mismatch
- **Stage 3 fails** → `.plan` build issue or `mobilenet_trt/config.pbtxt` mismatch
- **Stage 4 fails (stages 2 and 3 pass)** → `ensemble_pipeline/config.pbtxt` routing error

---

## What each assertion checks

### Stage 1 — Readiness
- `is_server_live()` — process is alive
- `is_server_ready()` — all models loaded without errors
- `is_model_ready("X")` — individual model loaded and healthy

### Stage 2 — Preprocessing
- Output shape `(1, 3, 224, 224)` — correct resize and CHW transpose
- Output dtype `float32` — normalisation ran (not still uint8)
- No NaN — divide-by-zero or overflow did not occur
- Value range `(-5, 5)` — ImageNet-normalised values cluster around 0; values outside this range suggest wrong normalisation constants

### Stage 3 — TensorRT
- Output shape `(1, 1000)` — engine loaded correctly and ran one forward pass
- No NaN — numerical instability (rare with FP16 on classification)

### Stage 4 — Full ensemble
- Output shape and dtype — end-to-end routing is working
- Softmax sums to ~1 — logits are real numbers (not garbage)
- Top-1 printed — human-readable confirmation

---

## Adding your own assertions

The smoke test is intentionally minimal — it does not assert a specific top-1 class because that would be brittle across different test images.  For regression testing in CI, you could:

```python
# Assert that a known image always returns the correct top-1 class
assert probs.argmax() == EXPECTED_CLASS_IDX, \
    f"Expected class {EXPECTED_CLASS_IDX}, got {probs.argmax()}"
```

---

## Next Step

→ [11-troubleshooting.md](11-troubleshooting.md)
