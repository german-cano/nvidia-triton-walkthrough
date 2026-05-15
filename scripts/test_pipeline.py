"""
test_pipeline.py — End-to-end smoke test for all three Triton models.

Why test each model in isolation?
----------------------------------
When the ensemble returns a wrong answer it's not obvious where the fault lies —
the preprocessing step, the TRT model, or the tensor routing in the ensemble
config.  By testing each component independently first, you can pinpoint failures
quickly without guessing.

Test stages
-----------
1. Health & readiness check   — all models report READY
2. `preprocessing` isolation  — send UINT8 image, verify output shape + dtype
3. `mobilenet_trt` isolation  — send float32 tensor, verify output shape
4. `ensemble_pipeline` full   — send UINT8 image, verify output shape + valid probs

Exit codes
----------
0 — all assertions passed
1 — at least one assertion failed (error printed before exit)

Usage
-----
    python3 scripts/test_pipeline.py [--url localhost:8000] [--image assets/test_image.jpg]
"""

import argparse
import pathlib
import sys

import numpy as np
import tritonclient.http as httpclient
from PIL import Image


def load_image_as_uint8(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def assert_equal(label: str, got, expected):
    if got != expected:
        print(f"  FAIL  {label}: expected {expected}, got {got}")
        sys.exit(1)
    print(f"  PASS  {label}: {got}")


def assert_true(label: str, condition: bool, detail: str = ""):
    if not condition:
        print(f"  FAIL  {label}" + (f": {detail}" if detail else ""))
        sys.exit(1)
    print(f"  PASS  {label}")


def run_tests(url: str, image_path: str) -> None:
    client = httpclient.InferenceServerClient(url=url, verbose=False)

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 1 — Health and readiness
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Stage 1] Server and model readiness")

    assert_true("server is live",         client.is_server_live())
    assert_true("server is ready",        client.is_server_ready())
    assert_true("preprocessing ready",    client.is_model_ready("preprocessing"))
    assert_true("mobilenet_trt ready",    client.is_model_ready("mobilenet_trt"))
    assert_true("ensemble_pipeline ready",client.is_model_ready("ensemble_pipeline"))

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 2 — Preprocessing model in isolation
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Stage 2] preprocessing model (Python backend)")

    image_np = load_image_as_uint8(image_path)          # [H, W, 3]
    image_batch = np.expand_dims(image_np, 0)            # [1, H, W, 3]

    # max_batch_size > 0: Triton reads dimension 0 as batch size.
    # Always send with an explicit batch=1 dimension.
    inp = httpclient.InferInput("RAW_IMAGE", list(image_batch.shape), "UINT8")
    inp.set_data_from_numpy(image_batch)
    out = httpclient.InferRequestedOutput("PREPROCESSED", binary_data=True)

    resp       = client.infer("preprocessing", inputs=[inp], outputs=[out])
    preprocessed = resp.as_numpy("PREPROCESSED")   # should be [1, 3, 224, 224]

    assert_equal("output shape",    tuple(preprocessed.shape), (1, 3, 224, 224))
    assert_equal("output dtype",    str(preprocessed.dtype),   "float32")
    assert_true ("no NaN values",   not np.isnan(preprocessed).any())
    # Normalised values should be roughly in [-3, 3] for ImageNet stats.
    assert_true ("value range plausible",
                 preprocessed.min() > -5 and preprocessed.max() < 5,
                 f"min={preprocessed.min():.2f} max={preprocessed.max():.2f}")

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 3 — TensorRT model in isolation
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Stage 3] mobilenet_trt model (TensorRT backend)")

    # mobilenet_trt has max_batch_size=32: first dim is the batch dimension.
    # Send [1, 3, 224, 224] so Triton sees batch=1, per-sample=[3,224,224].
    trt_input  = preprocessed   # [1, 3, 224, 224]
    inp2 = httpclient.InferInput("input", list(trt_input.shape), "FP32")
    inp2.set_data_from_numpy(trt_input)
    out2 = httpclient.InferRequestedOutput("output", binary_data=True)

    resp2  = client.infer("mobilenet_trt", inputs=[inp2], outputs=[out2])
    logits = resp2.as_numpy("output")   # [1, 1000]

    assert_equal("output shape", tuple(logits.shape), (1, 1000))
    assert_equal("output dtype", str(logits.dtype),   "float32")
    assert_true ("no NaN values", not np.isnan(logits).any())

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 4 — Full ensemble pipeline
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Stage 4] ensemble_pipeline (end-to-end)")

    inp3 = httpclient.InferInput("ENSEMBLE_INPUT_IMAGE", list(image_batch.shape), "UINT8")
    inp3.set_data_from_numpy(image_batch)
    out3 = httpclient.InferRequestedOutput("ENSEMBLE_OUTPUT_LOGITS", binary_data=True)

    resp3  = client.infer("ensemble_pipeline", inputs=[inp3], outputs=[out3])
    logits3 = resp3.as_numpy("ENSEMBLE_OUTPUT_LOGITS")  # [1, 1000]

    assert_equal("output shape", tuple(logits3.shape), (1, 1000))
    assert_equal("output dtype", str(logits3.dtype),   "float32")
    assert_true ("no NaN values", not np.isnan(logits3).any())

    # Softmax probabilities must sum to 1.
    probs = np.exp(logits3[0] - logits3[0].max())
    probs /= probs.sum()
    assert_true("softmax sums to ~1", abs(probs.sum() - 1.0) < 1e-4,
                f"sum={probs.sum():.6f}")

    top1_class = probs.argmax()
    print(f"\n  Top-1 class index : {top1_class}  (confidence: {probs[top1_class]:.2%})")

    # ─────────────────────────────────────────────────────────────────────────
    print("\nAll tests passed.")


def main():
    default_image = str(
        pathlib.Path(__file__).resolve().parent.parent / "assets" / "test_image.jpg"
    )
    parser = argparse.ArgumentParser(description="Triton pipeline smoke test")
    parser.add_argument("--url",   default="localhost:8000",
                        help="Triton HTTP address  (default: localhost:8000)")
    parser.add_argument("--image", default=default_image,
                        help="Path to test image")
    args = parser.parse_args()
    run_tests(args.url, args.image)


if __name__ == "__main__":
    main()
