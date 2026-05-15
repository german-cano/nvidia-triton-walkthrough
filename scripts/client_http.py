"""
client_http.py — Send an image to Triton over HTTP and print top-5 predictions.

This client talks to the `ensemble_pipeline` model, which means Triton handles
all preprocessing server-side.  The client only needs to send the raw image
pixels — no normalisation, no resizing.

KServe v2 inference protocol
-----------------------------
Triton implements the KServe v2 REST API.  A POST to:

    POST /v2/models/<model_name>/infer

with a JSON body (or binary-encoded body) describing the input tensors and
receives back a JSON (or binary) response with the output tensors.

tritonclient.http wraps this protocol into a Python API so you never write raw
HTTP requests by hand.  See docs/08-http-and-grpc-clients.md for a detailed
comparison with the gRPC client.

Usage
-----
    # Inside the client Docker container:
    python3 /workspace/scripts/client_http.py \
        --url triton-server:8000 \
        --image /workspace/assets/test_image.jpg

    # Or locally (requires tritonclient[http] installed):
    python3 scripts/client_http.py --image assets/test_image.jpg
"""

import argparse
import json
import pathlib

import numpy as np
import tritonclient.http as httpclient
from PIL import Image

# ── ImageNet class labels ─────────────────────────────────────────────────────
# A minimal mapping for readable output.  The full 1000-class list is in
# docs/appendix-b-glossary.md or downloadable from the ImageNet website.
LABELS_PATH = pathlib.Path(__file__).resolve().parent.parent / "assets" / "imagenet_labels.json"


def load_labels() -> dict:
    if LABELS_PATH.exists():
        with open(LABELS_PATH) as f:
            return json.load(f)  # {"0": "tench", "1": "goldfish", …}
    # Fallback: just use the numeric index.
    return {str(i): f"class_{i}" for i in range(1000)}


# ── Image loading ─────────────────────────────────────────────────────────────

def load_image_as_uint8(path: str) -> np.ndarray:
    """Load an image file and return a uint8 numpy array of shape [H, W, 3]."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


# ── Inference ─────────────────────────────────────────────────────────────────

def infer(url: str, image_path: str, model_name: str, top_k: int = 5) -> None:
    labels = load_labels()

    # Load the raw image — no preprocessing on the client side.
    # The ensemble's preprocessing model handles resize + normalisation.
    image_np = load_image_as_uint8(image_path)   # [H, W, 3]
    H, W, C  = image_np.shape
    print(f"Image loaded: {image_path}  ({H}×{W}×{C})")

    # max_batch_size > 0: Triton reads dim 0 as batch size.
    # Wrap in a batch-of-1 so Triton sees batch=1, not batch=H.
    image_np = np.expand_dims(image_np, 0)       # [1, H, W, 3]

    # ── Create Triton client ──────────────────────────────────────────────────
    # verbose=False keeps the terminal clean; set True to see raw HTTP traffic.
    client = httpclient.InferenceServerClient(url=url, verbose=False)

    # Confirm server and model are ready before sending requests.
    assert client.is_server_ready(),       "Triton server is not ready."
    assert client.is_model_ready(model_name), f"Model '{model_name}' is not ready."

    # ── Build the input tensor ────────────────────────────────────────────────
    # InferInput(name, shape, datatype)
    #   name     : must match the ensemble's input name in config.pbtxt
    #   shape    : [H, W, C] — batch dimension is NOT included here;
    #              tritonclient adds it as batch=1 automatically
    #   datatype : "UINT8" matches TYPE_UINT8 in config.pbtxt
    infer_input = httpclient.InferInput(
        name="ENSEMBLE_INPUT_IMAGE",
        shape=list(image_np.shape),   # [1, H, W, 3]
        datatype="UINT8",
    )
    infer_input.set_data_from_numpy(image_np)

    # ── Specify the requested output ──────────────────────────────────────────
    infer_output = httpclient.InferRequestedOutput(
        name="ENSEMBLE_OUTPUT_LOGITS",
        binary_data=True,   # binary encoding is faster than JSON for float arrays
    )

    # ── Send request ─────────────────────────────────────────────────────────
    print(f"Sending request to  http://{url}/v2/models/{model_name}/infer …")
    response = client.infer(
        model_name=model_name,
        inputs=[infer_input],
        outputs=[infer_output],
    )

    # ── Parse response ────────────────────────────────────────────────────────
    logits = response.as_numpy("ENSEMBLE_OUTPUT_LOGITS")   # shape: [1, 1000]
    logits = logits[0]                                      # shape: [1000]

    # Convert raw logits to probabilities.
    def softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()

    probs   = softmax(logits)
    top_idx = probs.argsort()[::-1][:top_k]

    print(f"\nTop-{top_k} predictions:")
    print(f"  {'Rank':<6} {'Class':<40} {'Confidence':>10}")
    print("  " + "-" * 58)
    for rank, idx in enumerate(top_idx, 1):
        label = labels.get(str(idx), f"class_{idx}")
        print(f"  {rank:<6} {label:<40} {probs[idx]:>10.2%}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Triton HTTP inference client")
    parser.add_argument("--url",        default="localhost:8000",
                        help="Triton server address  (default: localhost:8000)")
    parser.add_argument("--image",      required=True,
                        help="Path to input image (JPEG or PNG)")
    parser.add_argument("--model-name", default="ensemble_pipeline",
                        help="Triton model name  (default: ensemble_pipeline)")
    parser.add_argument("--top-k",      type=int, default=5,
                        help="Number of top predictions to display  (default: 5)")
    args = parser.parse_args()

    infer(
        url=args.url,
        image_path=args.image,
        model_name=args.model_name,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
