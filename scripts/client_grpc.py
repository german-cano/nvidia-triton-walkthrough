"""
client_grpc.py — Send an image to Triton over gRPC and print top-5 predictions.

This script is functionally identical to client_http.py but uses the gRPC
transport instead of HTTP.  Compare the two files side-by-side to understand
the API differences.

HTTP vs gRPC — when to use which
----------------------------------
HTTP  - easier to inspect with curl/Postman/browser DevTools
      - works through standard proxies and firewalls without configuration
      - JSON body is human-readable for debugging

gRPC  - binary-encoded Protocol Buffers → lower CPU overhead per request
      - bidirectional streaming → better for real-time / video use cases
      - requires HTTP/2; may need firewall rule for port 8001

Both expose the same KServe v2 inference protocol; only the transport differs.

Usage
-----
    # Inside the client Docker container:
    python3 /workspace/scripts/client_grpc.py \
        --url triton-server:8001 \
        --image /workspace/assets/test_image.jpg

    # Or locally:
    python3 scripts/client_grpc.py --image assets/test_image.jpg
"""

import argparse
import json
import pathlib

import numpy as np
import tritonclient.grpc as grpcclient
from PIL import Image

LABELS_PATH = pathlib.Path(__file__).resolve().parent.parent / "assets" / "imagenet_labels.json"


def load_labels() -> dict:
    if LABELS_PATH.exists():
        with open(LABELS_PATH) as f:
            return json.load(f)
    return {str(i): f"class_{i}" for i in range(1000)}


def load_image_as_uint8(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)


def infer(url: str, image_path: str, model_name: str, top_k: int = 5) -> None:
    labels = load_labels()

    image_np = load_image_as_uint8(image_path)
    H, W, C  = image_np.shape
    print(f"Image loaded: {image_path}  ({H}×{W}×{C})")

    # max_batch_size > 0: Triton reads dim 0 as batch size.
    image_np = np.expand_dims(image_np, 0)       # [1, H, W, 3]

    # ── Create gRPC client ────────────────────────────────────────────────────
    # The gRPC client connects to port 8001 (vs 8000 for HTTP).
    # ssl=False is fine for local/Docker setups; enable for production TLS.
    client = grpcclient.InferenceServerClient(url=url, verbose=False)

    assert client.is_server_ready(),           "Triton server is not ready."
    assert client.is_model_ready(model_name),  f"Model '{model_name}' is not ready."

    # ── Build input tensor ────────────────────────────────────────────────────
    # tritonclient.grpc.InferInput has the same interface as the HTTP variant,
    # but internally encodes the payload as Protobuf instead of JSON/HTTP body.
    infer_input = grpcclient.InferInput(
        name="ENSEMBLE_INPUT_IMAGE",
        shape=list(image_np.shape),   # [1, H, W, 3]
        datatype="UINT8",
    )
    infer_input.set_data_from_numpy(image_np)

    infer_output = grpcclient.InferRequestedOutput(name="ENSEMBLE_OUTPUT_LOGITS")

    # ── Send request ──────────────────────────────────────────────────────────
    print(f"Sending request to  grpc://{url}/v2/models/{model_name}/infer …")
    response = client.infer(
        model_name=model_name,
        inputs=[infer_input],
        outputs=[infer_output],
    )

    # ── Parse response ────────────────────────────────────────────────────────
    logits = response.as_numpy("ENSEMBLE_OUTPUT_LOGITS")[0]   # shape: [1000]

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


def main():
    parser = argparse.ArgumentParser(description="Triton gRPC inference client")
    parser.add_argument("--url",        default="localhost:8001",
                        help="Triton server gRPC address  (default: localhost:8001)")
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
