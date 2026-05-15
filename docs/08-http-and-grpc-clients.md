# 08 — HTTP and gRPC Clients

## The KServe v2 Inference Protocol

Triton implements the [KServe v2 inference protocol](https://kserve.github.io/website/0.10/modelserving/data_plane/v2_protocol/).  This is an open standard, so the same client libraries work with other KServe-compatible servers (Seldon, BentoML, etc.).

A request describes:
- Which model to call and which version
- A list of input tensors: name, shape, dtype, and data
- A list of requested outputs

A response contains:
- The same list of output tensors with their data

---

## Running the HTTP Client

```bash
# Option A — locally (requires tritonclient[http] installed)
python3 scripts/client_http.py \
    --url localhost:8000 \
    --image assets/test_image.jpg

# Option B — inside the client Docker container
docker compose run --rm client \
    python3 /workspace/scripts/client_http.py \
        --url triton-server:8000 \
        --image /workspace/assets/test_image.jpg
```

Expected output:

```
Image loaded: assets/test_image.jpg  (375×500×3)
Sending request to  http://localhost:8000/v2/models/ensemble_pipeline/infer …

Top-5 predictions:
  Rank   Class                                    Confidence
  ──────────────────────────────────────────────────────────
  1      tabby                                        34.21%
  2      tiger cat                                    28.56%
  3      Egyptian cat                                 15.32%
  4      lynx                                          6.44%
  5      Persian cat                                   3.11%
```

---

## Running the gRPC Client

```bash
python3 scripts/client_grpc.py \
    --url localhost:8001 \
    --image assets/test_image.jpg
```

The predictions will be identical — the only difference is the transport layer.

---

## HTTP vs gRPC — Side-by-Side API Comparison

### HTTP (`tritonclient.http`)

```python
import tritonclient.http as httpclient

client = httpclient.InferenceServerClient(url="localhost:8000")

inp = httpclient.InferInput("ENSEMBLE_INPUT_IMAGE", [H, W, 3], "UINT8")
inp.set_data_from_numpy(image_np)

out = httpclient.InferRequestedOutput("ENSEMBLE_OUTPUT_LOGITS", binary_data=True)

response = client.infer("ensemble_pipeline", inputs=[inp], outputs=[out])
logits = response.as_numpy("ENSEMBLE_OUTPUT_LOGITS")
```

### gRPC (`tritonclient.grpc`)

```python
import tritonclient.grpc as grpcclient

client = grpcclient.InferenceServerClient(url="localhost:8001")  # note: port 8001

inp = grpcclient.InferInput("ENSEMBLE_INPUT_IMAGE", [H, W, 3], "UINT8")
inp.set_data_from_numpy(image_np)

out = grpcclient.InferRequestedOutput("ENSEMBLE_OUTPUT_LOGITS")

response = client.infer("ensemble_pipeline", inputs=[inp], outputs=[out])
logits = response.as_numpy("ENSEMBLE_OUTPUT_LOGITS")
```

The API is almost identical by design.  The differences are:
- Different port (8001 gRPC vs 8000 HTTP)
- `binary_data=True` is HTTP-specific (gRPC is always binary)
- gRPC supports streaming APIs (`async_stream_infer`) for video/audio use cases

---

## HTTP vs gRPC — When to Use Which

| Criterion | HTTP | gRPC |
|---|---|---|
| Debugging | Easier (curl, Postman, browser) | Harder (need grpcurl or protobuf tools) |
| Firewall / proxy friendliness | High (standard port 80/443) | Lower (HTTP/2, may need rules) |
| Streaming support | No | Yes |
| Language support | Universal | Good but needs protobuf toolchain |
| **Recommendation for this walkthrough** | Start here | Use for production |

---

## What the request looks like on the wire (HTTP)

The HTTP client sends a `POST` to `/v2/models/ensemble_pipeline/infer`.  With `binary_data=True`, the body is a JSON header followed by raw binary tensor data:

```
POST /v2/models/ensemble_pipeline/infer HTTP/1.1
Content-Type: application/octet-stream
Inference-Header-Content-Length: <N>

{ "inputs": [{"name":"ENSEMBLE_INPUT_IMAGE","shape":[375,500,3],"datatype":"UINT8"}],
  "outputs": [{"name":"ENSEMBLE_OUTPUT_LOGITS","parameters":{"binary_data":true}}] }
<raw uint8 bytes>
```

You can inspect this with `verbose=True` in the client constructor or with `--log-verbose=1` on the Triton server.

---

## ImageNet labels file

The client scripts look for `assets/imagenet_labels.json` to map class indices to human-readable names.  Generate it once:

```bash
python3 - <<'EOF'
import json, urllib.request

url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
labels = json.loads(urllib.request.urlopen(url).read())
mapping = {str(i): label for i, label in enumerate(labels)}
with open("assets/imagenet_labels.json", "w") as f:
    json.dump(mapping, f, indent=2)
print("Saved assets/imagenet_labels.json")
EOF
```

Without the file, the client falls back to printing `class_N` indices.

---

## Next Step

→ [09-smoke-test.md](09-smoke-test.md)
