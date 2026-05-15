# NVIDIA Triton Inference Server Walkthrough

A self-contained toy project that teaches the full ML serving pipeline:

```
PyTorch (MobileNetV3-Small)  →  ONNX  →  TensorRT  →  Triton Server
```

The Triton deployment includes a **preprocessing model** (Python backend) and an **ensemble** that chains preprocessing → inference in a single client request.

The TensorRT engine is built at startup time by a dedicated `model-exporter` container running `trtexec` — matching how the team deploys in production.

---

## Quick Start

```bash
# 0. Download the pretrained MobileNetV3-Small weights
#    Writes: model_repository/mobilenet_trt/mobilenet_v3_small.pt
python3 scripts/download_model.py

# 1. Export the PyTorch model to ONNX
#    Writes: model_repository/mobilenet_trt/1/model.onnx
python3 scripts/export_onnx.py

# 2. Build TensorRT engine + start Triton server (one command)
#    Step 2a: model-exporter container runs trtexec → model.plan
#    Step 2b: triton-server loads all three models
bash exec/run.sh

# 3. Run the HTTP client (in a second terminal)
python3 scripts/client_http.py --image assets/test_image.jpg

# 4. Run the gRPC client
python3 scripts/client_grpc.py --image assets/test_image.jpg

# 5. Run the smoke test
python3 scripts/test_pipeline.py
```

---

## Project Structure

```
triton-walkthrough/
├── README.md
├── docker-compose.yml              ← 3 services: model-exporter, triton-server, client
├── .env                            ← port and image tag overrides
├── requirements.txt
│
├── exec/
│   └── run.sh                      ← builds engines then starts the server
│
├── services/
│   └── exporter/scripts/
│       └── export_models.sh        ← scans model_repository, builds missing .plan files
│
├── scripts/
│   ├── download_model.py           ← Step 0: download pretrained .pt weights
│   ├── export_onnx.py              ← Step 1: load .pt, export to ONNX
│   ├── client_http.py              ← HTTP inference client
│   ├── client_grpc.py              ← gRPC inference client
│   └── test_pipeline.py            ← 4-stage smoke test
│
├── model_repository/
│   ├── preprocessing/
│   │   ├── config.pbtxt            ← parameters: RESIZED_SIZE, MEAN, STD, CONVERT_BGR2RGB
│   │   └── 1/model.py              ← reads config params in initialize()
│   ├── mobilenet_trt/
│   │   ├── config.pbtxt            ← platform: "tensorrt_plan"
│   │   ├── export_to_tensor.sh     ← trtexec command for this model
│   │   └── 1/
│   │       ├── model.onnx          ← written by export_onnx.py (gitignored)
│   │       └── model.plan          ← written by export_to_tensor.sh (gitignored)
│   └── ensemble_pipeline/
│       ├── config.pbtxt
│       └── 1/
│
├── assets/
│   └── test_image.jpg
│
└── docs/                           ← detailed documentation
    ├── 00-overview.md
    └── ...
```

---

## How the engine build works

Each model that needs a TensorRT engine has an `export_to_tensor.sh` alongside its `config.pbtxt`.  `export_models.sh` scans the repository and calls each script only when the `.plan` is missing:

```
model_repository/mobilenet_trt/
├── export_to_tensor.sh   ← trtexec --onnx=1/model.onnx --saveEngine=1/model.plan ...
└── 1/model.onnx          ← the input; model.plan is the output
```

To add a new TensorRT model: drop its `.onnx` + `export_to_tensor.sh` + `config.pbtxt` into a new directory — `export_models.sh` picks it up automatically.

---

## Documentation (read in order)

| # | File | What you'll learn |
|---|---|---|
| 00 | [Overview](docs/00-overview.md) | Why ONNX → TRT → Triton; what each layer adds |
| 01 | [Prerequisites](docs/01-prerequisites.md) | Hardware, Docker, NVIDIA CTK, Python env |
| 02 | [Export to ONNX](docs/02-export-to-onnx.md) | ONNX format, dynamic axes, running the export script |
| 03 | [Build TensorRT Engine](docs/03-build-tensorrt-engine.md) | trtexec, export_to_tensor.sh, export_models.sh orchestrator |
| 04 | [Model Repository Layout](docs/04-model-repository-layout.md) | Directory structure, versioning, config.pbtxt field reference |
| 05 | [Preprocessing Backend](docs/05-preprocessing-backend.md) | Python backend, parameters block, pb_utils API |
| 06 | [Ensemble Pipeline](docs/06-ensemble-pipeline.md) | Tensor routing, ensemble_scheduling config |
| 07 | [Start Triton Server](docs/07-start-triton-server.md) | exec/run.sh workflow, health checks |
| 08 | [HTTP & gRPC Clients](docs/08-http-and-grpc-clients.md) | KServe v2 protocol, client API, HTTP vs gRPC |
| 09 | [Smoke Test](docs/09-smoke-test.md) | Four-stage test walkthrough |
| 10 | [Troubleshooting](docs/11-troubleshooting.md) | Common errors and fixes |
| A  | [Version Compatibility](docs/appendix-a-version-compatibility.md) | Pinned versions, NGC tags, opset matrix |
| B  | [Glossary](docs/appendix-b-glossary.md) | Definitions for all key terms |

---

## Key Tensor Names

| Tensor | Where | Name |
|---|---|---|
| Ensemble input (client sends) | `ensemble_pipeline/config.pbtxt` | `ENSEMBLE_INPUT_IMAGE` |
| Preprocessing input | `preprocessing/config.pbtxt`, ensemble `input_map.key` | `RAW_IMAGE` |
| Preprocessing output | `preprocessing/config.pbtxt`, ensemble `output_map.key` | `PREPROCESSED` |
| Internal pipeline tensor | ensemble `output_map.value` / `input_map.value` | `preprocessed_tensor` |
| TRT model input | `mobilenet_trt/config.pbtxt`, `export_onnx.py` | `input` |
| TRT model output | `mobilenet_trt/config.pbtxt`, `export_onnx.py` | `output` |
| Ensemble output (client receives) | `ensemble_pipeline/config.pbtxt` | `ENSEMBLE_OUTPUT_LOGITS` |

---

## Versions

- Triton `24.08-py3`
- TensorRT exporter `nvcr.io/nvidia/tensorrt:24.08-py3`
- ONNX opset 17
- PyTorch 2.3 / torchvision 0.18

See [Appendix A](docs/appendix-a-version-compatibility.md) for the full compatibility table.
