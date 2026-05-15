# 01 — Prerequisites & Environment Setup

Before running any scripts, verify that the following are in place.

---

## 1. Hardware

| Requirement | Minimum | Recommended |
|---|---|---|
| GPU | Any NVIDIA GPU with Compute Capability ≥ 7.0 (Turing) | Ampere (A10, A100, RTX 3090) |
| GPU VRAM | 4 GiB | 8+ GiB |
| RAM | 8 GiB | 16 GiB |
| Disk | 10 GiB free | 20 GiB |

Check your GPU compute capability: https://developer.nvidia.com/cuda-gpus

---

## 2. NVIDIA Driver

TensorRT 10.x requires CUDA 12.x, which requires driver ≥ 525.

```bash
nvidia-smi
# Look for: CUDA Version: 12.x   Driver Version: 5xx.xx
```

If the driver is missing or outdated, install it from the [NVIDIA driver page](https://www.nvidia.com/Download/index.aspx) or via your distro's package manager.

---

## 3. Docker & NVIDIA Container Toolkit

The walkthrough runs inside the official NGC containers.  You need:

```bash
# Verify Docker is installed
docker --version   # Docker 20.10+ recommended

# Verify the NVIDIA Container Toolkit is installed
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
# You should see your GPU listed.
```

**Installing NVIDIA Container Toolkit (Ubuntu):**

```bash
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## 4. Python Environment (for running scripts outside Docker)

The Python scripts can run either inside the provided Docker containers or in a local environment.

```bash
# Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** `tensorrt` is only installable on machines where the TensorRT libraries are present (i.e., inside the NGC container or a machine with TRT installed).  Comment it out in `requirements.txt` if you only need to run the Triton clients.

---

## 5. Pull NGC Container Images

Pull the images in advance to avoid waiting during the walkthrough:

```bash
# Triton Inference Server (includes TensorRT, Python backend, all backends)
docker pull nvcr.io/nvidia/tritonserver:24.08-py3

# Triton SDK (includes tritonclient)
docker pull nvcr.io/nvidia/tritonserver:24.08-py3-sdk
```

You need an [NGC account](https://ngc.nvidia.com) if you see authentication errors (free tier is sufficient).

```bash
docker login nvcr.io
# Username: $oauthtoken
# Password: <your NGC API key>
```

---

## 6. Clone / Navigate to the Project

```bash
cd /path/to/triton-walkthrough

# Confirm the structure is intact
ls -1
# docker-compose.yml  .env  requirements.txt  scripts/  model_repository/  docs/  assets/
```

---

## 7. Environment Variables

Copy and customise the `.env` file if needed:

```bash
cat .env
# TRITON_IMAGE_TAG=24.08-py3
# TRITON_HTTP_PORT=8000
# TRITON_GRPC_PORT=8001
# GPU_DEVICE=0
```

Change `GPU_DEVICE` if you want to use a specific GPU on a multi-GPU machine.

---

## Next Step

→ [02-export-to-onnx.md](02-export-to-onnx.md)
