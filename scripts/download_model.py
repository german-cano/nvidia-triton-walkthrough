"""
download_model.py — Step 0: Download MobileNetV3-Small pretrained weights.

Saves the model state_dict as a .pt file so the rest of the pipeline has a
local copy to work from without needing an internet connection later.

The file is saved to:
    model_repository/mobilenet_trt/mobilenet_v3_small.pt

export_onnx.py picks it up from that path in the next step.

Usage
-----
    python3 scripts/download_model.py
"""

import pathlib

import torch
import torchvision.models as models
from torchvision.models import MobileNet_V3_Small_Weights

ROOT       = pathlib.Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model_repository" / "mobilenet_trt" / "mobilenet_v3_small.pt"

print("Downloading MobileNetV3-Small pretrained weights from torchvision...")
model = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
model.eval()

# Save only the state_dict — the standard PyTorch practice.
# Loading requires knowing the architecture (done in export_onnx.py),
# but the file is smaller and forward-compatible with architecture changes.
torch.save(model.state_dict(), MODEL_PATH)

size_mb = MODEL_PATH.stat().st_size / (1024 ** 2)
total   = sum(p.numel() for p in model.parameters())
print(f"  Saved to  : {MODEL_PATH}")
print(f"  File size : {size_mb:.1f} MiB")
print(f"  Parameters: {total:,}")
print("Done.")
