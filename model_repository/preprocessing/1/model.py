"""
model.py — Triton Python backend: image preprocessing for MobileNetV3-Small.

All tunable settings (resize size, normalisation constants, channel order) are
read from config.pbtxt's parameters block in initialize() — no code changes
needed to reconfigure the preprocessing behaviour.

Pipeline per image:
    uint8 [H, W, 3]
    → cv2.resize to (W_target, H_target)
    → optional BGR→RGB conversion
    → scale to [0, 1]
    → subtract mean / divide std  (ImageNet or custom)
    → transpose HWC → CHW
    → float32 [3, H_target, W_target]
"""

import json
import re

import cv2
import numpy as np
import triton_python_backend_utils as pb_utils


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_size(s, default=(224, 224)):
    """Parse 'WxH' or 'W,H' string into (width, height) tuple."""
    if not s:
        return default
    m = re.match(r"\s*(\d+)\s*[,xX]\s*(\d+)\s*$", s)
    if not m:
        return default
    return int(m.group(1)), int(m.group(2))


def _parse_floats(s, n, default):
    """Parse a comma-separated string of n floats into a numpy array."""
    if not s:
        return np.array(default, dtype=np.float32)
    try:
        vals = [float(v.strip()) for v in s.split(",")]
        if len(vals) == n:
            return np.array(vals, dtype=np.float32)
    except ValueError:
        pass
    return np.array(default, dtype=np.float32)


def _parse_bool(s, default=False):
    return str(s).strip().lower() in ("1", "true", "yes", "y", "on")


# ── Model ─────────────────────────────────────────────────────────────────────

class TritonPythonModel:

    def initialize(self, args: dict) -> None:
        """
        Called once when Triton loads the model.

        Reads all tunable parameters from config.pbtxt so the preprocessing
        behaviour can be changed without modifying this file.
        """
        # Defaults (match MobileNetV3 + ImageNet conventions)
        self.target_w = 224
        self.target_h = 224
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.convert_bgr2rgb = False

        try:
            cfg = json.loads(args["model_config"])
            params = cfg.get("parameters", {})

            def get(name, default=None):
                p = params.get(name, {})
                if "string_value" in p:
                    return p["string_value"]
                if "int64_value" in p:
                    return str(p["int64_value"])
                return default

            w, h = _parse_size(get("RESIZED_SIZE"))
            self.target_w, self.target_h = w, h

            self.mean = _parse_floats(get("MEAN"), 3, [0.485, 0.456, 0.406])
            self.std  = _parse_floats(get("STD"),  3, [0.229, 0.224, 0.225])
            self.convert_bgr2rgb = _parse_bool(get("CONVERT_BGR2RGB", "0"))

        except Exception as exc:
            pb_utils.Logger.log_warn(
                f"[preprocessing] Could not read parameters from model_config: {exc}"
            )

    def execute(self, requests: list) -> list:
        """
        Called for each batch of inference requests.

        Each request contains one RAW_IMAGE tensor.
        The return list must have the same length as requests.
        """
        responses = []

        for request in requests:
            try:
                tensor = pb_utils.get_input_tensor_by_name(request, "RAW_IMAGE")
                if tensor is None:
                    raise ValueError("Input tensor 'RAW_IMAGE' not found in request.")

                # max_batch_size=0: the client sends the batch dim explicitly.
                # as_numpy() returns [B, H, W, 3] directly.
                img = tensor.as_numpy()
                B = img.shape[0]

                out = np.zeros((B, 3, self.target_h, self.target_w), dtype=np.float32)

                for b in range(B):
                    frame = img[b]

                    if frame.dtype != np.uint8:
                        frame = np.clip(frame, 0, 255).astype(np.uint8)

                    if self.convert_bgr2rgb:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    frame = cv2.resize(
                        frame, (self.target_w, self.target_h),
                        interpolation=cv2.INTER_LINEAR,
                    )

                    frame_f = frame.astype(np.float32) / 255.0
                    frame_f = (frame_f - self.mean) / self.std
                    out[b] = frame_f.transpose(2, 0, 1)

                output_tensor = pb_utils.Tensor("PREPROCESSED", out)
                responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))

            except Exception as exc:
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(str(exc)),
                ))

        return responses

    def finalize(self) -> None:
        pass
