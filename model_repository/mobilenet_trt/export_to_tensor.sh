#!/bin/bash
# export_to_tensor.sh — Build TensorRT engine from the ONNX model.
#
# Called automatically by services/exporter/scripts/export_models.sh when
# the Triton server starts and no model.plan is found.
#
# You can also run it manually inside the TensorRT container:
#
#   docker run --rm --gpus all \
#       -v $(pwd)/model_repository:/var/app/models \
#       nvcr.io/nvidia/tensorrt:25.06-py3 \
#       bash /var/app/models/mobilenet_trt/export_to_tensor.sh

trtexec \
    --onnx=/var/app/models/mobilenet_trt/1/model.onnx \
    --saveEngine=/var/app/models/mobilenet_trt/1/model.plan \
    --minShapes=input:1x3x224x224 \
    --optShapes=input:8x3x224x224 \
    --maxShapes=input:32x3x224x224 \
    --fp16 \
    --skipInference \
    --memPoolSize=workspace:2048
