#!/bin/bash
# export_models.sh — Scan model_repository and build TensorRT engines where needed.
#
# For each model directory this script:
#   - Skips ensemble models  (only a .gitkeep in the version dir)
#   - Skips Python-only models  (only .py files in the version dir)
#   - Skips models that already have model.plan  (nothing to do)
#   - Calls export_to_tensor.sh for models that have .onnx but no .plan

echo "Searching for ONNX models to export to TensorRT..."

shopt -s nullglob

for model_dir in /var/app/models/*/; do
  if [ -d "$model_dir" ]; then
    latest_version=$(find "$model_dir" -mindepth 1 -maxdepth 1 -type d | sort -Vr | head -n1)
    if [ -z "$latest_version" ]; then
      continue
    fi

    plan_file="$latest_version/model.plan"

    # Collect all regular files in the version directory.
    files=($(find "$latest_version" -maxdepth 1 -type f))
    num_files=${#files[@]}

    # Ensemble: only file is .gitkeep — nothing to build.
    if [ "$num_files" -eq 1 ] && [[ "${files[0]}" == *".gitkeep" ]]; then
      echo "  [ensemble]  $model_dir — skipping"
      continue
    fi

    # Pure Python backend: only .py files — nothing to build.
    non_py_files=($(find "$latest_version" -maxdepth 1 -type f ! -name '*.py'))
    if [ ${#non_py_files[@]} -eq 0 ]; then
      echo "  [python]    $model_dir — skipping"
      continue
    fi

    # No ONNX or ETLT source — nothing to convert.
    has_source=$(find "$latest_version" -maxdepth 2 -type f \( -name '*.onnx' -o -name '*.etlt' \))
    if [ -z "$has_source" ]; then
      echo "  [no source] $model_dir — skipping (no .onnx / .etlt found)"
      continue
    fi

    # engine already built — skip.
    if [ -f "$plan_file" ]; then
      echo "  [ready]     $model_dir — model.plan exists, skipping"
      continue
    fi

    # Build the engine.
    export_script="$model_dir/export_to_tensor.sh"
    if [ -f "$export_script" ]; then
      echo "  [building]  $model_dir ..."
      if bash "$export_script"; then
        echo "  [done]      $model_dir — model.plan created"
      else
        echo "  [ERROR]     $model_dir — export_to_tensor.sh failed"
        exit 1
      fi
    else
      echo "  [WARNING]   $model_dir has .onnx but no export_to_tensor.sh — skipping"
    fi
  fi
done

echo "Export finished."
