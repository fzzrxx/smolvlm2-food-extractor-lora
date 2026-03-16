#!/usr/bin/env bash
set -e

# Load environment variables (HF_TOKEN, etc.)
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

echo "[INFO] Starting training..."
cd src
python train.py

echo "[INFO] Cleaning up checkpoints..."
rm -rf "../smolvlm2-500m-FoodExtract-Vision-v1-VIDEO/checkpoint-*"

echo "[INFO] Done. Run 'python src/upload.py' to push to Hugging Face Hub."
