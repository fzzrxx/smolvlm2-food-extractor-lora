# VLM LoRA Food Extractor

Fine-tuning [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) with LoRA (via PEFT + TRL) to extract structured food and drink information from images.

Given an image, the model outputs a JSON object identifying whether food is present, a caption, and lists of food/drink items.

**Trained model on Hub:** [fzzrxx/VLM-LORA-based-food-extractor](https://huggingface.co/fzzrxx/VLM-LORA-based-food-extractor)

---

## Repo Structure

```
vlm-lora-food-extractor/
├── src/
│   ├── config.py       # All hyperparameters and constants
│   ├── data.py         # Dataset loading, prompts, formatting, collator helpers
│   ├── model.py        # Model + processor loading, vision backbone freezing
│   ├── train.py        # LoRA config, SFTTrainer setup, main training loop
│   └── upload.py       # Push fine-tuned model to Hugging Face Hub
├── scripts/
│   └── run_training.sh # One-command training launcher
├── notebooks/
│   └── gemma_3n_e2b_it_model.ipynb  # Original Colab exploration notebook
├── outputs/            # Gitignored — local model checkpoints saved here
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup

```bash
git clone https://github.com/your-username/vlm-lora-food-extractor
cd vlm-lora-food-extractor

pip install -r requirements.txt

cp .env.example .env
# Edit .env and add your Hugging Face token
```

---

## Training

```bash
bash scripts/run_training.sh
```

Or run directly:

```bash
cd src
python train.py
```

---

## Upload to Hugging Face Hub

```bash
python src/upload.py
```

Ensure `HF_TOKEN` is set in your `.env` file before uploading.

---

## Configuration

All key settings (model ID, LoRA params, training hyperparameters, dataset splits) live in `src/config.py`. Edit that file to experiment with different setups without touching training logic.

---

## Dataset

[mrdbourke/FoodExtract-1k-Vision](https://huggingface.co/datasets/mrdbourke/FoodExtract-1k-Vision) — ~1k food/non-food images with structured JSON labels.
