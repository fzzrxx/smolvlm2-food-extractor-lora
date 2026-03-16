import torch

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

MODEL_KWARGS = dict(
    attn_implementation="eager",
    dtype=torch.bfloat16,
    device_map="auto",
)

# Uncomment to enable 4-bit quantization
# from transformers import BitsAndBytesConfig
# MODEL_KWARGS["quantization_config"] = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=MODEL_KWARGS["dtype"],
#     bnb_4bit_quant_storage=MODEL_KWARGS["dtype"],
# )

# ── Dataset ────────────────────────────────────────────────────────────────────
DATASET_ID = "mrdbourke/FoodExtract-1k-Vision"
TRAIN_SAMPLES = 600   # Reduce for faster runs
EVAL_SAMPLES = 200
TRAIN_SPLIT_RATIO = 0.8
RANDOM_SEED = 42

# ── LoRA ───────────────────────────────────────────────────────────────────────
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TARGET_MODULES = "all-linear"
LORA_TASK_TYPE = "CAUSAL_LM"
LORA_MODULES_TO_SAVE = ["lm_head", "embed_tokens"]

# ── Training ───────────────────────────────────────────────────────────────────
OUTPUT_DIR = "smolvlm2-500m-FoodExtract-Vision-v1-VIDEO"
NUM_TRAIN_EPOCHS = 1
PER_DEVICE_TRAIN_BATCH_SIZE = 1
PER_DEVICE_EVAL_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
MAX_GRAD_NORM = 1.0
WARMUP_RATIO = 0.03
LR_SCHEDULER_TYPE = "constant"
LOGGING_STEPS = 1
SAVE_TOTAL_LIMIT = 1

# ── Hugging Face Hub ───────────────────────────────────────────────────────────
HF_REPO_ID = "fzzrxx/VLM-LORA-based-food-extractor"
