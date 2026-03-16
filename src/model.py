import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

from config import MODEL_ID, MODEL_KWARGS


# ── Parameter counting ─────────────────────────────────────────────────────────
def count_parameters(model):
    """Return (total, trainable, frozen) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return total, trainable, frozen


# ── Model & processor loading ──────────────────────────────────────────────────
def load_processor():
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return processor


def load_model():
    """Load the base VLM and freeze the vision backbone."""
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **MODEL_KWARGS)

    total, trainable, frozen = count_parameters(model)
    print(
        f"[INFO] Before freezing — Total: {total:,} | Trainable: {trainable:,} | Frozen: {frozen:,}"
    )

    # Freeze the vision encoder; only fine-tune the LLM layers
    for param in model.model.vision_model.parameters():
        param.requires_grad = False

    total, trainable, frozen = count_parameters(model)
    print(
        f"[INFO] After freezing  — Total: {total:,} | Trainable: {trainable:,} | Frozen: {frozen:,}"
    )

    return model
