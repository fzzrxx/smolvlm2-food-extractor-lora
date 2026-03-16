import random
from datasets import load_dataset
from PIL import Image

from config import (
    DATASET_ID,
    TRAIN_SAMPLES,
    EVAL_SAMPLES,
    TRAIN_SPLIT_RATIO,
    RANDOM_SEED,
)

# ── Prompts ────────────────────────────────────────────────────────────────────
SYSTEM_MESSAGE = """You are an expert food and drink image extractor.
You provide structured data to visual inputs classifing them as edible food/drink or not.
As well as titling the image with a simple food/drink related caption.
Finally you exract any and all visible food/drink items to lists."""

USER_PROMPT = """Classify the given input image into food or not and if edible food or drink items are present, exract those to a list. If no food/drink items are visbile, return empty lists.

Only return valid JSON in the following form:

```json
{
'is_food': 0, #int - 0 or 1 based on whether food/drinks are present(0 = no food, 1 = food)
'image_title': '', # str - short food-related title for what food/drinks are visible in the image, leave blank if no food
'food_items': [], #list[str] - list of visible edible food item nouns
'drink_items':[] #list[str] - list of visible edible drink item nouns
}
```
"""


# ── Formatting ─────────────────────────────────────────────────────────────────
def format_data(sample):
    """Convert a raw dataset sample into chat message format."""
    return {
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_MESSAGE}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample["image"]},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["output_label_json"]}],
            },
        ]
    }


def convert_message_to_list_of_images(messages: list[dict]) -> list[Image.Image]:
    """Helper function to turn message samples into lists of PIL images.

    Reference: https://ai.google.dev/gemma/docs/core/huggingface_vision_finetune_qlora
    """
    image_inputs = []
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            content = [content]
        for element in content:
            if isinstance(element, dict) and (
                "image" in element or element.get("type") == "image"
            ):
                image = element["image"] if "image" in element else element
                image_inputs.append(image.convert("RGB"))
    return image_inputs


# ── Dataset loading & splitting ────────────────────────────────────────────────
def load_and_prepare_dataset():
    """Load, format, shuffle, and split the dataset."""
    raw = load_dataset(DATASET_ID)
    processed = [format_data(sample) for sample in raw["train"]]

    random.seed(RANDOM_SEED)
    shuffled = random.sample(processed, k=len(processed))

    split_idx = round(TRAIN_SPLIT_RATIO * len(shuffled))
    train_dataset = shuffled[:split_idx]
    val_dataset = shuffled[split_idx:]

    print(f"[INFO] Train samples: {len(train_dataset)} | Val samples: {len(val_dataset)}")
    return train_dataset[:TRAIN_SAMPLES], val_dataset[:EVAL_SAMPLES]
