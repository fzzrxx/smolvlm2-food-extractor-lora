import torch
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from config import (
    OUTPUT_DIR,
    NUM_TRAIN_EPOCHS,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    PER_DEVICE_EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    WARMUP_RATIO,
    LR_SCHEDULER_TYPE,
    LOGGING_STEPS,
    SAVE_TOTAL_LIMIT,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_BIAS,
    LORA_TARGET_MODULES,
    LORA_TASK_TYPE,
    LORA_MODULES_TO_SAVE,
)
from data import load_and_prepare_dataset, convert_message_to_list_of_images
from model import load_processor, load_model


# ── Collator ───────────────────────────────────────────────────────────────────
def build_collate_fn(processor):
    def collate_fn(examples):
        texts, images = [], []
        for example in examples:
            image_inputs = convert_message_to_list_of_images(example["messages"])
            text = processor.apply_chat_template(
                example["messages"], add_generation_prompt=False, tokenize=False
            )
            texts.append(text.strip())
            images.append(image_inputs)

        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()

        image_token_id = processor.tokenizer.convert_tokens_to_ids("<image>")
        labels[labels == processor.tokenizer.pad_token_id] = -100
        labels[labels == image_token_id] = -100

        batch["labels"] = labels
        return batch

    return collate_fn


# ── LoRA config ────────────────────────────────────────────────────────────────
def build_peft_config():
    return LoraConfig(
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias=LORA_BIAS,
        target_modules=LORA_TARGET_MODULES,
        task_type=LORA_TASK_TYPE,
        modules_to_save=LORA_MODULES_TO_SAVE,
    )


# ── Training args ──────────────────────────────────────────────────────────────
def build_training_args():
    return SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        logging_steps=LOGGING_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        bf16=True,
        save_total_limit=SAVE_TOTAL_LIMIT,
        max_grad_norm=MAX_GRAD_NORM,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        push_to_hub=False,
        report_to="none",
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        load_best_model_at_end=True,
        remove_unused_columns=False,
    )


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    processor = load_processor()
    model = load_model()
    train_dataset, val_dataset = load_and_prepare_dataset()

    peft_config = build_peft_config()
    training_args = build_training_args()
    collate_fn = build_collate_fn(processor)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=peft_config,
        processing_class=processor,
        data_collator=collate_fn,
    )

    trainer.train()
    trainer.save_model()
    print(f"[INFO] Model saved to ./{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
