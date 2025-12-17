from unsloth import FastLanguageModel
from datasets import load_from_disk
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

# 1. 새 전처리 데이터 로드
train_dataset = load_from_disk("data/herald_train_unsloth")

model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Qwen3-1.7B-bnb-4bit",
    max_seq_length=2048, dtype=None, load_in_4bit=True
)

model = FastLanguageModel.get_peft_model(
    model, r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha=16, lora_dropout=0, bias="none",
    use_gradient_checkpointing=True
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    packing=False,
    args=TrainingArguments(
        output_dir="herald-qwen3-1.7b-sft",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs = 2.0,
        learning_rate=2e-4,
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=3407,
        report_to=["wandb"],
        run_name="qwen3-1.7b-herald-translate",
    ),
)

trainer.train()
trainer.save_model()
