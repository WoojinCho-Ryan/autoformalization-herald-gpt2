from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

# 1. 데이터 로드
train_dataset = load_dataset("json", data_files="data/herald_train.jsonl", split="train")
val_dataset   = load_dataset("json", data_files="data/herald_val.jsonl",   split="train")

def formatting_prompts_func(examples):
    texts = []
    for instruction, input_text, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        text = (
            f"<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n"
            f"<|im_start|>assistant\n{output}<|im_end|>"
        )
        texts.append(text)
    return {"text": texts}

train_dataset = train_dataset.map(formatting_prompts_func, batched=True)
val_dataset   = val_dataset.map(formatting_prompts_func,   batched=True)

# 2. 학습된 모델 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    "herald-qwen3-sft",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# 3. SFTTrainer로 train/val 둘 다 설정
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    packing=False,
    args=TrainingArguments(
        output_dir="herald-qwen3-sft",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        bf16=torch.cuda.is_bf16_supported(),
        report_to=["none"],
    ),
)

results = trainer.evaluate()
print("Validation Results:", results)
