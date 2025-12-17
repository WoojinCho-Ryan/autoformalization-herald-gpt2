from datasets import load_dataset
from datasets import Dataset
import json

# load json
train = load_dataset("json", data_files="data/herald_train.jsonl", split="train")
val   = load_dataset("json", data_files="data/herald_val.jsonl",   split="train")

def to_translation_format(examples):
    texts = []
    for instr, inp, out in zip(examples["instruction"], examples["input"], examples["output"]):
        text = (
            "### Informal proof:\n"
            f"{inp}\n\n"
            "### Lean formal proof (no English comments):\n"
            f"{out}"
        )
        texts.append(text)
    return {"text": texts}

train = train.map(to_translation_format, batched=True)
val   = val.map(to_translation_format,   batched=True)

train.save_to_disk("data/herald_train_unsloth")
val.save_to_disk("data/herald_val_unsloth")
print("Saved to data/herald_*_unsloth/")
