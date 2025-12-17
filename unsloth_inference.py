from unsloth import FastLanguageModel
from datasets import load_dataset
import torch

# 1. 학습된 모델 로드
model, tokenizer = FastLanguageModel.from_pretrained(
    "herald-qwen3-sft",   
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 2. validate data에서 샘플 로드
dataset = load_dataset("json", data_files="data/herald_val.jsonl", split="train")

def build_prompt(item):
    instruction = item["instruction"]
    input_text = item["input"]
    prompt = (
        f"<|im_start|>user\n{instruction}\n{input_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prompt

# 3. 여러 sample에 대해 생성
num_samples = 5  # checking number
for i in range(num_samples):
    sample = dataset[i]
    prompt = build_prompt(sample)

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0,
            top_p=0.9,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("=" * 80)
    print(f"[Sample {i}]")
    print("\n[Informal input]")
    print(sample["input"][:500])
    print("\n[Ground Truth formal (truncated)]")
    print(sample["output"][:500])
    print("\n[Model prediction (last part)]")
    print(generated[-500:])
    print("\n")
