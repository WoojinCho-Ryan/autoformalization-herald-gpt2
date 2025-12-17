from datasets import load_from_disk
from transformers import AutoTokenizer

ds = load_from_disk("data/herald_train_unsloth")

tokenizer = AutoTokenizer.from_pretrained("unsloth/Qwen3-1.7B-bnb-4bit") 

lengths = []
for i in range(len(ds)):   
    text = ds[i]["text"]
    ids = tokenizer(text).input_ids
    lengths.append(len(ids))

print("num_examples:", len(lengths))
print("max_len:", max(lengths))
print("min_len:", min(lengths))
print("avg_len:", sum(lengths)/len(lengths))