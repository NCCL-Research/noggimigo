
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model

BASE_MODEL = "Qwen/Qwen3-0.6B"
DATA_FILE = "data/math_train.jsonl"
OUTPUT_DIR = "artifacts/noggimigo-math-lora"
MAX_LENGTH = 1024

# Load data
dataset = load_dataset(
    "json",
    data_files=DATA_FILE,
    split="train"
)

if len(dataset) < 20:
    raise ValueError(
        "Pilot requires at least 20 examples. "
        "Build a larger, verified dataset first."
    )

split = dataset.train_test_split(
    test_size=0.15,
    seed=42
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.padding_side = "right"

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Prepare examples with loss only on assistant output
def prepare_example(row):
    messages = row["messages"]

    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Last message must be assistant.")

    prompt_ids = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True
    )

    full_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False
    )

    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template prefix mismatch.")

    if len(full_ids) > MAX_LENGTH:
        raise ValueError(
            "Example exceeds MAX_LENGTH. Shorten it."
        )

    labels = (
        [-100] * len(prompt_ids)
        + full_ids[len(prompt_ids):]
    )

    if all(label == -100 for label in labels):
        raise ValueError("No assistant tokens to train on.")

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }

train_data = split["train"].map(
    prepare_example,
    remove_columns=split["train"].column_names
)

eval_data = split["test"].map(
    prepare_example,
    remove_columns=split["test"].column_names
)

# Dynamic padding
def collate(features):
    max_len = max(len(x["input_ids"]) for x in features)

    input_ids = []
    attention_masks = []
    labels = []

    for item in features:
        padding = max_len - len(item["input_ids"])

        input_ids.append(
            item["input_ids"]
            + [tokenizer.pad_token_id] * padding
        )

        attention_masks.append(
            item["attention_mask"] + [0] * padding
        )

        labels.append(
            item["labels"] + [-100] * padding
        )

    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_masks),
        "labels": torch.tensor(labels),
    }

# Choose numerical precision
cuda = torch.cuda.is_available()
bf16 = cuda and torch.cuda.is_bf16_supported()

dtype = (
    torch.bfloat16 if bf16
    else torch.float16 if cuda
    else torch.float32
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=dtype
)

model.config.use_cache = False

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Training configuration
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_ratio=0.05,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,
    logging_steps=5,
    fp16=cuda and not bf16,
    bf16=bf16,
    gradient_checkpointing=True,
    report_to="none",
    seed=42,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_data,
    eval_dataset=eval_data,
    data_collator=collate,
)

trainer.train()

# Save adapter and tokenizer
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training complete.")
print("Adapter saved to:", OUTPUT_DIR)

print("Final evaluation:")
print(trainer.evaluate())
