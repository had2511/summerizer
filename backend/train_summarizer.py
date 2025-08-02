from datasets import load_dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments

# Load tokenizer and model
tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

# Load dataset (CNN/DailyMail)
dataset = load_dataset("cnn_dailymail", "3.0.0")

# Preprocessing
def preprocess_data(example):
    input_text = "summarize: " + example["article"]
    target_text = example["highlights"]
    
    input_encoding = tokenizer(input_text, max_length=512, padding="max_length", truncation=True)
    target_encoding = tokenizer(target_text, max_length=150, padding="max_length", truncation=True)

    return {
        "input_ids": input_encoding["input_ids"],
        "attention_mask": input_encoding["attention_mask"],
        "labels": target_encoding["input_ids"]
    }

# Use small subset for quick training
train_data = dataset["train"].select(range(1000)).map(preprocess_data)
val_data = dataset["validation"].select(range(200)).map(preprocess_data)

# Convert to torch tensors
train_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_data.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# Training arguments
training_args = TrainingArguments(
    output_dir="./t5-news-summary-model",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    eval_steps=500,
    save_steps=500,
    logging_dir="./logs",
    logging_steps=100,
    save_total_limit=2,
    evaluation_strategy="steps"
)

# Define Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data
)

# Train the model
trainer.train()

# Save model and tokenizer
model.save_pretrained("./t5-news-summary-model")
tokenizer.save_pretrained("./t5-news-summary-model")

