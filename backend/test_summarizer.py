from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch

# Load the model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("t5-small")
tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)


# Input text
text = """Apple announced that all iPhones starting 2026 will use entirely recycled rare earth materials, marking a major step toward its goal of becoming carbon-neutral across its entire supply chain."""

# Add prefix
input_text = "summarize: " + text

# Tokenize input
inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

# Generate summary
summary_ids = model.generate(inputs, max_length=100, min_length=10, length_penalty=2.0, num_beams=4, early_stopping=True)

# Decode and print
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print("Summary:", summary)
