

import torch
import pandas as pd
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DefaultDataCollator
)
import evaluate

# =============================
print("Loading SQuAD v1.1 dataset...")
dataset = load_dataset("squad")

# =============================
model_checkpoint = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = AutoModelForQuestionAnswering.from_pretrained(model_checkpoint)


# =============================
def preprocess_function(examples):
    return tokenizer(
        examples["question"],
        examples["context"],
        truncation=True,
        padding="max_length",
        max_length=384
    )

tokenized_datasets = dataset.map(preprocess_function, batched=True)
data_collator = DefaultDataCollator()


# =============================
metric = evaluate.load("squad")

def compute_metrics(p):
    return metric.compute(predictions=p.predictions, references=p.label_ids)


# =============================
training_args = TrainingArguments(
    output_dir="./qa_results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,     # Change to 3+ for full training
    weight_decay=0.01,
    save_total_limit=1,
    logging_dir="./logs",
    logging_steps=50
)


# =============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"].select(range(2000)),  # use small subset for quick run
    eval_dataset=tokenized_datasets["validation"].select(range(500)),
    tokenizer=tokenizer,
    data_collator=data_collator,
)


# =============================
print("Training model...")
trainer.train()


# =============================
print("Evaluating model...")
results = trainer.evaluate()
print("\nEvaluation Results (Approximation):")
print(results)


# =============================
def answer_question(question, context):
    inputs = tokenizer(question, context, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        start_idx = torch.argmax(outputs.start_logits)
        end_idx = torch.argmax(outputs.end_logits) + 1
        answer_tokens = inputs["input_ids"][0][start_idx:end_idx]
        answer = tokenizer.decode(answer_tokens)
    return answer

# Example usage
if __name__ == "__main__":
    print("\n--- Question Answering Demo ---")
    context = """The Eiffel Tower is located in Paris, France. It was built in 1889 and is one of the most famous landmarks in the world."""
    question = "Where is the Eiffel Tower located?"
    ans = answer_question(question, context)
    print(f"\nContext: {context}\nQuestion: {question}\nAnswer: {ans}")
