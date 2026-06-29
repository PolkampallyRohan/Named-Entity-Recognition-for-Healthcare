import json
import numpy as np
import evaluate
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)

MODEL_CHECKPOINT = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
OUTPUT_DIR = "saved_model/healthcare_ner_model"

LABELS = [
    "O",
    "B-DISEASE",
    "I-DISEASE",
    "B-MEDICATION",
    "I-MEDICATION",
    "B-SYMPTOM",
    "I-SYMPTOM",
    "B-TREATMENT",
    "I-TREATMENT",
    "B-PATIENT_INFO",
    "I-PATIENT_INFO",
]

label2id = {label: i for i, label in enumerate(LABELS)}
id2label = {i: label for label, i in label2id.items()}


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


dataset = DatasetDict({
    "train": Dataset.from_list(load_json("data/train.json")),
    "validation": Dataset.from_list(load_json("data/validation.json")),
    "test": Dataset.from_list(load_json("data/test.json")),
})

tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)


def convert_tags_to_ids(example):
    example["ner_tag_ids"] = [label2id[tag] for tag in example["ner_tags"]]
    return example


dataset = dataset.map(convert_tags_to_ids)


def align_labels_with_tokens(labels, word_ids):
    aligned_labels = []
    previous_word_id = None

    for word_id in word_ids:
        if word_id is None:
            aligned_labels.append(-100)
        elif word_id != previous_word_id:
            aligned_labels.append(labels[word_id])
        else:
            label = labels[word_id]

            if label % 2 == 1:
                label += 1

            aligned_labels.append(label)

        previous_word_id = word_id

    return aligned_labels


def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
    )

    all_labels = examples["ner_tag_ids"]
    new_labels = []

    for i, labels in enumerate(all_labels):
        word_ids = tokenized_inputs.word_ids(i)
        new_labels.append(align_labels_with_tokens(labels, word_ids))

    tokenized_inputs["labels"] = new_labels
    return tokenized_inputs


tokenized_dataset = dataset.map(
    tokenize_and_align_labels,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_CHECKPOINT,
    num_labels=len(LABELS),
    id2label=id2label,
    label2id=label2id,
)

seqeval = evaluate.load("seqeval")


def compute_metrics(eval_preds):
    logits, labels = eval_preds
    predictions = np.argmax(logits, axis=-1)

    true_labels = []
    true_predictions = []

    for prediction, label in zip(predictions, labels):
        current_labels = []
        current_predictions = []

        for pred_id, label_id in zip(prediction, label):
            if label_id != -100:
                current_labels.append(id2label[int(label_id)])
                current_predictions.append(id2label[int(pred_id)])

        true_labels.append(current_labels)
        true_predictions.append(current_predictions)

    results = seqeval.compute(
        predictions=true_predictions,
        references=true_labels,
        zero_division=0,
    )

    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


training_args = TrainingArguments(
    output_dir="outputs/training_checkpoints",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

test_results = trainer.evaluate(tokenized_dataset["test"])

print("\nFinal test results:")
for key, value in test_results.items():
    print(f"{key}: {value}")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

with open("outputs/test_results.json", "w", encoding="utf-8") as f:
    json.dump(test_results, f, indent=4)

print(f"\nModel saved to: {OUTPUT_DIR}")
print("Test metrics saved to: outputs/test_results.json")