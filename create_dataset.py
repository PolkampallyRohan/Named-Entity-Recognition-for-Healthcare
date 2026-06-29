import json
import os
import random

os.makedirs("data", exist_ok=True)

base_examples = [
    {
        "tokens": ["John", "reports", "chest", "pain", "and", "fatigue", "."],
        "ner_tags": ["B-PATIENT_INFO", "O", "B-SYMPTOM", "I-SYMPTOM", "O", "B-SYMPTOM", "O"],
    },
    {
        "tokens": ["Mary", "was", "diagnosed", "with", "diabetes", "and", "prescribed", "metformin", "."],
        "ner_tags": ["B-PATIENT_INFO", "O", "O", "O", "B-DISEASE", "O", "O", "B-MEDICATION", "O"],
    },
    {
        "tokens": ["The", "patient", "has", "hypertension", "and", "takes", "lisinopril", "daily", "."],
        "ner_tags": ["O", "B-PATIENT_INFO", "O", "B-DISEASE", "O", "O", "B-MEDICATION", "O", "O"],
    },
    {
        "tokens": ["Chemotherapy", "was", "recommended", "for", "breast", "cancer", "."],
        "ner_tags": ["B-TREATMENT", "O", "O", "O", "B-DISEASE", "I-DISEASE", "O"],
    },
    {
        "tokens": ["Aspirin", "was", "given", "after", "the", "patient", "reported", "headache", "."],
        "ner_tags": ["B-MEDICATION", "O", "O", "O", "O", "B-PATIENT_INFO", "O", "B-SYMPTOM", "O"],
    },
    {
        "tokens": ["Radiation", "therapy", "was", "planned", "for", "lung", "cancer", "."],
        "ner_tags": ["B-TREATMENT", "I-TREATMENT", "O", "O", "O", "B-DISEASE", "I-DISEASE", "O"],
    },
    {
        "tokens": ["The", "65-year-old", "male", "complained", "of", "shortness", "of", "breath", "."],
        "ner_tags": ["O", "B-PATIENT_INFO", "I-PATIENT_INFO", "O", "O", "B-SYMPTOM", "I-SYMPTOM", "I-SYMPTOM", "O"],
    },
    {
        "tokens": ["Insulin", "was", "started", "to", "manage", "type", "2", "diabetes", "."],
        "ner_tags": ["B-MEDICATION", "O", "O", "O", "O", "B-DISEASE", "I-DISEASE", "I-DISEASE", "O"],
    },
    {
        "tokens": ["Physical", "therapy", "helped", "with", "back", "pain", "."],
        "ner_tags": ["B-TREATMENT", "I-TREATMENT", "O", "O", "B-SYMPTOM", "I-SYMPTOM", "O"],
    },
    {
        "tokens": ["The", "female", "patient", "reported", "nausea", "after", "ibuprofen", "."],
        "ner_tags": ["O", "B-PATIENT_INFO", "I-PATIENT_INFO", "O", "B-SYMPTOM", "O", "B-MEDICATION", "O"],
    },
]

examples = base_examples * 30
random.seed(42)
random.shuffle(examples)

train = examples[:220]
validation = examples[220:260]
test = examples[260:]

for name, split in [
    ("train.json", train),
    ("validation.json", validation),
    ("test.json", test),
]:
    with open(os.path.join("data", name), "w", encoding="utf-8") as f:
        json.dump(split, f, indent=4)

print("Dataset created successfully.")
print(f"Train examples: {len(train)}")
print(f"Validation examples: {len(validation)}")
print(f"Test examples: {len(test)}")