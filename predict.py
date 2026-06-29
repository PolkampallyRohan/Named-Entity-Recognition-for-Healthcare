from transformers import pipeline

MODEL_PATH = "saved_model/healthcare_ner_model"

ner_pipeline = pipeline(
    "token-classification",
    model=MODEL_PATH,
    tokenizer=MODEL_PATH,
    aggregation_strategy="simple"
)

sample_text = (
    "John is a 65-year-old male with diabetes and hypertension. "
    "He reports chest pain and shortness of breath. "
    "The doctor prescribed metformin and recommended physical therapy."
)

results = ner_pipeline(sample_text)

print("\nInput text:")
print(sample_text)

print("\nExtracted entities:")
for entity in results:
    print(
        f"{entity['word']} | {entity['entity_group']} | "
        f"score={entity['score']:.4f}"
    )