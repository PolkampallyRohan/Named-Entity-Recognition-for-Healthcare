from transformers import pipeline
import pandas as pd
import matplotlib.pyplot as plt
import os

MODEL_PATH = "saved_model/healthcare_ner_model"

os.makedirs("outputs", exist_ok=True)

ner_pipeline = pipeline(
    "token-classification",
    model=MODEL_PATH,
    tokenizer=MODEL_PATH,
    aggregation_strategy="simple"
)

texts = [
    "John has diabetes and takes metformin daily.",
    "Mary reported chest pain and shortness of breath.",
    "Radiation therapy was planned for lung cancer.",
    "The 65-year-old male was prescribed lisinopril for hypertension.",
    "Physical therapy helped the patient with back pain."
]

records = []

for text in texts:
    entities = ner_pipeline(text)

    for entity in entities:
        records.append({
            "text": text,
            "entity": entity["word"],
            "entity_type": entity["entity_group"],
            "score": round(float(entity["score"]), 4)
        })

df = pd.DataFrame(records)
df.to_csv("outputs/extracted_entities.csv", index=False)

entity_counts = df["entity_type"].value_counts()

plt.figure(figsize=(8, 5))
entity_counts.plot(kind="bar")
plt.title("Extracted Healthcare Entity Counts")
plt.xlabel("Entity Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/entity_counts.png")
plt.close()

html_rows = ""

for _, row in df.iterrows():
    html_rows += f"""
    <tr>
        <td>{row['text']}</td>
        <td>{row['entity']}</td>
        <td>{row['entity_type']}</td>
        <td>{row['score']}</td>
    </tr>
    """

html_content = f"""
<html>
<head>
    <title>Healthcare NER Entity Visualization</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
        }}
        th, td {{
            border: 1px solid #cccccc;
            padding: 8px;
            text-align: left;
        }}
        th {{
            background-color: #f2f2f2;
        }}
    </style>
</head>
<body>
    <h1>Healthcare NER Entity Visualization</h1>
    <p>This table shows entities extracted by the fine-tuned biomedical Transformer model.</p>
    <table>
        <tr>
            <th>Source Text</th>
            <th>Extracted Entity</th>
            <th>Entity Type</th>
            <th>Confidence Score</th>
        </tr>
        {html_rows}
    </table>
</body>
</html>
"""

with open("outputs/entity_visualization.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("Visualization files generated successfully.")
print("Saved: outputs/extracted_entities.csv")
print("Saved: outputs/entity_counts.png")
print("Saved: outputs/entity_visualization.html")