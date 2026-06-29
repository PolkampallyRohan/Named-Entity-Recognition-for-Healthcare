import html
import torch
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification

MODEL_PATH = "saved_model/healthcare_ner_model"

ENTITY_COLORS = {
    "DISEASE": "#ffcccc",
    "MEDICATION": "#cce5ff",
    "SYMPTOM": "#d5f5d5",
    "TREATMENT": "#fff2cc",
    "PATIENT_INFO": "#eadcff",
}

st.set_page_config(
    page_title="Healthcare NER",
    page_icon="🏥",
    layout="wide"
)


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


def clean_entity_label(label):
    if label.startswith("B-") or label.startswith("I-"):
        return label[2:]
    return label


def extract_entities(text, tokenizer, model):
    encoded = tokenizer(
        text,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
    )

    offsets = encoded.pop("offset_mapping")[0].tolist()

    with torch.no_grad():
        outputs = model(**encoded)

    predictions = torch.argmax(outputs.logits, dim=-1)[0].tolist()
    scores = torch.softmax(outputs.logits, dim=-1)[0]

    entities = []
    current_entity = None

    for idx, label_id in enumerate(predictions):
        label = model.config.id2label[label_id]
        start, end = offsets[idx]

        if start == end:
            continue

        confidence = float(scores[idx][label_id])

        if label == "O":
            if current_entity:
                entities.append(current_entity)
                current_entity = None
            continue

        entity_type = clean_entity_label(label)

        if label.startswith("B-") or current_entity is None or current_entity["type"] != entity_type:
            if current_entity:
                entities.append(current_entity)

            current_entity = {
                "start": start,
                "end": end,
                "text": text[start:end],
                "type": entity_type,
                "scores": [confidence],
            }

        elif label.startswith("I-") and current_entity["type"] == entity_type:
            current_entity["end"] = end
            current_entity["text"] = text[current_entity["start"]:end]
            current_entity["scores"].append(confidence)

    if current_entity:
        entities.append(current_entity)

    for entity in entities:
        entity["confidence"] = round(sum(entity["scores"]) / len(entity["scores"]), 4)
        del entity["scores"]

    return entities


def render_highlighted_text(text, entities):
    html_output = ""
    last_idx = 0

    for entity in entities:
        start = entity["start"]
        end = entity["end"]
        entity_type = entity["type"]
        color = ENTITY_COLORS.get(entity_type, "#eeeeee")

        html_output += html.escape(text[last_idx:start])

        highlighted = html.escape(text[start:end])
        html_output += (
            f"<span style='background-color:{color}; padding:3px 5px; "
            f"border-radius:5px; font-weight:600;'>"
            f"{highlighted}"
            f"<span style='font-size:0.75em; margin-left:6px; "
            f"color:#333;'>[{entity_type}]</span>"
            f"</span>"
        )

        last_idx = end

    html_output += html.escape(text[last_idx:])

    return (
        "<div style='line-height:2.2; font-size:1.05rem; "
        "border:1px solid #ddd; padding:18px; border-radius:8px;'>"
        f"{html_output}"
        "</div>"
    )


tokenizer, model = load_model()

st.title("🏥 Healthcare Named Entity Recognition")

st.write(
    """
This application uses a fine-tuned biomedical Transformer model to extract
healthcare-related entities from clinical text.
"""
)

sample_text = (
    "John is a 65-year-old male with diabetes and hypertension. "
    "He reports chest pain and shortness of breath. "
    "The doctor prescribed metformin and recommended physical therapy."
)

text = st.text_area(
    "Enter clinical text",
    value=sample_text,
    height=180,
)

if st.button("Extract Entities"):
    entities = extract_entities(text, tokenizer, model)

    if not entities:
        st.warning("No healthcare entities were detected.")

    else:
        st.subheader("Highlighted Clinical Text")
        st.markdown(render_highlighted_text(text, entities), unsafe_allow_html=True)

        rows = [
            {
                "Entity": entity["text"],
                "Type": entity["type"],
                "Confidence": entity["confidence"],
            }
            for entity in entities
        ]

        df = pd.DataFrame(rows)

        st.subheader("Extracted Entities")
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Entity Distribution")
        st.bar_chart(df["Type"].value_counts())

        st.subheader("Model Information")
        st.write("Model: Fine-tuned BiomedBERT token classification model")
        st.write("Entity types: Disease, Medication, Symptom, Treatment, Patient Information")