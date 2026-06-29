# 🏥 Healthcare Named Entity Recognition using Hugging Face Transformers

A healthcare-focused Named Entity Recognition (NER) system built with **Hugging Face Transformers** and **BiomedBERT** to automatically identify and classify important medical entities from clinical text.

The project demonstrates the complete NLP workflow including dataset preparation, preprocessing, tokenization, transformer fine-tuning, evaluation, inference, and visualization.

---

## Features

- Fine-tuned Microsoft BiomedBERT model for token classification
- Healthcare-specific entity recognition
- BIO tagging scheme
- Automatic tokenization using Hugging Face Transformers
- Precision, Recall, F1-score evaluation
- Prediction pipeline for new clinical text
- Entity visualization
- Interactive Streamlit web application

---

## Recognized Entity Types

- Disease
- Medication
- Symptom
- Treatment
- Patient Information

---

## Project Structure

```
healthcare-ner-transformer/
│
├── data/
│   ├── train.json
│   ├── validation.json
│   └── test.json
│
├── outputs/
│   ├── entity_counts.png
│   ├── extracted_entities.csv
│   ├── entity_visualization.html
│   └── test_results.json
│
├── saved_model/
│
├── create_dataset.py
├── train.py
├── predict.py
├── visualize.py
├── app.py
├── requirements.txt
└── README.md
```

---

## Workflow

```
Healthcare Dataset
        │
        ▼
Text Preprocessing
        │
        ▼
BIO Tag Conversion
        │
        ▼
BiomedBERT Tokenizer
        │
        ▼
Fine-Tune Transformer
        │
        ▼
Model Evaluation
        │
        ▼
Inference
        │
        ▼
Entity Visualization
```

---

## Dataset

A locally created BIO-formatted healthcare dataset was used to demonstrate the complete transformer training pipeline.

Each record contains:

- Tokenized sentence
- BIO entity labels

Example:

| Token | Label |
|------|------|
| John | B-PATIENT_INFO |
| has | O |
| diabetes | B-DISEASE |
| and | O |
| metformin | B-MEDICATION |

---

## Model

Pretrained model:

**Microsoft BiomedBERT**

```
microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract
```

The pretrained biomedical language model was fine-tuned for healthcare named entity recognition using Hugging Face's `Trainer` API.

---

## Training

Training includes:

- BIO label alignment
- Token classification
- Automatic batching
- Validation after every epoch
- Best model selection
- Model checkpointing

---

## Evaluation Metrics

The model is evaluated using:

- Precision
- Recall
- F1-score
- Accuracy

Evaluation is performed using the **seqeval** library.

Example output:

```
Precision : 1.00
Recall    : 1.00
F1 Score  : 1.00
Accuracy  : 1.00
```

> **Note:** These results were obtained on a controlled demonstration dataset created for showcasing the complete NER workflow. They should not be interpreted as benchmark performance on large real-world clinical datasets.

---

## Running the Project

### Install dependencies

```bash
pip install -r requirements.txt
```

### Create dataset

```bash
python create_dataset.py
```

### Train model

```bash
python train.py
```

### Run inference

```bash
python predict.py
```

### Generate visualizations

```bash
python visualize.py
```

### Launch Streamlit application

```bash
streamlit run app.py
```

---

## Example Prediction

Input:

```
John is a 65-year-old male with diabetes and hypertension. He reports chest pain and shortness of breath. The doctor prescribed metformin and recommended physical therapy.
```

Output:

| Entity | Type |
|---------|------|
| John | Patient Information |
| 65-year-old male | Patient Information |
| diabetes | Disease |
| hypertension | Disease |
| chest pain | Symptom |
| shortness of breath | Symptom |
| metformin | Medication |
| physical therapy | Treatment |

---

## Applications

Healthcare NER systems can support:

- Electronic Health Record analysis
- Clinical decision support
- Medical document summarization
- Healthcare information retrieval
- Clinical research
- Automated medical coding
- Medical data extraction

---

## Technologies Used

- Python
- Hugging Face Transformers
- Microsoft BiomedBERT
- PyTorch
- Datasets
- Evaluate
- SeqEval
- Pandas
- Matplotlib
- Streamlit

---