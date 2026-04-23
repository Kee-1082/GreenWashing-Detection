# Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies

```bash
cd nlp
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Launch Web Dashboard

```bash
python -m nlp_pipeline.run_pipeline server
```

Open: `http://127.0.0.1:5000/`

## Workflow Stages

### Stage 0: Data Collection (YOUR INPUT REQUIRED)

**Status:** ⏳ Awaiting Real Data

The system expects annotated data in `data/raw/annotated_sentences.csv`:

```csv
sentence_id,text,label,source,sentence_index
1,"Reduced CO₂ by 15%",substantive_claim,company_a.pdf,45
2,"Committed to sustainability",vague_marketing,company_b.pdf,102
3,"Revenue: $5B",financial_data,company_c.pdf,78
```

**Get Data:**
```bash
# View data sources and collection instructions
python -m nlp_pipeline.run_pipeline data-collection

# Then follow the DATA_REQUIREMENTS.md guide
```

### Stage 1: Feature Engineering

**Once you have `annotated_sentences.csv`:**

```bash
python -m nlp_pipeline.run_pipeline extract-features \
  --annotated-csv data/raw/annotated_sentences.csv
```

**Output:** `data/processed/feature_vectors.csv`

### Stage 2: Train Classifier

**Once you have `feature_vectors.csv`:**

```bash
python -m nlp_pipeline.run_pipeline train-classifier \
  --feature-csv data/processed/feature_vectors.csv
```

**Output:** Model saved to `models/`

### Stage 3: Build Search Index

**Once you have trained model:**

```bash
python -m nlp_pipeline.run_pipeline build-ir-index \
  --feature-csv data/processed/feature_vectors.csv
```

**Output:** IR index ready for search

### Stage 4: Use API & Dashboard

**Launch Web UI:**

```bash
python -m nlp_pipeline.run_pipeline server
```

**Features:**
- 🔍 **Classify:** Single sentence classification
- 🔎 **Search:** Find greenwashing indicators
- 📊 **Company Score:** Risk assessment
- 🏆 **Leaderboard:** Cross-company rankings

## Command Reference

### Pipeline Commands

```bash
# View requirements
python -m nlp_pipeline.run_pipeline data-collection

# Validate dataset
python -m nlp_pipeline.run_pipeline validate-dataset \
  --annotated-csv data/raw/annotated_sentences.csv

# Extract features
python -m nlp_pipeline.run_pipeline extract-features \
  --annotated-csv data/raw/annotated_sentences.csv

# Train model
python -m nlp_pipeline.run_pipeline train-classifier \
  --feature-csv data/processed/feature_vectors.csv

# Build index
python -m nlp_pipeline.run_pipeline build-ir-index \
  --feature-csv data/processed/feature_vectors.csv

# Classify text
python -m nlp_pipeline.run_pipeline classify \
  --text "Reduced carbon by 30%"

# Launch API
python -m nlp_pipeline.run_pipeline server --port 5000
```

## API Examples

### Classification

```bash
curl -X POST http://127.0.0.1:5000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "We reduced emissions by 25%"}'
```

### Search

```bash
curl "http://127.0.0.1:5000/api/search?query=carbon&limit=10"
```

### Company Score

```bash
curl "http://127.0.0.1:5000/api/company/Apple/score?year=2023"
```

### Leaderboard

```bash
curl "http://127.0.0.1:5000/api/leaderboard?sector=Energy&metric=greenwashing_risk"
```

## Project Structure

```
nlp/
├── data/
│   ├── raw/
│   │   └── annotated_sentences.csv     ← YOUR DATA HERE
│   └── processed/
│       └── feature_vectors.csv         ← Generated
├── models/
│   ├── greenwashing_nb_model.joblib    ← Trained model
│   ├── scaler.joblib
│   └── tfidf_vectorizer.joblib
├── src/nlp_pipeline/
│   ├── config.py                       # Settings
│   ├── api.py                          # REST API
│   ├── run_pipeline.py                 # CLI
│   ├── static/index.html               # Web UI
│   ├── phase1/                         # C1-C3
│   └── phase2/                         # C4
├── DATA_REQUIREMENTS.md                # Data guide
├── API_DOCS.md                         # API reference
└── README.md                           # This file
```

## File Locations

| File | Purpose | Created By |
|------|---------|-----------|
| `data/raw/annotated_sentences.csv` | Labeled data | YOU (data annotation) |
| `data/processed/feature_vectors.csv` | Features | `extract-features` |
| `models/greenwashing_nb_model.joblib` | Classifier | `train-classifier` |
| `models/tfidf_vectorizer.joblib` | Search index | `build-ir-index` |
| `reports/classification_metrics.json` | Eval metrics | `train-classifier` |

## Troubleshooting

### "Module not found: spacy"

```bash
pip install spacy
python -m spacy download en_core_web_sm
```

### "No data file found"

```bash
# Create annotated_sentences.csv first
# See DATA_REQUIREMENTS.md
```

### "Model not trained"

```bash
# Train classifier first
python -m nlp_pipeline.run_pipeline train-classifier
```

### "Connection refused" (API)

```bash
# Make sure server is running
python -m nlp_pipeline.run_pipeline server
```

## Next Steps

### 1. Collect Data
- Follow [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md)
- Download 50+ corporate reports
- Annotate 300+ sentences

### 2. Train Model
```bash
python -m nlp_pipeline.run_pipeline train-classifier
```

### 3. Use API
```bash
python -m nlp_pipeline.run_pipeline server
```

### 4. Deploy
- Containerize with Docker
- Deploy to cloud (AWS, Azure, GCP)
- Add authentication
- Monitor performance

## Key Documentation

- **[DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md)** - How to get data
- **[API_DOCS.md](API_DOCS.md)** - API endpoints & examples
- **[README_NEW.md](README_NEW.md)** - Full documentation
- **[Greenwashing_Detection_PRD.md](Greenwashing_Detection_PRD.md)** - Project specification

## Common Tasks

### Classify Multiple Sentences

```python
import pandas as pd
from nlp_pipeline.phase1.classifier import GreenwashingClassifier

classifier = GreenwashingClassifier()

sentences = [
    "Reduced emissions by 20%",
    "Eco-friendly initiative",
    "Revenue: $5B"
]

for text in sentences:
    result = classifier.classify(text, {})
    print(f"{text} → {result['predicted_label']}")
```

### Export Results

```bash
# All classifications saved to:
# reports/classification_metrics.json
# reports/error_analysis.csv
```

### Visualize Performance

```bash
# View confusion matrix:
ls reports/confusion_matrix.png

# View metrics:
cat reports/classification_metrics.json | python -m json.tool
```

## Support

📖 **Documentation:**
- Full API: [API_DOCS.md](API_DOCS.md)
- Data Guide: [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md)
- Project: [README_NEW.md](README_NEW.md)
- Requirements: [Greenwashing_Detection_PRD.md](Greenwashing_Detection_PRD.md)

🐛 **Issues?**
1. Check documentation above
2. Review error messages carefully
3. Ensure data format matches specification

---

**Happy analyzing! 🌍**

Let me know if you need help collecting data or have questions about the pipeline!
