# Greenwashing Detection: Advanced NLP Pipeline

🌍 **A sophisticated NLP system for detecting greenwashing in corporate sustainability reports**

## Overview

This project implements a multi-component NLP pipeline to detect greenwashing—misleading environmental claims—in corporate ESG/CSR reports. It combines linguistic analysis, machine learning classification, and information retrieval to help investors and sustainability analysts identify vague marketing language versus substantive environmental commitments.

**Status:** Phase 1 Complete (Framework Ready) | Phase 2+ Pending Real Data

## Key Features

### ✨ Component C1: Data Collection Framework
- Integrations with SEC EDGAR, GRI, CSRHub, and academic greenwashing sources
- PDF extraction and sentence segmentation utilities
- Annotation validation with inter-rater agreement metrics (Cohen's kappa)
- Data quality checks and balancing analysis

**Note:** This component requires connecting to real external data sources. The framework is ready, but actual data collection needs to be performed.

### 🔬 Component C2: Feature Engineering
- **Linguistic Features:**
  - Vague adjective detection (eco-friendly, sustainable, etc.)
  - Concrete environmental noun identification
  - Quantifier detection (metrics, percentages)
  - Action verb analysis (strong vs. weak commitments)
  - Sentence structure metrics

- **Output:** Feature vectors for ML classification

### 🤖 Component C3: Classification Model (Naive Bayes)
- Gaussian Naive Bayes classifier
- Three-label classification:
  - **Substantive Claim:** Quantifiable environmental actions
  - **Vague Marketing:** Ambiguous commitments without metrics
  - **Financial Data:** Numbers without environmental context

- **Evaluation:** Precision, Recall, F1-Score per label
- **Model Persistence:** Joblib serialization

### 🔍 Component C4: Information Retrieval System
- TF-IDF vectorization and cosine similarity search
- Greenwashing risk scoring
- Company-level analysis and leaderboards
- Cross-company comparisons

### 🌐 Web UI & REST API
- **Interactive Dashboard:** Real-time classification and search
- **REST API Endpoints:**
  - `POST /api/classify` - Classify sentences
  - `GET /api/search` - Search by keywords
  - `GET /api/company/<name>/score` - Company risk assessment
  - `GET /api/leaderboard` - Cross-company rankings

- **Visualization:** Interactive charts with Plotly.js

## Project Structure

```
nlp/
├── data/
│   ├── raw/                    # Original reports (to be populated)
│   └── processed/              # Feature vectors
├── models/
│   ├── greenwashing_nb_model.joblib
│   ├── scaler.joblib
│   └── tfidf_vectorizer.joblib
├── reports/                    # Metrics, error analysis
├── src/nlp_pipeline/
│   ├── config.py              # Centralized configuration
│   ├── api.py                 # Flask REST API
│   ├── run_pipeline.py        # CLI orchestration
│   ├── static/
│   │   └── index.html         # Web dashboard UI
│   ├── phase1/
│   │   ├── data_sources.py    # C1: Data collection
│   │   ├── data_collection.py # Dataset validation
│   │   ├── feature_engineering.py  # C2: Feature extraction
│   │   └── classifier.py      # C3: Model training/inference
│   └── phase2/
│       └── ir_system.py       # C4: IR system
├── tests/
│   └── test_smoke.py          # Basic smoke tests
├── pyproject.toml             # Project metadata
├── requirements.txt           # Python dependencies
└── README.md                  # This file

```

## Quick Start

### 1. Installation

```bash
# Clone/navigate to project
cd nlp

# Install dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

### 2. Data Collection (C1)

The system requires real annotated data from corporate sustainability reports. To collect data:

```bash
# View data collection requirements
python -m nlp_pipeline.run_pipeline data-collection
```

This will show:
- Data sources (SEC EDGAR, GRI, CSRHub, etc.)
- How to download 50+ corporate reports
- Annotation guidelines for the 3 label categories

**Expected Inputs:** `data/raw/annotated_sentences.csv`
```csv
sentence_id,text,label,source,sentence_index
1,"Reduced CO₂ by 15% in 2022",substantive_claim,Company_A_2022.pdf,45
2,"Committed to sustainability",vague_marketing,Company_B_2023.pdf,102
...
```

### 3. Feature Engineering (C2)

Once annotated data is available:

```bash
python -m nlp_pipeline.run_pipeline extract-features \
  --annotated-csv data/raw/annotated_sentences.csv \
  --output data/processed/feature_vectors.csv
```

### 4. Model Training (C3)

```bash
python -m nlp_pipeline.run_pipeline train-classifier \
  --feature-csv data/processed/feature_vectors.csv
```

### 5. Build IR Index (C4)

```bash
python -m nlp_pipeline.run_pipeline build-ir-index \
  --feature-csv data/processed/feature_vectors.csv
```

### 6. Launch Web Dashboard & API

```bash
python -m nlp_pipeline.run_pipeline server
```

Open browser to: `http://127.0.0.1:5000/`

## API Usage Examples

### Classify a Sentence

```bash
curl -X POST http://127.0.0.1:5000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "Reduced carbon emissions by 20% in 2023"}'
```

**Response:**
```json
{
  "success": true,
  "classification": {
    "text": "Reduced carbon emissions by 20% in 2023",
    "predicted_label": "substantive_claim",
    "confidence": 0.89,
    "probabilities": {
      "substantive_claim": 0.89,
      "vague_marketing": 0.09,
      "financial_data": 0.02
    }
  }
}
```

### Search for Greenwashing Indicators

```bash
curl "http://127.0.0.1:5000/api/search?query=carbon%20emissions&limit=5"
```

### Get Company Score

```bash
curl "http://127.0.0.1:5000/api/company/Company_A/score?year=2023"
```

### Get Leaderboard

```bash
curl "http://127.0.0.1:5000/api/leaderboard?metric=greenwashing_risk&sector=Energy"
```

## Data Requirements

### Required External Sources

| Source | Type | Purpose | Access |
|--------|------|---------|--------|
| **SEC EDGAR** | 10-K filings | Corporate sustainability sections | https://www.sec.gov/edgar |
| **GRI Register** | Sustainability reports | Benchmark ESG data | https://www.globalreporting.org/gri-report-register/ |
| **CSRHub** | CSR reports | Company-level CSR data | https://www.csrhub.com/ |
| **InfluenceMap** | Greenwashing cases | Ground truth examples | https://influencemap.org/ |

### Data Pipeline

```
[Real Corporate Reports] 
    ↓
[Text Extraction + Segmentation] 
    ↓
[Manual Annotation (300+ sentences)]
    ↓
[data/raw/annotated_sentences.csv]
    ↓
[Feature Engineering]
    ↓
[data/processed/feature_vectors.csv]
    ↓
[Classifier Training]
    ↓
[models/greenwashing_nb_model.joblib]
    ↓
[IR Index Building]
    ↓
[Live API + Web Dashboard]
```

## Configuration

Edit `src/nlp_pipeline/config.py` to customize:

```python
# Labels and descriptions
LABELS = ["substantive_claim", "vague_marketing", "financial_data"]

# Feature vocabulary
VAGUE_ADJECTIVES = {"eco-friendly", "sustainable", "green", ...}
CONCRETE_ENVIRONMENTAL_NOUNS = {"carbon", "emissions", "renewable", ...}
STRONG_ACTION_VERBS = {"reduce", "eliminate", "achieve", ...}
WEAK_ACTION_VERBS = {"support", "promote", "explore", ...}

# API settings
API_HOST = "127.0.0.1"
API_PORT = 5000
API_DEBUG = True

# IR system
SEARCH_RESULT_LIMIT = 10
MIN_SIMILARITY_THRESHOLD = 0.1
```

## Model Evaluation Metrics

### Target Performance (Phase 1)

| Metric | Target | Status |
|--------|--------|--------|
| Overall Accuracy | ≥ 75% | Pending real data |
| Vague Marketing F1 | ≥ 0.70 | Pending real data |
| Substantive Claim F1 | ≥ 0.75 | Pending real data |
| Financial Data F1 | ≥ 0.80 | Pending real data |
| Weighted Avg F1 | ≥ 0.73 | Pending real data |

### Evaluation Metrics Explained

- **Precision:** Of predicted X, how many are actually X?
- **Recall:** Of actual X, how many did we predict?
- **F1-Score:** Harmonic mean of precision & recall
- **Accuracy:** Percentage of correct predictions

## Development Workflow

### 1. Feature Engineering Development

```python
from nlp_pipeline.phase1.feature_engineering import FeatureExtractor

extractor = FeatureExtractor()
features = extractor.extract_features(
    "Reduced emissions by 25%",
    sentence_id=1,
    label="substantive_claim",
    source="test"
)
print(features)  # FeatureVector dataclass
```

### 2. Classifier Training

```python
from nlp_pipeline.phase1.classifier import ClassifierTrainer

trainer = ClassifierTrainer()
data_splits, info = trainer.prepare_data(feature_df)
trainer.train(data_splits["train"]["X"], data_splits["train"]["y"])
metrics = trainer.evaluate(data_splits["test"]["X"], data_splits["test"]["y"])
trainer.save()
```

### 3. IR System Usage

```python
from nlp_pipeline.phase2.ir_system import GreenwashingIRSystem

ir = GreenwashingIRSystem()
ir.build_index(feature_df, metadata_df)
results = ir.search("carbon reduction", limit=10)
company_score = ir.company_greenwashing_score("Company_A", year=2023)
```

## Testing

```bash
# Run smoke tests
pytest tests/test_smoke.py -v

# Run with coverage
pytest tests/ --cov=src/nlp_pipeline
```

## Phase 2+ Improvements

Based on Phase 1 baseline:

- [ ] Fine-tune BERT/RoBERTa for better semantic understanding
- [ ] Add claim verification against historical data
- [ ] Expand corpus to 1,000+ sentences from 200+ companies
- [ ] Implement temporal analysis (track claims over years)
- [ ] Build investor-facing dashboard with risk alerts
- [ ] Add multi-language support
- [ ] Integrate with financial databases for validation

## Important Notes

### ⚠️ No Hallucinated Data

This project **does not use synthetic or hallucinated data** for training. All components are designed to work with real corporate sustainability reports from:
- SEC EDGAR (publicly available)
- GRI Report Register (publicly available)
- CSRHub (publicly available)
- Academic greenwashing studies (publicly available)

### Data Annotation

The annotation guidelines follow PRD specifications:

| Label | Definition | Example |
|-------|-----------|---------|
| **Substantive Claim** | Quantifiable, specific environmental action with metrics/timeline | "Reduced CO₂ by 15% in 2022" |
| **Vague Marketing** | Ambiguous, non-quantifiable; future commitments without specifics | "Committed to sustainability" |
| **Financial Data** | Metrics, percentages, dates without environmental context | "2023 revenue: $5B" |

### Model Limitations

Phase 1 Naive Bayes classifier:
- Assumes feature independence (may be violated in real text)
- No semantic understanding of context
- No claim verification against real data
- Limited to English text
- Requires labeled training data

## Contributing

To contribute:

1. Fork the repository
2. Create feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature/your-feature`
5. Submit pull request

## License

See LICENSE file for details.

## References

- **PRD:** [Greenwashing_Detection_PRD.md](Greenwashing_Detection_PRD.md)
- **spaCy:** https://spacy.io/
- **scikit-learn:** https://scikit-learn.org/
- **Flask:** https://flask.palletsprojects.com/

## Support

For issues or questions:
1. Check the [DEVELOPMENT_GUIDE.md](DEVELOPMENT_GUIDE.md)
2. Review the [API_DOCS.md](API_DOCS.md)
3. See [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md) for data setup

---

**Last Updated:** April 22, 2026  
**Project Status:** Phase 1 Framework Complete - Awaiting Real Data
