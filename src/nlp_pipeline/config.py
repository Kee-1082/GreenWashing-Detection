from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Data files
RAW_DATA_FILE = DATA_RAW / "annotated_sentences.csv"
PROCESSED_FEATURES_FILE = DATA_PROCESSED / "feature_vectors.csv"
TF_IDF_VECTORIZER_FILE = MODELS_DIR / "tfidf_vectorizer.joblib"
DOCUMENT_INDEX_FILE = MODELS_DIR / "document_index.json"

# Model files
CLASSIFIER_MODEL_FILE = MODELS_DIR / "greenwashing_nb_model.joblib"
SCALER_FILE = MODELS_DIR / "scaler.joblib"

# Metrics and analysis
METRICS_FILE = REPORTS_DIR / "classification_metrics.json"
CONFUSION_MATRIX_FILE = REPORTS_DIR / "confusion_matrix.png"
ERROR_ANALYSIS_FILE = REPORTS_DIR / "error_analysis.csv"

# PRD-specified configuration
MIN_SENTENCES = 300
LABELS = ["substantive_claim", "vague_marketing", "financial_data"]
LABEL_DESCRIPTIONS = {
    "substantive_claim": "Quantifiable, specific environmental action with metrics/timeline",
    "vague_marketing": "Ambiguous, non-quantifiable language; future commitments without specifics",
    "financial_data": "Metrics, percentages, dates, financial figures without environmental context"
}

# Feature engineering configuration
VAGUE_ADJECTIVES = {
    "eco-friendly", "sustainable", "green", "responsible", "conscious",
    "committed", "dedicated", "focused", "significant", "major", "enhanced",
    "improved", "modern", "advanced", "progressive", "ethical"
}

CONCRETE_ENVIRONMENTAL_NOUNS = {
    "carbon", "emissions", "renewable", "recycling", "water", "waste",
    "solar", "wind", "metric", "tons", "kilowatts", "gallons", "liters",
    "greenhouse", "footprint", "energy", "climate", "biodiversity",
    "sustainability", "environment", "conservation", "pollution"
}

STRONG_ACTION_VERBS = {
    "reduce", "eliminate", "transition", "achieve", "meet", "exceed",
    "remove", "cut", "phase out", "ban", "implement", "deploy",
    "install", "develop", "build", "create", "establish"
}

WEAK_ACTION_VERBS = {
    "support", "promote", "encourage", "explore", "consider", "aim",
    "seek", "plan", "propose", "strive", "aspire", "intend",
    "focus", "work", "contribute", "help", "assist"
}

# API configuration
API_HOST = "127.0.0.1"
API_PORT = 5000
API_DEBUG = True

# IR system configuration
SEARCH_RESULT_LIMIT = 10
MIN_SIMILARITY_THRESHOLD = 0.1
