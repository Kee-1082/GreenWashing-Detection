# PRD: Sustainable Tech — Green-Washing Detection in Corporate Reports

**Project Version:** 1.0  
**Status:** In Development  
**Domain:** Finance / Environmental Science / NLP  
**Target Users:** Investors, ESG Analysts, Sustainability Officers  
**Timeline:** 8–12 weeks  

---

## Executive Summary

This project builds a multi-component NLP pipeline to detect greenwashing—the practice of making misleading claims about environmental performance—in corporate sustainability reports. The system analyzes ESG/CSR reports using linguistic analysis, machine learning classification, and information retrieval to identify sections with vague marketing language versus substantive environmental commitments.

**Core Value Proposition:**
- Automated scanning of corporate sustainability claims for linguistic red flags
- Classification of report content into three categories: Substantive Claim, Vague Marketing, Financial Data
- Queryable IR system for investors to cross-reference greenwashing indicators across companies
- Baseline detection accuracy on real corporate data

---

## Problem Statement

**The Challenge:**
Corporate sustainability reports (ESG/CSR) frequently use ambiguous, non-quantifiable language to describe environmental efforts. Terms like "eco-friendly," "sustainable," and "committed to reducing carbon" lack measurable specificity. Investors and regulators struggle to distinguish genuine environmental progress from marketing-driven greenwashing.

**Impact:**
- ESG funds manage $35+ trillion globally but lack reliable greenwashing detection tools
- Manual review of 300+ page reports is time-intensive and subjective
- Greenwashing undermines investor trust and delays real environmental progress

**Scope Constraints (Phase 1):**
- Focus on linguistic and textual features only (not financial data matching or claim verification)
- Classify report sections; do not attempt full-document greenwashing scores
- Establish baseline metrics for future improvement

---

## System Architecture & Components

### Component C1: Data Collection & Corpus Building
**Objective:** Build a labeled dataset of 300+ sentences from corporate sustainability reports for model training and evaluation.

#### Datasets Required

| Dataset | Source | Size | Purpose | Access |
|---------|--------|------|---------|--------|
| **Corporate ESG Reports** | SEC EDGAR, Company Websites | 50–100 reports | Primary training corpus | Public |
| **Sustainability Reports** | GRI (Global Reporting Initiative) Database | 30–50 reports | Benchmark reports | Public |
| **CSR Report Corpus** | CSRHub Database | 20–30 reports | Supplementary examples | Freemium |
| **Greenwashing Case Studies** | University of Massachusetts (InfluenceMap), SEC FTC Cases | 10–15 documented cases | Ground truth labels | Public |
| **Environmental Metrics Reference** | EPA, IEA, Carbon Trust | Ongoing | Validation baseline | Public |

#### Data Collection Process

**Step 1: Source Identification**
- **SEC EDGAR (Form 10-K, Item 103 / 308):** Search "sustainability," "environmental," "carbon"
  - Link: https://www.sec.gov/edgar
  - Query example: Companies in S&P 500 with explicit ESG sections
- **GRI Database:** Filter by "Comprehensive" or "Core" reports
  - Link: https://www.globalreporting.org/how-to-use-the-gri-standards/gri-report-register/
- **CSRHub:** Download company reports by sector
  - Link: https://www.csrhub.com/
- **Greenwashing Case Studies:** NGO reports and academic sources
  - InfluenceMap: https://influencemap.org/
  - Academic papers on greenwashing (see Resources section)

**Step 2: Text Extraction**
- Extract PDF → Text (using pypdf or pdfplumber)
- Parse into paragraphs and sentences
- Remove headers, footers, boilerplate

**Step 3: Sentence Segmentation**
- Use NLTK or spaCy `sent_tokenize()`
- Target: 300+ unique sentences minimum
- Stratify by report source (diversity of companies/industries)

**Step 4: Manual Annotation**
- **Labeling Schema:** Three categories
  - **Substantive Claim:** Quantifiable, specific environmental action (e.g., "Reduced CO₂ by 15% in 2022")
  - **Vague Marketing:** Ambiguous, non-quantifiable language (e.g., "Committed to sustainability," "Eco-friendly products")
  - **Financial Data:** Metrics, percentages, dates without environmental context (e.g., "2023 revenue: $5B")
  
- **Annotation Tool:** Use Prodigy (commercial), Label Studio (open-source), or Google Sheets
- **Validation:** 3-person consensus on 10% of dataset (inter-rater agreement ≥ 0.80 Cohen's kappa)

**Output:**
```
CSV Format:
sentence_id, text, label, source, sentence_index
1, "We committed to net-zero by 2030", vague_marketing, Company_A_2022.pdf, 45
2, "Reduced scope 1 emissions by 23 metric tons", substantive_claim, Company_B_2023.pdf, 102
3, "Total revenue increased to $2.5 billion", financial_data, Company_C_2021.pdf, 78
```

#### Resources for C1

| Resource | Type | Cost | Notes |
|----------|------|------|-------|
| SEC EDGAR API | Web API | Free | Bulk download up to 10 GB/day |
| GRI Report Register | Database | Free | ~5,000 reports indexed |
| CSRHub | Freemium API | Free (limited) | 5,000+ reports, 50 downloads/month free |
| pypdf / pdfplumber | Python Library | Free | PDF extraction |
| NLTK / spaCy | NLP Library | Free | Sentence tokenization |
| Label Studio | Annotation Tool | Free (self-hosted) | Open-source, no API limits |
| Prodigy | Annotation Tool | $490/year | Commercial, fastest annotation |
| Google Sheets | Annotation Tool | Free | Manual CSV-based annotation |

---

### Component C2: Word Analysis & Feature Engineering
**Objective:** Extract linguistic features from sentences to identify vague vs. concrete language patterns using Part-of-Speech (POS) tagging and token-level analysis.

#### Feature Extraction Pipeline

**Input:** Annotated sentences from C1

**Process:**

1. **POS Tagging**
   - Library: spaCy or NLTK
   - Tag each word with grammatical role (NN, VB, JJ, etc.)
   - Example:
     ```
     Sentence: "We are committed to reducing carbon emissions"
     POS:      PRP VBP VBN TO VBG NN NNS
     ```

2. **Vague Adjective Identification**
   - Define list of vague adjectives common in greenwashing:
     - **Semantically vague:** "eco-friendly," "sustainable," "green," "responsible," "conscious"
     - **Intensifiers without specificity:** "significant," "major," "enhanced," "improved"
     - **Future-tense commitments without metric:** "committed," "dedicated," "focused"
   - Extract all JJ (adjective) tags matching vague list
   - Count: Vague adjective frequency per sentence

3. **Concrete Noun & Metric Extraction**
   - Concrete nouns (environmental specificity):
     - **Units:** "metric tons," "kilowatts," "gallons," "liters," "percentage," "dollar"
     - **Environmental terms:** "carbon," "emissions," "renewable," "recycling," "water," "waste," "solar," "wind"
   - Extract all NN (noun) tags; filter for concrete environmental nouns
   - Count: Concrete noun frequency per sentence

4. **Quantifier Detection**
   - Find numerical expressions: "15%," "2030," "50 metric tons," "10-year"
   - Pattern: `\d+(\.\d+)?[\s]?(%)?(metric tons|kg|tons|kW|MW|gallons|liters)?`
   - Binary flag: Sentence contains quantifier (1) or not (0)

5. **Action Verb Analysis**
   - Weak action verbs (non-committal): "support," "promote," "encourage," "explore"
   - Strong action verbs (committal): "reduce," "eliminate," "transition," "achieve," "meet"
   - Extract VB (verb) tags; classify by strength
   - Count: Strong verb ratio per sentence

#### Feature Vector (Output)

For each sentence, generate a feature vector:

```python
{
  'sentence_id': int,
  'text': str,
  'vague_adj_count': int,           # Count of vague adjectives
  'vague_adj_ratio': float,         # Vague adj / total adjectives
  'concrete_noun_count': int,       # Count of concrete environmental nouns
  'concrete_noun_ratio': float,     # Concrete nouns / total nouns
  'has_quantifier': int,            # 0 or 1
  'quantifier_count': int,          # Total quantifiers in sentence
  'strong_verb_count': int,         # Count of strong action verbs
  'weak_verb_count': int,           # Count of weak action verbs
  'strong_verb_ratio': float,       # Strong / total verbs
  'sentence_length': int,           # Word count
  'label': str,                     # Ground truth (from C1)
}
```

#### Resources for C2

| Resource | Type | Cost | Notes |
|----------|------|------|-------|
| spaCy | NLP Library | Free | Fast POS tagging, pre-trained models |
| NLTK | NLP Library | Free | Alternative POS tagger, pos_tag() |
| Stanford CoreNLP | NLP Tool | Free | Robust POS tagging, requires Java |
| WordNet (NLTK) | Lexicon | Free | Synonym lookup, semantic similarity |
| Regular Expressions (regex) | Pattern Matching | Free | Quantifier detection |
| Pandas | Data Processing | Free | Feature vector handling |
| Scikit-learn | ML Library | Free | Feature scaling, preprocessing |

#### Sample Feature Extraction Code

```python
import spacy
import re
from collections import defaultdict

nlp = spacy.load("en_core_web_sm")

VAGUE_ADJECTIVES = {
    "eco-friendly", "sustainable", "green", "responsible", "conscious",
    "committed", "dedicated", "focused", "significant", "major", "enhanced"
}

CONCRETE_NOUNS = {
    "carbon", "emissions", "renewable", "recycling", "water", "waste",
    "solar", "wind", "metric", "tons", "kilowatts", "gallons"
}

def extract_features(sentence):
    doc = nlp(sentence)
    
    features = {
        'text': sentence,
        'vague_adj_count': 0,
        'concrete_noun_count': 0,
        'has_quantifier': 0,
        'strong_verb_count': 0,
        'weak_verb_count': 0,
    }
    
    vague_adj_total = 0
    concrete_noun_total = 0
    verb_total = 0
    
    for token in doc:
        # POS tagging
        if token.pos_ == "ADJ":
            vague_adj_total += 1
            if token.text.lower() in VAGUE_ADJECTIVES:
                features['vague_adj_count'] += 1
        
        if token.pos_ == "NOUN":
            concrete_noun_total += 1
            if token.text.lower() in CONCRETE_NOUNS:
                features['concrete_noun_count'] += 1
        
        if token.pos_ == "VERB":
            verb_total += 1
            if token.text.lower() in STRONG_VERBS:
                features['strong_verb_count'] += 1
            else:
                features['weak_verb_count'] += 1
    
    # Quantifier detection
    quantifier_pattern = r'\d+(\.\d+)?[\s]?(%)?(metric tons|kg|tons|kW|MW|gallons)?'
    features['has_quantifier'] = 1 if re.search(quantifier_pattern, sentence) else 0
    
    # Ratios
    features['vague_adj_ratio'] = features['vague_adj_count'] / max(vague_adj_total, 1)
    features['concrete_noun_ratio'] = features['concrete_noun_count'] / max(concrete_noun_total, 1)
    features['strong_verb_ratio'] = features['strong_verb_count'] / max(verb_total, 1)
    features['sentence_length'] = len(sentence.split())
    
    return features
```

---

### Component C3: Classification Model (Naive Bayes)
**Objective:** Train a Naive Bayes classifier to categorize report sentences into Substantive Claim, Vague Marketing, or Financial Data using features from C2.

#### Model Training Pipeline

**Input:** Feature vectors + labels from C1 & C2

**Process:**

1. **Data Preparation**
   - Load annotated dataset (300+ sentences)
   - Split: 70% train, 15% validation, 15% test
   - Stratified split by label (maintain class distribution)
   ```python
   from sklearn.model_selection import train_test_split
   X_train, X_temp, y_train, y_temp = train_test_split(
       X, y, test_size=0.30, stratify=y, random_state=42
   )
   X_val, X_test, y_val, y_test = train_test_split(
       X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
   )
   ```

2. **Feature Scaling**
   - Use StandardScaler (normalize features to 0 mean, 1 std)
   - Fit on train set only; apply to val/test
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   X_train_scaled = scaler.fit_transform(X_train)
   X_val_scaled = scaler.transform(X_val)
   X_test_scaled = scaler.transform(X_test)
   ```

3. **Model Training**
   - Use Naive Bayes classifier (Gaussian NB for continuous features)
   ```python
   from sklearn.naive_bayes import GaussianNB
   nb_model = GaussianNB()
   nb_model.fit(X_train_scaled, y_train)
   ```
   - **Why Naive Bayes?** 
     - Simple, interpretable, fast
     - Works well with mixed feature types
     - Serves as strong baseline for Phase 1
     - Can be replaced with better models in Phase 2

4. **Hyperparameter Tuning (Optional)**
   - GaussianNB has minimal hyperparameters (var_smoothing)
   - Use GridSearchCV for sensitivity analysis:
   ```python
   from sklearn.model_selection import GridSearchCV
   params = {'var_smoothing': [1e-9, 1e-8, 1e-7]}
   grid = GridSearchCV(GaussianNB(), params, cv=5)
   grid.fit(X_train_scaled, y_train)
   best_model = grid.best_estimator_
   ```

5. **Validation & Evaluation**
   - Predict on validation set: `y_val_pred = nb_model.predict(X_val_scaled)`
   - Compute metrics:
     - **Precision:** True positives / (True positives + False positives)
     - **Recall:** True positives / (True positives + False negatives)
     - **F1-Score:** Harmonic mean of precision & recall
     - **Confusion Matrix:** Visualize misclassifications by category
   ```python
   from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
   precision, recall, f1, _ = precision_recall_fscore_support(
       y_val, y_val_pred, average='weighted'
   )
   ```

6. **Error Analysis**
   - Review misclassified examples
   - Identify systematic errors (e.g., "renewable" always classified as substantive?)
   - Document patterns for Phase 2 improvement

#### Evaluation Metrics (Target Baselines)

| Metric | Target | Rationale |
|--------|--------|-----------|
| **Overall Accuracy** | ≥ 75% | Binary baseline is 50%; we have 3 classes |
| **Vague Marketing F1** | ≥ 0.70 | Critical category; model should catch marketing language |
| **Substantive Claim F1** | ≥ 0.75 | Important for avoiding false positives |
| **Financial Data F1** | ≥ 0.80 | Easiest category; should be highest |
| **Weighted Avg F1** | ≥ 0.73 | Overall harmonic mean |

#### Resources for C3

| Resource | Type | Cost | Notes |
|----------|------|------|-------|
| Scikit-learn | ML Library | Free | GaussianNB, metrics, cross-validation |
| Pandas | Data Processing | Free | DataFrame handling |
| Numpy | Numerical Computing | Free | Array operations |
| Matplotlib / Seaborn | Visualization | Free | Confusion matrices, performance plots |
| Jupyter Notebook | Development | Free | Interactive experimentation |

#### Training Code Template

```python
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report

# Load feature vectors + labels
df = pd.read_csv('feature_vectors.csv')
X = df.drop(['sentence_id', 'text', 'label'], axis=1)
y = df['label']

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Train model
model = GaussianNB()
model.fit(X_train_scaled, y_train)

# Evaluate on validation set
y_val_pred = model.predict(X_val_scaled)
print(classification_report(y_val, y_val_pred))

# Final test
y_test_pred = model.predict(X_test_scaled)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_test_pred, average='weighted'
)
print(f"Test F1: {f1:.3f}")

# Save model
import pickle
with open('greenwashing_nb_model.pkl', 'wb') as f:
    pickle.dump((model, scaler), f)
```

---

### Component C4: Information Retrieval System
**Objective:** Build an IR system allowing investors to query reports and retrieve ranked results for greenwashing indicators.

#### IR System Architecture

**Query Types:**
1. **Term-based:** "carbon footprint," "emissions reduction," "renewable energy"
2. **Claim-based:** "How many companies claim net-zero by 2030?"
3. **Risk-based:** Return sections with high greenwashing probability

#### Index Structure

**Document Representation:**
```
{
  'doc_id': 'Company_A_2022.pdf',
  'company': 'Company A',
  'year': 2022,
  'sector': 'Energy',
  'sentences': [
    {
      'sentence_id': 1,
      'text': 'We committed to net-zero by 2030',
      'label': 'vague_marketing',  # From C3
      'confidence': 0.82,          # Model confidence
      'bow_vector': {...}          # Bag-of-words TF-IDF
    },
    ...
  ]
}
```

#### Retrieval Pipeline

**Step 1: Vectorization**
- Use TF-IDF (Term Frequency-Inverse Document Frequency) for semantic similarity
```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=1000,
    stop_words='english',
    ngram_range=(1, 2)  # Unigrams + bigrams
)
tfidf_matrix = vectorizer.fit_transform(all_sentences)
```

**Step 2: Query Processing**
- User submits query: "carbon footprint"
- Vectorize query using same TfidfVectorizer
```python
query_vector = vectorizer.transform([user_query])
```

**Step 3: Similarity Ranking**
- Compute cosine similarity between query and all sentences
- Rank by similarity score (0–1)
```python
from sklearn.metrics.pairwise import cosine_similarity
similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
ranked_indices = similarities.argsort()[::-1]  # Sort descending
```

**Step 4: Re-ranking by Greenwashing Risk**
- Combine text similarity with model confidence
- High greenwashing probability + high similarity = high priority
```python
def greenwashing_risk_score(similarity, model_confidence, label):
    """
    Weight vague_marketing higher than other labels.
    """
    if label == 'vague_marketing':
        label_weight = 0.8
    elif label == 'substantive_claim':
        label_weight = 0.2
    else:  # financial_data
        label_weight = 0.1
    
    return (0.4 * similarity) + (0.6 * model_confidence * label_weight)

# Rank results
results = []
for idx in ranked_indices:
    score = greenwashing_risk_score(
        similarities[idx],
        model_confidence[idx],
        labels[idx]
    )
    results.append({
        'sentence': sentences[idx],
        'company': companies[idx],
        'year': years[idx],
        'label': labels[idx],
        'risk_score': score
    })
results = sorted(results, key=lambda x: x['risk_score'], reverse=True)
```

#### API Interface

**Endpoint 1: Search by Keyword**
```
GET /api/search?query=carbon+footprint&limit=10
```

Response:
```json
{
  "query": "carbon footprint",
  "results": [
    {
      "rank": 1,
      "sentence": "Reduced carbon footprint by 30% in 2022",
      "company": "Company A",
      "year": 2022,
      "label": "substantive_claim",
      "risk_score": 0.45,
      "source_file": "Company_A_2022.pdf"
    },
    {
      "rank": 2,
      "sentence": "Committed to reducing our carbon footprint",
      "company": "Company B",
      "year": 2023,
      "label": "vague_marketing",
      "risk_score": 0.78,
      "source_file": "Company_B_2023.pdf"
    }
  ]
}
```

**Endpoint 2: Company Comparison**
```
GET /api/companies/Company_A/greenwashing_score?year=2022
```

Response:
```json
{
  "company": "Company A",
  "year": 2022,
  "greenwashing_risk": 0.35,
  "report_stats": {
    "total_sentences": 245,
    "substantive_claims": 120,
    "vague_marketing": 89,
    "financial_data": 36
  }
}
```

**Endpoint 3: Cross-Company Leaderboard**
```
GET /api/leaderboard?sector=Energy&year=2023&metric=greenwashing_risk
```

Response:
```json
{
  "sector": "Energy",
  "year": 2023,
  "companies": [
    {
      "rank": 1,
      "company": "Company X",
      "greenwashing_risk": 0.25,
      "substantive_claim_ratio": 0.72
    },
    {
      "rank": 2,
      "company": "Company Y",
      "greenwashing_risk": 0.52,
      "substantive_claim_ratio": 0.45
    }
  ]
}
```

#### Implementation Stack

**Backend:**
```python
# Framework
from flask import Flask, jsonify, request

app = Flask(__name__)

# Load model, vectorizer, index
import pickle
with open('greenwashing_nb_model.pkl', 'rb') as f:
    model, scaler = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Load document index
with open('document_index.json', 'r') as f:
    doc_index = json.load(f)

@app.route('/api/search', methods=['GET'])
def search():
    query = request.args.get('query')
    limit = int(request.args.get('limit', 10))
    
    # Vectorize query
    query_vector = vectorizer.transform([query])
    
    # Compute similarities
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    # Rank & return
    ranked_results = [...]
    return jsonify({'results': ranked_results[:limit]})
```

#### Resources for C4

| Resource | Type | Cost | Notes |
|----------|------|------|-------|
| Scikit-learn | ML Library | Free | TF-IDF, cosine similarity |
| Flask / FastAPI | Web Framework | Free | REST API development |
| Elasticsearch | Search Engine | Free (community) | Optional: scalable full-text search |
| Redis | Caching | Free (open-source) | Optional: cache common queries |
| Whoosh | IR Library | Free | Pure-Python full-text search |
| SQLite / PostgreSQL | Database | Free | Store document index |

---

## Datasets & Resources Summary

### Primary Training Data

| Dataset | Source | Format | Size | Access | Cost |
|---------|--------|--------|------|--------|------|
| SEC 10-K/Item 303 | SEC EDGAR | PDF/HTML | 5,000+ filings/year | Public API | Free |
| GRI Reports | GRI Database | PDF | ~5,000 reports | Public Register | Free |
| CSRHub Reports | CSRHub | PDF | 5,000+ | API | Free (50/mo) + Paid |
| Sustainalytics ESG Data | Refinitiv | CSV | Coverage for 9,500+ companies | Institutional only | Paid |
| MSCI ESG Data | MSCI | CSV | 8,500+ companies | Institutional only | Paid |
| Carbon Disclosure Project (CDP) | CDP | PDF/CSV | 18,000+ responses | Public + Premium | Freemium |

### Greenwashing Validation Data

| Source | Type | Size | Purpose |
|--------|------|------|---------|
| InfluenceMap Reports | Reports | 20+ studies | Case studies of greenwashing |
| SEC Division of Enforcement (Greenwashing Cases) | Legal | 30+ cases | Ground truth of confirmed greenwashing |
| University of Massachusetts Greenwashing Study | Academic | 252 companies | Labeled greenwashing data |
| Greenpeace Campaign Reports | NGO | Ongoing | Investigative greenwashing documentation |
| Public Citizen Reports | NGO | 15+ reports | False claims documentation |

### Reference Lexicons & Knowledge Bases

| Resource | Type | Purpose | Cost |
|----------|------|---------|------|
| WordNet (NLTK) | Lexicon | Semantic similarity, synonyms | Free |
| GloVe Word Embeddings | Embeddings | Word vector representations | Free |
| Environmental Terminology Glossary (EPA) | Reference | Official environmental terms | Free |
| Greenwashing Red Flag Checklist (University of British Columbia) | Guide | Common greenwashing patterns | Free |

### NLP & ML Libraries (Pre-installed)

```
# NLP
spacy==3.7.2
nltk==3.8.1
gensim==4.3.2

# ML & Data Processing
scikit-learn==1.3.2
pandas==2.0.3
numpy==1.24.3

# Web & API
flask==2.3.3
fastapi==0.104.1
uvicorn==0.24.0

# Utilities
python-dotenv==1.0.0
requests==2.31.0
```

---

## Data Collection & Preparation Timeline

### Phase 1: Initial Dataset (Weeks 1–2)

**Week 1:**
- [ ] Register for SEC EDGAR access, GRI database, CSRHub
- [ ] Write Python script to bulk download 50 company reports (PDF)
- [ ] Set up folder structure: `/data/raw/reports/{company}/{year}/`

**Week 2:**
- [ ] Extract text from PDFs using pdfplumber
- [ ] Sentence segmentation (spaCy)
- [ ] Manual annotation of 300–400 sentences (3-person panel, Prodigy or Sheets)
- [ ] Output: `annotated_sentences.csv`

### Phase 2: Feature Engineering (Week 3)

- [ ] Implement POS tagging pipeline (spaCy)
- [ ] Extract feature vectors for all 300+ sentences
- [ ] Output: `feature_vectors.csv`

### Phase 3: Model Training (Week 4)

- [ ] Train Naive Bayes classifier
- [ ] Evaluate on validation set
- [ ] Document baseline metrics
- [ ] Output: `greenwashing_nb_model.pkl`

### Phase 4: IR System & API (Weeks 5–6)

- [ ] Build TF-IDF vectorizer for all sentences
- [ ] Implement Flask API endpoints
- [ ] Create web dashboard for query interface
- [ ] Output: Running API server + web UI

---

## Acceptance Criteria & Deliverables

### Deliverable 1: Annotated Corpus (C1)
- [ ] 300+ sentences extracted from 50+ company reports
- [ ] CSV file with columns: `sentence_id, text, label, source, sentence_index`
- [ ] Inter-rater agreement ≥ 0.80 (Cohen's kappa) on 10% sample
- [ ] Balanced label distribution (roughly 1/3 per category)

### Deliverable 2: Feature Vectors (C2)
- [ ] Feature extraction code (Python script)
- [ ] Feature vector CSV: `feature_vectors.csv`
- [ ] Feature importance analysis (which features most predictive of vague marketing?)
- [ ] Jupyter notebook documenting feature engineering logic

### Deliverable 3: Trained Classifier (C3)
- [ ] Trained Naive Bayes model saved as pickle file
- [ ] Evaluation metrics on test set:
  - Accuracy ≥ 75%
  - Weighted F1 ≥ 0.73
  - Confusion matrix visualization
- [ ] Error analysis report (10–15 misclassified examples with explanations)
- [ ] Scikit-learn pipeline saved (model + scaler)

### Deliverable 4: IR System (C4)
- [ ] Flask API with ≥3 endpoints (search, company_score, leaderboard)
- [ ] Elasticsearch or in-memory TF-IDF index
- [ ] Query response time < 500ms for top 10 results
- [ ] Web UI (optional): Simple search interface + results display
- [ ] API documentation (Swagger/OpenAPI)

### Deliverable 5: Documentation
- [ ] README.md with setup instructions
- [ ] System architecture diagram
- [ ] Data pipeline diagram (C1 → C2 → C3 → C4)
- [ ] API endpoint documentation
- [ ] Dataset sources & licensing info

### Deliverable 6: Code Repository
- [ ] GitHub repo with all components (C1–C4)
- [ ] Organized folder structure:
  ```
  greenwashing_detection/
  ├── data/
  │   ├── raw/
  │   ├── processed/
  │   └── annotations/
  ├── src/
  │   ├── c1_data_collection.py
  │   ├── c2_feature_engineering.py
  │   ├── c3_classifier.py
  │   └── c4_ir_system.py
  ├── models/
  │   └── greenwashing_nb_model.pkl
  ├── notebooks/
  │   ├── 01_eda.ipynb
  │   ├── 02_feature_analysis.ipynb
  │   └── 03_model_evaluation.ipynb
  ├── api/
  │   └── flask_app.py
  ├── tests/
  │   └── test_*.py
  ├── requirements.txt
  ├── README.md
  └── PRD.md (this file)
  ```

---

## Success Metrics (Phase 1)

| Metric | Target | Owner | Validation |
|--------|--------|-------|-----------|
| **Corpus Size** | 300+ sentences | Data Team | Line count in annotated_sentences.csv |
| **Inter-Rater Agreement** | κ ≥ 0.80 | Annotation Team | Cohen's kappa on 10% sample |
| **Model Accuracy** | ≥ 75% | ML Engineer | sklearn.metrics on test set |
| **Vague Marketing F1** | ≥ 0.70 | ML Engineer | Weighted F1 score |
| **API Response Time** | < 500ms | Backend Engineer | ab (Apache Bench) stress test |
| **Label Distribution** | 33% each (±5%) | Data Team | Value counts in dataset |

---

## Known Limitations & Phase 2 Improvements

### Current Limitations (Phase 1)

1. **Feature Engineering is Static**
   - Hand-crafted vague adjective list may not capture all greenwashing language
   - No semantic understanding of context
   - Requires manual maintenance

2. **Naive Bayes Assumes Feature Independence**
   - Features are correlated (e.g., strong verbs often co-occur with quantifiers)
   - Model ignores word order and syntax

3. **No Claim Verification**
   - Cannot detect logical contradictions (claims X but data shows ¬X)
   - Purely surface-level linguistic analysis

4. **Limited Corpus**
   - 300 sentences from 50 reports may not generalize to all sectors/years
   - No temporal trends

### Phase 2 Roadmap

- [ ] Replace Naive Bayes with fine-tuned BERT or RoBERTa
- [ ] Add semantic understanding via embeddings (Word2Vec, GloVe, LSTM)
- [ ] Implement claim-verification: extract quantitative claims, check against historical data
- [ ] Expand corpus to 1,000+ sentences from 200+ companies
- [ ] Add temporal analysis: track language evolution over time
- [ ] Build investor dashboard with greenwashing risk scoring

---

## Risk Register

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|-----------|
| **Annotation quality issues (low inter-rater agreement)** | Medium | High | Use detailed annotation guidelines, 3-person consensus, Cohen's kappa validation |
| **Imbalanced dataset (e.g., 70% substantive, 20% vague)** | High | Medium | Stratified train/test split, class weighting in model, consider oversampling vague class |
| **PDF extraction failures** | Medium | Low | Use multiple libraries (pdfplumber + pypdf), manual fallback for corrupted files |
| **Model overfitting to specific company language** | Medium | Medium | Cross-validation, evaluate on reports from different companies/years |
| **Limited public greenwashing labels** | High | High | Use domain expert review, cross-reference with SEC cases + NGO reports |
| **API scalability** | Low | Low | Use Elasticsearch for indexing 1,000+ documents if needed in Phase 2 |

---

## Budget & Resources

### Personnel (8–12 weeks)

| Role | FTE-Weeks | Responsibility |
|------|-----------|-----------------|
| **Data Annotator** | 4 weeks | Manual labeling of 300+ sentences |
| **NLP Engineer** | 8 weeks | Feature engineering, model training, C1–C3 |
| **Backend Engineer** | 4 weeks | API development, C4 IR system |
| **Domain Expert (Advisor)** | 1 week | Validate annotation schema, review greenwashing patterns |

### Tools & Infrastructure

| Tool | Cost | Purpose |
|------|------|---------|
| Prodigy (License) | $490/year | Annotation tool |
| AWS EC2 (optional) | $20–50/month | Model training, API hosting |
| GitHub Pro | $4/month | Private repo, CI/CD |
| **Total (Phase 1)** | ~$550 | One-time + $50/month |

### Data Storage

```
Raw PDFs:              500 MB (50 reports × 10 MB avg)
Feature vectors:       50 MB (300+ sentences × 150KB)
Models:                20 MB (Naive Bayes + vectorizer)
API index:             100 MB (TF-IDF matrix)
─────────────────────────────────
Total:                 ~670 MB
```

---

## Dependencies & Prerequisites

### Software

- Python 3.9+ (tested on 3.9, 3.10, 3.11)
- Jupyter Notebook (for EDA)
- Git (version control)
- Database: SQLite (built-in) or PostgreSQL (optional)

### External APIs

- SEC EDGAR API (free, rate-limited 10 req/sec)
- GRI Report Register API (free)
- CSRHub API (free tier: 50 downloads/month)

### Hardware

- **Minimum:** 4 GB RAM, 10 GB storage
- **Recommended:** 8 GB RAM, 20 GB SSD (for Elasticsearch, if used)
- **Training:** GPU not required (NB is CPU-bound)

---

## Glossary

| Term | Definition |
|------|-----------|
| **Greenwashing** | Making misleading environmental claims to appear more sustainable than actual practices |
| **ESG** | Environmental, Social, Governance factors used by investors to assess corporate performance |
| **CSR Report** | Corporate Social Responsibility report detailing company's social & environmental impact |
| **POS Tagging** | Part-of-Speech tagging; labeling words as nouns, verbs, adjectives, etc. |
| **Naive Bayes** | Probabilistic classifier based on Bayes' theorem, assumes feature independence |
| **TF-IDF** | Term Frequency–Inverse Document Frequency; weights terms by importance in a corpus |
| **Cosine Similarity** | Measures angular distance between two vectors; used for semantic similarity (0–1 scale) |
| **F1-Score** | Harmonic mean of precision and recall; balances both metrics |
| **Confusion Matrix** | Table showing true/false positives/negatives for multi-class classification |

---

## Appendix: Sample Annotation Schema

```
CATEGORY: Substantive Claim
Definition: Quantifiable, specific environmental action with metrics/timeline
Examples:
  ✓ "Reduced CO₂ emissions by 15 metric tons in 2022"
  ✓ "Transitioned 40% of fleet to electric vehicles by 2023"
  ✓ "Achieved zero waste to landfill at 8 facilities in Europe"
  ✗ "Committed to sustainability" (no metric)
  ✗ "Eco-friendly products" (vague adjective)

CATEGORY: Vague Marketing
Definition: Ambiguous, non-quantifiable language; future commitments without specifics
Examples:
  ✓ "We are committed to reducing our environmental footprint"
  ✓ "Partnering with green organizations to enhance sustainability"
  ✓ "Dedicated to eco-friendly innovation"
  ✗ "Reduced CO₂ by 20%" (has metric; use Substantive Claim)
  ✗ "Our 2025 ESG report" (factual; use Financial Data)

CATEGORY: Financial Data
Definition: Metrics, percentages, dates, financial figures without environmental context
Examples:
  ✓ "2023 revenue: $5.2 billion"
  ✓ "Employed 15,000 people across 50 countries"
  ✓ "Operating in 8 geographic regions"
  ✗ "Reduced energy consumption by 30%" (environmental context; use Substantive Claim)
  ✗ "Promoting sustainability initiatives" (vague claim; use Vague Marketing)

BORDERLINE CASES:
1. "Reduced water usage" → SUBSTANTIVE (implies measurement, even if no number)
2. "Enhanced efficiency programs" → VAGUE (no specific claim)
3. "100% renewable energy target by 2030" → SUBSTANTIVE (specific timeline + metric)
4. "Supporting environmental causes" → VAGUE (no specificity)
```

---

## References & Further Reading

### Academic Papers

1. **Greenwashing Detection:**
   - "The Greenwashing Game: Corporate Sustainability Reporting" (Journal of Business Ethics, 2019)
   - "Natural Language Processing for Detecting Corporate Greenwashing" (NeurIPS Workshop, 2023)

2. **NLP for Finance:**
   - "Sentiment Analysis for Financial News" (ACL, 2020)
   - "Extracting Financial Events from News" (EMNLP, 2021)

### External Resources

- **SEC EDGAR:** https://www.sec.gov/edgar
- **GRI Standards:** https://www.globalreporting.org/standards/
- **CSRHub Database:** https://www.csrhub.com/
- **Carbon Disclosure Project:** https://www.cdp.net/
- **InfluenceMap:** https://influencemap.org/
- **Sustainalytics ESG Resources:** https://www.sustainalytics.com/

### Tools & Datasets

- **Prodigy Annotation:** https://prodi.gy/
- **Label Studio (open-source):** https://labelstud.io/
- **Scikit-learn Documentation:** https://scikit-learn.org/
- **spaCy Models:** https://spacy.io/models

---

## Document History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2025-04-22 | Team | Initial PRD with C1–C4 components, datasets, resources |

---

**Status:** Ready for Development  
**Next Step:** Approve PRD → Begin Phase 1 data collection (Week 1)

