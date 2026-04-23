# Data Requirements & Collection Guide

## Overview

This document details the external data sources required to train and deploy the Greenwashing Detection system.

**⚠️ IMPORTANT:** This project uses **ONLY REAL, PUBLICLY AVAILABLE DATA**. No synthetic or hallucinated data is used for training.

## Primary Data Sources

### 1. SEC EDGAR (SEC Form 10-K)

**Source:** https://www.sec.gov/edgar  
**Cost:** Free  
**Target:** 50-100 reports from 2020-2024

#### What to Look For

Form 10-K, Item 103 (Disclosure of Material Changes) and Item 308 (Management's Assessment of Internal Control) often contain sustainability disclosures.

#### How to Download

```bash
# Option 1: Use SEC EDGAR website search
# Go to: https://www.sec.gov/cgi-bin/browse-edgar
# Search keywords: "sustainability", "environmental", "ESG", "carbon"
# Filter by:
#   - Company: S&P 500 companies
#   - Form: 10-K
#   - Date: 2020-2024

# Option 2: SEC EDGAR API (Python)
import requests

# Example: Get Apple's recent 10-K filings
url = "https://data.sec.gov/submissions/CIK0000320193.json"
response = requests.get(url)
filings = response.json()
```

#### Expected Data Format

- File format: PDF or HTML
- Typical size: 50-200 MB per company
- Sustainability content: Usually Item 103 section
- Target sentences per company: 30-50 relevant sentences

### 2. GRI Report Register

**Source:** https://www.globalreporting.org/how-to-use-the-gri-standards/gri-report-register/  
**Cost:** Free  
**Target:** 30-50 reports

#### Access Method

1. Visit GRI Report Register
2. Filter by:
   - Report Type: "Comprehensive" or "Core"
   - Sector: Energy, Utilities, Manufacturing
   - Year: 2020-2024

3. Download PDF reports directly from the site

#### Expected Data

- File format: PDF
- Size: 30-100 MB per report
- GRI Section: Environmental indicators
- Language: Primarily English (some multilingual)

### 3. CSRHub Database

**Source:** https://www.csrhub.com/  
**Cost:** Free tier (50 downloads/month) or Paid  
**Target:** 20-30 reports

#### Free Tier Access

```bash
# CSRHub provides free download capability
# Limit: 50 reports/month for free users

# Steps:
# 1. Create free account
# 2. Search by company and sector
# 3. Download CSR reports in PDF format
# 4. Extract environmental section
```

#### API Access (Optional - Paid)

```python
import requests

# CSRHub API (requires API key)
api_key = "YOUR_CSRHUB_API_KEY"
headers = {"Authorization": f"Bearer {api_key}"}

# Example: Get company ESG data
company_id = 12345
url = f"https://www.csrhub.com/api/v2/companies/{company_id}"
response = requests.get(url, headers=headers)
```

### 4. Greenwashing Case Studies

**Sources:**
- InfluenceMap: https://influencemap.org/
- SEC FTC Enforcement Cases: https://www.ftc.gov/
- UMass Greenwashing Index: https://www.greenwashingindex.com/

**Cost:** Free  
**Target:** 10-15 documented cases

#### InfluenceMap

```bash
# Navigate to: https://influencemap.org/
# Search for: "greenwashing", "climate deception"
# Filter by: Company, Industry, Time period

# Download case study reports (PDF format)
# Contains:
#   - Company name
#   - Misleading claims
#   - Ground truth evidence
#   - Citations
```

#### SEC FTC Cases

```bash
# Visit: https://www.ftc.gov/
# Search: "greenwashing", "environmental claims", "false advertising"
# Download enforcement actions (PDF)

# Contains:
#   - Specific false claims made
#   - Company settlement
#   - Actual environmental impact
```

## Data Collection Workflow

### Phase 1: Sourcing (Week 1)

```
1. Register with data sources
   ├─ SEC EDGAR: Free (no registration needed)
   ├─ GRI: Free registration
   ├─ CSRHub: Free account
   └─ InfluenceMap: Free access

2. Download target reports (50-100 total)
   ├─ SEC 10-K: 30-40 reports
   ├─ GRI: 20-30 reports
   ├─ CSRHub: 10-15 reports
   └─ Case studies: 5-10 documented cases

3. Organize in folder structure
   data/raw/
   ├─ sec_edgar/
   │   ├─ company_a_2022_10k.pdf
   │   ├─ company_b_2023_10k.pdf
   │   └─ ...
   ├─ gri_reports/
   │   ├─ company_c_2022_gri.pdf
   │   └─ ...
   ├─ csrhub/
   │   └─ ...
   └─ greenwashing_cases/
       └─ ...
```

### Phase 2: Text Extraction (Week 2 - Part 1)

```python
# Extract text from PDFs
import pdfplumber
import pandas as pd

extracted_texts = []

for pdf_file in Path("data/raw").glob("**/*.pdf"):
    with pdfplumber.open(pdf_file) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()
            extracted_texts.append({
                "source_file": pdf_file.name,
                "page_number": page_num,
                "text": text
            })

df = pd.DataFrame(extracted_texts)
df.to_csv("data/raw/extracted_text.csv", index=False)
```

### Phase 3: Sentence Segmentation (Week 2 - Part 2)

```python
# Segment text into sentences
import spacy

nlp = spacy.load("en_core_web_sm")

sentences = []
for _, row in df.iterrows():
    doc = nlp(row["text"])
    for sent_idx, sent in enumerate(doc.sents):
        sentences.append({
            "sentence_id": len(sentences) + 1,
            "text": sent.text.strip(),
            "source": row["source_file"],
            "page": row["page_number"],
            "sentence_index": sent_idx
        })

sentences_df = pd.DataFrame(sentences)
# Filter: Keep sentences with 5-100 words (remove too short/long)
sentences_df = sentences_df[
    sentences_df["text"].str.split().str.len().between(5, 100)
]
sentences_df.to_csv("data/raw/sentences.csv", index=False)
```

### Phase 4: Manual Annotation (Week 2-3)

#### Option A: Using Label Studio (Recommended - Free & Open Source)

```bash
# Install Label Studio
pip install label-studio

# Start server
label-studio start

# Create project:
# 1. Go to http://localhost:8080
# 2. Create new project
# 3. Choose "Text Classification"
# 4. Upload sentences.csv
# 5. Define labels:
#    - substantive_claim
#    - vague_marketing
#    - financial_data
```

#### Option B: Using Google Sheets (Simpler)

```
1. Create Google Sheet
2. Import sentences from CSV
3. Add columns for 3 annotators
4. Share with annotation team
5. Each person labels independently
6. Export to CSV
```

#### Option C: Using Prodigy (Commercial - Faster)

```bash
# Install Prodigy
pip install prodigy

# Create annotation session
prodigy textcat.manual greenwashing-project \
  sentences.csv \
  --label substantive_claim,vague_marketing,financial_data
```

### Phase 5: Annotation Validation (Week 3)

```python
import pandas as pd
from sklearn.metrics import cohen_kappa_score

# Load annotations from 3 annotators
ann1 = pd.read_csv("annotations_annotator1.csv")
ann2 = pd.read_csv("annotations_annotator2.csv")
ann3 = pd.read_csv("annotations_annotator3.csv")

# Compute pairwise Cohen's kappas
kappa_12 = cohen_kappa_score(ann1["label"], ann2["label"])
kappa_13 = cohen_kappa_score(ann1["label"], ann3["label"])
kappa_23 = cohen_kappa_score(ann2["label"], ann3["label"])

print(f"Kappa (1,2): {kappa_12:.3f}")
print(f"Kappa (1,3): {kappa_13:.3f}")
print(f"Kappa (2,3): {kappa_23:.3f}")
print(f"Average: {(kappa_12 + kappa_13 + kappa_23) / 3:.3f}")

# Target: Average kappa >= 0.80 (substantial agreement)
```

### Phase 6: Create Final Dataset

```python
# Consensus labeling: Use majority vote
import pandas as pd
from scipy.stats import mode

ann1 = pd.read_csv("annotations_annotator1.csv")
ann2 = pd.read_csv("annotations_annotator2.csv")
ann3 = pd.read_csv("annotations_annotator3.csv")

# Stack labels
labels = pd.concat([
    ann1[["sentence_id", "label"]].set_index("sentence_id"),
    ann2[["sentence_id", "label"]].set_index("sentence_id"),
    ann3[["sentence_id", "label"]].set_index("sentence_id")
], axis=1)

# Majority vote
consensus = []
for idx, row in labels.iterrows():
    votes = row.values
    winner = mode(votes)[0]
    consensus.append({"sentence_id": idx, "label": winner})

final_df = pd.DataFrame(consensus)

# Merge with original sentences
sentences_df = pd.read_csv("data/raw/sentences.csv")
final_data = sentences_df.merge(final_df, on="sentence_id")

# Save final annotated dataset
final_data.to_csv("data/raw/annotated_sentences.csv", index=False)

print(f"✓ Final dataset: {len(final_data)} sentences")
print(final_data["label"].value_counts())
```

## Data Format Specifications

### annotated_sentences.csv

```csv
sentence_id,text,label,source,sentence_index
1,"Reduced CO₂ emissions by 23 metric tons",substantive_claim,Company_A_2022.pdf,45
2,"We are committed to sustainability",vague_marketing,Company_B_2023.pdf,102
3,"Total revenue increased to $2.5 billion",financial_data,Company_C_2021.pdf,78
...
```

**Columns:**
- `sentence_id`: Unique integer
- `text`: Original sentence text (150+ chars recommended)
- `label`: One of {substantive_claim, vague_marketing, financial_data}
- `source`: PDF filename or source identifier
- `sentence_index`: Position within source document

**Validation Rules:**
- No null/empty values
- Sentence length: 5-100 words
- Labels: Exactly one of the three
- Character encoding: UTF-8
- Total minimum: 300 sentences

## Quality Metrics

### Dataset Balance

```
Target distribution:
- Substantive Claim: 33% ± 5%
- Vague Marketing:   33% ± 5%
- Financial Data:    33% ± 5%

Rationale: Balanced training improves classifier generalization
```

### Text Quality

```
Minimum requirements:
- Average sentence length: 15-25 words
- Unique sentences: >= 90% (no exact duplicates)
- Language: English (>= 95%)
- Encoding: Valid UTF-8
```

### Inter-Rater Agreement

```
Cohen's Kappa: >= 0.80 (Substantial Agreement)

Interpretation:
- 0.81-1.00: Almost perfect
- 0.61-0.80: Substantial
- 0.41-0.60: Moderate
- 0.21-0.40: Fair
- 0.00-0.20: Slight
```

## Storage & Access

### Local Storage

```
Total dataset size (estimated):
- Raw PDFs: 500 MB
- Extracted text: 50 MB
- Final annotated CSV: 5 MB
- Total: ~555 MB
```

### Cloud Options

```
AWS S3:
- Bucket: nlp-greenwashing-data
- Access: IAM roles
- Cost: ~$1/month for 1GB

Google Drive/OneDrive:
- Free tier: 15-100 GB
- Access: Folder sharing
- Cost: Free
```

## Access Control & Licensing

### Data Licensing

- **SEC EDGAR:** Public domain
- **GRI Reports:** Creative Commons (varies by company)
- **CSRHub:** Terms of Service (non-commercial use)
- **Case Studies:** Check individual licenses

### Usage Restrictions

- **Prohibited:** Commercial sale of scraped data
- **Allowed:** Academic research, non-profit use
- **Required:** Citation of original sources
- **Recommended:** Contact company for permission if using proprietary data

## Troubleshooting

### PDF Extraction Issues

```python
# If pdfplumber fails, try pypdf
import pypdf

reader = pypdf.PdfReader("file.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()
```

### Encoding Errors

```python
# Handle encoding issues
with open(file, 'r', encoding='utf-8-sig') as f:
    text = f.read()
```

### Missing Company Data

```
# If a company's reports are unavailable:
# 1. Try alternative years
# 2. Use industry peers instead
# 3. Search company website directly
# 4. Check academic databases (JSTOR, ProQuest)
```

## Timeline & Effort

| Phase | Duration | Tasks | Person Hours |
|-------|----------|-------|--------------|
| Sourcing | 1 week | Download 50+ reports | 20 hours |
| Extraction | 2 days | Extract & segment text | 16 hours |
| Annotation | 2-3 weeks | Manual labeling (300+ sentences) | 80-120 hours |
| Validation | 3 days | Inter-rater agreement, consensus | 12 hours |
| **Total** | **4-5 weeks** | - | **128-168 hours** |

## Success Criteria

✅ **Data Collection Complete When:**
- [ ] 300+ sentences collected and annotated
- [ ] All 3 label categories represented
- [ ] Cohen's kappa >= 0.80 for inter-rater agreement
- [ ] Label distribution within ±5% of target
- [ ] Data saved to `data/raw/annotated_sentences.csv`
- [ ] Quality check: 0 null values, all valid UTF-8

---

**Questions?** See [DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md) or contact the project maintainers.
