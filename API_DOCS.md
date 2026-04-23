# API Documentation

## Overview

The Greenwashing Detection API provides RESTful endpoints for:
- Sentence classification
- Greenwashing indicator search
- Company risk scoring
- Cross-company leaderboards
- System status monitoring

**Base URL:** `http://127.0.0.1:5000/api`

## Authentication

Currently, the API is **open without authentication** for development/testing.

For production deployment, implement:
- API key validation
- OAuth 2.0
- JWT tokens

## Endpoints

### 1. Health Check

```http
GET /api/health
```

**Purpose:** Verify API is running

**Response:**
```json
{
  "status": "ok",
  "service": "Greenwashing Detection API",
  "version": "1.0.0"
}
```

**Status Code:** 200 OK

---

### 2. System Status

```http
GET /api/status
```

**Purpose:** Check component readiness

**Response:**
```json
{
  "api_version": "1.0.0",
  "components": {
    "feature_extractor": {
      "ready": true,
      "model": "en_core_web_sm"
    },
    "classifier": {
      "ready": true,
      "model": "GaussianNB"
    },
    "ir_system": {
      "ready": true,
      "indexed_documents": 4250
    }
  }
}
```

**Status Code:** 200 OK

---

### 3. Classify Sentence

```http
POST /api/classify
Content-Type: application/json

{
  "text": "Reduced CO2 emissions by 15% in 2022"
}
```

**Purpose:** Classify a sustainability claim

**Request Body:**
- `text` (string, required): Sentence to classify (5-500 characters)

**Response (Success):**
```json
{
  "success": true,
  "classification": {
    "text": "Reduced CO2 emissions by 15% in 2022",
    "predicted_label": "substantive_claim",
    "confidence": 0.87,
    "probabilities": {
      "substantive_claim": 0.87,
      "vague_marketing": 0.10,
      "financial_data": 0.03
    }
  }
}
```

**Response Fields:**
- `predicted_label` (string): One of {substantive_claim, vague_marketing, financial_data}
- `confidence` (float): 0-1, model confidence in prediction
- `probabilities` (object): Probability for each label

**Status Codes:**
- 200 OK: Classification successful
- 400 Bad Request: Missing or invalid text
- 503 Service Unavailable: Model not trained

**Example - cURL:**
```bash
curl -X POST http://127.0.0.1:5000/api/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "We are committed to reducing our environmental footprint"
  }'
```

**Example - Python:**
```python
import requests

url = "http://127.0.0.1:5000/api/classify"
data = {"text": "Achieved 100% renewable energy at 5 facilities"}

response = requests.post(url, json=data)
result = response.json()

print(f"Label: {result['classification']['predicted_label']}")
print(f"Confidence: {result['classification']['confidence']:.1%}")
```

---

### 4. Search Greenwashing Indicators

```http
GET /api/search?query=carbon%20emissions&limit=10&min_similarity=0.1
```

**Purpose:** Search for sentences related to greenwashing indicators

**Query Parameters:**
- `query` (string, required): Search keywords
- `limit` (integer, optional): Max results (1-50, default: 10)
- `min_similarity` (float, optional): Min similarity threshold (0-1, default: 0.1)

**Response:**
```json
{
  "success": true,
  "query": "carbon emissions",
  "total_results": 3,
  "results": [
    {
      "rank": 1,
      "sentence": "Reduced carbon emissions by 23 metric tons CO2e in 2022",
      "company": "TechCorp Inc",
      "year": 2022,
      "label": "substantive_claim",
      "confidence": 0.92,
      "risk_score": 0.18,
      "similarity_score": 0.89,
      "source_file": "techcorp_2022_esg.pdf"
    },
    {
      "rank": 2,
      "sentence": "We are committed to reducing carbon emissions",
      "company": "GreenEnergy Ltd",
      "year": 2023,
      "label": "vague_marketing",
      "confidence": 0.78,
      "risk_score": 0.62,
      "similarity_score": 0.76,
      "source_file": "greenenergy_2023_csr.pdf"
    }
  ]
}
```

**Response Fields:**
- `rank` (integer): Result ranking (1 = highest relevance)
- `sentence` (string): Original text
- `company` (string): Company name
- `year` (integer): Report year
- `label` (string): Predicted classification
- `confidence` (float): Model confidence in label prediction
- `risk_score` (float): 0-1, greenwashing risk (higher = more risky)
- `similarity_score` (float): Text similarity to query (0-1)
- `source_file` (string): Original document

**Risk Score Interpretation:**
- 0.0-0.3: Low risk (substantive claim)
- 0.3-0.6: Medium risk (mixed indicators)
- 0.6-1.0: High risk (vague marketing)

**Status Codes:**
- 200 OK: Search successful
- 400 Bad Request: Missing query parameter
- 503 Service Unavailable: IR index not built

**Example - cURL:**
```bash
curl "http://127.0.0.1:5000/api/search?query=net%20zero&limit=5&min_similarity=0.2"
```

**Example - Python:**
```python
import requests

url = "http://127.0.0.1:5000/api/search"
params = {
    "query": "renewable energy",
    "limit": 10,
    "min_similarity": 0.15
}

response = requests.get(url, params=params)
results = response.json()

for result in results["results"]:
    print(f"[{result['rank']}] {result['company']} ({result['year']})")
    print(f"    Label: {result['label']} (Risk: {result['risk_score']:.2f})")
    print(f"    \"{result['sentence'][:80]}...\"")
    print()
```

---

### 5. Company Greenwashing Score

```http
GET /api/company/Apple/score?year=2023
```

**Purpose:** Get aggregated greenwashing risk score for a company

**Path Parameters:**
- `company` (string, required): Company name

**Query Parameters:**
- `year` (integer, optional): Specific year

**Response:**
```json
{
  "success": true,
  "company_score": {
    "company": "Apple",
    "year": 2023,
    "total_sentences": 245,
    "label_distribution": {
      "substantive_claim": 142,
      "vague_marketing": 78,
      "financial_data": 25
    },
    "substantive_claim_ratio": 0.580,
    "vague_marketing_ratio": 0.318,
    "financial_data_ratio": 0.102,
    "greenwashing_risk": 0.35
  }
}
```

**Response Fields:**
- `total_sentences` (integer): Total analyzed sentences
- `label_distribution` (object): Count by category
- `substantive_claim_ratio` (float): % substantive claims
- `vague_marketing_ratio` (float): % vague marketing
- `financial_data_ratio` (float): % financial data
- `greenwashing_risk` (float): 0-1, overall company risk

**Greenwashing Risk Score:**
- 0.0-0.3: Low risk (60%+ substantive claims)
- 0.3-0.6: Medium risk (30-60% substantive claims)
- 0.6-1.0: High risk (<30% substantive claims)

**Status Codes:**
- 200 OK: Score retrieved
- 404 Not Found: Company not in index
- 503 Service Unavailable: IR index not built

**Example - cURL:**
```bash
curl "http://127.0.0.1:5000/api/company/Tesla/score?year=2022"
```

**Example - Python:**
```python
import requests

response = requests.get(
    "http://127.0.0.1:5000/api/company/Microsoft/score",
    params={"year": 2023}
)

score = response.json()["company_score"]
print(f"{score['company']} ({score['year']})")
print(f"Risk Score: {score['greenwashing_risk']:.2f}")
print(f"Substantive Claims: {score['substantive_claim_ratio']:.1%}")
```

---

### 6. Cross-Company Leaderboard

```http
GET /api/leaderboard?sector=Energy&year=2023&metric=greenwashing_risk
```

**Purpose:** Rank companies by greenwashing risk or substantive claim ratio

**Query Parameters:**
- `sector` (string, optional): Filter by industry sector
- `year` (integer, optional): Filter by year
- `metric` (string, optional): Ranking metric
  - `greenwashing_risk` (default): Higher = more risky
  - `substantive_claim_ratio`: Higher = more substantive

**Response:**
```json
{
  "success": true,
  "leaderboard": {
    "metric": "greenwashing_risk",
    "sector": "Energy",
    "year": 2023,
    "companies": [
      {
        "rank": 1,
        "company": "NextGen Energy",
        "greenwashing_risk": 0.22,
        "substantive_claim_ratio": 0.72,
        "total_sentences": 312,
        "year": 2023
      },
      {
        "rank": 2,
        "company": "EcoWatt Corp",
        "greenwashing_risk": 0.38,
        "substantive_claim_ratio": 0.58,
        "total_sentences": 285,
        "year": 2023
      },
      {
        "rank": 3,
        "company": "GreenPower Inc",
        "greenwashing_risk": 0.65,
        "substantive_claim_ratio": 0.35,
        "total_sentences": 198,
        "year": 2023
      }
    ]
  }
}
```

**Status Codes:**
- 200 OK: Leaderboard retrieved
- 503 Service Unavailable: IR index not built

**Example - cURL:**
```bash
curl "http://127.0.0.1:5000/api/leaderboard?metric=substantive_claim_ratio&sector=Technology"
```

**Example - Python:**
```python
import requests

response = requests.get(
    "http://127.0.0.1:5000/api/leaderboard",
    params={
        "sector": "Utilities",
        "year": 2023,
        "metric": "greenwashing_risk"
    }
)

leaderboard = response.json()["leaderboard"]
print(f"Top 5 by {leaderboard['metric']}:\n")

for company in leaderboard["companies"][:5]:
    print(f"{company['rank']}. {company['company']}")
    print(f"   Risk: {company['greenwashing_risk']:.2f}")
    print(f"   Substantive: {company['substantive_claim_ratio']:.1%}\n")
```

---

## Error Handling

### Common Error Responses

**400 Bad Request:**
```json
{
  "error": "Missing 'text' field",
  "required_fields": ["text"]
}
```

**404 Not Found:**
```json
{
  "error": "Company not found in index",
  "suggestion": "Check company name spelling"
}
```

**503 Service Unavailable:**
```json
{
  "error": "Classifier not trained. Please train the model first.",
  "status": "Components not ready"
}
```

**500 Internal Server Error:**
```json
{
  "error": "Internal server error",
  "details": "..."
}
```

### Error Handling Best Practices

```python
import requests
from requests.exceptions import RequestException

try:
    response = requests.post(
        "http://127.0.0.1:5000/api/classify",
        json={"text": "..."},
        timeout=5
    )
    response.raise_for_status()
    
    result = response.json()
    if result.get("success"):
        print(result["classification"])
    else:
        print(f"API Error: {result.get('error')}")
        
except requests.exceptions.Timeout:
    print("Request timeout - API took too long")
except requests.exceptions.ConnectionError:
    print("Connection error - API not reachable")
except Exception as e:
    print(f"Unexpected error: {e}")
```

---

## Rate Limiting

Currently, **no rate limiting** is enforced.

For production, implement:
- 100 requests/minute per IP
- 10 requests/second per API key
- Burst allowance: 20 requests/10 seconds

---

## Batch Operations

### Batch Classification

```python
import requests
import pandas as pd

url = "http://127.0.0.1:5000/api/classify"

# Load sentences
sentences = [
    "Reduced emissions by 20%",
    "Eco-friendly commitment",
    "Revenue: $5B"
]

# Classify each
results = []
for text in sentences:
    response = requests.post(url, json={"text": text})
    results.append(response.json()["classification"])

df = pd.DataFrame(results)
df.to_csv("classifications.csv", index=False)
```

---

## Pagination

Search results can be large. For pagination:

```python
# Get first 20 results
response1 = requests.get(
    "http://127.0.0.1:5000/api/search",
    params={"query": "carbon", "limit": 20}
)

# Process results1
# Then request next batch
```

---

## Response Time

**Typical Response Times:**
- Health check: < 10ms
- Classification: 50-100ms
- Search (10 results): 100-200ms
- Company score: 50-100ms
- Leaderboard: 200-500ms (depends on company count)

---

## Best Practices

### 1. Always Check Success

```python
response = requests.get(url)
data = response.json()

if data.get("success"):
    process(data["result"])
else:
    handle_error(data["error"])
```

### 2. Handle Timeouts

```python
try:
    response = requests.get(url, timeout=10)
except requests.Timeout:
    # Retry logic
    pass
```

### 3. Validate Confidence

```python
result = response.json()["classification"]

if result["confidence"] < 0.6:
    print("Warning: Low confidence prediction")
```

### 4. Use Batch Requests

```python
# Instead of 100 individual requests...
# Use batch processing on the client side
# Or implement server-side batch endpoint
```

---

## Testing the API

### Using Postman

1. Import Postman collection (included in repo)
2. Set environment variables
3. Run requests manually or use test script

### Using cURL

```bash
# Test all endpoints
bash test_api.sh
```

### Using Python Requests

```python
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry

# Resilient session
session = requests.Session()
retry = Retry(connect=3, backoff_factor=0.5)
adapter = HTTPAdapter(max_retries=retry)
session.mount('http://', adapter)

# Use session for all requests
response = session.get("http://127.0.0.1:5000/api/health")
```

---

## API Versioning

Current version: **1.0.0**

Future versions will maintain backward compatibility with `/api/v1/` endpoints.

---

**Last Updated:** April 22, 2026  
**Status:** Complete for Phase 1
