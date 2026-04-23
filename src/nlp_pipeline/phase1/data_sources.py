"""
C1: Data Collection & Corpus Building
Utilities for collecting and validating corporate sustainability reports.

This module provides framework for downloading reports from real sources:
- SEC EDGAR (10-K, Item 103/308)
- GRI Report Register
- CSRHub Database
- Greenwashing Case Studies
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests
import pandas as pd


@dataclass
class ReportMetadata:
    """Metadata for a corporate report."""
    doc_id: str
    company: str
    year: int
    sector: Optional[str]
    source: str  # "SEC_EDGAR", "GRI", "CSRHUB", "GREENWASHING_CASE_STUDY"
    url: str
    download_date: datetime
    file_path: Optional[Path] = None
    extraction_status: str = "pending"  # pending, extracted, failed
    error_message: Optional[str] = None


class DataSource(ABC):
    """Abstract base class for data sources."""

    @abstractmethod
    def search(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search for reports matching query.
        
        Returns list of dicts with keys: company, year, sector, url, title
        """
        pass

    @abstractmethod
    def download(self, report_metadata: ReportMetadata) -> Path:
        """Download report and return local file path."""
        pass


class SECEdgarDataSource(DataSource):
    """
    SEC EDGAR Data Source for Form 10-K sustainability sections.
    
    Requires:
    - SEC EDGAR API access (https://www.sec.gov/edgar)
    - Query example: Companies in S&P 500 with explicit ESG sections
    """

    BASE_URL = "https://data.sec.gov/submissions"
    SEARCH_URL = "https://www.sec.gov/cgi-bin/browse-edgar"

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search SEC EDGAR for sustainability reports.
        
        Args:
            query: Keywords like "sustainability", "environmental", "carbon"
            limit: Max number of results
            
        Returns:
            List of report metadata dictionaries
            
        Note:
            This is a placeholder implementation.
            Real implementation requires:
            1. SEC EDGAR API registration
            2. Proper pagination handling
            3. Rate limiting (10 req/sec max)
        """
        print(f"[SEC EDGAR] Searching for: {query}")
        print("⚠️  REQUIRES REAL DATA: SEC EDGAR API access")
        print(f"   Visit: https://www.sec.gov/edgar")
        print(f"   Search filters: CIK, company name, 10-K form, sustainability keywords")
        return []

    def download(self, report_metadata: ReportMetadata) -> Path:
        """
        Download 10-K form from SEC EDGAR.
        
        Note: Requires implementing SEC EDGAR filing download logic
        """
        print(f"[SEC EDGAR] Downloading {report_metadata.company} ({report_metadata.year})")
        print("⚠️  REQUIRES REAL DATA: Implement filing download")
        raise NotImplementedError("SEC EDGAR download requires authentication and rate-limiting")


class GRIDataSource(DataSource):
    """
    GRI Report Database.
    
    Requires:
    - GRI Report Register access (https://www.globalreporting.org/how-to-use-the-gri-standards/gri-report-register/)
    """

    BASE_URL = "https://www.globalreporting.org/how-to-use-the-gri-standards/gri-report-register/"

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search GRI database for sustainability reports.
        
        Note: This is a placeholder.
        Real implementation requires:
        1. GRI API access or web scraping
        2. Filtering by "Comprehensive" or "Core" reports
        3. Year and sector filtering
        """
        print(f"[GRI] Searching for: {query}")
        print("⚠️  REQUIRES REAL DATA: GRI Report Register access")
        print(f"   Visit: {self.BASE_URL}")
        print(f"   ~5,000 reports available, searchable by company and sector")
        return []

    def download(self, report_metadata: ReportMetadata) -> Path:
        """Download report from GRI database."""
        print(f"[GRI] Downloading {report_metadata.company} report")
        raise NotImplementedError("GRI download requires real data source integration")


class CSRHubDataSource(DataSource):
    """
    CSRHub Database.
    
    Requires:
    - CSRHub API access (https://www.csrhub.com/)
    - Free tier: 50 downloads/month
    """

    BASE_URL = "https://www.csrhub.com/api"

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search CSRHub for reports.
        
        Note: Placeholder implementation.
        Real implementation requires:
        1. CSRHub API credentials
        2. Company name or CIK lookup
        3. Sector filtering
        """
        print(f"[CSRHub] Searching for: {query}")
        print("⚠️  REQUIRES REAL DATA: CSRHub API access")
        print(f"   Visit: {self.BASE_URL}")
        print(f"   Free tier: 50 downloads/month, 5,000+ reports")
        return []

    def download(self, report_metadata: ReportMetadata) -> Path:
        """Download report from CSRHub."""
        print(f"[CSRHub] Downloading {report_metadata.company} report")
        raise NotImplementedError("CSRHub download requires real data source integration")


class GreenwashingCaseStudies(DataSource):
    """
    Curated greenwashing case studies from academic and NGO sources.
    
    Sources:
    - InfluenceMap (https://influencemap.org/)
    - SEC FTC enforcement cases
    - University of Massachusetts Greenwashing Study
    """

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """
        Search greenwashing case studies.
        
        Note: These are documented cases of greenwashing from reliable sources
        """
        print(f"[Greenwashing Cases] Searching for: {query}")
        print("⚠️  REQUIRES REAL DATA: Greenwashing case study sources")
        print("   Sources:")
        print("   - InfluenceMap: https://influencemap.org/")
        print("   - SEC FTC Cases: https://www.ftc.gov/")
        print("   - UMass Study: https://www.greenwashingindex.com/")
        return []

    def download(self, report_metadata: ReportMetadata) -> Path:
        """Download case study documentation."""
        raise NotImplementedError("Case study download requires real data source integration")


class DataCollectionManager:
    """
    Orchestrates data collection from multiple sources.
    
    Usage:
        manager = DataCollectionManager()
        manager.collect_reports(
            sources=["SEC_EDGAR", "GRI"],
            keywords=["carbon", "emissions", "renewable"],
            min_year=2020,
            target_count=300
        )
    """

    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or Path("data/raw")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.sources = {
            "SEC_EDGAR": SECEdgarDataSource(),
            "GRI": GRIDataSource(),
            "CSRHUB": CSRHubDataSource(),
            "GREENWASHING_CASES": GreenwashingCaseStudies(),
        }
        
        self.metadata_log = []

    def collect_reports(
        self,
        sources: list[str],
        keywords: list[str],
        min_year: int = 2020,
        target_count: int = 300,
    ) -> pd.DataFrame:
        """
        Collect reports from specified sources.
        
        Args:
            sources: List of source names ("SEC_EDGAR", "GRI", "CSRHUB", etc.)
            keywords: Search keywords
            min_year: Minimum report year
            target_count: Target number of sentences to collect
            
        Returns:
            DataFrame with metadata about downloaded reports
        """
        print("\n" + "="*80)
        print("DATA COLLECTION PHASE (C1)")
        print("="*80)
        
        reports_collected = []
        
        for source_name in sources:
            if source_name not in self.sources:
                print(f"❌ Unknown source: {source_name}")
                continue
                
            source = self.sources[source_name]
            print(f"\n🔍 Collecting from {source_name}...")
            
            for keyword in keywords:
                results = source.search(keyword, limit=10)
                reports_collected.extend(results)
        
        print("\n" + "="*80)
        print("⚠️  DATA COLLECTION REQUIRES REAL DATA SOURCES")
        print("="*80)
        print("\nNext Steps to Complete C1:")
        print("1. Register with data sources:")
        print("   - SEC EDGAR: https://www.sec.gov/edgar")
        print("   - GRI: https://www.globalreporting.org/gri-report-register/")
        print("   - CSRHub: https://www.csrhub.com/")
        print("2. Download 50+ company ESG/CSR reports")
        print("3. Extract text and segment into sentences")
        print("4. Annotate 300+ sentences with labels:")
        print("   - substantive_claim")
        print("   - vague_marketing")
        print("   - financial_data")
        print("5. Validate inter-rater agreement (Cohen's kappa ≥ 0.80)")
        print("6. Save to: data/raw/annotated_sentences.csv")
        print("="*80 + "\n")
        
        return pd.DataFrame(reports_collected) if reports_collected else pd.DataFrame()

    def validate_dataset(self, csv_path: Path) -> dict:
        """
        Validate collected dataset structure.
        
        Expected columns: sentence_id, text, label, source, sentence_index
        """
        if not csv_path.exists():
            return {
                "valid": False,
                "message": f"File not found: {csv_path}",
                "required_columns": [
                    "sentence_id",
                    "text",
                    "label",
                    "source",
                    "sentence_index"
                ]
            }
        
        try:
            df = pd.read_csv(csv_path)
            
            required_cols = {"sentence_id", "text", "label", "source", "sentence_index"}
            missing_cols = required_cols - set(df.columns)
            
            if missing_cols:
                return {
                    "valid": False,
                    "message": f"Missing columns: {missing_cols}"
                }
            
            # Validate labels
            valid_labels = {"substantive_claim", "vague_marketing", "financial_data"}
            invalid_labels = set(df["label"].unique()) - valid_labels
            
            if invalid_labels:
                return {
                    "valid": False,
                    "message": f"Invalid labels found: {invalid_labels}",
                    "valid_labels": list(valid_labels)
                }
            
            label_counts = df["label"].value_counts().to_dict()
            
            return {
                "valid": True,
                "total_sentences": len(df),
                "unique_sources": df["source"].nunique(),
                "label_distribution": label_counts,
                "balance_ratio": {
                    label: count / len(df) for label, count in label_counts.items()
                }
            }
            
        except Exception as e:
            return {
                "valid": False,
                "message": f"Error reading CSV: {str(e)}"
            }


def get_data_collection_report() -> str:
    """Generate a report on data collection requirements and status."""
    report = """
╔════════════════════════════════════════════════════════════════════════════════╗
║                    DATA COLLECTION STATUS & REQUIREMENTS (C1)                  ║
╚════════════════════════════════════════════════════════════════════════════════╝

📊 REQUIRED DATASETS:
├─ Corporate ESG Reports (SEC EDGAR)
│  ├─ Source: https://www.sec.gov/edgar
│  ├─ Target: 50-100 reports, 2020-2024
│  ├─ Searchable by: CIK, company name, Form 10-K
│  └─ Cost: Free
│
├─ GRI Sustainability Reports
│  ├─ Source: https://www.globalreporting.org/gri-report-register/
│  ├─ Target: 30-50 reports
│  ├─ Searchable by: Company, sector, GRI level (Core/Comprehensive)
│  └─ Cost: Free
│
├─ CSRHub Reports Database
│  ├─ Source: https://www.csrhub.com/
│  ├─ Target: 20-30 reports
│  ├─ Free tier: 50 downloads/month
│  └─ Cost: Free (limited) / Paid (unlimited)
│
└─ Greenwashing Case Studies
   ├─ Sources:
   │  ├─ InfluenceMap: https://influencemap.org/
   │  ├─ SEC FTC Cases: https://www.ftc.gov/
   │  └─ UMass Study: https://www.greenwashingindex.com/
   ├─ Target: 10-15 documented cases for ground truth
   └─ Cost: Free

📝 DATA COLLECTION STEPS:
1. Register with data sources
2. Download 50+ corporate reports (PDF format)
3. Extract text using PDF parsing (pypdf, pdfplumber)
4. Segment into sentences (spaCy, NLTK)
5. Manual annotation (300+ sentences minimum)
6. Validation: Inter-rater agreement ≥ 0.80 (Cohen's kappa)
7. Output CSV with structure:
   sentence_id, text, label, source, sentence_index

✅ ANNOTATION SCHEMA:
├─ Substantive Claim
│  └─ Quantifiable, specific environmental action with metrics/timeline
│     Examples:
│     • "Reduced CO₂ by 15% in 2022"
│     • "Transitioned 40% of fleet to electric vehicles"
│
├─ Vague Marketing
│  └─ Ambiguous, non-quantifiable language; future commitments without specifics
│     Examples:
│     • "Committed to reducing our environmental footprint"
│     • "Supporting sustainability initiatives"
│
└─ Financial Data
   └─ Metrics, percentages, dates without environmental context
      Examples:
      • "2023 revenue: $5.2 billion"
      • "Employed 15,000 people"

⏱️  TIMELINE:
├─ Week 1: Register with sources, download 50 reports
├─ Week 2: Extract text, segment into sentences, begin annotation
└─ Week 3: Complete annotation, validate inter-rater agreement

📦 OUTPUT STRUCTURE:
data/
├─ raw/
│  ├─ reports/  (Downloaded PDF files)
│  │  ├─ company_a_2022.pdf
│  │  ├─ company_b_2023.pdf
│  │  └─ ...
│  └─ annotated_sentences.csv (Final labeled dataset)
└─ processed/

⚙️  NO HALLUCINATED DATA:
This implementation expects REAL data from actual corporate reports.
Framework is set up to receive and process genuine datasets once collected.

Note: All data must be from publicly available, authorized sources.
"""
    return report


if __name__ == "__main__":
    print(get_data_collection_report())
