"""
Flask API for Greenwashing Detection
Provides REST endpoints for classification, search, and analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd

from nlp_pipeline.config import API_HOST, API_PORT, API_DEBUG, PROCESSED_FEATURES_FILE
from nlp_pipeline.phase1.feature_engineering import FeatureExtractor
from nlp_pipeline.phase1.classifier import GreenwashingClassifier
from nlp_pipeline.phase2.ir_system import GreenwashingIRSystem


# Get static folder path
STATIC_FOLDER = Path(__file__).parent / "static"

# Initialize Flask app
app = Flask(__name__, static_folder=str(STATIC_FOLDER), static_url_path="")
CORS(app)

# Initialize components
feature_extractor = FeatureExtractor()
classifier = GreenwashingClassifier()
ir_system = GreenwashingIRSystem()

# Try to load IR index from saved features
if PROCESSED_FEATURES_FILE.exists():
    try:
        features_df = pd.read_csv(PROCESSED_FEATURES_FILE)
        # Create dummy metadata
        metadata_df = pd.DataFrame({
            "company": ["Unknown Company"] * len(features_df),
            "year": [2023] * len(features_df),
            "sector": ["Unknown"] * len(features_df),
            "source_file": features_df.get("source", ["unknown"] * len(features_df))
        })
        # Build the index
        ir_system.build_index(features_df, metadata_df)
        print(f"✅ IR index loaded with {len(ir_system.document_index)} documents")
    except Exception as e:
        print(f"⚠️  Could not load IR index: {e}")


@app.route('/')
def index():
    """Serve the main HTML dashboard."""
    return send_from_directory(STATIC_FOLDER, 'index.html')


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "service": "Greenwashing Detection API",
        "version": "1.0.0"
    })


@app.route('/api/classify', methods=['POST'])
def classify_sentence():
    """
    Classify a single sentence.
    
    Request body:
    {
        "text": "Reduced CO2 emissions by 15% in 2022"
    }
    """
    try:
        data = request.get_json()
        text = data.get("text")
        
        if not text:
            return jsonify({"error": "Missing 'text' field"}), 400
        
        if not classifier.trainer.is_trained:
            return jsonify({
                "error": "Classifier not trained. Please train the model first."
            }), 503
        
        # Extract features
        if feature_extractor.nlp is None:
            return jsonify({
                "error": "spaCy model not loaded. Install with: python -m spacy download en_core_web_sm"
            }), 503
        
        features = feature_extractor.extract_features(text, 0, "unknown", "api")
        
        if features is None:
            return jsonify({"error": "Feature extraction failed"}), 500
        
        # Classify
        result = classifier.classify(text, vars(features))
        
        return jsonify({
            "success": True,
            "classification": result
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/search', methods=['GET'])
def search():
    """
    Search for greenwashing indicators.
    
    Query parameters:
    - query: Search keywords
    - limit: Max results (default: 10)
    - min_similarity: Min similarity threshold (default: 0.1)
    """
    try:
        query = request.args.get("query")
        limit = int(request.args.get("limit", 10))
        min_similarity = float(request.args.get("min_similarity", 0.1))
        
        if not query:
            return jsonify({"error": "Missing 'query' parameter"}), 400
        
        if not ir_system.document_index:
            return jsonify({
                "error": "IR index not built. Please build index from annotated data."
            }), 503
        
        # Update similarity threshold
        ir_system.min_similarity = min_similarity
        
        # Search
        results = ir_system.search(query, limit)
        
        results_json = [
            {
                "rank": int(r.rank) if hasattr(r, 'rank') else 0,
                "sentence": str(r.sentence) if hasattr(r, 'sentence') else "",
                "company": str(r.company) if hasattr(r, 'company') else "Unknown",
                "year": int(r.year) if hasattr(r, 'year') and r.year is not None else None,
                "label": str(r.label) if hasattr(r, 'label') else "unknown",
                "confidence": float(r.confidence) if hasattr(r, 'confidence') else 0.0,
                "risk_score": float(r.risk_score) if hasattr(r, 'risk_score') else 0.0,
                "similarity_score": float(r.similarity_score) if hasattr(r, 'similarity_score') else 0.0,
                "source_file": str(r.source_file) if hasattr(r, 'source_file') else "unknown"
            }
            for r in results
        ]
        
        return jsonify({
            "success": True,
            "query": query,
            "total_results": len(results_json),
            "results": results_json
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/company/<company>/score', methods=['GET'])
def company_score(company):
    """
    Get greenwashing risk score for a company.
    
    Query parameters:
    - year: Optional specific year
    """
    try:
        year = request.args.get("year")
        year = int(year) if year else None
        
        if not ir_system.document_index:
            return jsonify({
                "error": "IR index not built. Please build index from annotated data."
            }), 503
        
        score = ir_system.company_greenwashing_score(company, year)
        
        if "error" in score:
            return jsonify(score), 404
        
        return jsonify({
            "success": True,
            "company_score": score
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/leaderboard', methods=['GET'])
def leaderboard():
    """
    Get cross-company leaderboard.
    
    Query parameters:
    - sector: Filter by sector (optional)
    - year: Filter by year (optional)
    - metric: Ranking metric (greenwashing_risk or substantive_claim_ratio)
    """
    try:
        sector = request.args.get("sector")
        year = request.args.get("year")
        metric = request.args.get("metric", "greenwashing_risk")
        
        year = int(year) if year else None
        
        if not ir_system.document_index:
            return jsonify({
                "error": "IR index not built. Please build index from annotated data."
            }), 503
        
        leaderboard_data = ir_system.leaderboard(sector, year, metric)
        
        return jsonify({
            "success": True,
            "leaderboard": leaderboard_data
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Get API status and component readiness."""
    return jsonify({
        "api_version": "1.0.0",
        "components": {
            "feature_extractor": {
                "ready": feature_extractor.nlp is not None,
                "model": "en_core_web_sm"
            },
            "classifier": {
                "ready": classifier.trainer.is_trained,
                "model": "GaussianNB"
            },
            "ir_system": {
                "ready": len(ir_system.document_index) > 0,
                "indexed_documents": len(ir_system.document_index)
            }
        }
    })


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        "error": "Endpoint not found",
        "available_endpoints": [
            "/",
            "/api/health",
            "/api/status",
            "/api/classify",
            "/api/search",
            "/api/company/<company>/score",
            "/api/leaderboard"
        ]
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({"error": "Internal server error"}), 500


def run_api(host: str = API_HOST, port: int = API_PORT, debug: bool = API_DEBUG):
    """Run Flask API server."""
    print(f"\n{'='*80}")
    print("🚀 GREENWASHING DETECTION API")
    print(f"{'='*80}")
    print(f"Server: http://{host}:{port}")
    print(f"Web Dashboard: http://{host}:{port}/")
    print(f"\nAvailable API Endpoints:")
    print(f"  POST   /api/classify          - Classify single sentence")
    print(f"  GET    /api/search?query=...  - Search for greenwashing indicators")
    print(f"  GET    /api/company/<name>/score - Company risk score")
    print(f"  GET    /api/leaderboard       - Cross-company ranking")
    print(f"  GET    /api/status            - API and component status")
    print(f"  GET    /api/health            - Health check")
    print(f"{'='*80}\n")
    
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    run_api()
