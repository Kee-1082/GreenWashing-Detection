"""
Master Pipeline: Complete Greenwashing Detection Workflow

This module orchestrates:
- C1: Data Collection & Validation
- C2: Feature Engineering
- C3: Classification Model Training
- C4: Information Retrieval System Setup
- API Server Launch

Usage:
    python -m nlp_pipeline.run_pipeline train-classifier [--annotated-csv path/to/data.csv]
    python -m nlp_pipeline.run_pipeline build-ir-index [--feature-csv path/to/features.csv]
    python -m nlp_pipeline.run_pipeline classify [--text "your text here"]
    python -m nlp_pipeline.run_pipeline search [--query "carbon emissions"]
    python -m nlp_pipeline.run_pipeline server [--host 127.0.0.1] [--port 5000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from nlp_pipeline.config import (
    RAW_DATA_FILE,
    PROCESSED_FEATURES_FILE,
    CLASSIFIER_MODEL_FILE,
    SCALER_FILE,
    TF_IDF_VECTORIZER_FILE,
    REPORTS_DIR
)
from nlp_pipeline.phase1.data_collection import (
    load_annotated_dataset,
    print_dataset_report,
    DatasetValidator
)
from nlp_pipeline.phase1.feature_engineering import (
    FeatureExtractor,
    FeatureAnalyzer,
    generate_feature_report
)
from nlp_pipeline.phase1.classifier import (
    ClassifierTrainer,
    GreenwashingClassifier,
    generate_training_report
)
from nlp_pipeline.phase2.ir_system import (
    GreenwashingIRSystem,
    generate_ir_report
)
from nlp_pipeline.phase1.data_sources import (
    DataCollectionManager,
    get_data_collection_report
)


def show_banner():
    """Display project banner."""
    banner = """
╔════════════════════════════════════════════════════════════════════════════════╗
║         🌍 GREENWASHING DETECTION: NLP PIPELINE ORCHESTRATION                 ║
║         Advanced Classification & Information Retrieval System                 ║
╚════════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def command_data_collection(args):
    """Show data collection requirements and sources."""
    print(get_data_collection_report())


def command_validate_dataset(args):
    """Validate annotated dataset."""
    csv_path = Path(args.annotated_csv) if args.annotated_csv else RAW_DATA_FILE
    
    print("\n" + "="*80)
    print("VALIDATING DATASET")
    print("="*80 + "\n")
    
    df, result = load_annotated_dataset(csv_path)
    
    if not result.valid:
        print(f"❌ INVALID: {result.message}")
        return False
    
    print(f"✅ VALID: {result.message}")
    print(f"\nLabel Distribution:")
    for label, stats in result.label_distribution.items():
        print(f"  • {label}: {stats['count']} ({stats['percentage']}%)")
    
    return True


def command_extract_features(args):
    """Extract features from annotated dataset."""
    csv_path = Path(args.annotated_csv) if args.annotated_csv else RAW_DATA_FILE
    output_path = Path(args.output) if args.output else PROCESSED_FEATURES_FILE
    
    print("\n" + "="*80)
    print("FEATURE ENGINEERING (C2)")
    print("="*80 + "\n")
    
    # Load dataset
    df, result = load_annotated_dataset(csv_path)
    
    if not result.valid:
        print(f"❌ Dataset invalid: {result.message}")
        return False
    
    # Extract features
    print("🔄 Extracting features from sentences...")
    extractor = FeatureExtractor()
    
    if extractor.nlp is None:
        print("❌ spaCy model not loaded. Install with:")
        print("   python -m spacy download en_core_web_sm")
        return False
    
    features_df = extractor.extract_batch(df)
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)
    
    print(f"✅ Features extracted: {len(features_df)} sentences")
    print(f"✅ Saved to: {output_path}")
    print(generate_feature_report(features_df))
    
    return True


def command_train_classifier(args):
    """Train Naive Bayes classifier."""
    feature_csv = Path(args.feature_csv) if args.feature_csv else PROCESSED_FEATURES_FILE
    
    print("\n" + "="*80)
    print("MODEL TRAINING (C3)")
    print("="*80 + "\n")
    
    # Load features
    if not feature_csv.exists():
        print(f"❌ Feature file not found: {feature_csv}")
        print("   Run 'extract-features' first")
        return False
    
    print(f"📂 Loading features from: {feature_csv}")
    features_df = pd.read_csv(feature_csv)
    
    # Prepare data
    print("🔄 Preparing data splits (70% train, 15% val, 15% test)...")
    trainer = ClassifierTrainer()
    data_splits, info = trainer.prepare_data(features_df)
    
    # Train
    print("🤖 Training Naive Bayes classifier...")
    train_metrics = trainer.train(data_splits["train"]["X"], data_splits["train"]["y"])
    
    # Evaluate
    print("📊 Evaluating on test set...")
    test_metrics = trainer.evaluate(data_splits["test"]["X"], data_splits["test"]["y"])
    
    # Save model
    CLASSIFIER_MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(CLASSIFIER_MODEL_FILE, SCALER_FILE)
    
    print(generate_training_report(test_metrics, info))
    
    # Save metrics
    metrics_file = REPORTS_DIR / "classification_metrics.json"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    
    import json
    with open(metrics_file, 'w') as f:
        json.dump({
            "train": train_metrics,
            "test": test_metrics,
            "data_splits": info
        }, f, indent=2)
    
    print(f"✅ Metrics saved to: {metrics_file}")
    return True


def command_build_ir_index(args):
    """Build IR system index from features."""
    feature_csv = Path(args.feature_csv) if args.feature_csv else PROCESSED_FEATURES_FILE
    
    print("\n" + "="*80)
    print("INFORMATION RETRIEVAL SYSTEM (C4)")
    print("="*80 + "\n")
    
    if not feature_csv.exists():
        print(f"❌ Feature file not found: {feature_csv}")
        return False
    
    print(f"📂 Loading features from: {feature_csv}")
    features_df = pd.read_csv(feature_csv)
    
    # Create dummy metadata for demo
    metadata_df = pd.DataFrame({
        "company": ["Example Company"] * len(features_df),
        "year": [2023] * len(features_df),
        "sector": ["Energy"] * len(features_df),
        "source_file": ["demo.pdf"] * len(features_df)
    })
    
    # Build index
    print("🔄 Building TF-IDF index...")
    ir_system = GreenwashingIRSystem()
    stats = ir_system.build_index(features_df, metadata_df)
    
    print(f"✅ Index built:")
    print(f"   Documents: {stats['total_documents']}")
    print(f"   Vocabulary: {stats['vocabulary_size']} terms")
    print(f"   Matrix: {stats['matrix_shape']}")
    
    # Save
    TF_IDF_VECTORIZER_FILE.parent.mkdir(parents=True, exist_ok=True)
    ir_system.save(TF_IDF_VECTORIZER_FILE)
    
    return True


def command_classify(args):
    """Classify a single sentence."""
    text = args.text
    
    if not text:
        print("❌ Please provide text to classify with --text")
        return False
    
    print("\n" + "="*80)
    print("SENTENCE CLASSIFICATION")
    print("="*80 + "\n")
    
    # Check model
    if not CLASSIFIER_MODEL_FILE.exists():
        print("❌ Classifier model not found")
        print("   Train model first with: run_pipeline train-classifier")
        return False
    
    # Load
    extractor = FeatureExtractor()
    if extractor.nlp is None:
        print("❌ spaCy model required")
        print("   Install with: python -m spacy download en_core_web_sm")
        return False
    
    # Classify
    classifier = GreenwashingClassifier(CLASSIFIER_MODEL_FILE, SCALER_FILE)
    
    print(f"📝 Text: {text[:100]}...")
    features = extractor.extract_features(text, 0, "unknown", "cli")
    result = classifier.classify(text, vars(features))
    
    print(f"\n✅ Prediction: {result['predicted_label']}")
    print(f"   Confidence: {result['confidence']:.1%}")
    print(f"\n   Probabilities:")
    for label, prob in result['probabilities'].items():
        print(f"     • {label}: {prob:.1%}")
    
    return True


def command_search(args):
    """Search IR system."""
    query = args.query
    
    if not query:
        print("❌ Please provide search query with --query")
        return False
    
    print("\n" + "="*80)
    print("GREENWASHING SEARCH")
    print("="*80 + "\n")
    
    print(f"🔍 Query: {query}")
    print("   (Note: No data indexed yet. Build index with: run_pipeline build-ir-index)")
    
    return True


def command_server(args):
    """Launch Flask API server."""
    host = args.host or "127.0.0.1"
    port = args.port or 5000
    
    try:
        from nlp_pipeline.api import run_api
        run_api(host=host, port=port, debug=args.debug)
    except ImportError:
        print("❌ Flask not installed")
        print("   Install with: pip install flask flask-cors")
        return False


def command_full_demo(args):
    """Run complete pipeline demonstration."""
    print("\n" + "🎬 RUNNING FULL PIPELINE DEMONSTRATION")
    print("="*80 + "\n")
    
    print("Step 1: Data Collection Requirements")
    command_data_collection(None)
    input("Press Enter to continue...")
    
    print("\nStep 2: Feature Engineering")
    print("(Skipped - requires real annotated data)")
    input("Press Enter to continue...")
    
    print("\nStep 3: Model Training")
    print("(Skipped - requires feature vectors)")
    input("Press Enter to continue...")
    
    print("\nStep 4: API Server")
    print("🚀 Launching API server...")
    print("   Open browser to: http://127.0.0.1:5000/")
    command_server(args)


def main():
    """Main CLI entry point."""
    show_banner()
    
    parser = argparse.ArgumentParser(
        description="Greenwashing Detection NLP Pipeline"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Data collection
    subparsers.add_parser(
        "data-collection",
        help="Show data collection requirements and sources"
    )
    
    # Validate
    validate_parser = subparsers.add_parser(
        "validate-dataset",
        help="Validate annotated dataset"
    )
    validate_parser.add_argument(
        "--annotated-csv",
        help=f"Path to annotated CSV (default: {RAW_DATA_FILE})"
    )
    
    # Feature extraction
    extract_parser = subparsers.add_parser(
        "extract-features",
        help="Extract linguistic features from dataset"
    )
    extract_parser.add_argument(
        "--annotated-csv",
        help=f"Path to annotated CSV (default: {RAW_DATA_FILE})"
    )
    extract_parser.add_argument(
        "--output",
        help=f"Output path (default: {PROCESSED_FEATURES_FILE})"
    )
    
    # Train classifier
    train_parser = subparsers.add_parser(
        "train-classifier",
        help="Train Naive Bayes classifier"
    )
    train_parser.add_argument(
        "--feature-csv",
        help=f"Path to feature vectors CSV (default: {PROCESSED_FEATURES_FILE})"
    )
    
    # Build IR index
    ir_parser = subparsers.add_parser(
        "build-ir-index",
        help="Build TF-IDF index for IR system"
    )
    ir_parser.add_argument(
        "--feature-csv",
        help=f"Path to feature vectors CSV (default: {PROCESSED_FEATURES_FILE})"
    )
    
    # Classify
    classify_parser = subparsers.add_parser(
        "classify",
        help="Classify a single sentence"
    )
    classify_parser.add_argument(
        "--text",
        help="Text to classify"
    )
    
    # Search
    search_parser = subparsers.add_parser(
        "search",
        help="Search IR system"
    )
    search_parser.add_argument(
        "--query",
        help="Search query"
    )
    
    # Server
    server_parser = subparsers.add_parser(
        "server",
        help="Launch Flask API server with Web UI"
    )
    server_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Server host (default: 127.0.0.1)"
    )
    server_parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Server port (default: 5000)"
    )
    server_parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable Flask debug mode"
    )
    
    # Demo
    subparsers.add_parser(
        "demo",
        help="Run complete pipeline demonstration"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Route commands
    if args.command == "data-collection":
        command_data_collection(args)
    elif args.command == "validate-dataset":
        command_validate_dataset(args)
    elif args.command == "extract-features":
        command_extract_features(args)
    elif args.command == "train-classifier":
        command_train_classifier(args)
    elif args.command == "build-ir-index":
        command_build_ir_index(args)
    elif args.command == "classify":
        command_classify(args)
    elif args.command == "search":
        command_search(args)
    elif args.command == "server":
        command_server(args)
    elif args.command == "demo":
        command_full_demo(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
