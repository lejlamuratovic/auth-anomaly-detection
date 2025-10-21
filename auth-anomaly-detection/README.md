# Authentication Anomaly Detection

## Project Structure

```
auth-anomaly-detection/
├── configs/
│   └── experiment.yaml              # Experiment configuration and parameters
├── data/
│   ├── interim/                      # Processed data slices
│   │   ├── train_clean.parquet       # Training data (clean)
│   │   ├── train_features.parquet    # Training data with features
│   │   ├── calibration_clean.parquet # Calibration data (clean)
│   │   ├── calibration_features.parquet # Calibration data with features
│   │   ├── test_baseline_clean.parquet # Test baseline (clean)
│   │   ├── test_baseline_features.parquet # Test baseline with features
│   │   └── data_manifest.json        # Data processing metadata
│   ├── models/
│   │   ├── improved_isolation_forest.pkl # Trained ML model
│   │   └── calibration_results.json  # Calibrated detector thresholds
│   ├── raw/
│   │   └── auth.txt.gz              # Raw LANL authentication dataset
│   └── test_scenarios/               # Generated attack scenarios
│       ├── test_password_spray_*.parquet
│       ├── test_credential_stuffing_*.parquet
│       ├── test_low_and_slow_*.parquet
│       └── all_scenarios_metadata.json
├── results/
│   └── evaluation_results.json      # Final evaluation results
├── scripts/                         # Pipeline execution scripts
│   ├── 01_prepare_data_slices.py    # Prepare training/calibration/test data slices
│   ├── 02_extract_features.py       # Extract behavioral and temporal features
│   ├── 03_calibrate_detectors.py    # Calibrate detector thresholds for target FP rate
│   ├── 04_train_ml_detector.py      # Train the improved Isolation Forest model
│   ├── 05_generate_test_scenarios.py # Generate synthetic attack scenarios
│   └── 06_evaluate_detectors.py      # Evaluate all detectors on test scenarios
├── src/authdet/                     # Core source code
│   ├── config.py                    # Configuration management and validation
│   ├── detectors/                   # Anomaly detection algorithms
│   │   ├── base.py                  # Base detector interface
│   │   ├── ml/
│   │   │   └── improved_isolation_forest.py # Enhanced ML detector with burst scoring
│   │   └── rules/
│   │       ├── per_source_rate.py   # Rate-based detector (per IP)
│   │       └── per_user_rate.py     # Rate-based detector (per user)
│   ├── io/
│   │   └── loaders.py               # Data loading utilities for LANL dataset
│   ├── preprocessing/
│   │   └── clean.py                 # Data cleaning and validation
│   └── synthetic/                   # Synthetic attack generation
│       ├── base.py                  # Base attack generator with Poisson timing
│       ├── injector.py              # Attack injection coordinator
│       ├── password_spray.py        # Password spray attack generator
│       ├── credential_stuffing.py   # Credential stuffing attack generator
│       └── low_and_slow.py          # Low-and-slow attack generator
├── pyproject.toml                   # Project dependencies and metadata
├── requirements.txt                # Python package requirements
└── README.md                        # This file
```

## Pipeline Scripts

### Data Preparation & Processing
- **`01_prepare_data_slices.py`** - Loads LANL authentication data, cleans it, and splits into training, calibration, and test slices with proper temporal ordering.
- **`02_extract_features.py`** - Extracts comprehensive behavioral features including rolling failure counts, temporal patterns, and enhanced discriminative features for anomaly detection.

### Model Training & Calibration
- **`03_calibrate_detectors.py`** - Calibrates detector thresholds using clean calibration data to achieve target false positive rates (15 FP/hour for ML, 20 FP/hour for rules).
- **`04_train_ml_detector.py`** - Trains the improved Isolation Forest detector with burst-based scoring, distribution requirements, and adaptive thresholds.

### Attack Generation & Evaluation
- **`05_generate_test_scenarios.py`** - Generates realistic synthetic attack scenarios (password spray, credential stuffing, low-and-slow) using sophisticated Poisson timing and attack modeling.
- **`06_evaluate_detectors.py`** - Evaluates all detectors on test scenarios, computing event-level, burst-level, and operational metrics with comprehensive performance analysis.

## Quick Start

### 1. Installation
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline
```bash
# Run all steps in sequence
python scripts/01_prepare_data_slices.py
python scripts/02_extract_features.py
python scripts/03_calibrate_detectors.py
python scripts/04_train_ml_detector.py
python scripts/05_generate_test_scenarios.py
python scripts/06_evaluate_detectors.py
```

### 3. View Results
Results are saved in:
- `results/evaluation_results.json` - Comprehensive evaluation metrics
- `data/test_scenarios/` - Generated attack scenarios
- `data/models/` - Trained models and calibration results

## Key Features

### Sophisticated Attack Generation
- **Password Spray**: Many users, few IPs, low rate (stealthy)
- **Credential Stuffing**: Single high-value user, many IPs, high rate (distributed)
- **Low-and-Slow**: Very low rate, long duration, few IPs (stealthy)

### Advanced ML Detector
- **Improved Isolation Forest** with burst-based scoring
- **Adaptive distribution requirements** for high-confidence alerts
- **Temporal burst aggregation** with exponential moving averages
- **Alert muting and hysteresis** to prevent spam

### Comprehensive Evaluation
- **Event-level metrics**: Precision, recall, F1-score
- **Burst-level metrics**: Time-to-first-alert, detection rates
- **Operational metrics**: False positives per hour, runtime performance
