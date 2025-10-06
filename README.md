# Authentication Anomaly Detection

---

## Project Structure (for now)

```
auth-anomaly-detection/
├── configs/              # Experiment configurations
├── data/                 # Raw, interim, and feature data
├── src/authdet/          # Core source code
│   ├── io/              # Data loaders
│   ├── schema/          # Data models & validation
│   ├── preprocessing/   # Data cleaning
│   ├── synthetic/       # Attack generators
│   ├── features/        # Feature engineering
│   ├── detectors/       # Rule & ML detectors
│   ├── evaluation/      # Metrics & splits
│   └── utils/           # Helper functions
├── scripts/             # Pipeline scripts
├── tests/               # Unit tests
```

---

## Quick Start

### 1. Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

Place LANL authentication dataset in `data/raw/`.

### 3. Run Pipeline

```bash
# Full pipeline (all steps)
python -m authdet.cli run-all --config configs/experiment.yaml

# Or run individual steps:
python -m authdet.cli prepare --config configs/experiment.yaml
python -m authdet.cli inject --config configs/experiment.yaml
python -m authdet.cli features --config configs/experiment.yaml
python -m authdet.cli train --config configs/experiment.yaml
python -m authdet.cli evaluate --config configs/experiment.yaml
```

---

## Configuration

Edit `configs/experiment.yaml` to customize:

- Dataset paths and date ranges
- Synthetic attack scenarios
- Feature engineering parameters
- Detector configurations
- Evaluation metrics

---

## Dependencies

- Python 3.9+

---