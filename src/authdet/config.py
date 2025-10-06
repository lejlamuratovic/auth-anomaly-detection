"""
Configuration management for the experiments.
This handles loading, validating, and accessing experiment configurations from YAML files.
"""

import yaml
from pathlib import Path
from typing import List, Dict, Any, Optional, Literal
from pydantic import BaseModel, Field, validator
from datetime import datetime

# Configuration for dataset loading and preprocessing
class DatasetConfig(BaseModel):
    name: str = Field(..., description="Dataset name")
    version: str = Field(..., description="Dataset version")
    timezone: str = Field(default="UTC", description="Timezone for timestamps")
    date_range: List[str] = Field(..., description="Start and end dates [YYYY-MM-DD, YYYY-MM-DD]")
    path_raw: str = Field(..., description="Path to raw dataset file")
    
    columns: Dict[str, str] = Field(
        default_factory=lambda: {
            "event_id": "EventID",
            "timestamp": "TimeStamp",
            "user": "AccountName",
            "ip": "SourceIP",
            "event_type": "Status",
            "domain": "DomainName",
            "label": "RedTeamLabel"
        },
        description="Column name mappings"
    )
    
    # Validate date range
    @validator('date_range')
    def validate_date_range(cls, v):
        if len(v) != 2:
            raise ValueError("date_range must contain exactly 2 dates [start, end]")
        
        try:
            start = datetime.strptime(v[0], "%Y-%m-%d")
            end = datetime.strptime(v[1], "%Y-%m-%d")
        except ValueError as e:
            raise ValueError(f"Dates must be in YYYY-MM-DD format: {e}")
        
        if start >= end:
            raise ValueError("Start date must be before end date")
        
        return v

# Configuration for a single synthetic attack scenario
class SyntheticScenarioConfig(BaseModel):
    enabled: bool = Field(default=True, description="Whether to generate this scenario")
    count: int = Field(..., ge=1, description="Number of attack bursts to generate")
    rate_per_min: float = Field(..., gt=0, description="Events per minute")
    duration_min: int = Field(..., ge=1, description="Duration in minutes")
    seed: int = Field(..., description="Random seed for reproducibility")
    
    target_users: Optional[int] = Field(None, description="Number of target users")
    target_user: Optional[str] = Field(None, description="Specific target user")
    source_ips: Optional[int] = Field(None, description="Number of source IPs")
    spread_ips: Optional[int] = Field(None, description="IP spread for distributed attacks")

# Configuration for synthetic attack injection
class SyntheticConfig(BaseModel):    
    enable: bool = Field(default=True, description="Enable synthetic attacks")
    base_rate: float = Field(default=0.001, ge=0, le=1, description="Background attack probability")
    
    scenarios: Dict[str, SyntheticScenarioConfig] = Field(
        default_factory=dict,
        description="Attack scenarios to generate"
    )

# Configuration for feature engineering
class FeatureConfig(BaseModel):
    windows_seconds: List[int] = Field(
        default=[60, 300, 1800],
        description="Time windows in seconds (e.g., 1min, 5min, 30min)"
    )
    
    temporal: List[str] = Field(
        default=[
            "fail_count_per_window",
            "success_count_per_window",
            "fail_ratio_per_window",
            "unique_ips_per_user_per_window",
            "unique_users_per_ip_per_window",
            "interarrival_mean_per_window",
        ],
        description="Temporal features to compute"
    )
    
    behavioral: List[str] = Field(
        default=[
            "consecutive_fails_before_success",
            "fail_success_pattern_score",
        ],
        description="Behavioral pattern features"
    )
    
    temporal_encoding: List[str] = Field(
        default=["hour_sin", "hour_cos", "day_of_week", "is_weekend"],
        description="Temporal encoding features"
    )

# Configuration for temporal train/validation/test splits
class SplitConfig(BaseModel):
    method: Literal["rolling", "expanding"] = Field(
        default="rolling",
        description="Split method: rolling or expanding window"
    )
    train_days: int = Field(..., ge=1, description="Training window size in days")
    validation_days: int = Field(..., ge=1, description="Validation window size in days")
    test_days: int = Field(..., ge=1, description="Test window size in days")
    stride_days: int = Field(..., ge=1, description="Stride between windows in days")

# Configuration for a single rule-based detector
class RuleDetectorConfig(BaseModel):
    window_s: int = Field(..., ge=1, description="Time window in seconds")
    threshold: float = Field(..., gt=0, description="Threshold value")
    key: Optional[str] = Field(None, description="Key field (for EWMA: ip or user)")
    alpha: Optional[float] = Field(None, ge=0, le=1, description="EWMA smoothing factor")
    baseline_init: Optional[float] = Field(None, description="Initial baseline value")
    k_sigma: Optional[float] = Field(None, gt=0, description="Standard deviations for alert")

# Configuration for Isolation Forest detector
class IsolationForestConfig(BaseModel):
    n_estimators: int = Field(default=300, ge=10, description="Number of trees")
    max_samples: str | int = Field(default="auto", description="Samples per tree")
    max_features: float = Field(default=1.0, gt=0, le=1, description="Features per tree")
    contamination_candidates: List[float] = Field(
        default=[0.001, 0.003, 0.005, 0.01, 0.02],
        description="Contamination values to try during calibration"
    )
    random_state: int = Field(default=1337, description="Random seed")

# Configuration for all detectors
class DetectorConfig(BaseModel):
    rules: Dict[str, RuleDetectorConfig] = Field(
        default_factory=dict,
        description="Rule-based detector configurations"
    )
    
    ml: Dict[str, IsolationForestConfig] = Field(
        default_factory=dict,
        description="ML detector configurations"
    )

# Configuration for threshold calibration
class CalibrationConfig(BaseModel):
    target_fp_per_hour: float = Field(
        default=2.0,
        gt=0,
        description="Target false positives per hour"
    )
    method: Literal["quantile", "precision_at_k"] = Field(
        default="quantile",
        description="Calibration method"
    )

# Configuration for evaluation metrics
class EvaluationMetrics(BaseModel):
    event_level: List[str] = Field(
        default=["precision", "recall", "f1_score", "pr_auc", "roc_auc"],
        description="Event-level metrics"
    )
    
    burst_level: List[str] = Field(
        default=[
            "ttfa_median_s",
            "ttfa_p95_s",
            "pct_detected_within_10s",
            "pct_detected_within_60s",
            "burst_detection_rate"
        ],
        description="Burst-level metrics"
    )
    
    operational: List[str] = Field(
        default=["fp_per_hour", "alerts_per_day", "tp_per_hour"],
        description="Operational metrics"
    )

# Configuration for bootstrap confidence intervals
class BootstrapConfig(BaseModel):
    enabled: bool = Field(default=True, description="Enable bootstrap")
    n_iterations: int = Field(default=1000, ge=100, description="Number of bootstrap iterations")
    confidence_level: float = Field(default=0.95, gt=0, lt=1, description="Confidence level")

# Configuration for evaluation
class EvaluationConfig(BaseModel):
    metrics: EvaluationMetrics = Field(
        default_factory=EvaluationMetrics,
        description="Metrics to compute"
    )
    
    bootstrap: BootstrapConfig = Field(
        default_factory=BootstrapConfig,
        description="Bootstrap configuration"
    )

# Configuration for logging
class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level"
    )
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        description="Log format"
    )
    artifact_dir: str = Field(
        default="artifacts/run-{timestamp}",
        description="Directory for experiment artifacts"
    )

# Main experiment configuration
class ExperimentConfig(BaseModel):
    seed: int = Field(default=1337, description="Global random seed")
    project_name: str = Field(default="auth_anomaly_phase1", description="Project name")
    
    dataset: DatasetConfig
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    splits: SplitConfig
    detectors: DetectorConfig = Field(default_factory=DetectorConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    
    class Config:
        extra = "forbid"  # Reject unknown fields

# Load and validate experiment configuration from YAML file
def load_config(config_path: str | Path) -> ExperimentConfig:
    """
    Load and validate experiment configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        Validated ExperimentConfig object
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config is invalid
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    try:
        config = ExperimentConfig(**config_dict)
    except Exception as e:
        raise ValueError(f"Invalid configuration: {e}")
    
    return config

# Save configuration to YAML file
def save_config(config: ExperimentConfig, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to dict and save as YAML
    config_dict = config.dict()
    
    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

