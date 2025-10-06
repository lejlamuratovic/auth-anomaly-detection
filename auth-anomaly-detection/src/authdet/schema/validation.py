"""
These schemas validate pandas DataFrames at key pipeline stages, ensuring data quality and catching errors early.
"""

import pandera as pa
from pandera import Column, DataFrameSchema, Check
import re


# Authentication Events Schema

auth_event_schema = DataFrameSchema(
    {
        "event_id": Column(
            str,
            unique=True,
            nullable=False,
            description="Unique event identifier"
        ),
        "timestamp": Column(
            pa.DateTime,
            nullable=False,
            description="Event timestamp (must be UTC-aware)"
        ),
        "user": Column(
            str,
            nullable=False,
            checks=[
                Check.str_length(min_value=1),
            ],
            description="Username"
        ),
        "src_ip": Column(
            str,
            nullable=False,
            checks=[
                Check.str_length(min_value=1),
            ],
            description="Source IP address (IPv4) or computer ID"
        ),
        "event_type": Column(
            str,
            nullable=False,
            checks=[
                Check.isin(["SuccessfulLogin", "FailedLogin"]),
            ],
            description="Authentication outcome"
        ),
        "domain": Column(
            str,
            nullable=True,
            description="Active Directory domain (optional)"
        ),
        "is_attack": Column(
            bool,
            nullable=False,
            description="Ground truth attack label"
        ),
        "burst_id": Column(
            "Int64",
            nullable=True,
            checks=[
                Check.greater_than_or_equal_to(0, ignore_na=True),
            ],
            description="Attack burst identifier (null for non-attacks)"
        ),
        "scenario_type": Column(
            str,
            nullable=True,
            checks=[
                Check.isin([
                    "password_spray",
                    "credential_stuffing",
                    "low_and_slow",
                    "geo_jump",
                    None
                ])
            ],
            description="Attack scenario type"
        ),
    },
    strict=False,
    coerce=True,
    ordered=False,
    description="Schema for authentication events"
)


# Feature Table Schema

feature_schema = DataFrameSchema(
    {
        # Identifiers
        "event_id": Column(str, nullable=False, unique=True),
        "timestamp": Column(pa.DateTime, nullable=False),
        
        # 60s window features
        "fail_count_60s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "success_count_60s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "fail_ratio_60s": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False
        ),
        "unique_ips_60s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "unique_users_from_ip_60s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        
        # 300s window features
        "fail_count_300s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "success_count_300s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "fail_ratio_300s": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False
        ),
        "unique_ips_300s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "unique_users_from_ip_300s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        
        # 1800s window features
        "fail_count_1800s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "success_count_1800s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "fail_ratio_1800s": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False
        ),
        "unique_ips_1800s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "unique_users_from_ip_1800s": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        
        # Behavioral features
        "consecutive_fails": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "fails_then_success": Column(bool, nullable=False),
        
        # Temporal encoding
        "hour_sin": Column(
            float,
            checks=[Check.in_range(-1.0, 1.0)],
            nullable=False
        ),
        "hour_cos": Column(
            float,
            checks=[Check.in_range(-1.0, 1.0)],
            nullable=False
        ),
        "day_of_week": Column(
            int,
            checks=[Check.in_range(0, 6)],
            nullable=False
        ),
        "is_weekend": Column(bool, nullable=False),
        
        # Labels
        "is_attack": Column(bool, nullable=False),
        "burst_id": Column(
            pa.Int,
            nullable=True,
            checks=[Check.greater_than_or_equal_to(0)]
        ),
    },
    strict=False,
    coerce=True,
    description="Schema for feature table"
)


# Detection Results Schema

detection_result_schema = DataFrameSchema(
    {
        "event_id": Column(str, nullable=False),
        "timestamp": Column(pa.DateTime, nullable=False),
        "detector_name": Column(str, nullable=False),
        "detector_type": Column(
            str,
            checks=[Check.isin(["rule", "ml"])],
            nullable=False
        ),
        "is_anomaly": Column(bool, nullable=False),
        "anomaly_score": Column(float, nullable=True),
        "threshold": Column(float, nullable=True),
        "is_attack": Column(bool, nullable=False),
        "burst_id": Column(pa.Int, nullable=True),
    },
    strict=False,
    coerce=True,
    description="Schema for detection results"
)


# Evaluation Metrics Schema

metrics_schema = DataFrameSchema(
    {
        "detector_name": Column(str, nullable=False),
        "window_id": Column(int, nullable=False),
        "test_start": Column(pa.DateTime, nullable=False),
        "test_end": Column(pa.DateTime, nullable=False),
        
        # Event-level metrics
        "precision": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False
        ),
        "recall": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False
        ),
        "f1_score": Column(
            float,
            checks=[Check.in_range(0.0, 1.0)],
            nullable=False
        ),
        
        # Confusion matrix
        "true_positives": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "false_positives": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "true_negatives": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "false_negatives": Column(
            int,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        
        # Operational metrics
        "fp_per_hour": Column(
            float,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
        "alerts_per_day": Column(
            float,
            checks=[Check.greater_than_or_equal_to(0)],
            nullable=False
        ),
    },
    strict=False,
    coerce=True,
    description="Schema for evaluation metrics"
)


# Helper Functions

# Validate authentication events DataFrame
def validate_auth_events(df, lazy=False):
    return auth_event_schema.validate(df, lazy=lazy)

# Validate feature table DataFrame
def validate_features(df, lazy=False):
    return feature_schema.validate(df, lazy=lazy)

# Validate detection results DataFrame
def validate_detections(df, lazy=False):
    return detection_result_schema.validate(df, lazy=lazy)

# Validate evaluation metrics DataFrame
def validate_metrics(df, lazy=False):
    return metrics_schema.validate(df, lazy=lazy)

# Validate experiment configuration
def validate_metrics(df, lazy=False):
    return metrics_schema.validate(df, lazy=lazy)

