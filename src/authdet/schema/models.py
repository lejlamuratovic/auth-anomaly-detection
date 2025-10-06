"""
Models for authentication events and features
These models define the structure and validation rules for dataflowing through the enire pipeline.
"""

from pydantic import BaseModel, Field, validator
from datetime import datetime
from typing import Optional, Literal
import re

# Single authentication event from LANL dataset or synthetic generator
# Represents one login attempt (successful or failed) with metadata
class AuthEvent(BaseModel):
    event_id: str = Field(..., description="Unique event identifier")
    timestamp: datetime = Field(..., description="Event timestamp (UTC)")
    user: str = Field(..., min_length=1, description="Username attempting authentication")
    src_ip: str = Field(..., alias="ip", description="Source IP address")
    event_type: Literal["SuccessfulLogin", "FailedLogin"] = Field(
        ..., 
        description="Authentication outcome"
    )
    
    # Optional fields
    domain: Optional[str] = Field(None, description="Active Directory domain")
    workstation: Optional[str] = Field(None, description="Client workstation name")
    
    # Labels (for evaluation)
    is_attack: bool = Field(default=False, description="Ground truth attack label")
    burst_id: Optional[int] = Field(None, description="Synthetic attack burst identifier")
    scenario_type: Optional[str] = Field(None, description="Attack scenario type")
    
    @validator('timestamp')
    def timestamp_must_be_utc(cls, v):
        if v.tzinfo is None:
            raise ValueError('Timestamp must be timezone-aware (UTC)')
        return v
    
    @validator('src_ip')
    def validate_ip_format(cls, v):
        ipv4_pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
        if not re.match(ipv4_pattern, v):
            raise ValueError(f'Invalid IP address format: {v}')
        
        octets = v.split('.')
        for octet in octets:
            if int(octet) > 255:
                raise ValueError(f'Invalid IP address: octet {octet} > 255')
        
        return v
    
    @validator('event_type')
    def normalize_event_type(cls, v):
        mapping = {
            'Success': 'SuccessfulLogin',
            'Failure': 'FailedLogin',
            'SuccessfulLogin': 'SuccessfulLogin',
            'FailedLogin': 'FailedLogin',
        }
        
        if v in mapping:
            return mapping[v]
        
        raise ValueError(f'Unknown event type: {v}')
    
    class Config:
        allow_population_by_field_name = True
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


# Feature vector for a single authentication event
# Contains temporal, behavioral, and encoding features computed from historical event windows
class FeatureRow(BaseModel):
    
    # Event identification
    event_id: str = Field(..., description="Links to AuthEvent")
    timestamp: datetime = Field(..., description="Event timestamp")
    
    # Temporal features - 60 second window
    fail_count_60s: int = Field(default=0, ge=0, description="Failed logins in last 60s")
    success_count_60s: int = Field(default=0, ge=0, description="Successful logins in last 60s")
    fail_ratio_60s: float = Field(default=0.0, ge=0.0, le=1.0, description="Fail rate in 60s")
    unique_ips_60s: int = Field(default=0, ge=0, description="Unique IPs in 60s (per user)")
    unique_users_from_ip_60s: int = Field(default=0, ge=0, description="Unique users from IP in 60s")
    interarrival_mean_60s: Optional[float] = Field(None, ge=0, description="Mean time between events (60s)")
    
    # Temporal features - 300 second window (5 minutes)
    fail_count_300s: int = Field(default=0, ge=0, description="Failed logins in last 300s")
    success_count_300s: int = Field(default=0, ge=0, description="Successful logins in last 300s")
    fail_ratio_300s: float = Field(default=0.0, ge=0.0, le=1.0, description="Fail rate in 300s")
    unique_ips_300s: int = Field(default=0, ge=0, description="Unique IPs in 300s (per user)")
    unique_users_from_ip_300s: int = Field(default=0, ge=0, description="Unique users from IP in 300s")
    interarrival_mean_300s: Optional[float] = Field(None, ge=0, description="Mean time between events (300s)")
    
    # Temporal features - 1800 second window (30 minutes)
    fail_count_1800s: int = Field(default=0, ge=0, description="Failed logins in last 1800s")
    success_count_1800s: int = Field(default=0, ge=0, description="Successful logins in last 1800s")
    fail_ratio_1800s: float = Field(default=0.0, ge=0.0, le=1.0, description="Fail rate in 1800s")
    unique_ips_1800s: int = Field(default=0, ge=0, description="Unique IPs in 1800s (per user)")
    unique_users_from_ip_1800s: int = Field(default=0, ge=0, description="Unique users from IP in 1800s")
    interarrival_mean_1800s: Optional[float] = Field(None, ge=0, description="Mean time between events (1800s)")
    
    # Behavioral features
    consecutive_fails: int = Field(default=0, ge=0, description="Consecutive failures before this event")
    fails_then_success: bool = Field(default=False, description="Pattern: N fails then success")
    
    # Temporal encoding
    hour_sin: float = Field(..., ge=-1.0, le=1.0, description="Hour of day (sine)")
    hour_cos: float = Field(..., ge=-1.0, le=1.0, description="Hour of day (cosine)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    is_weekend: bool = Field(..., description="Is Saturday or Sunday")
    
    # Label (for supervised evaluation)
    is_attack: bool = Field(default=False, description="Ground truth label")
    burst_id: Optional[int] = Field(None, description="Attack burst identifier")
    
    @validator('timestamp')
    def timestamp_must_be_utc(cls, v):
        if v.tzinfo is None:
            raise ValueError('Timestamp must be timezone-aware (UTC)')
        return v
    
    @validator('fail_ratio_60s', 'fail_ratio_300s', 'fail_ratio_1800s')
    def validate_ratio(cls, v):
        if not (0 <= v <= 1):
            raise ValueError(f'Ratio must be in [0, 1], got {v}')
        return v
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


# Result from a detector for a single event
# Contains anomaly score, binary decision, and metadata
class DetectionResult(BaseModel):
    # Metadata
    event_id: str = Field(..., description="Links to AuthEvent/FeatureRow")
    timestamp: datetime = Field(..., description="Event timestamp")
    detector_name: str = Field(..., description="Detector identifier")
    detector_type: Literal["rule", "ml"] = Field(..., description="Detector category")
    
    # Detection outputs
    is_anomaly: bool = Field(..., description="Binary anomaly decision")
    anomaly_score: Optional[float] = Field(None, description="Continuous anomaly score")
    threshold: Optional[float] = Field(None, description="Threshold used for decision")
    
    # Metadata
    triggered_rule: Optional[str] = Field(None, description="Which rule triggered (for rule-based)")
    processing_time_ms: Optional[float] = Field(None, ge=0, description="Processing time in milliseconds")
    
    # Ground truth (for evaluation)
    is_attack: bool = Field(default=False, description="Ground truth label")
    burst_id: Optional[int] = Field(None, description="Attack burst identifier")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


# Evaluation metrics for a detector on a test window
# Contains accuracy, burst-level, and operational metrics
class EvaluationMetrics(BaseModel):
    # Metadata
    detector_name: str = Field(..., description="Detector identifier")
    window_id: int = Field(..., description="Test window number")
    test_start: datetime = Field(..., description="Test period start")
    test_end: datetime = Field(..., description="Test period end")
    
    # Event-level metrics
    precision: float = Field(..., ge=0, le=1, description="TP / (TP + FP)")
    recall: float = Field(..., ge=0, le=1, description="TP / (TP + FN)")
    f1_score: float = Field(..., ge=0, le=1, description="Harmonic mean of P and R")
    pr_auc: Optional[float] = Field(None, ge=0, le=1, description="Precision-Recall AUC")
    roc_auc: Optional[float] = Field(None, ge=0, le=1, description="ROC AUC")
    
    # Confusion matrix
    true_positives: int = Field(..., ge=0, description="Correctly detected attacks")
    false_positives: int = Field(..., ge=0, description="False alarms")
    true_negatives: int = Field(..., ge=0, description="Correctly identified normal events")
    false_negatives: int = Field(..., ge=0, description="Missed attacks")
    
    # Burst-level metrics
    ttfa_median_s: Optional[float] = Field(None, ge=0, description="Time-to-first-alert median (seconds)")
    ttfa_p95_s: Optional[float] = Field(None, ge=0, description="Time-to-first-alert 95th percentile")
    pct_detected_within_10s: Optional[float] = Field(None, ge=0, le=100, description="% bursts detected within 10s")
    pct_detected_within_60s: Optional[float] = Field(None, ge=0, le=100, description="% bursts detected within 60s")
    burst_detection_rate: Optional[float] = Field(None, ge=0, le=1, description="% bursts detected")
    
    # Operational metrics
    fp_per_hour: float = Field(..., ge=0, description="False positives per hour")
    alerts_per_day: float = Field(..., ge=0, description="Total alerts per day")
    tp_per_hour: float = Field(..., ge=0, description="True positives per hour")
    
    # Bootstrap confidence intervals (optional)
    precision_ci_lower: Optional[float] = Field(None, ge=0, le=1)
    precision_ci_upper: Optional[float] = Field(None, ge=0, le=1)
    recall_ci_lower: Optional[float] = Field(None, ge=0, le=1)
    recall_ci_upper: Optional[float] = Field(None, ge=0, le=1)
    f1_ci_lower: Optional[float] = Field(None, ge=0, le=1)
    f1_ci_upper: Optional[float] = Field(None, ge=0, le=1)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

