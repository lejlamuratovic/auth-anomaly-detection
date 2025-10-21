"""
Per-user rate detector.
Flags users with high failure rates in recent time windows.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from ..base import Detector


class PerUserRateDetector(Detector):
    def __init__(self, 
                 threshold_60s: int = 3,
                 threshold_300s: int = 8,
                 name: str = "per_user_rate"):
        super().__init__(name=name)
        self.threshold_60s = threshold_60s
        self.threshold_300s = threshold_300s
        self.calibrated_threshold = None  # Will be set during calibration
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'PerUserRateDetector':
        self._validate_features(X)
        self.is_fitted_ = True
        return self
        
    def predict(self, X: pd.DataFrame) -> pd.Series:
        self._check_is_fitted()
        self._validate_features(X)
        
        # If we have a calibrated threshold, use it with decision scores
        if self.calibrated_threshold is not None:
            scores = self.get_decision_scores(X)
            anomalies = scores > self.calibrated_threshold
        else:
            # Otherwise use the default rule-based logic
            anomaly_60s = X['user_fail_count_60s'] > self.threshold_60s
            anomaly_300s = X['user_fail_count_300s'] > self.threshold_300s
            anomalies = anomaly_60s | anomaly_300s
        
        return anomalies.astype(int)
    
    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        predictions = self.predict(X)
        
        # Convert to probabilities
        proba_df = pd.DataFrame(index=X.index)
        proba_df['normal'] = 1 - predictions
        proba_df['anomaly'] = predictions
        
        return proba_df
    
    def get_decision_scores(self, X: pd.DataFrame) -> pd.Series:
        self._check_is_fitted()
        self._validate_features(X)
        
        # Use max of both counts as score
        scores = np.maximum(X['user_fail_count_60s'], X['user_fail_count_300s'])
        
        return scores
    
    def set_threshold(self, threshold: float) -> None:
        self.calibrated_threshold = threshold
    
    def _validate_features(self, X: pd.DataFrame) -> None:
        required_features = ['user_fail_count_60s', 'user_fail_count_300s']
        missing = [f for f in required_features if f not in X.columns]
        
        if missing:
            raise ValueError(f"Missing required features: {missing}")
    
    def get_params(self) -> Dict[str, Any]:
        return {
            'threshold_60s': self.threshold_60s,
            'threshold_300s': self.threshold_300s,
            'name': self.name
        }
    
    def set_params(self, **params) -> 'PerUserRateDetector':
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self
