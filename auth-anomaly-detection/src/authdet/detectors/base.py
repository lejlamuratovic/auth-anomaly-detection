"""
Base detector class for all anomaly detection algorithms.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import pandas as pd


class Detector(ABC):
    """
    Abstract base class for all anomaly detectors.
    
    Provides common interface for training, prediction, and calibration.
    """
    
    def __init__(self, name: str):
        """
        Initialize detector.
        
        Args:
            name: Detector name for logging and identification
        """
        self.name = name
        self.is_fitted_ = False
    
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'Detector':
        """
        Fit the detector to training data.
        
        Args:
            X: Training features
            y: Training labels (optional, for supervised methods)
            
        Returns:
            Self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Predict anomalies (binary: 0 = normal, 1 = anomaly).
        
        Args:
            X: Features to predict
            
        Returns:
            Series of binary predictions
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Predict anomaly probabilities.
        
        Args:
            X: Features to predict
            
        Returns:
            DataFrame with columns ['normal', 'anomaly']
        """
        pass
    
    def get_decision_scores(self, X: pd.DataFrame) -> pd.Series:
        """
        Get decision scores for threshold calibration.
        
        Higher scores indicate higher anomaly likelihood.
        Default implementation uses anomaly probability.
        
        Args:
            X: Features to score
            
        Returns:
            Series of decision scores
        """
        proba = self.predict_proba(X)
        return proba['anomaly']
    
    def set_threshold(self, threshold: float) -> None:
        """
        Set decision threshold for binary classification.
        
        Args:
            threshold: New threshold value
        """
        # Default implementation does nothing
        # Subclasses should override if they support threshold tuning
        pass
    
    def _check_is_fitted(self) -> None:
        """Check if detector has been fitted."""
        if not self.is_fitted_:
            raise ValueError(f"Detector {self.name} must be fitted before prediction")
    
    def get_params(self) -> Dict[str, Any]:
        """Get detector parameters."""
        return {'name': self.name}
    
    def set_params(self, **params) -> 'Detector':
        """Set detector parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self
