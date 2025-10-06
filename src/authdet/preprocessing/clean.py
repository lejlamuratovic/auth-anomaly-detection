"""
Data cleaning and normalization for authentication events. Handles:
- Missing value imputation
- Outlier detection and removal
- Data type normalization
- Deduplication
- Quality checks
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


# Cleans and normalizes authentication event data
# Ensures data quality before feature engineering and detection
class AuthEventCleaner:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.stats = {} 
        
    # Apply full cleaning pipeline
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info(f"Starting data cleaning on {len(df):,} events")
        
        df_clean = df.copy()
        
        # 1. Remove duplicates
        df_clean = self._remove_duplicates(df_clean)
        
        # 2. Handle missing values
        df_clean = self._handle_missing_values(df_clean)
        
        # 3. Normalize event types
        df_clean = self._normalize_event_types(df_clean)
        
        # 4. Validate IP addresses
        df_clean = self._validate_ip_addresses(df_clean)
        
        # 5. Remove invalid timestamps
        df_clean = self._validate_timestamps(df_clean)
        
        # 6. Detect and remove outliers (optional)
        df_clean = self._remove_outliers(df_clean)
        
        logger.info(f"Cleaning complete: {len(df_clean):,} events retained")
        logger.info(f"Cleaning stats: {self.stats}")
        
        return df_clean
    
    # Remove duplicate authentication events
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        n_before = len(df)
        
        # Check if we have the required columns
        dup_cols = ['timestamp', 'user', 'src_ip', 'event_type']
        dup_cols = [c for c in dup_cols if c in df.columns]
        
        if len(dup_cols) >= 2:
            df = df.drop_duplicates(subset=dup_cols, keep='first')
            n_removed = n_before - len(df)
            self.stats['duplicates_removed'] = n_removed
            
            if n_removed > 0:
                logger.warning(f"Removed {n_removed:,} duplicate events ({n_removed/n_before*100:.2f}%)")
        
        return df

    # Handle missing values in critical fields
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        n_before = len(df)
        
        # Critical fields: drop rows with missing values
        critical_fields = ['timestamp', 'user', 'src_ip', 'event_type']
        critical_fields = [f for f in critical_fields if f in df.columns]
        
        for field in critical_fields:
            n_missing = df[field].isna().sum()
            if n_missing > 0:
                logger.warning(f"Found {n_missing:,} missing values in {field}, removing rows")
                df = df.dropna(subset=[field])
        
        n_removed = n_before - len(df)
        self.stats['missing_critical_removed'] = n_removed
        
        # Optional fields: fill with placeholder
        optional_fields = ['domain', 'workstation']
        for field in optional_fields:
            if field in df.columns:
                n_missing = df[field].isna().sum()
                if n_missing > 0:
                    logger.info(f"Filling {n_missing:,} missing values in {field} with 'UNKNOWN'")
                    df[field] = df[field].fillna('UNKNOWN')
        
        return df
    
    def _normalize_event_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize event type values to standard format.
        
        Maps various representations to 'SuccessfulLogin' or 'FailedLogin'.
        """
        if 'event_type' not in df.columns:
            logger.warning("No 'event_type' column found, skipping normalization")
            return df
        
        # Mapping from various formats to standard
        event_type_mapping = {
            # LANL format
            'Success': 'SuccessfulLogin',
            'Failure': 'FailedLogin',
            'Failed': 'FailedLogin',
            
            # Windows Event Log format
            '4624': 'SuccessfulLogin',  # Successful logon
            '4625': 'FailedLogin',      # Failed logon
            '4648': 'SuccessfulLogin',  # Logon with explicit credentials
            '4634': 'SuccessfulLogin',  # Logoff (counted as successful auth)
            
            # Already normalized
            'SuccessfulLogin': 'SuccessfulLogin',
            'FailedLogin': 'FailedLogin',
        }
        
        # Apply mapping
        original_values = df['event_type'].value_counts()
        df['event_type'] = df['event_type'].map(
            lambda x: event_type_mapping.get(str(x), x)
        )
        
        # Check for unmapped values
        valid_types = {'SuccessfulLogin', 'FailedLogin'}
        invalid_mask = ~df['event_type'].isin(valid_types)
        n_invalid = invalid_mask.sum()
        
        if n_invalid > 0:
            invalid_values = df.loc[invalid_mask, 'event_type'].unique()
            logger.warning(
                f"Found {n_invalid:,} events with unmapped event types: {invalid_values}. "
                f"Removing these rows."
            )
            df = df[~invalid_mask]
            self.stats['invalid_event_types_removed'] = n_invalid
        
        logger.info(f"Event type distribution: {df['event_type'].value_counts().to_dict()}")
        
        return df
    
    # Validate and normalize IP addresses or computer IDs
    def _validate_ip_addresses(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'src_ip' not in df.columns:
            return df
        
        n_before = len(df)
        
        # Validate IP address or computer ID
        def is_valid_identifier(identifier):
            if pd.isna(identifier):
                return False
            
            identifier_str = str(identifier).strip()
            
            # Check if it's a valid IP address
            if '.' in identifier_str:
                parts = identifier_str.split('.')
                if len(parts) == 4:
                    try:
                        return all(0 <= int(part) <= 255 for part in parts)
                    except ValueError:
                        return False
            
            # Also check if it's a LANL computer ID
            if identifier_str:
                clean_id = identifier_str.replace('$', '')
                return len(clean_id) > 0
            
            return False
        
        valid_mask = df['src_ip'].apply(is_valid_identifier)
        n_invalid = (~valid_mask).sum()
        
        if n_invalid > 0:
            logger.warning(f"Removing {n_invalid:,} events with invalid identifiers")
            df = df[valid_mask]
            self.stats['invalid_ips_removed'] = n_invalid
        
        return df
    
    # Validate timestamps are reasonable
    def _validate_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'timestamp' not in df.columns:
            return df
        
        n_before = len(df)
        
        # Check for timestamps in the future
        now = pd.Timestamp.now(tz='UTC')
        future_mask = df['timestamp'] > now
        n_future = future_mask.sum()
        
        if n_future > 0:
            logger.warning(f"Removing {n_future:,} events with future timestamps")
            df = df[~future_mask]
        
        # Check for unreasonably old timestamps
        epoch_2000 = pd.Timestamp('2000-01-01', tz='UTC')
        old_mask = df['timestamp'] < epoch_2000
        n_old = old_mask.sum()
        
        if n_old > 0:
            logger.warning(f"Removing {n_old:,} events with timestamps before 2000")
            df = df[~old_mask]
        
        n_removed = n_before - len(df)
        self.stats['invalid_timestamps_removed'] = n_removed
        
        return df
    
    # Remove statistical outliers (optional)
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        # Currently a placeholder - can be extended to detect anomalous data quality issues
        # For authentication events, most "outliers" are legitimate (a user with many failed logins might be under attack)
        # So we don't remove statistical outliers by default
        self.stats['outliers_removed'] = 0
        return df
    
    # Generate data quality report
    def get_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        report = {
            'total_events': len(df),
            'date_range': (df['timestamp'].min(), df['timestamp'].max()),
            'unique_users': df['user'].nunique() if 'user' in df.columns else 0,
            'unique_ips': df['src_ip'].nunique() if 'src_ip' in df.columns else 0,
            'event_type_distribution': df['event_type'].value_counts().to_dict() if 'event_type' in df.columns else {},
            'missing_values': df.isna().sum().to_dict(),
            'cleaning_stats': self.stats,
        }
        
        return report

# Clean authentication dataset and return quality report
def clean_dataset(df: pd.DataFrame, config: Dict[str, Any] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    config = config or {}
    cleaner = AuthEventCleaner(config)
    
    df_clean = cleaner.clean(df)
    report = cleaner.get_quality_report(df_clean)
    
    return df_clean, report
