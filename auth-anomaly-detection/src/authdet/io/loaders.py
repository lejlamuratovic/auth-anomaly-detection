"""
Data loaders for authentication event datasets.

This module handles loading and initial parsing of authentication logs
from various sources (LANL, enterprise logs, etc.).
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime
import logging
import gzip

logger = logging.getLogger(__name__)


class LANLAuthLoader:
    """
    Loader for Los Alamos National Laboratory authentication dataset.
    
    The LANL dataset contains authentication events with the following structure:
    - Time: Unix timestamp
    - Source User@Domain: User attempting authentication
    - Destination User@Domain: Target account
    - Source Computer: Originating computer
    - Destination Computer: Target computer
    - Authentication Type: Type of authentication (e.g., Kerberos)
    - Logon Type: Type of logon (e.g., Network, Interactive)
    - Authentication Orientation: Direction (e.g., TGS, TGT)
    - Success/Failure: Result of authentication attempt
    
    Reference:
    Kent, A. D. (2016). Comprehensive, Multi-Source Cyber-Security Events.
    Los Alamos National Laboratory. https://csr.lanl.gov/data/cyber1/
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize LANL loader with configuration.
        
        Args:
            config: Dataset configuration dict with keys:
                - path_raw: Path to raw CSV file
                - columns: Column name mappings
                - date_range: [start_date, end_date] for filtering
                - timezone: Timezone for timestamps (default: UTC)
        """
        self.config = config
        self.path_raw = Path(config['path_raw'])
        self.column_mapping = config.get('columns', {})
        self.date_range = config.get('date_range', None)
        self.timezone = config.get('timezone', 'UTC')
        
    def load(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """
        Load LANL authentication logs from CSV.
        
        Args:
            nrows: Optional limit on number of rows to load (for testing)
            
        Returns:
            DataFrame with columns: timestamp, user, src_ip, event_type, domain, workstation
            
        Raises:
            FileNotFoundError: If raw data file doesn't exist
            ValueError: If required columns are missing
        """
        if not self.path_raw.exists():
            raise FileNotFoundError(
                f"LANL dataset not found at {self.path_raw}. "
                f"Please download from https://csr.lanl.gov/data/cyber1/ "
                f"and place in {self.path_raw.parent}/"
            )
        
        logger.info(f"Loading LANL dataset from {self.path_raw}")
        
        # Determine if this is the real LANL format (no header) or test format (with header)
        # Real LANL format: Time,SourceUser@Domain,DestUser@Domain,SourceComputer,DestComputer,AuthType,LogonType,AuthOrientation,Status
        is_real_format = self._detect_real_lanl_format()
        
        if is_real_format:
            logger.info("Detected real LANL format (no header)")
            df = self._load_real_lanl_format(nrows)
        else:
            logger.info("Detected test/custom format (with header)")
            df = self._load_custom_format(nrows)
        
        logger.info(f"Loaded {len(df):,} raw authentication events")
        
        # Parse timestamps
        df = self._parse_timestamps(df)
        
        # Filter by date range if specified
        if self.date_range:
            df = self._filter_date_range(df)
            logger.info(f"Filtered to {len(df):,} events in date range {self.date_range}")
        
        # Sort by timestamp (critical for temporal features)
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Generate event IDs if not present
        if 'event_id' not in df.columns:
            df['event_id'] = [f"evt_{i:08d}" for i in range(len(df))]
        
        # Add placeholder attack labels (will be set during synthetic injection)
        if 'is_attack' not in df.columns:
            df['is_attack'] = False
        if 'burst_id' not in df.columns:
            df['burst_id'] = None
        if 'scenario_type' not in df.columns:
            df['scenario_type'] = None
        
        logger.info(f"Preprocessed dataset shape: {df.shape}")
        
        return df
    
    def _detect_real_lanl_format(self) -> bool:
        """
        Detect if file is the real LANL format (no header) or custom format.
        
        Returns:
            True if real LANL format, False otherwise
        """
        # Handle gzipped files
        if str(self.path_raw).endswith('.gz'):
            with gzip.open(self.path_raw, 'rt') as f:
                first_line = f.readline().strip()
        else:
            with open(self.path_raw, 'r') as f:
                first_line = f.readline().strip()
        
        # Real LANL format starts with timestamp (numeric)
        # Custom format has header row (alphabetic)
        first_field = first_line.split(',')[0]
        return first_field.isdigit()
    
    def _load_real_lanl_format(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """
        Load real LANL dataset format (no header, specific column order).
        
        Format: Time,SourceUser@Domain,DestUser@Domain,SourceComputer,DestComputer,AuthType,LogonType,AuthOrientation,Status
        """
        # Define column names
        column_names = [
            'time', 'source_user', 'dest_user', 'source_computer', 
            'dest_computer', 'auth_type', 'logon_type', 'auth_orientation', 'status'
        ]
        
        # Load CSV without header
        df = pd.read_csv(
            self.path_raw,
            names=column_names,
            header=None,
            nrows=nrows,
            low_memory=False,
        )
        
        # Parse user field (format: "USER@DOMAIN" or "USER@?" for unknown domain)
        df['user'] = df['source_user'].str.split('@').str[0]
        df['domain'] = df['source_user'].str.split('@').str[1].fillna('UNKNOWN')
        
        # Map computer IDs to our field names
        # In LANL, computer IDs are anonymized (C1234 format) - we use them as "IPs"
        df['src_ip'] = df['source_computer']
        df['workstation'] = df['dest_computer']
        
        # Map event type based on Status (Success/Fail)
        # LANL has auth_orientation (LogOn, LogOff, TGT, TGS) and status (Success/Fail)
        # We only care about authentication attempts, so map status to event_type
        df['event_type'] = df['status'].map({
            'Success': 'SuccessfulLogin',
            'Fail': 'FailedLogin'
        })
        
        # Keep auth_orientation as metadata
        df['auth_orientation'] = df['auth_orientation'].str.lower()
        
        # Rename time column to timestamp for consistency
        df['timestamp'] = df['time']
        
        # Select and reorder columns
        df = df[[
            'timestamp', 'user', 'src_ip', 'event_type', 'domain', 
            'workstation', 'auth_type', 'logon_type', 'auth_orientation'
        ]]
        
        return df
    
    def _load_custom_format(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """
        Load custom/test format with header row.
        """
        # Load CSV with header
        df = pd.read_csv(
            self.path_raw,
            nrows=nrows,
            low_memory=False,
        )
        
        # Apply column mappings if provided
        if self.column_mapping:
            df = self._apply_column_mapping(df)
        
        return df
    
    def _apply_column_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename columns according to configuration mapping.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            DataFrame with renamed columns
        """
        # Reverse mapping: raw_name -> standard_name
        rename_dict = {v: k for k, v in self.column_mapping.items()}
        
        # Only rename columns that exist
        rename_dict = {k: v for k, v in rename_dict.items() if k in df.columns}
        
        if rename_dict:
            logger.debug(f"Applying column mapping: {rename_dict}")
            df = df.rename(columns=rename_dict)
        
        return df
    
    def _parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse timestamp column to datetime with timezone.
        
        Args:
            df: DataFrame with 'timestamp' column
            
        Returns:
            DataFrame with parsed datetime
        """
        if 'timestamp' not in df.columns:
            raise ValueError("DataFrame missing required 'timestamp' column")
        
        # Try parsing as Unix timestamp (numeric)
        if pd.api.types.is_numeric_dtype(df['timestamp']):
            # Check if timestamps are relative (LANL format starts at 1)
            # vs absolute Unix timestamps (should be > 1 billion)
            min_ts = df['timestamp'].min()
            
            if min_ts < 1e9:  # Relative timestamps (LANL format)
                # LANL dataset uses relative time (seconds from start)
                # Collection started around March 2015
                # Use 2015-03-01 as epoch for realistic dates
                logger.debug("Parsing LANL relative timestamps (epoch: 2015-03-01)")
                epoch = pd.Timestamp('2015-03-01', tz=self.timezone)
                df['timestamp'] = epoch + pd.to_timedelta(df['timestamp'], unit='s')
            else:  # Absolute Unix timestamps
                logger.debug("Parsing timestamps as Unix epoch")
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        else:
            # Try parsing as ISO string
            logger.debug("Parsing timestamps as ISO strings")
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Ensure timezone-aware (critical for validation)
        if df['timestamp'].dt.tz is None:
            logger.debug(f"Localizing timestamps to {self.timezone}")
            df['timestamp'] = df['timestamp'].dt.tz_localize(self.timezone)
        else:
            # Convert to configured timezone
            df['timestamp'] = df['timestamp'].dt.tz_convert(self.timezone)
        
        return df
    
    def _filter_date_range(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter events to specified date range.
        
        Args:
            df: DataFrame with 'timestamp' column
            
        Returns:
            Filtered DataFrame
        """
        if not self.date_range or len(self.date_range) != 2:
            return df
        
        start_date, end_date = self.date_range
        
        # Parse date strings
        start_dt = pd.to_datetime(start_date).tz_localize(self.timezone)
        end_dt = pd.to_datetime(end_date).tz_localize(self.timezone)
        
        # Filter
        mask = (df['timestamp'] >= start_dt) & (df['timestamp'] < end_dt)
        df_filtered = df[mask].copy()
        
        logger.info(
            f"Date range filter: {start_date} to {end_date} "
            f"({len(df_filtered):,} / {len(df):,} events retained)"
        )
        
        return df_filtered


def load_dataset(config: Dict[str, Any], nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Factory function to load dataset based on configuration.
    
    Args:
        config: Dataset configuration dict
        nrows: Optional row limit for testing
        
    Returns:
        Loaded DataFrame
        
    Example:
        >>> from authdet.config import load_config
        >>> config = load_config("configs/experiment.yaml")
        >>> df = load_dataset(config.dataset.model_dump(), nrows=1000)
    """
    dataset_name = config.get('name', 'LANL_auth_logs')
    
    if 'LANL' in dataset_name:
        loader = LANLAuthLoader(config)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return loader.load(nrows=nrows)


def save_interim_data(df: pd.DataFrame, output_path: Path) -> None:
    """
    Save preprocessed data to interim storage.
    
    Uses Parquet format for efficiency and type preservation.
    
    Args:
        df: DataFrame to save
        output_path: Path to save file (e.g., data/interim/clean_events.parquet)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(
        output_path,
        engine='pyarrow',
        compression='snappy',
        index=False
    )
    
    logger.info(f"Saved {len(df):,} events to {output_path}")


def load_interim_data(input_path: Path) -> pd.DataFrame:
    """
    Load preprocessed data from interim storage.
    
    Args:
        input_path: Path to Parquet file
        
    Returns:
        Loaded DataFrame
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Interim data not found: {input_path}")
    
    df = pd.read_parquet(input_path, engine='pyarrow')
    
    logger.info(f"Loaded {len(df):,} events from {input_path}")
    
    return df

