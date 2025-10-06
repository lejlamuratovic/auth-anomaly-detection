"""
Base classes for synthetic attack generation.
This provides the foundation for generating realistic attack patterns.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)

# Abstract base class for generating synthetic attacks.
# All attack generators inherit from this and implement generate_burst().
class AttackGenerator(ABC):
    
    def __init__(self, config: Dict[str, Any], clean_data: pd.DataFrame, seed: Optional[int] = None):
        # config: Attack scenario configuration
        # clean_data: Clean authentication events (for context)
        # seed: Random seed for reproducibility

        self.config = config
        self.clean_data = clean_data
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        
        # Extract time range from clean data
        self.start_time = clean_data['timestamp'].min()
        self.end_time = clean_data['timestamp'].max()
        self.duration_seconds = (self.end_time - self.start_time).total_seconds()
        
        # Get available users and IPs from clean data
        self.available_users = clean_data['user'].unique().tolist()
        self.available_ips = clean_data['src_ip'].unique().tolist()
        
        logger.info(
            f"Initialized {self.__class__.__name__} "
            f"with {len(self.available_users)} users, "
            f"{len(self.available_ips)} IPs, "
            f"time range: {self.start_time} to {self.end_time}"
        )
    
    
    @abstractmethod
    def generate_burst(self, burst_id: int) -> pd.DataFrame:
        # Generate a single attack burst.
        # burst_id: Unique identifier for this burst
            
        # Returns DataFrame of attack events with columns:
        # timestamp: Event time
        # user: Target username
        # src_ip: Source IP/computer ID
        # event_type: 'FailedLogin' (attacks are failed attempts)
        # domain: User domain
        # workstation: Target workstation
        # is_attack: True
        # burst_id: This burst's ID
        # scenario_type: Attack type name
        pass
    
    # Generate multiple attack bursts
    def generate_all(self, count: int) -> pd.DataFrame:
        logger.info(f"Generating {count} {self.__class__.__name__} bursts...")
        
        all_bursts = []
        for burst_id in range(count):
            burst_df = self.generate_burst(burst_id)
            all_bursts.append(burst_df)
            
            if (burst_id + 1) % 10 == 0:
                logger.info(f"  Generated {burst_id + 1}/{count} bursts")
        
        # Combine all bursts
        attacks_df = pd.concat(all_bursts, ignore_index=True)
        
        # Sort by timestamp
        attacks_df = attacks_df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(
            f"Generated {len(attacks_df):,} total attack events "
            f"across {count} bursts"
        )
        
        return attacks_df
    
    # Generate random start time for attack burst
    def _random_start_time(self, duration_minutes: int) -> datetime:
        # Reserve space at the end for burst duration
        duration_seconds = duration_minutes * 60
        available_seconds = self.duration_seconds - duration_seconds
        
        if available_seconds <= 0:
            return self.start_time
        
        offset_seconds = self.rng.uniform(0, available_seconds)
        start_time = self.start_time + timedelta(seconds=offset_seconds)
        
        return start_time
    
    # Sample random users from available users
    # n: Number of users to sample
    # exclude: Users to exclude from sampling
    def _sample_users(self, n: int, exclude: Optional[List[str]] = None) -> List[str]:
        available = [u for u in self.available_users if not exclude or u not in exclude]
        
        if n > len(available):
            logger.warning(
                f"Requested {n} users but only {len(available)} available. "
                f"Using all available users."
            )
            n = len(available)
        
        return self.rng.choice(available, size=n, replace=False).tolist()
    
    # Sample random IPs from available IPs
    # n: Number of IPs to sample
    def _sample_ips(self, n: int) -> List[str]:
        if n > len(self.available_ips):
            logger.warning(
                f"Requested {n} IPs but only {len(self.available_ips)} available. "
                f"Using all available IPs."
            )
            n = len(self.available_ips)
        
        return self.rng.choice(self.available_ips, size=n, replace=False).tolist()
    
    # Generate timestamps for attack events
    # start_time: When attack starts
    # rate_per_minute: Average events per minute
    # duration_minutes: How long attack lasts
    def _generate_timestamps(
        self,
        start_time: datetime,
        rate_per_minute: float,
        duration_minutes: int
    ) -> List[datetime]:
        # Uses Poisson process for realistic arrival times  
        # Convert rate to events per second
        rate_per_second = rate_per_minute / 60.0
        duration_seconds = duration_minutes * 60
        
        # Expected number of events
        expected_events = rate_per_minute * duration_minutes
        
        # Generate inter-arrival times
        inter_arrival_times = self.rng.exponential(
            scale=1.0 / rate_per_second,
            size=int(expected_events * 1.5)
        )
        
        # Compute absolute timestamps
        cumulative_times = np.cumsum(inter_arrival_times)
        
        # Keep only events within duration
        valid_times = cumulative_times[cumulative_times <= duration_seconds]
        
        # Convert to datetime objects
        timestamps = [
            start_time + timedelta(seconds=float(t))
            for t in valid_times
        ]
        
        return timestamps
    
    # Create a single attack event
    # timestamp: Event time
    # user: Target username
    # src_ip: Source IP/computer ID
    # burst_id: Attack burst ID
    # scenario_type: Type of attack
    # domain: User domain
    # workstation: Target workstation
    def _create_event(
        self,
        timestamp: datetime,
        user: str,
        src_ip: str,
        burst_id: int,
        scenario_type: str,
        domain: str = "UNKNOWN",
        workstation: Optional[str] = None
    ) -> Dict[str, Any]:
        # Attacks are failed login attempts
        return {
            'timestamp': timestamp,
            'user': user,
            'src_ip': src_ip,
            'event_type': 'FailedLogin',
            'domain': domain,
            'workstation': workstation or src_ip,  # Use src_ip if no workstation
            'is_attack': True,
            'burst_id': burst_id,
            'scenario_type': scenario_type,
        }

# Convert list of event dictionaries to DataFrame
# events: List of event dicts
def create_event_dataframe(events: List[Dict[str, Any]]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(columns=[
            'timestamp', 'user', 'src_ip', 'event_type', 'domain',
            'workstation', 'is_attack', 'burst_id', 'scenario_type'
        ])
    
    df = pd.DataFrame(events)
    
    # Ensure correct types
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df['is_attack'] = df['is_attack'].astype(bool)
    df['burst_id'] = df['burst_id'].astype('Int64')
    
    return df
