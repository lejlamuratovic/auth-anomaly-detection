"""
Credential stuffing is a distributed attack where the attacker:
- Targets a SINGLE high-value user (or few users)
- Uses MANY stolen username/password pairs
- From MANY IPs (distributed botnet)
- At HIGHER rate (no single-IP rate limit concern)

This is realistic for attacks using leaked credential databases
"""

import pandas as pd
from typing import Dict, Any, Optional
import logging

from .base import AttackGenerator, create_event_dataframe

logger = logging.getLogger(__name__)


# Attack Characteristics:
# - Single or few target users (high-value accounts)
# - Many source IPs (50-500 typical from botnet)
# - Higher rate (5-20 attempts/minute)
# - Medium duration (20-60 minutes)
class CredentialStuffingGenerator(AttackGenerator):
    
    def __init__(self, config: Dict[str, Any], clean_data: pd.DataFrame, seed: Optional[int] = None):
        super().__init__(config, clean_data, seed)
        
        # Auto-select target user if not specified
        if config.get('target_user') is None:
            # Find user with most activity
            user_counts = clean_data['user'].value_counts()
            self.target_user = user_counts.index[0]  # Most active user
            logger.info(
                f"Auto-selected target user: {self.target_user} "
                f"({user_counts.iloc[0]} events in clean data)"
            )
        else:
            self.target_user = config['target_user']
    
    # Generate a single credential stuffing burst
    # burst_id: Unique identifier for this burst
    def generate_burst(self, burst_id: int) -> pd.DataFrame:
        rate_per_min = self.config.get('rate_per_min', 10.0)
        duration_min = self.config.get('duration_min', 30)
        source_ip_count = self.config.get('source_ips', 100)
        
        start_time = self._random_start_time(duration_min)
        
        source_ips = self._sample_ips(source_ip_count)
        
        logger.debug(
            f"Burst {burst_id}: Target user: {self.target_user}, "
            f"{len(source_ips)} IPs, "
            f"{rate_per_min} attempts/min, "
            f"{duration_min} min duration, "
            f"starting at {start_time}"
        )
        
        # Generate events from each source IP
        events = []
        for src_ip in source_ips:
            # Generate timestamps for this IP
            timestamps = self._generate_timestamps(
                start_time,
                rate_per_minute=rate_per_min,
                duration_minutes=duration_min
            )
            
            # All attempts from this IP target the same user
            for timestamp in timestamps:
                event = self._create_event(
                    timestamp=timestamp,
                    user=self.target_user, # Same user for all attempts
                    src_ip=src_ip,
                    burst_id=burst_id,
                    scenario_type='credential_stuffing',
                    domain='DOM1',
                )
                events.append(event)
        
        df = create_event_dataframe(events)
        
        logger.debug(
            f"Burst {burst_id}: Generated {len(df)} events "
            f"targeting {self.target_user} "
            f"({len(df) / duration_min:.1f} events/min avg)"
        )
        
        return df
