"""
Low-and-slow attacks are the stealthiest type where the attacker:
- Uses VERY LOW rate (< 1 attempt/minute)
- Over LONG duration (hours to days)
- From FEW IPs (often just 1-2)
- Targeting MODERATE number of users
"""

import pandas as pd
from typing import Dict, Any
import logging

from .base import AttackGenerator, create_event_dataframe

logger = logging.getLogger(__name__)


class LowAndSlowGenerator(AttackGenerator):
    # Generate a single low-and-slow burst
    # burst_id: Unique identifier for this burst
    def generate_burst(self, burst_id: int) -> pd.DataFrame:
        # Extract configuration
        rate_per_min = self.config.get('rate_per_min', 0.3)  # Very low default
        target_user_count = self.config.get('target_users', 50)
        duration_min = self.config.get('duration_min', 180)  # 3 hours default
        source_ip_count = self.config.get('source_ips', 2)
        
        # Generate random start time
        start_time = self._random_start_time(duration_min)
        
        # Sample target users
        target_users = self._sample_users(target_user_count)
        
        # Sample source IPs
        source_ips = self._sample_ips(source_ip_count)
        
        logger.debug(
            f"Burst {burst_id}: {len(target_users)} users, "
            f"{len(source_ips)} IPs, "
            f"{rate_per_min:.2f} attempts/min (LOW RATE), "
            f"{duration_min} min duration (LONG), "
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
            
            # Randomly assign users to timestamps
            # Low-and-slow typically cycles through users slowly
            users_for_ip = self.rng.choice(
                target_users,
                size=len(timestamps),
                replace=True
            )
            
            # Create events
            for timestamp, user in zip(timestamps, users_for_ip):
                event = self._create_event(
                    timestamp=timestamp,
                    user=user,
                    src_ip=src_ip,
                    burst_id=burst_id,
                    scenario_type='low_and_slow',
                    domain='DOM1',
                )
                events.append(event)
        
        # Convert to DataFrame
        df = create_event_dataframe(events)
        
        logger.debug(
            f"Burst {burst_id}: Generated {len(df)} events "
            f"({len(df) / duration_min:.3f} events/min avg) "
            f"[STEALTHY - very low rate]"
        )
        
        return df
