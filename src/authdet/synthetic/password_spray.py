"""
Password spraying is a stealthy attack where the attacker:
- Targets MANY users (broad scope)
- Uses a FEW common passwords
- From a SMALL number of IPs
- At a LOW rate (to avoid lockout/detection)
"""

import pandas as pd
from typing import Dict, Any
import logging

from .base import AttackGenerator, create_event_dataframe

logger = logging.getLogger(__name__)


class PasswordSprayGenerator(AttackGenerator):
    # Generate a single password spray burst
    # burst_id: Unique identifier for this burst
    def generate_burst(self, burst_id: int) -> pd.DataFrame:
        # Extract configuration
        rate_per_min = self.config.get('rate_per_min', 2.0)
        target_user_count = self.config.get('target_users', 200)
        duration_min = self.config.get('duration_min', 60)
        source_ip_count = self.config.get('source_ips', 5)
        
        # Generate random start time
        start_time = self._random_start_time(duration_min)
        
        # Sample target users
        target_users = self._sample_users(target_user_count)
        
        # Sample source IPs
        source_ips = self._sample_ips(source_ip_count)
        
        logger.debug(
            f"Burst {burst_id}: {len(target_users)} users, "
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
            
            # Randomly assign users to timestamps
            # Password spray typically cycles through users
            users_for_ip = self.rng.choice(
                target_users,
                size=len(timestamps),
                replace=True # Same user can be tried multiple times
            )
            
            # Create events
            for timestamp, user in zip(timestamps, users_for_ip):
                event = self._create_event(
                    timestamp=timestamp,
                    user=user,
                    src_ip=src_ip,
                    burst_id=burst_id,
                    scenario_type='password_spray',
                    domain='DOM1', # Use primary domain
                )
                events.append(event)
        
        # Convert to DataFrame
        df = create_event_dataframe(events)
        
        logger.debug(
            f"Burst {burst_id}: Generated {len(df)} events "
            f"({len(df) / duration_min:.1f} events/min avg)"
        )
        
        return df
