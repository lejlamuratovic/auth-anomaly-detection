"""
This module coordinates all attack generators and injects attacks into
clean baseline data while maintaining:
- Temporal ordering (critical for time-series analysis)
- Metadata labeling (is_attack, burst_id, scenario_type)
- Data integrity (same schema as clean data)
"""

import pandas as pd
from typing import Dict, Any, List, Optional
import logging

from .password_spray import PasswordSprayGenerator
from .credential_stuffing import CredentialStuffingGenerator
from .low_and_slow import LowAndSlowGenerator

logger = logging.getLogger(__name__)


# Coordinates attack generation and injection into clean data.
class AttackInjector:
    def __init__(self, config: Dict[str, Any], clean_data: pd.DataFrame):
        self.config = config
        self.clean_data = clean_data.copy()
        
        self.clean_data['is_attack'] = False
        self.clean_data['burst_id'] = pd.NA
        self.clean_data['scenario_type'] = pd.NA
        
        self.clean_data['burst_id'] = self.clean_data['burst_id'].astype('Int64')
        
        logger.info(
            f"Initialized AttackInjector with {len(clean_data):,} clean events"
        )
    
    # Generate and inject all configured attack scenarios
    def inject_all(self) -> pd.DataFrame:
        attack_dataframes = []
        
        # Track burst IDs globally across scenarios
        burst_id_offset = 0
        
        # Generate each attack scenario
        for scenario_name, scenario_config in self.config.items():
            if not scenario_config.get('enabled', True):
                logger.info(f"Skipping disabled scenario: {scenario_name}")
                continue
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Generating {scenario_name} attacks...")
            logger.info(f"{'='*60}")
            
            # Generate attacks for this scenario
            attacks_df = self._generate_scenario(
                scenario_name,
                scenario_config,
                burst_id_offset
            )
            
            if attacks_df is not None and len(attacks_df) > 0:
                attack_dataframes.append(attacks_df)
                
                # Update burst ID offset for next scenario
                burst_id_offset += scenario_config.get('count', 0)
                
                logger.info(
                    f"Generated {len(attacks_df):,} events "
                    f"in {attacks_df['burst_id'].nunique()} bursts"
                )
        
        # Combine clean and attack data
        if attack_dataframes:
            all_attacks = pd.concat(attack_dataframes, ignore_index=True)
            logger.info(
                f"\n{'='*60}\n"
                f"Total attacks generated: {len(all_attacks):,} events\n"
                f"Across {all_attacks['burst_id'].nunique()} bursts\n"
                f"Scenario breakdown:\n{all_attacks['scenario_type'].value_counts()}\n"
                f"{'='*60}"
            )
            
            # Merge with clean data
            synthetic_df = pd.concat(
                [self.clean_data, all_attacks],
                ignore_index=True
            )
        else:
            logger.warning("No attacks generated. Returning clean data only.")
            synthetic_df = self.clean_data
        
        # Sort by timestamp to maintain temporal ordering (critical!!!)
        synthetic_df = synthetic_df.sort_values('timestamp').reset_index(drop=True)
        
        # Calculate attack statistics
        attack_ratio = (synthetic_df['is_attack'].sum() / len(synthetic_df)) * 100
        
        logger.info(
            f"\n{'='*60}\n"
            f"FINAL SYNTHETIC DATASET:\n"
            f"  Total events: {len(synthetic_df):,}\n"
            f"  Clean events: {(~synthetic_df['is_attack']).sum():,}\n"
            f"  Attack events: {synthetic_df['is_attack'].sum():,}\n"
            f"  Attack ratio: {attack_ratio:.2f}%\n"
            f"  Time range: {synthetic_df['timestamp'].min()} to {synthetic_df['timestamp'].max()}\n"
            f"{'='*60}"
        )
        
        return synthetic_df
    
    # Generate attacks for a single scenario
    # scenario_name: Name of attack scenario
    # scenario_config: Configuration for this scenario
    # burst_id_offset: Starting burst ID
    def _generate_scenario(
        self,
        scenario_name: str,
        scenario_config: Dict[str, Any],
        burst_id_offset: int
    ) -> Optional[pd.DataFrame]:
        # Get seed for reproducibility
        seed = scenario_config.get('seed')
        
        # Select appropriate generator
        if scenario_name == 'password_spray':
            generator = PasswordSprayGenerator(
                config=scenario_config,
                clean_data=self.clean_data,
                seed=seed
            )
        elif scenario_name == 'credential_stuffing':
            generator = CredentialStuffingGenerator(
                config=scenario_config,
                clean_data=self.clean_data,
                seed=seed
            )
        elif scenario_name == 'low_and_slow':
            generator = LowAndSlowGenerator(
                config=scenario_config,
                clean_data=self.clean_data,
                seed=seed
            )
        else:
            logger.warning(f"Unknown attack scenario: {scenario_name}")
            return None
        
        # Generate all bursts
        count = scenario_config.get('count', 0)
        if count == 0:
            logger.warning(f"Scenario {scenario_name} has count=0, skipping")
            return None
        
        attacks_df = generator.generate_all(count)
        
        # Adjust burst IDs to be globally unique
        if len(attacks_df) > 0:
            attacks_df['burst_id'] = attacks_df['burst_id'] + burst_id_offset
        
        return attacks_df


# High-level function to inject attacks into clean data
# config: Full experiment configuration (uses 'synthetic' section)
# clean_data: Clean authentication events
def inject_attacks(
    config: Dict[str, Any],
    clean_data: pd.DataFrame
) -> pd.DataFrame:
    synthetic_config = config.get('synthetic', {})
    
    if not synthetic_config:
        logger.warning("No 'synthetic' config found.")

        # Add required columns
        clean_data['is_attack'] = False
        clean_data['burst_id'] = pd.NA
        clean_data['scenario_type'] = pd.NA
        clean_data['burst_id'] = clean_data['burst_id'].astype('Int64')
        return clean_data
    
    injector = AttackInjector(synthetic_config, clean_data)
    return injector.inject_all()
