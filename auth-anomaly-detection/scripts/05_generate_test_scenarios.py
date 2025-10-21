"""
Generate synthetic test scenarios with attacks.

Creates separate test files for each attack type:
- Password spray
- Credential stuffing  
- Low and slow

Each scenario gets its own file with features extracted.
"""

import sys
import json
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from authdet.synthetic.injector import AttackInjector


def extract_features_for_scenario(df: pd.DataFrame, scenario_name: str) -> pd.DataFrame:

    from datetime import timedelta
    
    print(f"Extracting features for {scenario_name}...")
    
    if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='coerce')
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Add is_failure flag
    df['is_failure'] = (df['event_type'] == 'FailedLogin')
    
    # Add basic temporal features
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Compute rolling failure counts
    print(f"Computing per-source failure counts...")
    df = compute_rolling_fail_counts(df, 'src_ip', 60, 'fail_count_60s')
    df = compute_rolling_fail_counts(df, 'src_ip', 300, 'fail_count_300s')
    
    print(f"Computing per-user failure counts...")
    df = compute_rolling_fail_counts(df, 'user', 60, 'user_fail_count_60s')
    df = compute_rolling_fail_counts(df, 'user', 300, 'user_fail_count_300s')
    
    # Failure pattern features
    df['failure_intensity_60s'] = df['fail_count_60s'] / (df['fail_count_60s'] + 1)
    df['failure_intensity_300s'] = df['fail_count_300s'] / (df['fail_count_300s'] + 1)
    
    # Relative failure rates
    df['user_failure_rate_60s'] = df['fail_count_60s'] / (df['user_fail_count_60s'] + 1)
    df['user_failure_rate_300s'] = df['fail_count_300s'] / (df['user_fail_count_300s'] + 1)
    
    # Burst indicators - per source
    df['is_consecutive_failure'] = (
        df.sort_values('timestamp')
          .groupby('src_ip')['is_failure']
          .apply(lambda s: (s & s.shift(1).fillna(False)))
          .reset_index(level=0, drop=True)
          .astype(int)
    )
    
    # Failure concentration
    df['failure_concentration_60s'] = df['fail_count_60s'] / (df['fail_count_300s'] + 1)
    df['failure_concentration_300s'] = df['fail_count_300s'] / (df['user_fail_count_300s'] + 1)
    
    # Interaction features
    df['fail_ratio_60s_300s'] = df['fail_count_60s'] / (df['fail_count_300s'] + 1)
    df['user_source_ratio_60s'] = df['user_fail_count_60s'] / (df['fail_count_60s'] + 1)
    df['user_source_ratio_300s'] = df['user_fail_count_300s'] / (df['fail_count_300s'] + 1)
    
    # Temporal encoding (cyclical)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
    
    print(f"Enhanced features extracted ({len(df.columns)} total features)")
    
    # Ensure all new features are numeric
    feature_cols = [
        'fail_count_60s','fail_count_300s','user_fail_count_60s','user_fail_count_300s',
        'failure_intensity_60s','failure_intensity_300s',
        'user_failure_rate_60s','user_failure_rate_300s',
        'is_consecutive_failure',
        'failure_concentration_60s','failure_concentration_300s',
        'fail_ratio_60s_300s','user_source_ratio_60s','user_source_ratio_300s',
        'hour','minute','day_of_week','is_weekend',
        'hour_sin','hour_cos','minute_sin','minute_cos'
    ]
    df[feature_cols] = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0.0)
    
    return df


def compute_rolling_fail_counts(df: pd.DataFrame, entity_col: str, window_seconds: int, output_col: str) -> pd.DataFrame:
    # Sort by timestamp to prevent future leakage
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    df_work = df[[entity_col, 'timestamp', 'is_failure']].copy()
    df_work['row_idx'] = np.arange(len(df))
    
    # Get only failures
    failures = df_work[df_work['is_failure'] == True][[entity_col, 'timestamp', 'row_idx']].copy()
    
    result = np.zeros(len(df), dtype=np.int32)
    
    # Process per entity
    for entity in df_work[entity_col].unique():
        entity_mask = df_work[entity_col] == entity
        entity_df = df_work[entity_mask].copy().sort_values('timestamp')  # Sort within group
        entity_failures = failures[failures[entity_col] == entity].copy()
        
        if len(entity_failures) == 0:
            continue
        
        # For each event, count failures in window
        for idx, row in entity_df.iterrows():
            ts = row['timestamp']
            window_start = ts - pd.Timedelta(seconds=window_seconds)
            
            count = ((entity_failures['timestamp'] >= window_start) & 
                     (entity_failures['timestamp'] < ts)).sum()
            
            result[row['row_idx']] = count
    
    df[output_col] = result
    return df


def generate_scenario(scenario_name: str, scenario_config: dict, clean_df: pd.DataFrame, output_dir: Path):
    print(f"\n{'='*60}")
    print(f"GENERATING: {scenario_name.upper()}")
    print(f"{'='*60}")
    
    # Create injector with just this scenario
    injector_config = {scenario_name: scenario_config}
    injector = AttackInjector(injector_config, clean_df)
    
    # Generate attacks
    print(f"[1/3] Injecting {scenario_name} attacks...")
    scenario_df = injector.inject_all()
    
    # Save raw events
    raw_path = output_dir / f"test_{scenario_name}_raw.parquet"
    scenario_df.to_parquet(raw_path, index=False, compression='snappy')
    print(f"Saved raw events to {raw_path}")
    print(f"Total events: {len(scenario_df):,}")
    print(f"Attack events: {scenario_df['is_attack'].sum():,}")
    print(f"Attack bursts: {scenario_df['burst_id'].nunique()}")
    
    # Extract features
    print(f"\n[2/3] Extracting features...")
    scenario_df = extract_features_for_scenario(scenario_df, scenario_name)
    
    # Save with features
    features_path = output_dir / f"test_{scenario_name}_features.parquet"
    scenario_df.to_parquet(features_path, index=False, compression='snappy')
    print(f"Saved features to {features_path}")
    
    # Save scenario metadata
    print(f"\n[3/3] Saving metadata...")
    metadata = {
        'scenario_name': scenario_name,
        'total_events': len(scenario_df),
        'clean_events': int((~scenario_df['is_attack']).sum()),
        'attack_events': int(scenario_df['is_attack'].sum()),
        'attack_ratio_pct': float(scenario_df['is_attack'].mean() * 100),
        'num_bursts': int(scenario_df['burst_id'].nunique()),
        'time_range': {
            'start': scenario_df['timestamp'].min().isoformat(),
            'end': scenario_df['timestamp'].max().isoformat(),
            'duration_hours': (scenario_df['timestamp'].max() - scenario_df['timestamp'].min()).total_seconds() / 3600
        },
        'config': scenario_config
    }
    
    metadata_path = output_dir / f"test_{scenario_name}_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved metadata to {metadata_path}")
    
    return metadata


def main():
    print("="*60)
    print("STEP 5: GENERATE TEST SCENARIOS")
    print("="*60)
    
    test_baseline_path = Path("data/interim/test_baseline_clean.parquet")
    output_dir = Path("data/test_scenarios")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not test_baseline_path.exists():
        print(f"Test baseline not found: {test_baseline_path}")
        return 1
    
    clean_df = pd.read_parquet(test_baseline_path)
    print(f"Loaded {len(clean_df):,} clean events")
    print(f"Time span: {(clean_df['timestamp'].max() - clean_df['timestamp'].min()).total_seconds() / 3600:.2f} hours")
    
    print(f"\n[2/4] Defining attack scenarios...")
    
    scenarios = {
        'password_spray': {
            'enabled': True,
            'count': 3,
            'rate_per_min': 5.0,
            'target_users': 100,
            'duration_min': 30,
            'source_ips': 3,
            'seed': 42
        },
        'credential_stuffing': {
            'enabled': True,
            'count': 3,
            'rate_per_min': 50.0,
            'credential_pairs': 200,
            'duration_min': 10,
            'source_ips': 10,
            'seed': 43
        },
        'low_and_slow': {
            'enabled': True,
            'count': 3,
            'rate_per_min': 1.0,
            'target_users': 10,
            'duration_min': 60,
            'source_ips': 1,
            'seed': 44
        }
    }
    
    for name, config in scenarios.items():
        print(f"{name}: {config['count']} bursts, {config['rate_per_min']} attempts/min")
    
    print(f"\n[3/4] Generating scenarios...")
    
    all_metadata = {}
    
    for scenario_name, scenario_config in scenarios.items():
        metadata = generate_scenario(scenario_name, scenario_config, clean_df, output_dir)
        all_metadata[scenario_name] = metadata
    
    # Save combined metadata
    print(f"\n[4/4] Saving combined metadata...")
    
    combined_metadata_path = output_dir / "all_scenarios_metadata.json"
    with open(combined_metadata_path, 'w') as f:
        json.dump(all_metadata, f, indent=2)
    
    print(f"Saved to {combined_metadata_path}")
    
    print("\n" + "="*60)
    print("TEST SCENARIO GENERATION COMPLETE")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
