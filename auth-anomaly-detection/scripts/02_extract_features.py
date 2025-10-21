"""
Extract features from authentication events

1. Loads clean event data (train/cal/test slices)
2. Computes rolling window features:
   - fail_count_60s: Failures in last 60 seconds (per source)
   - fail_count_300s: Failures in last 300 seconds (per source)
   - user_fail_count_60s: Failures in last 60 seconds (per user)
   - user_fail_count_300s: Failures in last 300 seconds (per user)
3. Adds temporal features:
   - hour: Hour of day (0-23)
   - is_failure: Boolean flag
4. Saves enriched data back to parquet
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
import argparse
import json
from datetime import timedelta

def compute_rolling_fail_counts(df, entity_col, window_seconds):
    print(f"Computing {window_seconds}s window for {entity_col}")
    
    # Prepare data
    df_work = df[[entity_col, 'timestamp', 'is_failure']].copy()
    df_work['row_idx'] = np.arange(len(df))
    
    # Get only failures for counting
    failures = df_work[df_work['is_failure'] == True][[entity_col, 'timestamp', 'row_idx']].copy()
    failures['is_fail'] = 1
    
    # For each row, count failures in the past window_seconds
    result = np.zeros(len(df), dtype=np.int32)
    
    for entity in df_work[entity_col].unique():
        entity_mask = df_work[entity_col] == entity
        entity_df = df_work[entity_mask].copy().sort_values('timestamp')  # Sort within group
        entity_failures = failures[failures[entity_col] == entity].copy()
        
        if len(entity_failures) == 0:
            continue

        for idx, row in entity_df.iterrows():
            ts = row['timestamp']
            window_start = ts - pd.Timedelta(seconds=window_seconds)
            
            # Count failures in window
            count = ((entity_failures['timestamp'] >= window_start) & 
                     (entity_failures['timestamp'] < ts)).sum()
            
            result[row['row_idx']] = count
    
    return pd.Series(result, index=df.index, dtype=int)


def extract_features(df, slice_name):
    print(f"\n  Processing {slice_name}: {len(df):,} events")
    
    if df['timestamp'].dt.tz is None:
        print("Timestamps not tz-aware, localizing to UTC...")
        df['timestamp'] = df['timestamp'].dt.tz_localize('UTC')
    
    # Ensure sorted by timestamp (critical for rolling)
    if not df['timestamp'].is_monotonic_increasing:
        print("    Sorting by timestamp...")
        df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Add is_failure flag
    df['is_failure'] = (df['event_type'] == 'FailedLogin')
    print(f"    Failure rate: {df['is_failure'].mean()*100:.2f}%")
    
    # Add hour feature
    df['hour'] = df['timestamp'].dt.hour
    
    # Compute rolling fail counts per source
    df['fail_count_60s'] = compute_rolling_fail_counts(df, 'src_ip', 60)
    df['fail_count_300s'] = compute_rolling_fail_counts(df, 'src_ip', 300)
    
    # Compute rolling fail counts per user
    df['user_fail_count_60s'] = compute_rolling_fail_counts(df, 'user', 60)
    df['user_fail_count_300s'] = compute_rolling_fail_counts(df, 'user', 300)

    # Add minute feature
    df['minute'] = df['timestamp'].dt.minute
    # Add day of week feature
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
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
    
    # Temporal encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Extract features from clean event data')
    parser.add_argument('--input-dir', type=str, default='data/interim',
                       help='Directory containing clean parquet files')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory (default: same as input-dir)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("STEP 2: EXTRACT FEATURES")
    print("="*60)
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir) if args.output_dir else input_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load manifest to get metadata
    manifest_path = input_dir / 'data_manifest.json'
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        print(f"\n[1/4] Loaded manifest from {manifest_path}")
    else:
        print(f"\nWarning: No manifest found at {manifest_path}")
        manifest = None
    
    # Process each slice
    slices = [
        ('train', 'train_clean.parquet'),
        ('calibration', 'calibration_clean.parquet'),
        ('test', 'test_baseline_clean.parquet')
    ]
    
    for slice_name, filename in slices:
        input_path = input_dir / filename
        
        if not input_path.exists():
            print(f"\{input_path} not found")
            return 1
        
        print(f"\n[{slice_name.upper()}] Loading {input_path}")
        df = pd.read_parquet(input_path)
        
        df_features = extract_features(df, slice_name)
        
        output_path = output_dir / filename.replace('_clean', '_features')
        df_features.to_parquet(output_path, index=False, compression='snappy')
        print(f"Saved to {output_path} (snappy compressed)")
    
    print("\n" + "="*60)
    print("FEATURE EXTRACTION COMPLETE")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code if exit_code else 0)

