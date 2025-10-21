"""
Prepare data slices for training, calibration, and testing

1. Loads LANL authentication data
2. Cleans and validates it
3. Splits into three slices:
   - Training: For training Isolation Forest
   - Calibration: For threshold tuning (target FP/h)
   - Test baseline: Clean 4h window for injecting attacks
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import argparse
import json
from datetime import timedelta

from authdet.config import load_config
from authdet.io.loaders import load_dataset
from authdet.preprocessing.clean import clean_dataset

def main():
    parser = argparse.ArgumentParser(description='Prepare train/cal/test data slices')
    parser.add_argument('--config', type=str, default='configs/experiment.yaml',
                       help='Path to experiment config')
    parser.add_argument('--nrows', type=int, default=None,
                       help='Limit rows for testing (None = all data)')
    parser.add_argument('--output-dir', type=str, default='data/interim',
                       help='Output directory for slices')
    parser.add_argument('--train-hours', type=float, default=8.0,
                       help='Training slice duration in hours (default: 8)')
    parser.add_argument('--cal-hours', type=float, default=6.0,
                       help='Calibration slice duration in hours (default: 6)')
    parser.add_argument('--test-hours', type=float, default=4.0,
                       help='Test slice duration in hours (default: 4)')
    parser.add_argument('--min-events', type=int, default=1000,
                       help='Minimum events per slice (default: 1000)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("STEP 1: PREPARE DATA SLICES")
    print("="*60)
    
    # Load configuration
    print("\n[1/5] Loading configuration...")
    cfg = load_config(args.config)
    print(f"Loaded config: {cfg.project_name}")
    
    # Load raw data
    print(f"\n[2/5] Loading LANL data from {cfg.dataset.path_raw}...")
    if args.nrows:
        print(f"(Limited to {args.nrows:,} rows for testing)")
    
    df_raw = load_dataset(cfg.dataset.model_dump(), nrows=args.nrows)
    print(f"Loaded {len(df_raw):,} raw events")
    print(f"Time range: {df_raw['timestamp'].min()} to {df_raw['timestamp'].max()}")
    
    # 3. Clean data
    print(f"\n[3/5] Cleaning data...")
    df_clean, quality_report = clean_dataset(df_raw, cfg.dataset.model_dump())
    print(f"Cleaned {len(df_clean):,} events ({len(df_clean)/len(df_raw)*100:.1f}% retained)")
    print(f"Unique users: {df_clean['user'].nunique():,}")
    print(f"Unique IPs/Computers: {df_clean['src_ip'].nunique():,}")
    
    # Ensure timezone-aware timestamps
    if df_clean['timestamp'].dt.tz is None:
        print("Timestamps not tz-aware, localizing to UTC...")
        df_clean['timestamp'] = df_clean['timestamp'].dt.tz_localize('UTC')
    else:
        print(f"Timestamps are tz-aware ({df_clean['timestamp'].dt.tz})")
    
    # 4. Split into slices by time
    print(f"\n[4/5] Splitting into time-based slices...")
    
    # Sort by timestamp
    df_clean = df_clean.sort_values('timestamp').reset_index(drop=True)
    
    # Get time range
    start_time = df_clean['timestamp'].min()
    end_time = df_clean['timestamp'].max()
    total_duration = (end_time - start_time).total_seconds() / 3600  # hours
    
    print(f"Total duration: {total_duration:.1f} hours")
    
    # Use CLI-provided hours or adjust based on available data
    train_hours = args.train_hours
    cal_hours = args.cal_hours
    test_hours = args.test_hours
    
    total_requested = train_hours + cal_hours + test_hours
    
    if total_duration < total_requested:
        print(f"Limited data ({total_duration:.1f}h < {total_requested:.1f}h requested)")
        ratio = total_duration / total_requested * 0.95
        train_hours = train_hours * ratio
        cal_hours = cal_hours * ratio
        test_hours = test_hours * ratio
        print(f"Adjusted: train={train_hours:.1f}h, cal={cal_hours:.1f}h, test={test_hours:.1f}h")
    
    # Warning if nrows truncated the data
    if args.nrows:
        estimated_full_duration = total_duration * (len(df_raw) / args.nrows)
        if estimated_full_duration > total_requested:
            print(f"--nrows={args.nrows} limited data to {total_duration:.1f}h")
            print(f"Full dataset likely has ~{estimated_full_duration:.1f}h available")
    
    # Calculate time boundaries
    train_start = start_time
    train_end = train_start + timedelta(hours=train_hours)
    
    cal_start = train_end
    cal_end = cal_start + timedelta(hours=cal_hours)
    
    test_start = cal_end
    test_end = test_start + timedelta(hours=test_hours)
    
    # Split dataframes
    df_train = df_clean[
        (df_clean['timestamp'] >= train_start) & 
        (df_clean['timestamp'] < train_end)
    ].copy()
    
    df_cal = df_clean[
        (df_clean['timestamp'] >= cal_start) & 
        (df_clean['timestamp'] < cal_end)
    ].copy()
    
    df_test = df_clean[
        (df_clean['timestamp'] >= test_start) & 
        (df_clean['timestamp'] < test_end)
    ].copy()
    
    # Calculate actual durations (may differ slightly from requested)
    actual_train_hours = (train_end - train_start).total_seconds() / 3600
    actual_cal_hours = (cal_end - cal_start).total_seconds() / 3600
    actual_test_hours = (test_end - test_start).total_seconds() / 3600
    
    # Calculate failure rates
    train_fail_rate = (df_train['event_type'] == 'FailedLogin').mean() * 100
    cal_fail_rate = (df_cal['event_type'] == 'FailedLogin').mean() * 100
    test_fail_rate = (df_test['event_type'] == 'FailedLogin').mean() * 100
    
    print(f"\nTRAINING slice: {len(df_train):,} events ({actual_train_hours:.2f}h)")
    print(f"Time: {train_start} to {train_end}")
    print(f"Failure rate: {train_fail_rate:.1f}%")
    
    print(f"\nCALIBRATION slice: {len(df_cal):,} events ({actual_cal_hours:.2f}h)")
    print(f"Time: {cal_start} to {cal_end}")
    print(f"Failure rate: {cal_fail_rate:.1f}%")
    
    print(f"\nTEST BASELINE slice: {len(df_test):,} events ({actual_test_hours:.2f}h)")
    print(f"Time: {test_start} to {test_end}")
    print(f"Failure rate: {test_fail_rate:.1f}%")
    
    # Guard against too-small slices
    min_events = args.min_events
    if len(df_train) < min_events:
        print(f"\nTraining slice too small ({len(df_train)} < {min_events} events)")
        print(f"Try: --nrows with larger value or --train-hours with smaller value")
        return 1
    if len(df_cal) < min_events:
        print(f"\nCalibration slice too small ({len(df_cal)} < {min_events} events)")
        print(f"Try: --nrows with larger value or --cal-hours with smaller value")
        return 1
    if len(df_test) < min_events:
        print(f"\nTest slice too small ({len(df_test)} < {min_events} events)")
        print(f"Try: --nrows with larger value or --test-hours with smaller value")
        return 1
    
    print(f"\n  ✓ All slices have sufficient events (min={min_events:,})")
    
    # 5. Save slices
    print(f"\n[5/5] Saving data slices and manifest...")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save as parquet
    train_path = output_dir / 'train_clean.parquet'
    cal_path = output_dir / 'calibration_clean.parquet'
    test_path = output_dir / 'test_baseline_clean.parquet'
    
    df_train.to_parquet(train_path, index=False)
    df_cal.to_parquet(cal_path, index=False)
    df_test.to_parquet(test_path, index=False)
    
    print(f"Saved training data: {train_path}")
    print(f"Saved calibration data: {cal_path}")
    print(f"Saved test baseline: {test_path}")
    
    # Save manifest with metadata
    manifest = {
        "created_at": pd.Timestamp.now(tz='UTC').isoformat(),
        "source_file": str(cfg.dataset.path_raw),
        "total_raw_events": len(df_raw),
        "total_clean_events": len(df_clean),
        "nrows_limit": args.nrows,
        "train": {
            "file": str(train_path),
            "events": len(df_train),
            "start_time": train_start.isoformat(),
            "end_time": train_end.isoformat(),
            "hours": actual_train_hours,
            "failure_rate_pct": train_fail_rate,
            "unique_users": int(df_train['user'].nunique()),
            "unique_sources": int(df_train['src_ip'].nunique())
        },
        "calibration": {
            "file": str(cal_path),
            "events": len(df_cal),
            "start_time": cal_start.isoformat(),
            "end_time": cal_end.isoformat(),
            "hours": actual_cal_hours,
            "failure_rate_pct": cal_fail_rate,
            "unique_users": int(df_cal['user'].nunique()),
            "unique_sources": int(df_cal['src_ip'].nunique())
        },
        "test": {
            "file": str(test_path),
            "events": len(df_test),
            "start_time": test_start.isoformat(),
            "end_time": test_end.isoformat(),
            "hours": actual_test_hours,
            "failure_rate_pct": test_fail_rate,
            "unique_users": int(df_test['user'].nunique()),
            "unique_sources": int(df_test['src_ip'].nunique())
        }
    }
    
    manifest_path = output_dir / 'data_manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)
    
    print(f"Saved manifest: {manifest_path}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total events processed: {len(df_clean):,}")
    print(f"\nData splits:")
    print(f"Training: {len(df_train):,} events ({actual_train_hours:.2f}h, {train_fail_rate:.1f}% fail)")
    print(f"Train Isolation Forest on normal behavior")
    print(f"Calibration: {len(df_cal):,} events ({actual_cal_hours:.2f}h, {cal_fail_rate:.1f}% fail)")
    print(f"Tune thresholds to target FP/h=5")
    print(f"Test: {len(df_test):,} events ({actual_test_hours:.2f}h, {test_fail_rate:.1f}% fail)")
    print(f"Inject attacks & evaluate")

    print(f"Location: {manifest_path}")
    
    print("\nData preparation complete!")
    print("="*60)
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code if exit_code else 0)
