#!/usr/bin/env python3
"""
Calibrate detector thresholds to achieve target FP/h

This script calibrates all detectors on clean calibration data
to achieve a consistent false positive rate
"""

import sys
import json
import pickle
import copy
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import hmean

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from authdet.detectors.rules import PerSourceRateDetector, PerUserRateDetector
from authdet.detectors.ml import ImprovedIsolationForestDetector


def calibrate_detector(detector, df: pd.DataFrame, target_fp_per_hour: float = 20.0):
    # Only fit rule-based detectors
    from authdet.detectors.rules import PerSourceRateDetector, PerUserRateDetector
    if isinstance(detector, (PerSourceRateDetector, PerUserRateDetector)):
        detector.fit(df)
    
    # For IF, use its own calibrate_threshold() method
    if hasattr(detector, 'calibrate_threshold'):
        print(f"\n[{detector.name}]")
        threshold = detector.calibrate_threshold(df, target_fp_per_hour)
        preds = detector.predict(df)
        time_span = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600.0
        actual_fps = int(preds.sum())
        actual_fp_per_hour = actual_fps / time_span
        
        print(f"Time span: {time_span:.2f} hours")
        print(f"Target FPs: {int(target_fp_per_hour * time_span)} ({target_fp_per_hour} FP/hour × {time_span:.2f}h)")
        print(f"Total events: {len(df):,}")
        print(f"Calibrated threshold: {threshold:.2f}")
        print(f"Actual FPs: {actual_fps} ({actual_fp_per_hour:.2f} FP/hour)")
        print(f"FP rate: {actual_fps/len(df)*100:.3f}%")
        
        return {
            'detector_name': detector.name,
            'threshold': float(threshold),
            'target_fp_per_hour': target_fp_per_hour,
            'actual_fp_per_hour': float(actual_fp_per_hour),
            'total_events': len(df),
            'time_span_hours': float(time_span),
            'target_fps': int(target_fp_per_hour * time_span),
            'actual_fps': actual_fps
        }
    
    # For other detectors, use score-based calibration
    scores = detector.get_decision_scores(df)
    
    # Calculate time span
    time_span = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600.0  # hours
    
    # Calculate target number of FPs
    target_fps = int(target_fp_per_hour * time_span)
    
    print(f"\n[{detector.name}]")
    print(f"  Time span: {time_span:.2f} hours")
    print(f"  Target FPs: {target_fps} ({target_fp_per_hour} FP/hour × {time_span:.2f}h)")
    print(f"  Total events: {len(df):,}")
    
    # Find threshold that yields target_fps
    sorted_scores = np.sort(scores)[::-1]
    
    if target_fps >= len(sorted_scores):
        threshold = 0.0
        print(f"Target FPs >= total events, using threshold=0")
    else:
        threshold = sorted_scores[target_fps]
        print(f"  Calibrated threshold: {threshold:.2f}")
    
    # Verify calibration
    predictions = (scores > threshold).astype(int)
    actual_fps = predictions.sum()
    actual_fp_per_hour = actual_fps / time_span
    
    print(f"Actual FPs: {actual_fps} ({actual_fp_per_hour:.2f} FP/hour)")
    print(f"FP rate: {100 * actual_fps / len(df):.3f}%")
    
    # Store calibration info
    calibration = {
        'detector_name': detector.name,
        'threshold': float(threshold),
        'target_fp_per_hour': target_fp_per_hour,
        'actual_fp_per_hour': float(actual_fp_per_hour),
        'total_events': len(df),
        'time_span_hours': float(time_span),
        'target_fps': target_fps,
        'actual_fps': int(actual_fps),
        'original_params': detector.get_params()
    }
    
    return calibration


def main():
    """Calibrate all detectors using multi-slice approach for stability."""
    print("=" * 60)
    print("STEP 3: CALIBRATE DETECTORS (MULTI-SLICE)")
    print("=" * 60)
    
    # Configuration
    target_fp_per_hour = 20.0
    num_slices = 3
    output_dir = Path("data/models")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Different targets for different detector types
    detector_targets = {
        "per_source_rate": 20.0,
        "per_user_rate": 20.0,
        "improved_isolation_forest": 15.0
    }
    
    # Load calibration data
    cal_path = Path("data/interim/calibration_features.parquet")
    print(f"\n[1/5] Loading calibration data from {cal_path}...")
    
    if not cal_path.exists():
        print(f"Calibration data not found: {cal_path}")
        return 1
    
    df_cal = pd.read_parquet(cal_path)
    print(f"Loaded {len(df_cal):,} events")
    
    df_cal = df_cal.sort_values('timestamp').reset_index(drop=True)
    print(f"Sorted by timestamp")
    
    manifest_path = Path("data/interim/data_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    
    cal_hours = manifest['calibration']['hours']
    print(f"Calibration window: {cal_hours:.2f} hours")
    print(f"Expected FPs for targets: {dict((k, int(v * cal_hours)) for k, v in detector_targets.items())}")
    
    # Create non-overlapping slices for stability testing
    print(f"\n[2/5] Creating {num_slices} non-overlapping calibration slices...")
    slices = []
    slice_size = len(df_cal) // num_slices
    for i in range(num_slices):
        start_idx = i * slice_size
        end_idx = (i + 1) * slice_size if i < num_slices - 1 else len(df_cal)
        slice_df = df_cal.iloc[start_idx:end_idx].copy()
        slice_hours = (slice_df['timestamp'].max() - slice_df['timestamp'].min()).total_seconds() / 3600.0
        print(f"  ✓ Slice {i+1}: {len(slice_df):,} events, {slice_hours:.2f} hours")
        slices.append(slice_df)
    
    # Initialize detectors
    print(f"\n[3/5] Loading detectors...")
    
    # Rule-based detectors
    detectors = [
        PerSourceRateDetector(threshold_60s=5, threshold_300s=10, name="per_source_rate"),
        PerUserRateDetector(threshold_60s=3, threshold_300s=8, name="per_user_rate"),
    ]
    
    # ML detector
    ml_model_path = Path("data/models/improved_isolation_forest.pkl")
    if ml_model_path.exists():
        print(f"Loading Improved Isolation Forest from {ml_model_path}")
        import joblib
        improved_detector = joblib.load(str(ml_model_path))
        detectors.append(improved_detector)
    else:
        print(f"Improved Isolation Forest model not found at {ml_model_path}")
    
    print(f"Loaded {len(detectors)} detectors")
    
    # Calibrate all detectors on multiple slices
    print(f"\n[4/5] Calibrating detectors on {num_slices} slices...")
    
    calibrations = {}
    
    for detector in detectors:
        detector_target = detector_targets.get(detector.name, target_fp_per_hour)
        print(f"\n[{detector.name}] (target: {detector_target} FP/hour)")
        thresholds = []
        slice_results = []
        
        for i, slice_df in enumerate(slices):
            print(f"  Slice {i+1}...", end=" ")
            # Clone detector to avoid state bleed between slices
            det = copy.deepcopy(detector)
            calibration = calibrate_detector(det, slice_df, detector_target)
            thresholds.append(calibration['threshold'])
            slice_results.append(calibration)
            print(f"threshold={calibration['threshold']:.6f}, FP/h={calibration['actual_fp_per_hour']:.2f}")
        
        # Use robust threshold aggregation for stability
        # Filter out extreme outliers and use median for IF detector
        if detector.name == "improved_isolation_forest":
            # For IF detector, use median to avoid extreme values
            # Filter out thresholds that are more than 10x smaller than median
            median_thresh = float(np.median(thresholds))
            valid_thresholds = [t for t in thresholds if t >= median_thresh / 10]
            
            if len(valid_thresholds) >= 2:
                final_threshold = float(np.median(valid_thresholds))
                aggregation_method = "median (outlier_filtered)"
                print(f"{len(thresholds) - len(valid_thresholds)} outlier thresholds filtered")
            else:
                final_threshold = median_thresh
                aggregation_method = "median (unfiltered)"
                print(f"Too many outliers, using median of all")
        else:
            # For rule-based detectors use harmonic mean
            valid_thresholds = [t for t in thresholds if t > 1e-10]
            
            if len(valid_thresholds) > 0 and len(valid_thresholds) == len(thresholds):
                final_threshold = float(hmean(valid_thresholds))
                aggregation_method = "harmonic_mean"
            elif len(valid_thresholds) > 0:
                final_threshold = float(np.median(valid_thresholds))
                aggregation_method = "median (filtered)"
                print(f"{len(thresholds) - len(valid_thresholds)} near-zero thresholds filtered")
            else:
                final_threshold = float(np.median(thresholds))
                aggregation_method = "median (unfiltered)"
                print(f"All thresholds near-zero, using median")
        
        threshold_std = float(np.std(thresholds))
        threshold_drift = (threshold_std / final_threshold * 100) if final_threshold > 0 else 0
        
        print(f"{aggregation_method.capitalize()} threshold: {final_threshold:.6f}")
        print(f"Threshold std: {threshold_std:.6f} ({threshold_drift:.1f}% drift)")
        print(f"Threshold range: [{min(thresholds):.6f}, {max(thresholds):.6f}]")
        
        # Set detector to use aggregated threshold
        detector.set_threshold(final_threshold)
        
        # Re-fit rule-based detectors
        if isinstance(detector, (PerSourceRateDetector, PerUserRateDetector)):
            detector.fit(df_cal)
        
        # Test median threshold
        preds = detector.predict(df_cal)
        actual_fps = int(preds.sum())
        actual_fp_per_hour = actual_fps / cal_hours
        
        print(f"Final FP/h: {actual_fp_per_hour:.2f}")
        
        calibrations[detector.name] = {
            'detector_name': detector.name,
            'threshold': final_threshold,
            'threshold_aggregation_method': aggregation_method,
            'threshold_std': threshold_std,
            'threshold_drift_pct': threshold_drift,
            'threshold_range': [float(min(thresholds)), float(max(thresholds))],
            'target_fp_per_hour': detector_target,
            'actual_fp_per_hour': actual_fp_per_hour,
            'time_span_hours': cal_hours,
            'actual_fps': actual_fps,
            'slice_results': slice_results
        }
    
    # Save calibration results
    print(f"\n[5/5] Saving calibration results...")
    
    output_file = output_dir / "calibration_results.json"
    with open(output_file, 'w') as f:
        json.dump(calibrations, f, indent=2)
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
