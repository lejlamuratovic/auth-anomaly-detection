#!/usr/bin/env python3
"""
Evaluate all detectors on all test scenarios.

Produces comprehensive comparison of rule-based vs ML detectors
across different attack types.
"""

import sys
import json
import pickle
import joblib
import pandas as pd
import numpy as np
import platform
import sklearn
import random
import time
from pathlib import Path
from datetime import timedelta
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from authdet.detectors.rules import PerSourceRateDetector, PerUserRateDetector
from authdet.detectors.ml import ImprovedIsolationForestDetector


def load_calibrated_detectors():
    print("Loading calibrated detectors")
    
    cal_json_path = Path("data/models/calibration_results.json")
    ml_model_path = Path("data/models/improved_isolation_forest.pkl")
    
    if not cal_json_path.exists():
        raise FileNotFoundError(f"Calibration results not found: {cal_json_path}")
    
    with open(cal_json_path, 'r') as f:
        cal_results = json.load(f)
    
    detectors = []
    
    # Rule-based detectors
    if 'per_source_rate' in cal_results:
        det = PerSourceRateDetector(
            threshold_60s=5,
            threshold_300s=10,
            name="per_source_rate"
        )
        det.set_threshold(cal_results['per_source_rate']['threshold'])
        detectors.append(det)
    
    if 'per_user_rate' in cal_results:
        det = PerUserRateDetector(
            threshold_60s=3,
            threshold_300s=8,
            name="per_user_rate"
        )
        det.set_threshold(cal_results['per_user_rate']['threshold'])
        detectors.append(det)
    
    # ML detector
    if 'improved_isolation_forest' in cal_results:
        if ml_model_path.exists():
            print(f"Loading Improved Isolation Forest from {ml_model_path}")
            det = joblib.load(str(ml_model_path))
            
            if not hasattr(det, 'is_fitted_') or not det.is_fitted_:
                raise RuntimeError("Loaded IF model is not fitted.")
            
            # Verify required features exist
            print(f"Model features: {len(det.features)} features")
            
            det.set_threshold(cal_results['improved_isolation_forest']['threshold'])
            detectors.append(det)
        else:
            print(f"ML model not found at {ml_model_path}")
    
    for det in detectors:
        if hasattr(det, 'calibrated_threshold') and det.calibrated_threshold is not None:
            print(f"{det.name}: calibrated_threshold={det.calibrated_threshold:.2f}")
        elif hasattr(det, 'threshold_'):
            print(f"{det.name}: threshold={det.threshold_:.4f}")
        else:
            print(f"{det.name}")
    
    return detectors


def calculate_event_metrics(y_true: pd.Series, y_pred: pd.Series, duration_hours: float, 
                           df: pd.DataFrame = None, contamination_buffer_seconds: int = 300) -> Dict:
    tp = int((y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())

    if df is not None and 'timestamp' in df.columns and 'burst_id' in df.columns:
        # Find all attack burst time ranges
        attack_times = df[df['is_attack']][['timestamp', 'burst_id']].copy()
        
        if len(attack_times) > 0:
            # For each burst, find its time range
            burst_ranges = []
            for burst_id in attack_times['burst_id'].unique():
                burst_events = attack_times[attack_times['burst_id'] == burst_id]
                start_time = burst_events['timestamp'].min()
                end_time = burst_events['timestamp'].max() + pd.Timedelta(seconds=contamination_buffer_seconds)
                burst_ranges.append((start_time, end_time))
            
            # Mark clean events as "contaminated" if they fall within burst ranges
            clean_events = df[~df['is_attack']].copy()
            clean_events['contaminated'] = False
            
            for start, end in burst_ranges:
                mask = (clean_events['timestamp'] >= start) & (clean_events['timestamp'] <= end)
                clean_events.loc[mask, 'contaminated'] = True
            
            # FP = predictions on uncontaminated clean events
            uncontaminated_mask = clean_events.index[~clean_events['contaminated']]
            fp_uncontaminated = int(y_pred.loc[uncontaminated_mask].sum())
            
            # Also track contaminated FPs separately
            contaminated_mask = clean_events.index[clean_events['contaminated']]
            fp_contaminated = int(y_pred.loc[contaminated_mask].sum())
            
            fp = fp_uncontaminated
            fp_total = fp_uncontaminated + fp_contaminated
        else:
            # No attacks, all FPs are uncontaminated
            fp = int((~y_true & y_pred).sum())
            fp_total = fp
            fp_contaminated = 0
    else:
        # No contamination filtering
        fp = int((~y_true & y_pred).sum())
        fp_total = fp
        fp_contaminated = 0
    
    # Rates
    precision = tp / (tp + fp_total) if (tp + fp_total) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # False positive rate per hour (using uncontaminated FPs)
    fp_per_hour = fp / duration_hours if duration_hours > 0 else 0.0
    
    return {
        'tp': tp,
        'fp': fp,
        'fp_contaminated': fp_contaminated,
        'fp_total': fp_total,
        'fn': fn,
        'tn': tn,
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'fp_per_hour': float(fp_per_hour),
        'total_attacks': int(y_true.sum()),
        'total_clean': int((~y_true).sum())
    }


def calculate_burst_metrics(df: pd.DataFrame, y_pred: pd.Series) -> Dict:
    """Calculate burst-level metrics."""
    
    # Get all attack bursts
    attack_events = df[df['is_attack']].copy()
    
    if len(attack_events) == 0:
        return {
            'total_bursts': 0,
            'bursts_detected': 0,
            'burst_recall': 0.0,
            'ttfa_median_seconds': None,
            'ttfa_mean_seconds': None
        }
    
    bursts = attack_events.groupby('burst_id')
    total_bursts = len(bursts)
    
    bursts_detected = 0
    ttfa_list = []
    
    for burst_id, burst_df in bursts:
        burst_indices = burst_df.index
        burst_preds = y_pred.loc[burst_indices]
        
        # Check if burst was detected
        if burst_preds.any():
            bursts_detected += 1
            
            # Calculate time to first alert
            alert_indices = burst_preds.index[burst_preds.values]
            if len(alert_indices) > 0:
                first_alert_idx = alert_indices[0]
                burst_start_time = burst_df['timestamp'].min()
                alert_time = df.loc[first_alert_idx, 'timestamp']
                ttfa = (alert_time - burst_start_time).total_seconds()
                ttfa_list.append(ttfa)
    
    burst_recall = bursts_detected / total_bursts if total_bursts > 0 else 0.0
    
    return {
        'total_bursts': int(total_bursts),
        'bursts_detected': int(bursts_detected),
        'burst_recall': float(burst_recall),
        'ttfa_median_seconds': float(np.median(ttfa_list)) if ttfa_list else None,
        'ttfa_mean_seconds': float(np.mean(ttfa_list)) if ttfa_list else None,
        'ttfa_list': [float(x) for x in ttfa_list]
    }


def evaluate_on_scenario(detectors: List, scenario_name: str, scenario_path: Path) -> Dict:
    print(f"\nEVALUATING: {scenario_name.upper()}")
    print(f"{'='*60}")
    
    print(f"Loading scenario from {scenario_path}")
    df = pd.read_parquet(scenario_path)
    
    REQUIRED = {'timestamp', 'is_attack', 'burst_id'}
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"{scenario_name}: missing required columns: {missing}")
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)

    duration_hours = max(1e-9, (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600)
    
    print(f"Total events: {len(df):,}")
    print(f"Attack events: {df['is_attack'].sum():,} ({df['is_attack'].mean()*100:.2f}%)")
    print(f"Attack bursts: {df['burst_id'].nunique()}")
    print(f"Duration: {duration_hours:.2f} hours")
    print()
    
    y_true = df['is_attack']
    
    results = {
        'scenario_name': scenario_name,
        'total_events': len(df),
        'attack_events': int(y_true.sum()),
        'clean_events': int((~y_true).sum()),
        'attack_bursts': int(df['burst_id'].nunique()),
        'duration_hours': float(duration_hours),
        'detectors': {}
    }
    
    # Evaluate each detector
    for detector in detectors:
        print(f"Evaluating {detector.name}...")
        
        # Feature validation for ML detectors
        if isinstance(detector, ImprovedIsolationForestDetector):
            missing_feats = set(detector.features) - set(df.columns)
            if missing_feats:
                raise ValueError(f"{detector.name}: scenario missing features: {missing_feats}")
        
        # Fit rule-based detectors on the scenario data 
        # ML detectors are pre-trained and should NOT be refitted
        from authdet.detectors.rules import PerSourceRateDetector, PerUserRateDetector
        if isinstance(detector, (PerSourceRateDetector, PerUserRateDetector)):
            detector.fit(df)
        
        # Get predictions with safety checks
        start_time = time.perf_counter()
        y_pred = detector.predict(df)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        
        y_pred = pd.Series(y_pred, index=df.index).astype(bool)
        
        # Calculate metrics
        event_metrics = calculate_event_metrics(y_true, y_pred, duration_hours, df=df)
        burst_metrics = calculate_burst_metrics(df, y_pred)
        
        # Combine results
        detector_results = {
            'detector_name': detector.name,
            'event_metrics': event_metrics,
            'burst_metrics': burst_metrics,
            'runtime_ms': float(elapsed_ms)
        }
        
        results['detectors'][detector.name] = detector_results
        
        # Print summary
        print(f"Precision: {event_metrics['precision']:.1%}, "
              f"Recall: {event_metrics['recall']:.1%}, "
              f"F1: {event_metrics['f1']:.1%}")
        print(f"FP/h: {event_metrics['fp_per_hour']:.2f} (clean), "
              f"{event_metrics['fp_total']} total FPs ({event_metrics['fp_contaminated']} contaminated)")
        print(f"Bursts: {burst_metrics['bursts_detected']}/{burst_metrics['total_bursts']}", end="")
        if burst_metrics['ttfa_median_seconds'] is not None:
            print(f", TTFA median: {burst_metrics['ttfa_median_seconds']:.1f}s")
        else:
            print()
    
    return results


def generate_summary_report(all_results: Dict, output_dir: Path):
    print("\nSUMMARY: DETECTOR COMPARISON ACROSS SCENARIOS")
    print("="*60)
    
    scenario_names = list(all_results.keys())
    detector_names = list(all_results[scenario_names[0]]['detectors'].keys())
    
    # Print event-level metrics
    print("\n" + "-"*60)
    print("EVENT-LEVEL METRICS")
    print("-"*60)
    
    print(f"\n{'Detector':<20} | {'Scenario':<20} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FP/h':>6}")
    print("-" * 80)
    
    for det_name in detector_names:
        for i, scenario in enumerate(scenario_names):
            metrics = all_results[scenario]['detectors'][det_name]['event_metrics']
            
            det_display = det_name if i == 0 else ""
            
            print(f"{det_display:<20} | {scenario:<20} | "
                  f"{metrics['precision']:>5.1%} | "
                  f"{metrics['recall']:>5.1%} | "
                  f"{metrics['f1']:>5.1%} | "
                  f"{metrics['fp_per_hour']:>6.2f}")
        print()
    
    # Print burst-level metrics
    print("-"*60)
    print("BURST-LEVEL METRICS")
    print("-"*60)
    
    print(f"\n{'Detector':<20} | {'Scenario':<20} | {'Detected':>10} | {'Recall':>6} | {'TTFA (s)':>9}")
    print("-" * 80)
    
    for det_name in detector_names:
        for i, scenario in enumerate(scenario_names):
            metrics = all_results[scenario]['detectors'][det_name]['burst_metrics']
            
            det_display = det_name if i == 0 else ""
            detected_str = f"{metrics['bursts_detected']}/{metrics['total_bursts']}"
            ttfa_str = f"{metrics['ttfa_median_seconds']:.1f}" if metrics['ttfa_median_seconds'] is not None else "N/A"
            
            print(f"{det_display:<20} | {scenario:<20} | "
                  f"{detected_str:>10} | "
                  f"{metrics['burst_recall']:>5.1%} | "
                  f"{ttfa_str:>9}")
        print()
    
    # Summary insights
    print("-"*60)
    print("KEY INSIGHTS")
    print("-"*60)
    
    # Find best detector per scenario
    print("\nBest F1-Score per Scenario:")
    for scenario in scenario_names:
        best_det = max(
            all_results[scenario]['detectors'].items(),
            key=lambda x: x[1]['event_metrics']['f1']
        )
        f1 = best_det[1]['event_metrics']['f1']
        print(f"  {scenario:<20}: {best_det[0]} (F1={f1:.1%})")
    
    # Find detector with lowest FP/h
    print("\nLowest False Positive Rate per Scenario:")
    for scenario in scenario_names:
        best_det = min(
            all_results[scenario]['detectors'].items(),
            key=lambda x: x[1]['event_metrics']['fp_per_hour']
        )
        fp_h = best_det[1]['event_metrics']['fp_per_hour']
        print(f"{scenario:<20}: {best_det[0]} (FP/h={fp_h:.2f})")
    
    # Find fastest detector (lowest TTFA)
    print("\nFastest Detection (lowest TTFA) per Scenario:")
    for scenario in scenario_names:
        valid_dets = [
            (name, det['burst_metrics']['ttfa_median_seconds'])
            for name, det in all_results[scenario]['detectors'].items()
            if det['burst_metrics']['ttfa_median_seconds'] is not None
        ]
        
        if valid_dets:
            best_det = min(valid_dets, key=lambda x: x[1])
            print(f"{scenario:<20}: {best_det[0]} (TTFA={best_det[1]:.1f}s)")
        else:
            print(f"{scenario:<20}: N/A")


def save_detailed_results(all_results: Dict, output_dir: Path):
    output_file = output_dir / "evaluation_results.json"
    
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


def main():
    # Set reproducibility seeds
    np.random.seed(42)
    random.seed(42)
    
    print("="*60)
    print("STEP 6: EVALUATE DETECTORS ON TEST SCENARIOS")
    print("="*60)
    print(f"Python {platform.python_version()} | pandas {pd.__version__} | numpy {np.__version__} | sklearn {sklearn.__version__}")
    print(f"Random seeds: numpy=42, random=42")
    print("="*60)
    print()
    
    # Setup paths
    scenarios_dir = Path("data/test_scenarios")
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load detectors
    print("Loading detectors")
    detectors = load_calibrated_detectors()
    print(f"Loaded {len(detectors)} detectors")
    
    # Find all test scenarios
    print("\nFinding test scenarios")
    scenario_files = sorted(scenarios_dir.glob("test_*_features.parquet"))
    
    if not scenario_files:
        print(f"No test scenarios found in {scenarios_dir}")
        return 1
    
    scenario_names = [f.stem.replace('test_', '').replace('_features', '') for f in scenario_files]
    
    print(f"Found {len(scenario_files)} scenarios:")
    for name in scenario_names:
        print(f"    - {name}")
    
    # Evaluate all scenarios
    print("\nRunning evaluation")
    
    all_results = {}
    
    for scenario_name, scenario_file in zip(scenario_names, scenario_files):
        results = evaluate_on_scenario(detectors, scenario_name, scenario_file)
        all_results[scenario_name] = results
    
    # Generate summary
    generate_summary_report(all_results, output_dir)
    
    # Save detailed results
    save_detailed_results(all_results, output_dir)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

