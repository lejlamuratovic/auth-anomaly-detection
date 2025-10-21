"""
Train the improved Isolation Forest detector 
with burst-based scoring and distribution requirements.
"""

import sys
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from authdet.detectors.ml import ImprovedIsolationForestDetector


def main():
    print("="*60)
    print("STEP 4: TRAIN ML DETECTOR")
    print("="*60)
    
    # Load training data
    train_path = Path("data/interim/train_features.parquet")
    
    if not train_path.exists():
        print(f"Training data not found: {train_path}")
        return 1
    
    df_train = pd.read_parquet(train_path)
    print(f"Loaded {len(df_train):,} training events")
    print(f"Failure rate: {df_train['is_failure'].mean()*100:.2f}%")
    
    # Define features
    print("\n[2/4] Setting up improved detector...")
    basic_features = ['fail_count_60s', 'fail_count_300s', 'user_fail_count_60s', 'user_fail_count_300s', 'hour']
    enhanced_features = [
        'minute', 'day_of_week', 'is_weekend',
        'failure_intensity_60s', 'failure_intensity_300s',
        'user_failure_rate_60s', 'user_failure_rate_300s',
        'is_consecutive_failure',
        'failure_concentration_60s', 'failure_concentration_300s',
        'fail_ratio_60s_300s', 'user_source_ratio_60s', 'user_source_ratio_300s',
        'hour_sin', 'hour_cos', 'minute_sin', 'minute_cos'
    ]
    
    available_enhanced = [f for f in enhanced_features if f in df_train.columns]
    all_features = basic_features + available_enhanced
    
    print(f"Features: {len(all_features)}")
    print(f"Burst window: 5 minutes")
    print(f"Mute window: 5 minutes (IMPROVED: reduced from 10)")
    print(f"Min distribution: 2+ sources/users")
    print(f"Adaptive distribution multiplier: 1.5 (IMPROVED: more aggressive)")
    
    # Create detector
    detector = ImprovedIsolationForestDetector(
        features=all_features,
        n_estimators=200,
        contamination=0.001,
        random_state=42,
        burst_window_minutes=5,
        mute_window_minutes=5,
        min_distribution_sources=2,
        min_distribution_users=2,
        hysteresis_alpha=0.7,
        burst_dedup_window_minutes=5,
        clip_quantile=0.995,
        max_samples=2048,
        adaptive_distribution_multiplier=1.5,
        name="improved_isolation_forest"
    )
    
    # Train detector
    print(f"\n[3/4] Training detector...")
    detector.fit(df_train)
    print(f"✓ Training complete!")
    
    # Test on training data
    print(f"\n[4/4] Testing detector...")
    scores = detector.get_decision_scores(df_train)
    print(f"Score range: {scores.min():.3f} to {scores.max():.3f}")
    
    # Test burst scoring
    burst_scores = detector._compute_burst_scores(df_train, scores)
    print(f"Burst score range: {burst_scores.min():.3f} to {burst_scores.max():.3f}")
    
    # Sanity check: burst score percentiles
    burst_percentiles = np.nanpercentile(burst_scores, [50, 75, 90, 95, 99])
    print(f"Burst score percentiles: {burst_percentiles}")
    
    # Sanity check: failed logins scoring
    failed_mask = df_train['is_failure'] == True
    failed_scores = scores[failed_mask]
    print(f"Failed logins scored: {len(failed_scores):,} events")
    print(f"Failed login score range: {failed_scores.min():.3f} to {failed_scores.max():.3f}")
    
    # Check if burst scores have proper spread
    if burst_scores.max() < 0.01:
        print(f"Burst scores are very low")
    else:
        print(f"Burst scores show good spread")
    
    # Save detector
    output_dir = Path("data/models")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = output_dir / "improved_isolation_forest.pkl"
    detector.save(str(model_path))
    
    print(f"✓ Saved to {model_path}")
    
    print("\n" + "="*60)
    print("DETECTOR TRAINING COMPLETE")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
