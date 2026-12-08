"""
XGBoost Direction Model — Train on 5-min candle data.
Three Musketeers consensus: ML ensemble to capture non-linear indicator interactions.

Walk-forward validation prevents overfitting.
Saves model for production use in engine/ml_gate.py.

Usage:
    cd trading_bot && venv/bin/python -u -m backtester.xgboost_trainer
"""

import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

FEATURE_NAMES = [
    "rsi", "mean_reversion", "volume_ratio", "trend_50",
    "volatility_24h", "range_position", "roc_5", "atr_ratio",
    "hour_sin", "hour_cos", "day_of_week", "bollinger_pos", "macd_norm",
]

LOOKBACK = 288   # 24h of 5-min candles for feature computation
FORWARD = 12     # 60-min forward window for labeling


def load_candles(cache_key="sol"):
    cache_dir = Path(__file__).parent / "cache"
    path = cache_dir / f"klines_5m_{cache_key}.json"
    with open(path) as f:
        raw = json.load(f)
    # Format: [{"ts": ..., "o": ..., "h": ..., "l": ..., "c": ..., "v": ...}, ...]
    arr = np.array(
        [[c["ts"], c["o"], c["h"], c["l"], c["c"], c["v"]] for c in raw],
        dtype=np.float64,
    )
    return arr


def extract_features_for_index(close, high, low, volume, timestamps, idx):
    """Extract 13 features for a single candle at position idx."""
    price = close[idx]
    if price <= 0:
        return None

    c = close[idx - LOOKBACK:idx + 1]
    h = high[idx - LOOKBACK:idx + 1]
    l = low[idx - LOOKBACK:idx + 1]
    v = volume[idx - LOOKBACK:idx + 1]

    # 0. RSI (14-period)
    deltas = np.diff(c[-15:])
    gains = deltas[deltas > 0].sum()
    losses = -deltas[deltas < 0].sum()
    rsi = gains / (gains + losses) if (gains + losses) > 0 else 0.5

    # 1. Mean reversion (50-period SMA deviation)
    sma50 = c[-50:].mean()
    mean_rev = (price - sma50) / sma50 if sma50 > 0 else 0

    # 2. Volume ratio (current vs 288-period avg)
    avg_vol = v.mean()
    vol_ratio = v[-1] / avg_vol if avg_vol > 0 else 1.0

    # 3. Trend (50-period ROC)
    trend = (price - c[-51]) / c[-51] if c[-51] > 0 else 0

    # 4. Volatility (288-period return std)
    rets = np.diff(c) / np.where(c[:-1] > 0, c[:-1], 1e-8)
    vol = rets.std()

    # 5. Range position (288-period high/low)
    h_max, l_min = h.max(), l.min()
    span = h_max - l_min
    range_pos = (price - l_min) / span if span > 0 else 0.5

    # 6. Short-term ROC (5-period)
    roc5 = (price - c[-6]) / c[-6] if c[-6] > 0 else 0

    # 7. ATR ratio (12 vs 288)
    tr = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
    )
    atr_short = tr[-12:].mean()
    atr_long = tr.mean()
    atr_ratio = atr_short / atr_long if atr_long > 0 else 1.0

    # 8-9. Hour (cyclical encoding)
    hour = (timestamps[idx] / 3600000) % 24
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    # 10. Day of week (0=Mon, 6=Sun)
    day_epoch = int(timestamps[idx] / 86400000)
    dow = (day_epoch + 3) % 7

    # 11. Bollinger position
    sma20 = c[-20:].mean()
    std20 = c[-20:].std()
    bb_pos = (price - sma20) / (2 * std20) if std20 > 0 else 0

    # 12. MACD normalized
    sma12 = c[-12:].mean()
    sma26 = c[-26:].mean()
    macd = (sma12 - sma26) / price if price > 0 else 0

    return [rsi, mean_rev, vol_ratio, trend, vol, range_pos, roc5,
            atr_ratio, hour_sin, hour_cos, dow, bb_pos, macd]


def prepare_dataset(candles):
    """Extract features and labels for all valid candles."""
    close = candles[:, 4]
    high = candles[:, 2]
    low = candles[:, 3]
    volume = candles[:, 5]
    timestamps = candles[:, 0]
    n = len(close)

    valid_start = LOOKBACK
    valid_end = n - FORWARD
    count = valid_end - valid_start

    print(f"  Extracting features for {count:,} candles...")
    features = []
    labels = []

    for idx in range(valid_start, valid_end):
        f = extract_features_for_index(close, high, low, volume, timestamps, idx)
        if f is None:
            continue

        # Label: 1 if price went up in next 60 min
        future_close = close[idx + FORWARD]
        label = 1 if future_close > close[idx] else 0

        features.append(f)
        labels.append(label)

        done = idx - valid_start
        if done % 20000 == 0 and done > 0:
            print(f"    {done:,}/{count:,} done...")

    X = np.array(features, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    print(f"  Dataset: {len(X):,} samples, {X.shape[1]} features")
    print(f"  Class balance: {y.mean():.3f} up / {1 - y.mean():.3f} down")
    return X, y


def walk_forward_cv(X, y, n_folds=6):
    """Walk-forward cross-validation. Returns per-fold metrics."""
    import xgboost as xgb

    n = len(X)
    fold_size = n // (n_folds + 1)

    accuracies = []
    gated_accs = []

    for fold in range(n_folds):
        train_end = fold_size * (fold + 2)
        test_start = train_end
        test_end = min(test_start + fold_size, n)

        X_train, y_train = X[:train_end], y[:train_end]
        X_test, y_test = X[test_start:test_end], y[test_start:test_end]

        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        y_pred = model.predict(X_test)
        acc = (y_pred == y_test).mean()

        # Gated accuracy: only count predictions where model is confident
        y_proba = model.predict_proba(X_test)[:, 1]
        confident_mask = (y_proba > 0.55) | (y_proba < 0.45)
        if confident_mask.sum() > 0:
            gated_pred = (y_proba[confident_mask] > 0.5).astype(int)
            gated_acc = (gated_pred == y_test[confident_mask]).mean()
            gated_pct = confident_mask.mean()
        else:
            gated_acc = acc
            gated_pct = 0

        accuracies.append(acc)
        gated_accs.append(gated_acc)

        print(f"  Fold {fold + 1}: train={len(X_train):,} test={len(X_test):,} | "
              f"Raw: {acc:.4f} | Gated@55%: {gated_acc:.4f} ({gated_pct:.0%} of trades)")

    return accuracies, gated_accs


def train_final_model(X, y, save_dir=None):
    """Train on 90% of data, validate on last 10%, save model."""
    import xgboost as xgb

    split = int(len(X) * 0.9)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    y_pred = model.predict(X_val)
    val_acc = (y_pred == y_val).mean()

    # Gated accuracy on validation set
    y_proba = model.predict_proba(X_val)[:, 1]
    thresholds = [0.53, 0.55, 0.57, 0.60]
    print(f"\n  Validation accuracy: {val_acc:.4f}")
    print(f"  Gated accuracy by threshold:")
    for t in thresholds:
        mask = (y_proba > t) | (y_proba < (1 - t))
        if mask.sum() > 0:
            g_pred = (y_proba[mask] > 0.5).astype(int)
            g_acc = (g_pred == y_val[mask]).mean()
            g_pct = mask.mean()
            print(f"    Threshold {t:.0%}: accuracy {g_acc:.4f} "
                  f"({mask.sum():,} trades, {g_pct:.0%} of total)")

    # Feature importance
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print(f"\n  Feature importance:")
    for idx in sorted_idx:
        bar = "+" * int(importances[idx] * 50)
        print(f"    {FEATURE_NAMES[idx]:<20}: {importances[idx]:.3f} {bar}")

    # Save model
    if save_dir is None:
        save_dir = Path(__file__).parent / "models"
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    model_path = save_dir / "xgboost_direction.json"
    model.save_model(str(model_path))

    meta = {
        "feature_names": FEATURE_NAMES,
        "lookback": LOOKBACK,
        "forward": FORWARD,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "val_accuracy": round(float(val_acc), 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = save_dir / "xgboost_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Model saved to {model_path}")
    return model, val_acc


def main():
    print()
    print("=" * 70)
    print("  XGBOOST DIRECTION MODEL — TRAINING PIPELINE")
    print("  Three Musketeers consensus: ML ensemble for signal gating")
    print("=" * 70)

    print(f"\n  Loading 5-min candle data...")
    candles = load_candles("sol")
    print(f"  Loaded {len(candles):,} candles")

    X, y = prepare_dataset(candles)

    print(f"\n  Walk-forward cross-validation (6 folds)...")
    accuracies, gated_accs = walk_forward_cv(X, y)
    mean_raw = np.mean(accuracies)
    mean_gated = np.mean(gated_accs)

    print(f"\n  Mean raw accuracy:   {mean_raw:.4f} +/- {np.std(accuracies):.4f}")
    print(f"  Mean gated accuracy: {mean_gated:.4f} +/- {np.std(gated_accs):.4f}")

    print(f"\n  Training final model (90/10 split)...")
    model, val_acc = train_final_model(X, y)

    print()
    print("=" * 70)
    print(f"  SUMMARY")
    print("=" * 70)
    print(f"  Walk-forward raw:    {mean_raw:.4f}")
    print(f"  Walk-forward gated:  {mean_gated:.4f}")
    print(f"  Final validation:    {val_acc:.4f}")
    print(f"  Baseline (random):   0.5000")
    print(f"  Target (profitable): 0.5700+")
    edge = val_acc - 0.5
    print(f"  Edge over random:    {edge:+.4f} ({edge * 100:+.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
