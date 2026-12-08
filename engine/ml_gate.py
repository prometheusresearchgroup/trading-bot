"""
ML Gate — XGBoost direction prediction for trade gating.
Loads trained model, extracts features from recent Binance candles,
and filters trades where ML disagrees with composite direction.

Three Musketeers consensus: XGBoost captures non-linear interactions
that weighted averaging misses. Dynamic confidence thresholding
directly boosts win rate by filtering marginal trades.
"""

import os
import json
import logging
import numpy as np
import aiohttp

logger = logging.getLogger(__name__)

_model = None
_meta = None

MODEL_DIR = os.path.join(os.path.dirname(__file__), "../backtester/models")
CONFIDENCE_THRESHOLD = 0.40  # only block when model STRONGLY disagrees (val_acc=51.87%, marginal edge)


def _load_model():
    global _model, _meta
    if _model is not None:
        return _model, _meta

    try:
        import xgboost as xgb
        model_path = os.path.join(MODEL_DIR, "xgboost_direction.json")
        meta_path = os.path.join(MODEL_DIR, "xgboost_meta.json")

        if not os.path.exists(model_path):
            logger.info("ML gate: no trained model found — gate disabled")
            return None, None

        model = xgb.XGBClassifier()
        model.load_model(model_path)

        with open(meta_path) as f:
            meta = json.load(f)

        _model = model
        _meta = meta
        logger.info("ML gate: loaded model (val_acc=%.4f, trained=%s)",
                     meta.get("val_accuracy", 0), meta.get("trained_at", "?"))
        return model, meta
    except ImportError:
        logger.info("ML gate: xgboost not installed — gate disabled")
        return None, None
    except Exception as e:
        logger.warning("ML gate: failed to load model: %s", e)
        return None, None


def _extract_features(klines):
    """Extract 13 features for the most recent candle from Binance kline data."""
    if len(klines) < 300:
        return None

    close = np.array([float(k[4]) for k in klines])
    high = np.array([float(k[2]) for k in klines])
    low = np.array([float(k[3]) for k in klines])
    volume = np.array([float(k[5]) for k in klines])
    timestamp_ms = float(klines[-1][0])

    price = close[-1]
    if price <= 0:
        return None

    c, h, l, v = close, high, low, volume

    # 0. RSI (14-period)
    deltas = np.diff(c[-15:])
    gains = deltas[deltas > 0].sum()
    losses = -deltas[deltas < 0].sum()
    rsi = gains / (gains + losses) if (gains + losses) > 0 else 0.5

    # 1. Mean reversion
    sma50 = c[-50:].mean()
    mean_rev = (price - sma50) / sma50 if sma50 > 0 else 0

    # 2. Volume ratio
    avg_vol = v.mean()
    vol_ratio = v[-1] / avg_vol if avg_vol > 0 else 1.0

    # 3. Trend (50-period ROC)
    trend = (price - c[-51]) / c[-51] if c[-51] > 0 else 0

    # 4. Volatility
    rets = np.diff(c) / np.where(c[:-1] > 0, c[:-1], 1e-8)
    vol = rets.std()

    # 5. Range position
    h_max, l_min = h.max(), l.min()
    span = h_max - l_min
    range_pos = (price - l_min) / span if span > 0 else 0.5

    # 6. Short-term ROC
    roc5 = (price - c[-6]) / c[-6] if c[-6] > 0 else 0

    # 7. ATR ratio (12 vs 288)
    tr = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])),
    )
    atr_short = tr[-12:].mean()
    atr_long = tr.mean()
    atr_ratio = atr_short / atr_long if atr_long > 0 else 1.0

    # 8-9. Hour (cyclical)
    hour = (timestamp_ms / 3600000) % 24
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    # 10. Day of week
    day_epoch = int(timestamp_ms / 86400000)
    dow = (day_epoch + 3) % 7

    # 11. Bollinger position
    sma20 = c[-20:].mean()
    std20 = c[-20:].std()
    bb_pos = (price - sma20) / (2 * std20) if std20 > 0 else 0

    # 12. MACD normalized
    sma12 = c[-12:].mean()
    sma26 = c[-26:].mean()
    macd = (sma12 - sma26) / price if price > 0 else 0

    return np.array([[rsi, mean_rev, vol_ratio, trend, vol, range_pos, roc5,
                      atr_ratio, hour_sin, hour_cos, dow, bb_pos, macd]],
                    dtype=np.float32)


async def check_ml_gate(composite_direction: str) -> tuple[bool, dict]:
    """
    Check if ML model agrees with composite direction.

    Args:
        composite_direction: "long" or "short" from composite scorer

    Returns: (allow_trade, metadata_dict)
    """
    model, meta = _load_model()
    if model is None:
        return True, {"gate": "pass", "reason": "no_model"}

    try:
        async with aiohttp.ClientSession() as session:
            url = "https://api.binance.com/api/v3/klines"
            params = {"symbol": "SOLUSDT", "interval": "5m", "limit": 300}
            async with session.get(url, params=params,
                                   timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    return True, {"gate": "pass", "error": f"status_{resp.status}"}
                klines = await resp.json()
    except Exception as e:
        return True, {"gate": "pass", "error": str(e)}

    features = _extract_features(klines)
    if features is None:
        return True, {"gate": "pass", "error": "feature_extraction_failed"}

    proba = model.predict_proba(features)[0]
    p_up = float(proba[1])

    result = {
        "p_up": round(p_up, 4),
        "p_down": round(1 - p_up, 4),
        "composite_direction": composite_direction,
        "threshold": CONFIDENCE_THRESHOLD,
    }

    if composite_direction == "long":
        if p_up >= CONFIDENCE_THRESHOLD:
            result["gate"] = "pass"
            result["agreement"] = "agree"
            return True, result
        else:
            result["gate"] = "blocked"
            result["agreement"] = "disagree"
            return False, result
    else:  # short
        p_down = 1 - p_up
        if p_down >= CONFIDENCE_THRESHOLD:
            result["gate"] = "pass"
            result["agreement"] = "agree"
            return True, result
        else:
            result["gate"] = "blocked"
            result["agreement"] = "disagree"
            return False, result
