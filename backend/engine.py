"""
Hybrid Fraud Detection & Anomaly Scoring Engine.

Combines three complementary layers:
1. Deterministic Rule Engine (domain heuristics & checkout guard policies)
2. Unsupervised Outlier Detection (Isolation Forest on transaction feature space)
3. Supervised Classification Model (Logistic Regression with feature contributions)

Returns a unified 0-100 risk score, decision (APPROVE / REVIEW / BLOCK),
layer breakdown, triggered rules, and feature-level explainability.
"""

from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Feature order shared by the unsupervised and supervised models
FEATURE_NAMES = [
    "amount_log",
    "amount_to_avg_ratio",
    "tx_count_1h",
    "tx_count_24h",
    "distance_from_home_km",
    "hour_of_day",
    "is_night_hour",
    "device_age_days",
    "account_age_days",
    "country_mismatch",
    "avs_mismatch",
    "cvv_mismatch",
    "is_high_risk_mcc",
    "is_disposable_email",
    "failed_attempts_1h",
]

FEATURE_LABELS = {
    "amount_log": "Transaction Amount (log)",
    "amount_to_avg_ratio": "Amount vs. User Avg Ratio",
    "tx_count_1h": "Velocity (Txns in 1h)",
    "tx_count_24h": "Velocity (Txns in 24h)",
    "distance_from_home_km": "Distance from Home (km)",
    "hour_of_day": "Hour of Day (UTC)",
    "is_night_hour": "Late-Night Window (0-5 UTC)",
    "device_age_days": "Device Age (days)",
    "account_age_days": "Account Age (days)",
    "country_mismatch": "IP vs. Billing Country Mismatch",
    "avs_mismatch": "AVS Address Mismatch",
    "cvv_mismatch": "CVV Verification Mismatch",
    "is_high_risk_mcc": "High-Risk Merchant Category",
    "is_disposable_email": "Disposable Email Domain",
    "failed_attempts_1h": "Failed Attempts (1h)",
}

HIGH_RISK_MCCS = {"crypto", "gift_cards", "wire_transfer", "gambling", "luxury_resale"}
NORMAL_MCCS = {"groceries", "dining", "retail", "utilities", "saas", "travel", "electronics"}
COUNTRIES = ["US", "GB", "CA", "DE", "FR", "IN", "SG", "AU", "BR", "NG", "RU"]
HIGH_RISK_COUNTRIES = {"NG", "RU", "BR"}


def _clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))


def _bool_int(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if val != 0 else 0
    if isinstance(val, str):
        return 1 if val.strip().lower() in {"1", "true", "yes", "y", "mismatch", "fail"} else 0
    return 0


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return default if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return default


def normalize_transaction(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce raw API/CSV transaction dicts into a clean, consistent schema."""
    tx_id = str(raw.get("transaction_id") or raw.get("id") or f"TX-{uuid.uuid4().hex[:8].upper()}")
    timestamp = str(raw.get("timestamp") or datetime.now(timezone.utc).isoformat())
    user_id = str(raw.get("user_id") or f"USR-{random.randint(1000, 9999)}")
    merchant_category = str(raw.get("merchant_category") or raw.get("category") or "retail").strip().lower()
    billing_country = str(raw.get("billing_country") or "US").strip().upper()
    ip_country = str(raw.get("ip_country") or billing_country).strip().upper()

    amount = max(0.01, _to_float(raw.get("amount"), 50.0))
    user_avg_amount = max(1.0, _to_float(raw.get("user_avg_amount"), 75.0))
    tx_count_1h = max(0, int(_to_float(raw.get("tx_count_1h"), 1)))
    tx_count_24h = max(tx_count_1h, int(_to_float(raw.get("tx_count_24h"), 3)))
    distance_from_home_km = max(0.0, _to_float(raw.get("distance_from_home_km"), 12.0))
    hour_of_day = int(_to_float(raw.get("hour_of_day"), datetime.now(timezone.utc).hour)) % 24
    device_age_days = max(0.0, _to_float(raw.get("device_age_days"), 45.0))
    account_age_days = max(0.0, _to_float(raw.get("account_age_days"), 180.0))
    failed_attempts_1h = max(0, int(_to_float(raw.get("failed_attempts_1h"), 0)))

    avs_match = raw.get("avs_match")
    if avs_match is None:
        avs_mismatch = _bool_int(raw.get("avs_mismatch", 0))
    else:
        avs_mismatch = 0 if _bool_int(avs_match) == 1 else 1

    cvv_match = raw.get("cvv_match")
    if cvv_match is None:
        cvv_mismatch = _bool_int(raw.get("cvv_mismatch", 0))
    else:
        cvv_mismatch = 0 if _bool_int(cvv_match) == 1 else 1

    is_disposable_email = _bool_int(raw.get("is_disposable_email", 0))
    country_mismatch = 1 if billing_country != ip_country else _bool_int(raw.get("country_mismatch", 0))

    return {
        "transaction_id": tx_id,
        "timestamp": timestamp,
        "user_id": user_id,
        "merchant": str(raw.get("merchant") or merchant_category.replace("_", " ").title() + " Store"),
        "merchant_category": merchant_category,
        "amount": round(amount, 2),
        "currency": str(raw.get("currency") or "USD").upper(),
        "user_avg_amount": round(user_avg_amount, 2),
        "tx_count_1h": tx_count_1h,
        "tx_count_24h": tx_count_24h,
        "distance_from_home_km": round(distance_from_home_km, 1),
        "hour_of_day": hour_of_day,
        "device_age_days": round(device_age_days, 1),
        "account_age_days": round(account_age_days, 1),
        "billing_country": billing_country,
        "ip_country": ip_country,
        "country_mismatch": country_mismatch,
        "avs_mismatch": avs_mismatch,
        "cvv_mismatch": cvv_mismatch,
        "is_disposable_email": is_disposable_email,
        "failed_attempts_1h": failed_attempts_1h,
    }


def extract_features(tx: Dict[str, Any]) -> np.ndarray:
    """Convert normalized transaction dict to the 1D numeric feature vector."""
    ratio = tx["amount"] / max(tx["user_avg_amount"], 1.0)
    is_night = 1.0 if tx["hour_of_day"] in (0, 1, 2, 3, 4, 5) else 0.0
    is_high_risk_mcc = 1.0 if tx["merchant_category"] in HIGH_RISK_MCCS else 0.0
    return np.array(
        [
            math.log1p(tx["amount"]),
            min(ratio, 30.0),
            float(tx["tx_count_1h"]),
            float(tx["tx_count_24h"]),
            min(tx["distance_from_home_km"], 10000.0),
            float(tx["hour_of_day"]),
            is_night,
            min(tx["device_age_days"], 1000.0),
            min(tx["account_age_days"], 2000.0),
            float(tx["country_mismatch"]),
            float(tx["avs_mismatch"]),
            float(tx["cvv_mismatch"]),
            is_high_risk_mcc,
            float(tx["is_disposable_email"]),
            float(tx["failed_attempts_1h"]),
        ],
        dtype=np.float64,
    )


def evaluate_rules(tx: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]]]:
    """Deterministic checkout guard rules. Returns (rule_score_0_100, triggered_rules)."""
    rules: List[Dict[str, Any]] = []
    points = 0.0
    ratio = tx["amount"] / max(tx["user_avg_amount"], 1.0)

    def trigger(rule_id: str, name: str, severity: str, weight: float, detail: str) -> None:
        nonlocal points
        points += weight
        rules.append(
            {
                "id": rule_id,
                "name": name,
                "severity": severity,
                "weight": round(weight, 1),
                "detail": detail,
            }
        )

    if ratio >= 5.0 and tx["amount"] >= 200:
        trigger(
            "R01",
            "Extreme Amount Spike",
            "high",
            28,
            f"Amount ${tx['amount']:,.2f} is {ratio:.1f}× higher than user average (${tx['user_avg_amount']:,.2f}).",
        )
    elif ratio >= 3.0 and tx["amount"] >= 150:
        trigger(
            "R02",
            "Elevated Amount vs Baseline",
            "medium",
            16,
            f"Amount ${tx['amount']:,.2f} is {ratio:.1f}× above user average (${tx['user_avg_amount']:,.2f}).",
        )

    if tx["tx_count_1h"] >= 6:
        trigger(
            "R03",
            "High 1h Velocity Burst",
            "high",
            24,
            f"{tx['tx_count_1h']} transactions attempted within the last hour.",
        )
    elif tx["tx_count_1h"] >= 4:
        trigger(
            "R04",
            "Elevated 1h Velocity",
            "medium",
            12,
            f"{tx['tx_count_1h']} transactions attempted within the last hour.",
        )

    if tx["country_mismatch"]:
        trigger(
            "R05",
            "IP / Billing Country Mismatch",
            "high",
            20,
            f"Checkout IP is in {tx['ip_country']} while billing country is {tx['billing_country']}.",
        )

    if tx["cvv_mismatch"]:
        trigger(
            "R06",
            "CVV Verification Failed",
            "high",
            22,
            "Card security code (CVV) did not match issuer records.",
        )

    if tx["avs_mismatch"]:
        trigger(
            "R07",
            "AVS Address Mismatch",
            "medium",
            14,
            "Billing street/ZIP failed Address Verification System check.",
        )

    if tx["distance_from_home_km"] >= 800:
        trigger(
            "R08",
            "Geo-Distance Anomaly",
            "high",
            18,
            f"Transaction originated {tx['distance_from_home_km']:,.0f} km from the cardholder's typical location.",
        )
    elif tx["distance_from_home_km"] >= 250:
        trigger(
            "R09",
            "Unusual Location Distance",
            "low",
            8,
            f"Transaction originated {tx['distance_from_home_km']:,.0f} km from usual location.",
        )

    if tx["merchant_category"] in HIGH_RISK_MCCS:
        trigger(
            "R10",
            "High-Risk Merchant Category",
            "medium",
            14,
            f"Merchant category '{tx['merchant_category']}' carries elevated chargeback/fraud risk.",
        )

    if tx["device_age_days"] < 1.0 and tx["account_age_days"] > 30:
        trigger(
            "R11",
            "Brand-New Device on Established Account",
            "medium",
            12,
            f"Device is {tx['device_age_days']:.1f} days old on a {tx['account_age_days']:.0f}-day-old account.",
        )

    if tx["is_disposable_email"]:
        trigger(
            "R12",
            "Disposable Email Domain",
            "medium",
            14,
            "Account email matches a known temporary/disposable email provider.",
        )

    if tx["failed_attempts_1h"] >= 3:
        trigger(
            "R13",
            "Card-Testing / Retry Pattern",
            "high",
            22,
            f"{tx['failed_attempts_1h']} failed checkout attempts detected in the past hour.",
        )

    if tx["hour_of_day"] in (0, 1, 2, 3, 4) and tx["amount"] >= 250:
        trigger(
            "R14",
            "Late-Night High-Value Checkout",
            "low",
            8,
            f"High-value order (${tx['amount']:,.2f}) placed at {tx['hour_of_day']:02d}:00 UTC.",
        )

    return _clamp(points), rules


def generate_synthetic_transaction(force_fraud: Optional[bool] = None, rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """Generate a realistic checkout transaction (legit or fraudulent)."""
    r = rng or random
    is_fraud = force_fraud if force_fraud is not None else (r.random() < 0.16)

    if is_fraud:
        pattern = r.choice(["takeover", "card_testing", "high_value_mismatch", "velocity_burst"])
        billing_country = r.choice(["US", "GB", "CA", "DE", "AU"])
        ip_country = r.choice(list(HIGH_RISK_COUNTRIES | {"US", "DE"})) if r.random() < 0.72 else billing_country
        user_avg = round(r.uniform(35, 160), 2)
        if pattern == "card_testing":
            amount = round(r.uniform(1.5, 25.0), 2)
            tx_1h = r.randint(5, 14)
            failed_1h = r.randint(3, 9)
        elif pattern == "high_value_mismatch":
            amount = round(user_avg * r.uniform(4.2, 11.0), 2)
            tx_1h = r.randint(2, 6)
            failed_1h = r.randint(1, 4)
        else:
            amount = round(user_avg * r.uniform(3.0, 8.5), 2)
            tx_1h = r.randint(4, 10)
            failed_1h = r.randint(0, 5)

        raw = {
            "user_id": f"USR-{r.randint(1000, 9999)}",
            "merchant_category": r.choice(list(HIGH_RISK_MCCS)) if r.random() < 0.65 else r.choice(["electronics", "travel"]),
            "amount": amount,
            "user_avg_amount": user_avg,
            "tx_count_1h": tx_1h,
            "tx_count_24h": tx_1h + r.randint(2, 18),
            "distance_from_home_km": round(r.uniform(350, 5800), 1),
            "hour_of_day": r.choice([0, 1, 2, 3, 4, 23, 14]),
            "device_age_days": round(r.uniform(0.0, 1.5), 1),
            "account_age_days": round(r.uniform(0.5, 360), 1),
            "billing_country": billing_country,
            "ip_country": ip_country,
            "avs_mismatch": 1 if r.random() < 0.58 else 0,
            "cvv_mismatch": 1 if r.random() < 0.48 else 0,
            "is_disposable_email": 1 if r.random() < 0.45 else 0,
            "failed_attempts_1h": failed_1h,
        }
    else:
        country = r.choice(["US", "GB", "CA", "DE", "FR", "IN", "SG", "AU"])
        user_avg = round(r.uniform(30, 180), 2)
        amount = round(max(4.0, user_avg * r.lognormvariate(-0.1, 0.45)), 2)
        tx_1h = r.choices([1, 2, 3, 4], weights=[68, 22, 8, 2])[0]
        raw = {
            "user_id": f"USR-{r.randint(1000, 9999)}",
            "merchant_category": r.choice(list(NORMAL_MCCS)),
            "amount": amount,
            "user_avg_amount": user_avg,
            "tx_count_1h": tx_1h,
            "tx_count_24h": tx_1h + r.randint(0, 6),
            "distance_from_home_km": round(max(0.5, r.expovariate(1 / 25)), 1),
            "hour_of_day": r.randint(7, 22),
            "device_age_days": round(r.uniform(12, 420), 1),
            "account_age_days": round(r.uniform(45, 1400), 1),
            "billing_country": country,
            "ip_country": country if r.random() < 0.96 else r.choice(["US", "GB", "CA"]),
            "avs_mismatch": 1 if r.random() < 0.04 else 0,
            "cvv_mismatch": 1 if r.random() < 0.02 else 0,
            "is_disposable_email": 1 if r.random() < 0.02 else 0,
            "failed_attempts_1h": 1 if r.random() < 0.05 else 0,
        }

    tx = normalize_transaction(raw)
    return tx


class HybridFraudEngine:
    """Trains and serves the combined rules + IsolationForest + LogisticRegression engine."""

    def __init__(self, n_samples: int = 2400, seed: int = 42) -> None:
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=120,
            contamination=0.14,
            random_state=seed,
        )
        self.clf = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=seed,
        )
        self.iso_min = -0.2
        self.iso_max = 0.2
        self.train_samples = n_samples
        self._fit_synthetic(n_samples, seed)

    def _fit_synthetic(self, n_samples: int, seed: int) -> None:
        rng = random.Random(seed)
        X_list: List[np.ndarray] = []
        y_list: List[int] = []
        for _ in range(n_samples):
            label = 1 if rng.random() < 0.16 else 0
            tx = generate_synthetic_transaction(force_fraud=bool(label), rng=rng)
            X_list.append(extract_features(tx))
            y_list.append(label)

        X = np.vstack(X_list)
        y = np.array(y_list, dtype=np.int32)

        X_scaled = self.scaler.fit_transform(X)
        self.iso_forest.fit(X_scaled)
        raw_scores = self.iso_forest.decision_function(X_scaled)
        # Lower decision_function => more anomalous
        self.iso_min = float(np.percentile(raw_scores, 1))
        self.iso_max = float(np.percentile(raw_scores, 99))

        self.clf.fit(X_scaled, y)

    def score(self, raw_tx: Dict[str, Any]) -> Dict[str, Any]:
        tx = normalize_transaction(raw_tx)
        vec = extract_features(tx).reshape(1, -1)
        vec_scaled = self.scaler.transform(vec)

        # 1. Rule engine score (0-100)
        rule_score, triggered_rules = evaluate_rules(tx)

        # 2. Unsupervised anomaly score (0-100) via Isolation Forest
        iso_raw = float(self.iso_forest.decision_function(vec_scaled)[0])
        denom = max(self.iso_max - self.iso_min, 1e-6)
        anomaly_norm = 1.0 - ((iso_raw - self.iso_min) / denom)
        anomaly_score = _clamp(anomaly_norm * 100.0)

        # 3. Supervised probability (0-100) via Logistic Regression
        fraud_prob = float(self.clf.predict_proba(vec_scaled)[0][1])
        ml_score = _clamp(fraud_prob * 100.0)

        # Weighted ensemble score
        final_score = _clamp(0.40 * rule_score + 0.25 * anomaly_score + 0.35 * ml_score)

        # Hard policy overrides for critical combinations
        if tx["cvv_mismatch"] and tx["country_mismatch"] and final_score < 72:
            final_score = 72.0

        if final_score >= 70:
            decision = "BLOCK"
        elif final_score >= 40:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        # Feature-level linear contributions for explainability
        coefs = self.clf.coef_[0]
        scaled_vals = vec_scaled[0]
        contributions = []
        for idx, fname in enumerate(FEATURE_NAMES):
            impact = float(coefs[idx] * scaled_vals[idx])
            contributions.append(
                {
                    "feature": fname,
                    "label": FEATURE_LABELS[fname],
                    "value": round(float(vec[0][idx]), 2),
                    "impact": round(impact, 3),
                    "direction": "risk" if impact >= 0 else "safe",
                }
            )
        contributions.sort(key=lambda c: abs(c["impact"]), reverse=True)

        summary_reasons = [r["name"] for r in triggered_rules[:3]]
        if not summary_reasons:
            if anomaly_score >= 55:
                summary_reasons.append("Unusual feature combination (Isolation Forest)")
            elif ml_score >= 55:
                summary_reasons.append("Elevated supervised fraud probability")
            else:
                summary_reasons.append("Consistent with normal cardholder baseline")

        return {
            "transaction": tx,
            "risk_score": round(final_score, 1),
            "decision": decision,
            "breakdown": {
                "rules_score": round(rule_score, 1),
                "anomaly_score": round(anomaly_score, 1),
                "ml_score": round(ml_score, 1),
                "weights": {"rules": 0.40, "anomaly": 0.25, "ml": 0.35},
            },
            "triggered_rules": triggered_rules,
            "top_features": contributions[:8],
            "summary_reasons": summary_reasons,
        }

    def metadata(self) -> Dict[str, Any]:
        return {
            "engine": "Hybrid Checkout Guard v1.0",
            "layers": [
                {"name": "Deterministic Rules", "weight": 0.40, "type": "heuristic"},
                {"name": "Isolation Forest", "weight": 0.25, "type": "unsupervised"},
                {"name": "Logistic Regression", "weight": 0.35, "type": "supervised"},
            ],
            "training_samples": self.train_samples,
            "features": len(FEATURE_NAMES),
            "thresholds": {"review": 40, "block": 70},
        }
