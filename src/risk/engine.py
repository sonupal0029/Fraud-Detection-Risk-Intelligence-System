"""Fraud risk scoring engine: one call turns transaction features into a full risk assessment.

Design rules (important for the project's honesty):
  * The ML model produces the fraud probability. Nothing here lets text or an LLM change it.
  * The engine only RECOMMENDS an action. It never blocks money; a human decides.
  * "Top signals" show which features are unusual compared with normal traffic. They are NOT
    causal explanations; proper SHAP explanations arrive in Phase 8.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.common.exceptions import DataValidationError
from src.risk.calibration import logit

CATEGORIES = ["Low", "Medium", "High", "Critical"]
ACTIONS = {
    "Low": "Approve; no action.",
    "Medium": "Request additional verification (e.g. OTP / step-up authentication).",
    "High": "Route to a fraud analyst for manual review.",
    "Critical": "Recommend temporary hold pending analyst approval (a human must decide).",
}


def _describe(name: str, value: float, direction: str, rarity: float) -> str:
    special = {
        ("is_new_device", "high"): "payment from a device this customer has never used before",
        ("is_new_payee", "high"): "payee is new for this customer",
        ("is_new_city", "high"): "payment from a city not seen before for this customer",
        ("is_night", "high"): "made at night (00:00-05:59)",
        ("is_cold_start", "high"): "customer has very little transaction history",
        ("amount_to_avg_ratio", "low"): "amount is far below the customer's usual average",
        ("amount_to_avg_ratio", "high"): f"amount is {value:.1f}x the customer's usual average",
        ("txn_count_last_1h", "high"): f"{value:.0f} earlier transactions by this customer in the last hour",
        ("txn_count_last_24h", "high"): f"{value:.0f} earlier transactions by this customer in the last 24 hours",
        ("amount_inr", "high"): f"unusually large amount (INR {value:,.0f})",
        ("time_since_last_txn_sec", "low"): f"only {value:.0f} seconds since the customer's previous transaction",
    }
    text = special.get((name, direction))
    if text is None:
        text = f"{name} is unusually {direction} (value {value:.3g})"
    share = "<0.1%" if rarity < 0.001 else f"{rarity:.1%}"
    return f"{text} [only {share} of normal transactions look like this]"


@dataclass
class RiskEngine:
    sup_model: object
    anomaly_model: object                 # IsolationForest-like: score_samples(array) -> higher = more normal
    prob_model: object                    # fitted calibrator / stacker with .predict(F)
    prob_model_name: str
    anomaly_ref: np.ndarray               # sorted anomaly scores of NORMAL validation rows
    feature_names: list
    feature_ref: dict                     # feature -> sorted values among NORMAL training rows
    importances: np.ndarray               # global weights for ranking unusual features
    base_rate: float
    fp_cost: float
    anchor_probability: float = 0.9
    category_cuts: list = field(default_factory=lambda: [40, 70, 90])
    explain_min_rarity: float = 0.05
    top_signals: int = 3

    # ------------------------------------------------------------ assembly
    @classmethod
    def assemble(cls, sup_model, anomaly_model, prob_model, prob_model_name, anomaly_ref_scores,
                 X_ref_normal: pd.DataFrame, base_rate: float, fp_cost: float, risk_cfg: dict,
                 seed: int = 42) -> "RiskEngine":
        names = list(X_ref_normal.columns)
        rng = np.random.default_rng(seed)
        ref = X_ref_normal
        if len(ref) > risk_cfg["max_reference_rows"]:
            ref = ref.iloc[rng.choice(len(ref), risk_cfg["max_reference_rows"], replace=False)]
        imp = getattr(sup_model, "feature_importances_", None)
        imp = np.ones(len(names)) if imp is None else np.asarray(imp, dtype=float)
        imp = imp / imp.max() if imp.max() > 0 else np.ones(len(names))
        return cls(sup_model, anomaly_model, prob_model, prob_model_name, np.sort(np.asarray(anomaly_ref_scores)),
                   names, {n: np.sort(ref[n].to_numpy(dtype=float)) for n in names}, imp, base_rate, fp_cost,
                   risk_cfg["anchor_probability"], list(risk_cfg["category_cuts"]),
                   risk_cfg["explain_min_rarity"], risk_cfg["top_signals"])

    # ------------------------------------------------------------ pieces
    def anomaly_percentile(self, X: pd.DataFrame) -> np.ndarray:
        s = -self.anomaly_model.score_samples(X[self.feature_names].to_numpy())   # higher = more anomalous
        return np.searchsorted(self.anomaly_ref, s, side="right") / len(self.anomaly_ref)

    def risk_score(self, p: np.ndarray) -> np.ndarray:
        """0 = no riskier than the average transaction (base rate); 100 = anchor probability (default 90%).
        Linear in log-odds, so equal steps mean equal multiples of fraud odds."""
        lo, hi = logit(self.base_rate), logit(self.anchor_probability)
        return np.clip(100 * (logit(p) - lo) / (hi - lo), 0, 100)

    def _unusual_features(self, X: pd.DataFrame):
        n, d = len(X), len(self.feature_names)
        p_le, p_ge = np.empty((n, d)), np.empty((n, d))
        for j, name in enumerate(self.feature_names):
            ref, x = self.feature_ref[name], X[name].to_numpy(dtype=float)
            p_le[:, j] = np.searchsorted(ref, x, side="right") / len(ref)
            p_ge[:, j] = 1 - np.searchsorted(ref, x, side="left") / len(ref)
        return p_le, p_ge

    # ------------------------------------------------------------ main entry
    def score(self, X: pd.DataFrame, amounts) -> pd.DataFrame:
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise DataValidationError(f"Missing feature columns: {missing}")
        X = X[self.feature_names].reset_index(drop=True)
        amounts = np.asarray(amounts, dtype=float)
        raw = self.sup_model.predict_proba(X)[:, 1]
        pct = self.anomaly_percentile(X)
        p = self.prob_model.predict(np.column_stack([raw, pct]))
        risk = self.risk_score(p)
        cat_idx = np.searchsorted(self.category_cuts, risk, side="right")
        category = np.array(CATEGORIES)[cat_idx]

        decisive = np.maximum(p, 1 - p)       # how far the probability is from a coin flip
        conf = np.where(decisive >= 0.9, "High", np.where(decisive >= 0.7, "Medium", "Low"))
        cold = X["is_cold_start"].to_numpy() == 1 if "is_cold_start" in X.columns else np.zeros(len(X), bool)
        conf = np.where(cold & (conf == "High"), "Medium", conf)   # little history caps confidence

        p_le, p_ge = self._unusual_features(X)
        rarity = np.minimum(p_le, p_ge)
        contribution = -np.log10(np.clip(rarity, 1e-4, 1)) * self.importances
        contribution[rarity > self.explain_min_rarity] = 0
        signals, notes = [], []
        for i in range(len(X)):
            sig, note = [], []
            if cat_idx[i] >= 1:                           # explain only transactions worth a look
                for j in np.argsort(-contribution[i])[: self.top_signals]:
                    if contribution[i, j] > 0:
                        direction = "high" if p_ge[i, j] < p_le[i, j] else "low"
                        sig.append(_describe(self.feature_names[j], X.iloc[i, j], direction, rarity[i, j]))
                if not sig:
                    sig = ["no single feature is unusual on its own; the model relies on a combination of features"]
                if cold[i]:
                    note.append("customer has little history, so behavioural baselines are weak")
                note.append("the anomaly detector also finds this unusual" if pct[i] >= 0.99
                            else "the anomaly detector does not find this unusual")
            signals.append(sig)
            notes.append("; ".join(note))

        expected_loss = p * amounts
        return pd.DataFrame({
            "fraud_probability": p, "anomaly_percentile": pct, "risk_score": np.round(risk, 1),
            "risk_category": category, "confidence": conf, "confidence_notes": notes,
            "top_signals": signals, "expected_loss": expected_loss,
            "review_worthwhile": expected_loss >= self.fp_cost,
            "recommended_action": [ACTIONS[c] for c in category],
            "raw_model_score": raw,
        })
