"""A small, transparent rule layer that sits AFTER the ML model.

WHY IT EXISTS: models only know the patterns in their training data. Phase 11 testing showed the trained model gives
~0 probability to a transfer 28,000x a customer's usual amount when device, payee, city and time all look familiar,
because in the SIMULATED data fraud always came with a new device/payee/city or a burst. Real fraud programmes keep a
few deterministic rules for exactly this reason (and for regulatory limits), alongside the model.

RULES OF THE ROAD
  * The ML probability is never edited. A rule can only RAISE the category/score floor, and says so in plain words.
  * Every rule has a reason string that starts with "RULE:" so analysts and the dashboard can tell model from policy.
  * Thresholds come from config (policy), not from tuning on fraud labels.
"""
from __future__ import annotations

from src.risk.engine import CATEGORIES


def apply_safety_rules(features: dict, risk_score: float, category: str, rules_cfg: dict | None,
                       category_cuts: list[float]) -> tuple[float, str, list[str]]:
    """Returns (risk_score, category, reasons). reasons is empty when nothing fired."""
    if not rules_cfg or not rules_cfg.get("enabled", False):
        return risk_score, category, []
    reasons: list[str] = []
    ratio, amount = features["amount_to_avg_ratio"], features["amount_inr"]
    if (not features["is_cold_start"]) and ratio >= rules_cfg["extreme_ratio"] and amount >= rules_cfg["min_amount_inr"]:
        reasons.append(f"RULE: amount is {ratio:,.0f}x this customer's average (policy: review at >= "
                       f"{rules_cfg['extreme_ratio']}x and >= INR {rules_cfg['min_amount_inr']:,.0f})")
    if not reasons:
        return risk_score, category, []
    floor_idx = CATEGORIES.index(rules_cfg["min_category"])
    if CATEGORIES.index(category) < floor_idx:
        category = CATEGORIES[floor_idx]
        risk_score = max(risk_score, float(category_cuts[floor_idx - 1]))     # lower bound of that category's band
    return risk_score, category, reasons
