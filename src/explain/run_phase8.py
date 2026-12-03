
"""Phase 8 report: local + global explanations of the supervised fraud model.

Run:
    python -m src.explain.run_phase8 --dataset upi
    python -m src.explain.run_phase8 --dataset upi --n-alerts 5 --n-global 300
    python -m src.explain.run_phase8 --dataset upi --backend shap

The explained quantity is the supervised model's raw fraud probability,
not the final calibrated risk score.
"""
from __future__ import annotations

import argparse

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from src.common.config import load_config
from src.common.logger import get_logger
from src.explain.shapley import (
    ShapleyExplainer,
    deletion_check,
    global_importance,
    top_contributions,
)
from src.models.data import load_dataset

logger = get_logger(__name__)


def run(
    dataset: str,
    n_alerts: int,
    n_global: int,
    backend: str,
    n_perm: int,
    seed: int = 42,
) -> None:
    """Generate local/global explanations and a Phase 8 report."""

    # Validate user-supplied parameters before loading data.
    if n_alerts < 1:
        raise ValueError("n_alerts must be at least 1.")

    if n_global < 2:
        raise ValueError("n_global must be at least 2.")

    if n_perm < 1:
        raise ValueError("n_perm must be at least 1.")

    cfg = load_config()
    data = load_dataset(dataset, cfg)

    model_path = cfg["paths"]["models_dir"] / dataset / "risk_engine.joblib"
    engine = joblib.load(model_path)

    names = engine.feature_names
    model = engine.sup_model

    def predict(X: pd.DataFrame) -> np.ndarray:
        """Return the supervised model's fraud probabilities."""
        return model.predict_proba(X[names])[:, 1]

    rng = np.random.default_rng(seed)

    # Use only legitimate training transactions as the explanation background.
    X_tr = data.X["train"][names]
    y_tr = data.y["train"]

    normal = X_tr[y_tr == 0]

    if len(normal) == 0:
        raise ValueError(
            "No legitimate transactions available for background selection."
        )

    background_size = min(200, len(normal))
    background_indices = rng.choice(
        len(normal),
        size=background_size,
        replace=False,
    )
    background = normal.iloc[background_indices]

    explainer = ShapleyExplainer(
        predict,
        background,
        n_permutations=n_perm,
        seed=seed,
        backend=backend,
        model=model,
    )

    # Prepare test data.
    X_te = data.X["test"][names].reset_index(drop=True)
    y_te = data.y["test"]

    scores = predict(X_te)

    out_dir = cfg["paths"]["reports_dir"]
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    report_title = (
        f"# Phase 8 explainability report ({dataset}, SIMULATED data)"
        if dataset == "upi"
        else f"# Phase 8 explainability report ({dataset})"
    )

    lines = [
        report_title,
        "",
        f"Backend: `{backend}` | background rows: {len(background)} "
        f"| permutations per transaction: {n_perm}",
        "Background selection: legitimate training transactions.",
        "Explained quantity: the supervised model's raw fraud probability.",
        "",
    ]

    # ---------------------------------------------------------
    # 1. Local explanations: highest-scoring test transactions
    # ---------------------------------------------------------
    top_idx = np.argsort(-scores)[:n_alerts]

    if len(top_idx) == 0:
        raise ValueError(
            "No test transactions are available for local explanations."
        )

    top_rows = X_te.iloc[top_idx].reset_index(drop=True)
    local = explainer.explain(top_rows)

    lines += [
        "## Local explanations (highest-scoring test transactions)",
        "",
        "Additivity check (base + sum(contributions) - prediction), "
        f"max abs error: {local.additivity_error():.2e}",
        "",
    ]

    for row_number, test_index in enumerate(top_idx):
        true_label = "fraud" if y_te[test_index] else "legitimate"

        lines.append(
            f"### Test row {test_index}: model probability "
            f"{scores[test_index]:.3f} "
            f"(true label: {true_label}; "
            f"background average {local.base_values[row_number]:.3f})"
        )

        contributions = top_contributions(
            local,
            row_number,
            top_rows,
        )

        for contribution in contributions:
            lines.append(
                f"- `{contribution['feature']}` = "
                f"{contribution['value']:.3g} "
                f"{contribution['direction']} the score by "
                f"{abs(contribution['contribution']):.3f}"
            )

        lines.append("")

    # Local explanation chart for the highest-scoring transaction.
    first_explanation = 0
    feature_order = np.argsort(local.values[first_explanation])

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.barh(
        [names[index] for index in feature_order][-10:],
        local.values[first_explanation][feature_order][-10:],
        color="#2a6fbb",
    )

    ax.set_xlabel("Contribution to fraud probability")
    ax.set_title(
        f"Why test row {top_idx[0]} scored {scores[top_idx[0]]:.2f}"
    )

    fig.tight_layout()
    fig.savefig(
        fig_dir / f"shap_local_{dataset}.png",
        dpi=130,
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 2. Global explanations: fraud and legitimate transactions
    # ---------------------------------------------------------
    fraud_rows = np.where(y_te == 1)[0]
    legit_rows = np.where(y_te == 0)[0]

    if len(fraud_rows) == 0 or len(legit_rows) == 0:
        raise ValueError(
            "Global explanation requires both fraud and legitimate test rows."
        )

    # Sample both classes so the global explanation is not dominated
    # by the majority legitimate class.
    half = n_global // 2

    fraud_sample_size = min(half, len(fraud_rows))
    legit_sample_size = min(half, len(legit_rows))

    sampled_fraud = rng.choice(
        fraud_rows,
        size=fraud_sample_size,
        replace=False,
    )

    sampled_legitimate = rng.choice(
        legit_rows,
        size=legit_sample_size,
        replace=False,
    )

    global_indices = np.concatenate(
        [sampled_fraud, sampled_legitimate]
    )

    if len(global_indices) < 2:
        raise ValueError(
            "Not enough transactions from both classes for global explanation."
        )

    global_explanations = explainer.explain(
        X_te.iloc[global_indices]
    )

    global_imp = global_importance(global_explanations)

    # Compare Shapley importance with permutation and impurity importance.
    permutation = permutation_importance(
        model,
        X_te,
        y_te,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )

    permutation_scores = pd.Series(
        permutation.importances_mean,
        index=names,
    )

    impurity_scores = pd.Series(
        getattr(
            model,
            "feature_importances_",
            np.zeros(len(names)),
        ),
        index=names,
    )

    shapley_permutation_agreement = spearmanr(
        global_imp[names],
        permutation_scores[names],
    )[0]

    shapley_impurity_agreement = spearmanr(
        global_imp[names],
        impurity_scores[names],
    )[0]

    agreement = {
        "shapley_vs_permutation": float(shapley_permutation_agreement),
        "shapley_vs_impurity": float(shapley_impurity_agreement),
    }

    lines += [
        "## Global importance (mean |contribution| over a fraud / "
        "legitimate test sample)",
        "",
        "| feature | mean abs Shapley | permutation importance "
        "(drop in PR-AUC) | impurity importance |",
        "|---|---|---|---|",
    ]

    for feature in global_imp.index[:12]:
        lines.append(
            f"| `{feature}` | "
            f"{global_imp[feature]:.4f} | "
            f"{permutation_scores[feature]:.4f} | "
            f"{impurity_scores[feature]:.4f} |"
        )

    lines += [
        "",
        "Rank agreement (Spearman): "
        f"Shapley vs permutation = "
        f"{agreement['shapley_vs_permutation']:.2f}, "
        f"Shapley vs impurity = "
        f"{agreement['shapley_vs_impurity']:.2f}.",
        "Disagreement is normal and informative: impurity importance "
        "is biased toward features with many split points, permutation "
        "importance measures effect on model performance, and Shapley "
        "measures effect on the model's output.",
        "",
    ]

    # Global importance chart.
    fig, ax = plt.subplots(figsize=(7, 5))

    global_imp.head(12)[::-1].plot.barh(
        ax=ax,
        color="#2a6fbb",
    )

    ax.set_xlabel("Mean absolute contribution")
    ax.set_title("Global feature importance (Shapley)")

    fig.tight_layout()
    fig.savefig(
        fig_dir / f"shap_global_{dataset}.png",
        dpi=130,
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 3. Faithfulness: check whether explanations reflect model output
    # ---------------------------------------------------------
    top_threshold = np.quantile(scores, 0.99)

    high_score_indices = np.where(scores >= top_threshold)[0][:100]

    if len(high_score_indices) == 0:
        raise ValueError(
            "No high-scoring transactions available for the deletion check."
        )

    high_score_explanations = explainer.explain(
        X_te.iloc[high_score_indices]
    )

    check = deletion_check(
        predict,
        X_te.iloc[high_score_indices],
        high_score_explanations,
        background,
        k=3,
        seed=seed,
    )

    lines += [
        "## Faithfulness (deletion) check on the top-1% scored transactions",
        "",
        "Neutralising the top-3 attributed features lowers the score by "
        f"{check['mean_drop_top_features']:.3f} on average, versus "
        f"{check['mean_drop_random_features']:.3f} for 3 random features.",
        f"Top-3 beat random on "
        f"{check['top_beats_random_share'] * 100:.0f}% of "
        f"{check['n']} transactions.",
        "",
        "## Limits you must state",
        "",
        "- Attributions describe the MODEL, not the world: they do not "
        "prove why fraud happened.",
        "- They depend on the background set (legitimate training transactions).",
        "- Correlated features (e.g. new device and new payee) share credit; "
        "one alone may look smaller than it is.",
        "- Monte Carlo estimates have sampling noise; raise `--n-perm` "
        "to reduce it.",
        "- UPI data is SIMULATED, so these explanations show the pipeline "
        "works, not real-world fraud drivers.",
    ]

    # ---------------------------------------------------------
    # 4. Save report
    # ---------------------------------------------------------
    report_path = out_dir / f"phase8_explainability_{dataset}.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    logger.info("Wrote %s", report_path)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="upi",
        choices=["upi", "creditcard"],
    )

    parser.add_argument(
        "--n-alerts",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--n-global",
        type=int,
        default=300,
    )

    parser.add_argument(
        "--n-perm",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--backend",
        default="builtin",
        choices=["builtin", "shap"],
    )

    args = parser.parse_args()

    run(
        dataset=args.dataset,
        n_alerts=args.n_alerts,
        n_global=args.n_global,
        backend=args.backend,
        n_perm=args.n_perm,
    )
