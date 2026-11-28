
"""
Phase 8 report: local + global explanations of the supervised fraud model,
with honesty checks.

Run:
    python -m src.explain.run_phase8 --dataset upi
    python -m src.explain.run_phase8 --dataset upi --n-perm 128
    python -m src.explain.run_phase8 --dataset upi --backend shap

What gets explained:
    The SUPERVISED model's raw fraud probability, not the final calibrated
    risk score. The risk engine adds an anomaly signal and a calibrator
    on top (Phase 5).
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

    # ---------------------------------------------------------
    # 1. LOAD CONFIGURATION, DATASET AND TRAINED MODEL
    # ---------------------------------------------------------

    cfg = load_config()

    data = load_dataset(dataset, cfg)

    engine = joblib.load(
        cfg["paths"]["models_dir"] / dataset / "risk_engine.joblib"
    )

    names = engine.feature_names
    model = engine.sup_model

    # Explain the supervised model's raw fraud probability.
    predict = lambda X: model.predict_proba(X[names])[:, 1]

    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------
    # 2. NORMAL BACKGROUND SELECTION
    # ---------------------------------------------------------

    X_tr = data.X["train"][names]
    y_tr = data.y["train"]

    # Use legitimate training transactions as the reference population.
    normal = X_tr[y_tr == 0]

    if len(normal) == 0:
        raise ValueError(
            "No legitimate transactions available for background selection."
        )

    background = normal.iloc[
        rng.choice(
            len(normal),
            size=min(200, len(normal)),
            replace=False,
        )
    ]

    explainer = ShapleyExplainer(
        predict,
        background,
        n_permutations=n_perm,
        seed=seed,
        backend=backend,
        model=model,
    )

    # ---------------------------------------------------------
    # 3. PREPARE TEST DATA
    # ---------------------------------------------------------

    X_te = data.X["test"][names].reset_index(drop=True)
    y_te = data.y["test"]

    scores = predict(X_te)

    out_dir = cfg["paths"]["reports_dir"]
    fig_dir = out_dir / "figures"

    fig_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    lines = [
        (
            f"# Phase 8 explainability report ({dataset}, SIMULATED data)"
            if dataset == "upi"
            else f"# Phase 8 explainability report ({dataset})"
        ),
        "",
        f"Backend: `{backend}` | background rows: {len(background)} | "
        f"permutations per transaction: {n_perm}",
        "Background selection: legitimate training transactions.",
        "Explained quantity: the supervised model's raw fraud probability.",
        "",
    ]

    # ---------------------------------------------------------
    # 4. LOCAL EXPLANATIONS
    # ---------------------------------------------------------

    # Select highest-scoring transactions.
    top_idx = np.argsort(-scores)[:n_alerts]

    local = explainer.explain(
        X_te.iloc[top_idx]
    )

    lines += [
        "## Local explanations (highest-scoring test transactions)",
        "",
        "Additivity check (base + sum(contributions) - prediction), "
        f"max abs error: {local.additivity_error():.2e}",
        "",
    ]

    for r, i in enumerate(top_idx):

        lines.append(
            f"### Test row {i}: model probability {scores[i]:.3f} "
            f"(true label: "
            f"{'fraud' if y_te[i] else 'legitimate'}; "
            f"background average {local.base_values[r]:.3f})"
        )

        contributions = top_contributions(
            local,
            r,
            X_te.iloc[top_idx].reset_index(drop=True),
        )

        for c in contributions:

            lines.append(
                f"- `{c['feature']}` = {c['value']:.3g} "
                f"{c['direction']} the score by "
                f"{abs(c['contribution']):.3f}"
            )

        lines.append("")

    # ---------------------------------------------------------
    # 5. LOCAL EXPLANATION CHART
    # ---------------------------------------------------------

    r0 = 0

    order = np.argsort(
        local.values[r0]
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    ax.barh(
        [names[j] for j in order][-10:],
        local.values[r0][order][-10:],
        color="#2a6fbb",
    )

    ax.set_xlabel(
        "contribution to fraud probability"
    )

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
    # 6. GLOBAL EXPLANATIONS
    # ---------------------------------------------------------

    # Include both fraud and legitimate test transactions.
    fraud_rows = np.where(y_te == 1)[0]
    legit_rows = np.where(y_te == 0)[0]

    if len(fraud_rows) == 0 or len(legit_rows) == 0:
        raise ValueError(
            "Global explanation requires both fraud and legitimate test rows."
        )

    half = n_global // 2

    g_idx = np.concatenate(
        [
            rng.choice(
                fraud_rows,
                size=min(half, len(fraud_rows)),
                replace=False,
            ),
            rng.choice(
                legit_rows,
                size=min(half, len(legit_rows)),
                replace=False,
            ),
        ]
    )

    g_expl = explainer.explain(
        X_te.iloc[g_idx]
    )

    g_imp = global_importance(
        g_expl
    )

    # Permutation importance.
    perm = permutation_importance(
        model,
        X_te,
        y_te,
        scoring="average_precision",
        n_repeats=5,
        random_state=seed,
        n_jobs=1,
    )

    perm_s = pd.Series(
        perm.importances_mean,
        index=names,
    )

    # Tree impurity importance.
    impurity = pd.Series(
        getattr(
            model,
            "feature_importances_",
            np.zeros(len(names)),
        ),
        index=names,
    )

    # Compare rankings.
    agree = {
        "shapley_vs_permutation": float(
            spearmanr(
                g_imp[names],
                perm_s[names],
            )[0]
        ),
        "shapley_vs_impurity": float(
            spearmanr(
                g_imp[names],
                impurity[names],
            )[0]
        ),
    }

    lines += [
        "## Global importance (mean |contribution| over a "
        "50/50 fraud / legitimate test sample)",
        "",
        "| feature | mean abs Shapley | permutation importance "
        "(drop in PR-AUC) | impurity importance |",
        "|---|---|---|---|",
    ]

    for f in g_imp.index[:12]:

        lines.append(
            f"| `{f}` | {g_imp[f]:.4f} | "
            f"{perm_s[f]:.4f} | {impurity[f]:.4f} |"
        )

    lines += [
        "",
        f"Rank agreement (Spearman): "
        f"Shapley vs permutation = "
        f"{agree['shapley_vs_permutation']:.2f}, "
        f"Shapley vs impurity = "
        f"{agree['shapley_vs_impurity']:.2f}. "
        "Disagreement is normal and informative: "
        "impurity importance is biased toward features with many split points, "
        "permutation importance measures effect on accuracy, "
        "Shapley measures effect on the model's output.",
        "",
    ]

    # ---------------------------------------------------------
    # 7. GLOBAL EXPLANATION CHART
    # ---------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    g_imp.head(12)[::-1].plot.barh(
        ax=ax,
        color="#2a6fbb",
    )

    ax.set_xlabel(
        "mean |contribution|"
    )

    ax.set_title(
        "Global feature importance (Shapley)"
    )

    fig.tight_layout()

    fig.savefig(
        fig_dir / f"shap_global_{dataset}.png",
        dpi=130,
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 8. FAITHFULNESS / DELETION CHECK
    # ---------------------------------------------------------

    hi = np.where(
        scores >= np.quantile(scores, 0.99)
    )[0][:100]

    hi_expl = explainer.explain(
        X_te.iloc[hi]
    )

    chk = deletion_check(
        predict,
        X_te.iloc[hi],
        hi_expl,
        background,
        k=3,
        seed=seed,
    )

    lines += [
        "## Faithfulness (deletion) check on the top-1% scored transactions",
        "",
        f"Neutralising the top-3 attributed features lowers the score by "
        f"{chk['mean_drop_top_features']:.3f} on average, "
        f"versus {chk['mean_drop_random_features']:.3f} for 3 random features. "
        f"Top-3 beat random on "
        f"{chk['top_beats_random_share'] * 100:.0f}% of {chk['n']} transactions.",
        "",
    ]

    # ---------------------------------------------------------
    # 9. LIMITATIONS
    # ---------------------------------------------------------

    lines += [
        "## Limits you must state",
        "",
        "- Attributions describe the MODEL, not the world: "
        "they do not prove why fraud happened.",
        "- They depend on the background set "
        "(here: normal training transactions).",
        "- Correlated features (e.g. new device and new payee) "
        "share credit; one alone may look smaller than it is.",
        "- Monte Carlo estimates have sampling noise; "
        "raise `--n-perm` to reduce it.",
        "- UPI data is SIMULATED, so these explanations show "
        "the pipeline works, not real-world fraud drivers.",
    ]

    # ---------------------------------------------------------
    # 10. SAVE REPORT
    # ---------------------------------------------------------

    report_path = (
        out_dir / f"phase8_explainability_{dataset}.md"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    logger.info(
        "Wrote %s",
        report_path,
    )

    print(
        "\n".join(lines)
    )


if __name__ == "__main__":

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--dataset",
        default="upi",
        choices=["upi", "creditcard"],
    )

    ap.add_argument(
        "--n-alerts",
        type=int,
        default=5,
    )

    ap.add_argument(
        "--n-global",
        type=int,
        default=300,
    )

    ap.add_argument(
        "--n-perm",
        type=int,
        default=64,
    )

    ap.add_argument(
        "--backend",
        default="builtin",
        choices=["builtin", "shap"],
    )

    a = ap.parse_args()

    run(
        a.dataset,
        a.n_alerts,
        a.n_global,
        a.backend,
        a.n_perm,
    )
