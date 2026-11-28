"""Tests for preprocessing, fusion and (when PyTorch is present) the autoencoder."""
import numpy as np
import pandas as pd
import pytest

from src.common.exceptions import DataValidationError
from src.models.fusion import log_error, logit, oof_scores
from src.models.preprocessing import AEPreprocessor


def _frame(rng, n=500):
    return pd.DataFrame({"amount_inr": rng.lognormal(6, 1, n), "is_night": rng.integers(0, 2, n),
                         "txn_count_last_1h": rng.poisson(0.3, n)})


def test_preprocessor_standardises_normal_rows_and_clips():
    rng = np.random.default_rng(0)
    X = _frame(rng)
    pre = AEPreprocessor(clip=10).fit(X)
    Z = pre.transform(X)
    assert Z.dtype == np.float32 and abs(Z[:, 0].mean()) < 1e-3 and abs(Z[:, 0].std() - 1) < 1e-2
    extreme = X.iloc[:1].copy()
    extreme["amount_inr"] = 1e12
    assert pre.transform(extreme).max() <= 10          # clipping protects the network


def test_preprocessor_uses_training_statistics_only_and_checks_columns():
    rng = np.random.default_rng(1)
    pre = AEPreprocessor().fit(_frame(rng))
    with pytest.raises(DataValidationError):
        pre.transform(_frame(rng).drop(columns=["is_night"]))
    with pytest.raises(DataValidationError):
        AEPreprocessor().fit(_frame(rng).iloc[0:0])


def test_logit_and_log_error_are_finite_at_extremes():
    assert np.isfinite(logit(np.array([0.0, 1.0]))).all()
    assert np.isfinite(log_error(np.array([0.0, 1e-30]))).all()


def test_oof_scores_returns_probability_for_every_row():
    rng = np.random.default_rng(2)
    y = np.array([1] * 20 + [0] * 180)
    F = np.column_stack([rng.normal(size=200) + 2 * y, rng.normal(size=200)])
    s = oof_scores(F, y)
    assert s.shape == (200,) and (0 <= s).all() and (s <= 1).all()
    assert s[y == 1].mean() > s[y == 0].mean()


def test_autoencoder_learns_to_reconstruct_normal_better_than_outliers():
    from src.models.autoencoder import reconstruction_error, torch_available, train_autoencoder
    if not torch_available():                       # not installed OR blocked by the OS
        pytest.skip("PyTorch is unavailable on this machine")
    rng = np.random.default_rng(3)
    base = rng.normal(size=(2000, 2))
    X = np.hstack([base, base * 2, base[:, :1] - base[:, 1:]]).astype(np.float32)   # 5 features, rank-2 structure
    model, hist = train_autoencoder(X[:1500], X[1500:], [8], 2, epochs=60, batch_size=128,
                                    lr=1e-2, weight_decay=0.0, patience=10, seed=0)
    outliers = rng.normal(size=(200, 5)).astype(np.float32) * 3          # break the learned structure
    assert hist[-1]["val_loss"] < hist[0]["val_loss"]
    assert reconstruction_error(model, outliers).mean() > 5 * reconstruction_error(model, X[1500:]).mean()
