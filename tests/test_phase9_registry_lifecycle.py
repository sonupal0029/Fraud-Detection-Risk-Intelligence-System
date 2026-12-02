from pathlib import Path
from src.mlops.registry import ModelRegistry


def test_registry_promotion_rollback_and_integrity(tmp_path):
    source_model = tmp_path / "model.bin"                       # self-contained: no dependence on generated, git-ignored files
    source_model.write_bytes(b"fake model bytes for the registry lifecycle test")

    registry = ModelRegistry(tmp_path / "registry")
    name = "registry_lifecycle_test"

    v1 = registry.register(
        name=name,
        artifact_paths=[source_model],
        metrics={"pr_auc": 0.85},
        notes="Lifecycle test v1",
    )
    registry.promote(
        name, v1,
        {"passed": True, "reasons": ["Test gate passed"]},
        "test-approver",
    )

    v2 = registry.register(
        name=name,
        artifact_paths=[source_model],
        metrics={"pr_auc": 0.90},
        notes="Lifecycle test v2",
    )
    registry.promote(
        name, v2,
        {"passed": True, "reasons": ["Test gate passed"]},
        "test-approver",
    )

    assert registry.production_version(name) == v2

    restored = registry.rollback(
        name,
        reason="Testing rollback",
        approved_by="test-approver",
    )

    assert restored == v1
    assert registry.production_version(name) == v1
    assert registry.meta(name, v1)["stage"] == "production"
    assert registry.meta(name, v2)["stage"] == "archived"

    registry.verify(name, v1)
    registry.verify(name, v2)

    actions = [event["action"] for event in registry.audit_trail(name)]
    assert actions == ["register", "promote", "register", "promote", "rollback"]
