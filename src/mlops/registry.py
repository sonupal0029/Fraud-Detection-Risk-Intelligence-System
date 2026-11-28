"""A small, auditable, file-based model registry (the idea behind the MLflow Model Registry).

Layout:  models/registry/<name>/v<N>/<artifact files> + meta.json     and     models/registry/<name>/state.json
Stages:  candidate  ->  production  ->  archived.      Exactly one version of a name is 'production'.

Safety features (each is an interview talking point):
  * every artifact is fingerprinted with SHA-256, and verified again on load (tamper / corruption check)
  * promotion needs a gate report that PASSED and a named approver; there is no silent auto-promotion
  * rollback re-activates the previous production version in one step
  * state is written atomically (temp file + rename) so a crash cannot leave a half-written state
  * every action is appended to an audit trail
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src.common.exceptions import FraudPlatformError, NotFoundError


class RegistryError(FraudPlatformError):
    """A registry rule was violated (e.g. promoting without passing gates)."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths / state
    def _dir(self, name: str) -> Path:
        if not name.replace("_", "").replace("-", "").isalnum():
            raise RegistryError(f"Invalid model name: {name!r}")           # blocks path traversal like '../x'
        return self.root / name

    def _state(self, name: str) -> dict:
        p = self._dir(name) / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"production": None, "history": [], "audit": []}

    def _save_state(self, name: str, state: dict) -> None:
        _atomic_write_json(self._dir(name) / "state.json", state)

    def _audit(self, state: dict, action: str, version: int, **extra) -> None:
        state["audit"].append({"at": _now(), "action": action, "version": version, **extra})

    # ------------------------------------------------------------------ register
    def register(self, name: str, artifact_paths: list[Path], metrics: dict, params: dict | None = None,
                 data_fingerprint: str | None = None, notes: str = "") -> int:
        """Store a new version as 'candidate'. Never changes what is serving."""
        d = self._dir(name)
        d.mkdir(parents=True, exist_ok=True)
        versions = [int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit()]
        version = max(versions, default=0) + 1
        vdir = d / f"v{version}"
        vdir.mkdir()
        files = {}
        for src in map(Path, artifact_paths):
            if not src.exists():
                shutil.rmtree(vdir)
                raise NotFoundError(f"Artifact not found: {src}")
            shutil.copy2(src, vdir / src.name)
            files[src.name] = _sha256(vdir / src.name)
        meta = {"name": name, "version": version, "stage": "candidate", "created_at": _now(), "files": files,
                "metrics": metrics, "params": params or {}, "data_fingerprint": data_fingerprint, "notes": notes}
        _atomic_write_json(vdir / "meta.json", meta)
        state = self._state(name)
        self._audit(state, "register", version)
        self._save_state(name, state)
        return version

    def meta(self, name: str, version: int) -> dict:
        p = self._dir(name) / f"v{version}" / "meta.json"
        if not p.exists():
            raise NotFoundError(f"{name} v{version} not found")
        return json.loads(p.read_text(encoding="utf-8"))

    def _set_stage(self, name: str, version: int, stage: str) -> None:
        meta = self.meta(name, version)
        meta["stage"] = stage
        _atomic_write_json(self._dir(name) / f"v{version}" / "meta.json", meta)

    # ------------------------------------------------------------------ promote / rollback
    def promote(self, name: str, version: int, gate_report: dict, approved_by: str) -> None:
        """Make `version` the production model. Requires a passed gate report AND a named human approver."""
        if not approved_by or not approved_by.strip():
            raise RegistryError("Promotion needs a named approver (a person, not an empty string).")
        if not gate_report.get("passed", False):
            raise RegistryError(f"Promotion refused: gate report did not pass ({gate_report.get('reasons', [])}).")
        self.meta(name, version)                                            # must exist
        self.verify(name, version)                                          # must be uncorrupted
        state = self._state(name)
        current = state["production"]
        if current == version:
            return
        if current is not None:
            self._set_stage(name, current, "archived")
            state["history"].append(current)
        self._set_stage(name, version, "production")
        state["production"] = version
        self._audit(state, "promote", version, approved_by=approved_by, replaced=current, gates=gate_report)
        self._save_state(name, state)

    def rollback(self, name: str, reason: str, approved_by: str) -> int:
        """Re-activate the previous production version (the one-step escape hatch)."""
        state = self._state(name)
        if not state["history"]:
            raise RegistryError("No earlier production version to roll back to.")
        if not reason or not approved_by:
            raise RegistryError("Rollback needs a reason and an approver (it goes in the audit trail).")
        bad, previous = state["production"], state["history"].pop()
        self.verify(name, previous)
        if bad is not None:
            self._set_stage(name, bad, "archived")
        self._set_stage(name, previous, "production")
        state["production"] = previous
        self._audit(state, "rollback", previous, approved_by=approved_by, reason=reason, rolled_back_from=bad)
        self._save_state(name, state)
        return previous

    # ------------------------------------------------------------------ read
    def production_version(self, name: str) -> int | None:
        return self._state(name)["production"]

    def verify(self, name: str, version: int) -> None:
        meta = self.meta(name, version)
        for fname, digest in meta["files"].items():
            if _sha256(self._dir(name) / f"v{version}" / fname) != digest:
                raise RegistryError(f"{name} v{version}: {fname} does not match its recorded SHA-256 (corrupted or modified).")

    def artifact_path(self, name: str, version: int | None, filename: str) -> Path:
        """Path to a verified artifact; version=None means the current production version."""
        version = version if version is not None else self.production_version(name)
        if version is None:
            raise NotFoundError(f"{name} has no production version")
        self.verify(name, version)
        return self._dir(name) / f"v{version}" / filename

    def audit_trail(self, name: str) -> list[dict]:
        return self._state(name)["audit"]

    def list_versions(self, name: str) -> list[dict]:
        return [self.meta(name, int(p.name[1:])) for p in sorted(self._dir(name).glob("v*"), key=lambda p: int(p.name[1:]))]
