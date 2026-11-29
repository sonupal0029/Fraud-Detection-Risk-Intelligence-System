"""Documentation and packaging must not rot: these fail when README commands, links or requirements drift from the code."""
import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
# third-party imports that are intentionally not pip-listed, with the reason
PLATFORM_SPECIFIC = {"torch": "installed per platform, see requirements.txt comment"}
TRANSITIVE_OK = {"starlette": "comes with fastapi; only used behind pytest.importorskip"}


def _requirements() -> set[str]:
    names = set()
    for f in ROOT.glob("requirements*.txt"):
        for line in f.read_text().splitlines():
            line = line.split("#")[0].strip()
            if line and not line.startswith("-"):
                names.add(re.split(r"[<>=\[; ]", line)[0].lower().replace("-", "_"))
    return names


def test_every_third_party_import_is_declared_in_a_requirements_file():
    alias = {
    "yaml": "pyyaml",
    "sklearn": "scikit_learn",
    "psycopg2": "psycopg2_binary",
    "dotenv": "python_dotenv",
}
    declared, std, missing = _requirements(), set(sys.stdlib_module_names), {}
    for folder in ("src", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                mods = ([a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import)
                        else [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
                for m in mods:
                    name = alias.get(m, m).lower().replace("-", "_")
                    if m in std or m in {"src", "tests"} or name in declared or m in PLATFORM_SPECIFIC or m in TRANSITIVE_OK:
                        continue
                    missing.setdefault(m, str(path.relative_to(ROOT)))
    assert not missing, f"imported but not in any requirements file: {missing}"


@pytest.fixture(scope="module")
def readme():
    assert README.exists(), "README.md is a required project file"
    return README.read_text(encoding="utf-8")


def test_readme_python_m_commands_point_at_real_modules(readme):
    modules = set(re.findall(r"python -m ((?:src)(?:\.\w+)+)", readme))
    assert len(modules) >= 8, "README should document the main commands"
    broken = [m for m in modules if importlib.util.find_spec(m) is None]
    assert not broken, f"README mentions modules that do not exist: {broken}"


def test_readme_relative_links_exist(readme):
    links = [l for l in re.findall(r"\]\(([^)#\s]+)\)", readme) if not l.startswith(("http://", "https://", "mailto:"))]
    assert links, "README should link to the docs"
    missing = [l for l in links if not (ROOT / l).exists()]
    assert not missing, f"README links to files that do not exist: {missing}"


def test_readme_headline_numbers_match_the_generated_reports(readme):
    import pandas as pd
    csv = ROOT / "reports" / "model_comparison_upi.csv"
    if not csv.exists():
        pytest.skip("reports not generated")
    rf = pd.read_csv(csv).set_index("model").loc["random_forest"]
    for label, value in {"PR-AUC": f"{rf.test_pr_auc:.4f}", "CI low": f"{rf.test_pr_auc_ci_low:.4f}", "CI high": f"{rf.test_pr_auc_ci_high:.4f}",
                         "recall": f"{rf.test_recall * 100:.1f}%", "precision": f"{rf.test_precision * 100:.1f}%"}.items():
        assert value in readme, f"README does not contain the current {label} ({value}); re-run the reports and update it"


def test_license_exists():
    assert (ROOT / "LICENSE").exists()
