"""What the viz layer imports must be what an install of this project installs.

Review finding 11: `bioagents.viz.render` imports matplotlib, `requirements.txt` pinned it, and
`pyproject.toml` did not declare it -- so `pip install -e .` (the README's install) left the viz
layer failing at import time, which no test caught because the developer's environment happened to
have matplotlib from another package's tree.

These tests read the declaration and check it against the interpreter actually running them, so the
declaration cannot drift from the code or from the pinned lock file without a failure here.
"""
from __future__ import annotations

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from packaging.requirements import Requirement

#: tests/viz/test_declared_dependencies.py -> the repository root.
_ROOT = Path(__file__).resolve().parents[2]
_PYPROJECT = _ROOT / "pyproject.toml"
_REQUIREMENTS = _ROOT / "requirements.txt"

#: Third-party distributions the viz layer imports directly. `matplotlib.pyplot` is deliberately not
#: used (see `render.py`), but the Figure API is, and that is the same distribution.
VIZ_IMPORTS = ("matplotlib",)


def _declared() -> dict[str, Requirement]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    requirements = [Requirement(entry) for entry in data["project"]["dependencies"]]
    return {requirement.name.lower(): requirement for requirement in requirements}


def _pinned_in_requirements(name: str) -> str | None:
    for line in _REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry and "==" in entry:
            pinned_name, _, pinned_version = entry.partition("==")
            if pinned_name.strip().lower().replace("_", "-") == name:
                return pinned_version.strip()
    return None


@pytest.mark.parametrize("name", VIZ_IMPORTS)
def test_every_distribution_the_viz_layer_imports_is_declared_in_pyproject(name: str) -> None:
    assert name in _declared(), (
        f"{name} is imported by bioagents.viz but not in pyproject.toml's dependencies: an editable "
        "install per the README would not install it"
    )


@pytest.mark.parametrize("name", VIZ_IMPORTS)
def test_the_declared_version_is_one_this_environment_actually_satisfies(name: str) -> None:
    """A declaration nobody checks is a guess; this checks it against the installed distribution."""
    requirement = _declared()[name]
    try:
        installed = version(name)
    except PackageNotFoundError:  # pragma: no cover - only in an environment without the dependency
        pytest.skip(f"{name} is not installed in this environment")
    assert requirement.specifier.contains(installed, prereleases=True), (
        f"pyproject.toml declares {requirement} but {installed} is installed"
    )


@pytest.mark.parametrize("name", VIZ_IMPORTS)
def test_the_declaration_and_the_pinned_lock_file_do_not_contradict_each_other(name: str) -> None:
    """requirements.txt is the exact lock; pyproject.toml is the minimum. The lock must satisfy it."""
    pinned = _pinned_in_requirements(name)
    assert pinned, f"{name} is not pinned in requirements.txt"
    requirement = _declared()[name]
    assert requirement.specifier.contains(pinned, prereleases=True), (
        f"requirements.txt pins {name}=={pinned}, which pyproject.toml's {requirement} excludes"
    )


def test_a_dependency_this_project_does_not_use_is_not_reported_as_declared() -> None:
    """The accepted twin: the reader above says no for a name that genuinely is not declared."""
    declared = _declared()
    assert "matplotlib" in declared
    assert "definitely-not-a-dependency" not in declared
    assert _pinned_in_requirements("definitely-not-a-dependency") is None
