"""What contract section 14.3 says must be absent really is absent.

Running new structure predictions needs a rented GPU the owner has not approved, and AlphaFold 3's weights
terms restrict who may use them, so `submit_prediction` is absent rather than stubbed.
`predict_mutation_effect` is absent because a predicted wild-type versus mutant difference is not evidence
(near-zero correlation across 1,154 mutations). Geometry, confidence metrics and coordinate parsing are
piece 4.4, blocked on a geometry dependency, so this package reads API *metadata* only.

The source checks below run on the code with every comment and string literal removed, because docstrings
legitimately *explain* why the two functions do not exist.
"""
from __future__ import annotations

import ast
import importlib
import pkgutil
import re
from pathlib import Path

import pytest

import bioagents.structure as structure_package
from bioagents.structure import afdb_predictions, fetch_structure_file

from . import helpers as h

FORBIDDEN_NAMES = ("submit_prediction", "predict_mutation_effect")

MODULE_NAMES = sorted(
    module.name for module in pkgutil.iter_modules(structure_package.__path__, "bioagents.structure.")
)
MODULES = [importlib.import_module(name) for name in MODULE_NAMES]
SOURCE_FILES = sorted({module.__file__ for module in [structure_package, *MODULES] if module.__file__})


class _BlankStrings(ast.NodeTransformer):
    """Replace every string literal (docstrings included) with an empty one."""

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        if isinstance(node.value, str):
            return ast.copy_location(ast.Constant(value=""), node)
        return node


def code_only(path: str) -> str:
    """The module's executable code: comments dropped, string literals emptied."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return ast.unparse(_BlankStrings().visit(tree))


def imported_modules(path: str) -> set[str]:
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_the_package_holds_only_the_modules_the_contract_lists():
    assert MODULE_NAMES == [
        "bioagents.structure.cache",
        "bioagents.structure.numbering",
        "bioagents.structure.sources",
        "bioagents.structure.tools",
    ]
    assert len(SOURCE_FILES) == 5, "four modules plus the package __init__"


# --------------------------------------------------------------------------------------------------
# submit_prediction and predict_mutation_effect
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", FORBIDDEN_NAMES)
def test_the_forbidden_functions_are_not_importable(name):
    assert not hasattr(structure_package, name)
    assert name not in structure_package.__all__
    for module in MODULES:
        assert not hasattr(module, name), f"{module.__name__} exposes {name}"


@pytest.mark.parametrize("name", FORBIDDEN_NAMES)
def test_the_forbidden_functions_are_not_defined_anywhere(name):
    pattern = re.compile(rf"\b(?:def|class)\s+{name}\b")
    for path in SOURCE_FILES:
        assert not pattern.search(code_only(path)), f"{path} defines {name}"


@pytest.mark.parametrize("name", FORBIDDEN_NAMES)
def test_the_forbidden_names_appear_only_in_prose(name):
    """They may be explained in a docstring; no code may refer to them."""
    for path in SOURCE_FILES:
        assert name not in code_only(path), f"{path} refers to {name} in code"
    assert any(name in Path(path).read_text(encoding="utf-8") for path in SOURCE_FILES), (
        f"{name} is not even explained in a docstring, so a reader cannot tell it was left out on purpose"
    )


# --------------------------------------------------------------------------------------------------
# No geometry, no coordinate parsing
# --------------------------------------------------------------------------------------------------

GEOMETRY_LIBRARIES = frozenset(
    {"gemmi", "Bio", "biopython", "numpy", "scipy", "MDAnalysis", "prody", "openmm", "rdkit", "pymol", "freesasa"}
)


def test_no_geometry_or_structure_parsing_library_is_imported():
    for path in SOURCE_FILES:
        for module in imported_modules(path):
            root = module.split(".")[0]
            assert root not in GEOMETRY_LIBRARIES, f"{path} imports {module}; geometry is piece 4.4"


@pytest.mark.parametrize(
    "token",
    [
        "HETATM",  # coordinate records
        "_atom_site",  # the mmCIF coordinate loop
        "CRYST1",
        "sqrt",
        "linalg",
        "hypot",
        "euclidean",
        "distance_matrix",
        "pLDDT",  # confidence metrics are piece 4.4's get_confidence
        "ipTM",
        "centroid",
        "coordinates",
    ],
)
def test_no_coordinate_or_geometry_token_appears_in_the_code(token):
    for path in SOURCE_FILES:
        assert token.lower() not in code_only(path).lower(), f"{path} looks like it touches coordinates ({token})"


def test_the_package_never_reads_a_structure_file_back():
    """A downloaded file is written and handed on by path; this piece never opens it for reading."""
    for path in SOURCE_FILES:
        code = code_only(path)
        assert "read_bytes" not in code, path
        assert "iter_lines" not in code, path
        if not path.endswith("cache.py"):  # the response cache does read its own JSON entries
            assert "read_text" not in code, path


def test_a_download_writes_one_file_and_nothing_else(http, tmp_path):
    hit = afdb_predictions(http, h.GBA_ID)[0]
    destination = tmp_path / "files"
    path = fetch_structure_file(http, hit, destination)
    assert [p.name for p in destination.iterdir()] == [path.name]
    assert path.suffix == ".cif"


def test_the_public_surface_promises_no_geometry_verdict_or_prediction_run():
    for name in structure_package.__all__:
        assert not re.search(r"(?i)(measure|geometry|distance|contact|verdict|evaluate|confidence|plddt)", name)
    assert "check_residue_numbering" in structure_package.__all__
    assert "find_structures" in structure_package.__all__
