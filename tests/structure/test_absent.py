"""What contract section 14.3 says must be absent really is absent (updated for piece 14.2).

Running new structure predictions needs a rented GPU the owner has not approved, and AlphaFold 3's weights
terms restrict who may use them, so `submit_prediction` is absent rather than stubbed.
`predict_mutation_effect` is absent because a predicted wild-type versus mutant difference is not evidence
(near-zero correlation across 1,154 mutations). Neither may come back, and neither may appear as a stub
that returns "not implemented": a tool the model can see is a tool it will try.

Piece 14.2 (approved 2026-11-03) added `geometry.py` and `verdict.py`, which may import **numpy and gemmi
and nothing else**. The checks that said "no geometry at all" are now the narrower ones the contract
allows: only the geometry module may touch a geometry library, no unapproved structure library appears
anywhere, coordinates are parsed by gemmi rather than by hand-written column slicing, and no module can
run or queue a prediction of its own.

The source checks below run on the code with every comment and string literal removed, because docstrings
legitimately *explain* why the absent functions do not exist.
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
    """14.1 listed four modules; 14.2 adds `geometry.py` and `verdict.py` and nothing else."""
    assert MODULE_NAMES == [
        "bioagents.structure.cache",
        "bioagents.structure.geometry",
        "bioagents.structure.numbering",
        "bioagents.structure.sources",
        "bioagents.structure.tools",
        "bioagents.structure.verdict",
    ]
    assert len(SOURCE_FILES) == 7, "six modules plus the package __init__"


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
# Only the approved geometry libraries, only in the geometry module
# --------------------------------------------------------------------------------------------------

# Contract 14.2: "may import 14.1 plus numpy and gemmi". Everything else on this list is an unapproved
# dependency, which rule 1 of CLAUDE.md forbids adding without the owner's say-so.
APPROVED_GEOMETRY_LIBRARIES = frozenset({"gemmi", "numpy"})
UNAPPROVED_STRUCTURE_LIBRARIES = frozenset(
    {"Bio", "biopython", "scipy", "MDAnalysis", "prody", "openmm", "rdkit", "pymol", "freesasa",
     "torch", "jax", "tensorflow", "pyrosetta", "openbabel"}
)


def test_no_unapproved_structure_or_model_library_is_imported():
    for path in SOURCE_FILES:
        for module in imported_modules(path):
            root = module.split(".")[0]
            assert root not in UNAPPROVED_STRUCTURE_LIBRARIES, f"{path} imports {module}"


def test_only_the_geometry_module_touches_a_geometry_library():
    """The sources, numbering, cache, verdict and tool layers stay free of coordinate code."""
    for path in SOURCE_FILES:
        roots = {module.split(".")[0] for module in imported_modules(path)}
        used = roots & APPROVED_GEOMETRY_LIBRARIES
        if path.endswith("geometry.py"):
            assert used == APPROVED_GEOMETRY_LIBRARIES, "geometry.py reads coordinates with gemmi and numpy"
        else:
            assert used == set(), f"{path} imports {used}; only geometry.py may"


@pytest.mark.parametrize(
    "token",
    [
        "HETATM",       # coordinate records: gemmi parses the file, we never slice columns ourselves
        "_atom_site",   # the mmCIF coordinate loop
        "CRYST1",
        "sqrt",         # distances come from numpy, not from hand-written maths
        "hypot",
        "euclidean",
        "distance_matrix",
    ],
)
def test_no_coordinate_file_is_parsed_by_hand(token):
    for path in SOURCE_FILES:
        assert token.lower() not in code_only(path).lower(), f"{path} looks like hand-rolled parsing ({token})"


def test_no_module_slurps_a_structure_file_itself():
    """Coordinates reach the code only through gemmi's reader, given a path the store produced."""
    for path in SOURCE_FILES:
        code = code_only(path)
        assert "read_bytes" not in code, path
        assert "iter_lines" not in code, path
        if not path.endswith("cache.py"):  # the response cache does read its own JSON entries
            assert "read_text" not in code, path


def test_coordinates_are_read_only_from_a_path_the_store_built():
    """`gemmi.read_structure` is called in exactly one place, on the file `load_structure` checked."""
    geometry = next(path for path in SOURCE_FILES if path.endswith("geometry.py"))
    code = code_only(geometry)
    assert code.count("gemmi.read_structure") == 1
    tree = ast.parse(Path(geometry).read_text(encoding="utf-8"))
    readers = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and "gemmi.read_structure" in ast.unparse(node)
    ]
    assert [node.name for node in readers] == ["load_structure"]
    # Nothing else in the package opens a coordinate file by name.
    for path in SOURCE_FILES:
        if not path.endswith("geometry.py"):
            assert "read_structure" not in code_only(path), path


def test_a_download_writes_one_file_and_nothing_else(http, tmp_path):
    hit = afdb_predictions(http, h.GBA_ID)[0]
    destination = tmp_path / "files"
    path = fetch_structure_file(http, hit, destination)
    assert [p.name for p in destination.iterdir()] == [path.name]
    assert path.suffix == ".cif"


def test_the_public_surface_promises_no_prediction_run():
    """Nothing exported anywhere offers to run a prediction or to judge a mutant structure."""
    exported = set(structure_package.__all__)
    for module in MODULES:
        exported |= set(getattr(module, "__all__", []) or [])
    for name in exported:
        assert not re.search(r"(?i)(submit|predict_|mutation_effect|mutant)", name), name
    assert "check_residue_numbering" in structure_package.__all__
    assert "find_structures" in structure_package.__all__


def test_the_geometry_half_is_reachable_through_its_modules():
    """14.2's four tool factories exist, so "absent" above means absent on purpose, not unbuilt."""
    from bioagents.structure import geometry, tools, verdict

    for name in ("measure_geometry", "interface_contacts", "get_confidence"):
        assert callable(getattr(geometry, name))
    assert callable(verdict.evaluate_claim)
    for name in ("make_measure_geometry_tool", "make_interface_contacts_tool",
                 "make_get_confidence_tool", "make_evaluate_claim_tool", "make_geometry_tools"):
        assert callable(getattr(tools, name))


def test_no_module_can_queue_or_run_a_structure_prediction():
    """Contract 14.3: no job submission, no local model run, no third-party prediction service."""
    for path in SOURCE_FILES:
        code = code_only(path).lower()
        for token in ("colabfold", "openfold", "boltz", "esmfold", "alphafold3", "af3",
                      "subprocess", "nvidia", "cuda", "sbatch", "runpod", "modal.run"):
            assert token not in code, f"{path} looks like it can run a prediction ({token})"
