"""
Stage-2 partial charges: charge methods, COMPASS bond increments and the
neutralization of the written charges (forcefields/partial_charges.py).
"""

import logging
from pathlib import Path

import pytest
from rdkit import Chem

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.core.system import System
from AutoPoly.forcefields.partial_charges import (
    BondIncrementCharges,
    neutralize_composition,
    round_charges,
)
from AutoPoly.models.molecule import Molecule
from AutoPoly.models.polymer import Polymer
from AutoPoly.monomers.monomer_generator import SMARTSTyper
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig
from AutoPoly.pipeline.packer import BoxPacker
from AutoPoly.pipeline.typing import UnitTyper

REPO = Path(__file__).resolve().parent.parent.parent
COMPASS_LT = REPO / "AutoPoly" / "extern" / "moltemplate" / "force_fields" / "compass_published.lt"
PMMA = ["CC(C)(C(=O)OC)[*]", "[*]CC(C)(C(=O)OC)[*]", "[*]CC(C)C(=O)OC"]
# compass_published.lt has no c3prime-c4-c4 angle, so COMPASS refuses PMMA
PVAC = ["CC(OC(C)=O)[*]", "[*]CC(OC(C)=O)[*]", "[*]CC(OC(C)=O)"]


def _geometry(tmp_path, models, name="sys"):
    system = System(out=str(tmp_path / "out"))
    return GeometryBuilder(system, name, GeometryConfig(use_mc_chain_growth=False)).build(models)


def _lt_charges(path):
    """Charges in units of 1e-4 e from the Data Atoms block of a .lt file."""
    out, inside = [], False
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s == 'write("Data Atoms") {':
            inside = True
        elif inside and s == "}":
            break
        elif inside and s:
            out.append(round(float(s.split()[3]) * 10**4))
    return out


def _chain_totals(build_dir, geom_dir):
    """Exact written total (1e-4 e) of every chain, from its variant files."""
    import json
    geometry = json.loads((Path(geom_dir) / "geometry.json").read_text())
    totals = []
    for chain in geometry["chains"]:
        totals.append(sum(sum(_lt_charges(build_dir / f"{p['variant']}.lt"))
                          for p in chain["placements"]))
    return totals


# ---------------------------------------------------------------------------
# Rounding / neutralization helpers
# ---------------------------------------------------------------------------
def test_round_charges_hits_the_total_exactly():
    charges = [0.33333, 0.33333, 0.33333]
    assert sum(round_charges(charges, 10000)) == 10000
    assert round_charges([0.12344, -0.12344], 0) == [1234, -1234]
    # the residual goes to the atoms whose rounding was furthest off
    assert round_charges([0.00004, 0.00001], 1) == [1, 0]


def test_neutralize_composition_is_exact_for_the_copies():
    # head + 98 middles + tail, middle carries a rounding-sized excess
    charges = {"h": [0.1, -0.05], "m": [0.20003, -0.2], "t": [-0.05, 0.0]}
    formal = {"h": 0, "m": 0, "t": 0}
    counts = {"h": 1, "m": 98, "t": 1}
    new, excess, residual = neutralize_composition(charges, formal, counts)
    assert excess == pytest.approx(98 * 3e-5)
    assert residual == 0
    total = sum(counts[u] * sum(round(q * 1e4) for q in new[u]) for u in counts)
    assert total == 0


def test_neutralize_composition_keeps_exact_charges():
    charges = {"h": [-0.18, 0.06, 0.06, 0.06, 0.05], "t": [-0.05]}
    new, excess, _ = neutralize_composition(charges, {"h": 0, "t": 0}, {"h": 1, "t": 1})
    assert excess == pytest.approx(0, abs=1e-12)
    assert new == charges


def test_neutralize_composition_targets_the_formal_charge():
    new, excess, _ = neutralize_composition({"a": [0.9, 0.3]}, {"a": 1}, {"a": 1})
    assert excess == pytest.approx(0.2)
    assert new["a"] == [0.8, 0.2]


# ---------------------------------------------------------------------------
# COMPASS bond increments
# ---------------------------------------------------------------------------
def test_compass_bond_increments():
    increments = BondIncrementCharges(COMPASS_LT)
    assert increments.increments[("c4", "h1")] == (-0.053, 0.053)
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    SMARTSTyper("compass", verbose=False).assign_atom_types(mol)
    charges, missing = increments.charges(mol)
    assert not missing
    assert sum(charges) == pytest.approx(0, abs=1e-12)
    # CH3: 3 x c4-h1, c4-c4 = 0
    assert charges[0] == pytest.approx(-0.159)
    assert charges[2] == pytest.approx(-0.16 - 0.41)  # O: c4-o2h, h1-o2h


def test_compass_charges_are_written_to_the_lt_files(tmp_path):
    geom = _geometry(tmp_path, [Molecule(Count=2, Smiles="CCO", Name="ethanol")])
    UnitTyper(geom.dir, "compass").type()
    charges = _lt_charges(Path(geom.dir).parent / "build" / "compass" / "ethanol.lt")
    assert charges[0] == -1590 and sum(charges) == 0


# ---------------------------------------------------------------------------
# Charge methods
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ff, options, message", [
    ("oplsaa", {"charge_method": "gasteiger"}, "part of the force field"),
    ("compass", {"nagl_model": "x.pt"}, "part of the force field"),
    ("gaff2", {"charge_method": "none"}, "charge_method must be one of"),
    ("dreiding", {"charge_method": "resp"}, "charge_method must be one of"),
])
def test_charge_options_are_validated(tmp_path, ff, options, message):
    geom = _geometry(tmp_path, [Molecule(Count=1, Smiles="CCO", Name="ethanol")])
    with pytest.raises(ValidationError, match=message):
        UnitTyper(geom.dir, ff, typer_options=options)


def test_dreiding_gets_gasteiger_charges_unless_none(tmp_path):
    geom = _geometry(tmp_path, [Molecule(Count=1, Smiles="CCO", Name="ethanol")])
    UnitTyper(geom.dir, "dreiding").type()
    path = Path(geom.dir).parent / "build" / "dreiding" / "ethanol.lt"
    charges = _lt_charges(path)
    assert charges[2] < -3000 and sum(charges) == 0  # hydroxyl O
    UnitTyper(geom.dir, "dreiding", typer_options={"charge_method": "none"}).type()
    assert set(_lt_charges(path)) == {0}


def test_nagl_charges_for_gaff2(tmp_path):
    pytest.importorskip("openff.nagl")
    geom = _geometry(tmp_path, [Molecule(Count=1, Smiles="CCO", Name="ethanol")])
    UnitTyper(geom.dir, "gaff2", typer_options={"charge_method": "nagl"}).type()
    charges = _lt_charges(Path(geom.dir).parent / "build" / "gaff2" / "ethanol.lt")
    assert sum(charges) == 0 and charges[2] < -5000


# ---------------------------------------------------------------------------
# Neutralization in UnitTyper
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ff, sequence", [
    ("gaff2", PMMA), ("oplsaa", PMMA), ("dreiding", PMMA), ("compass", PVAC)])
def test_written_chains_are_exactly_neutral(tmp_path, ff, sequence):
    geom = _geometry(tmp_path, [Polymer(chain_num=2, sequence=sequence,
                                        tacticity="syndiotactic")])
    UnitTyper(geom.dir, ff).type()
    build = Path(geom.dir).parent / "build" / ff
    assert set(_chain_totals(build, geom.dir)) == {0}


def test_written_long_chain_is_exactly_neutral(tmp_path):
    seq = [PMMA[0]] + [PMMA[1]] * 30 + [PMMA[2]]
    geom = _geometry(tmp_path, [Polymer(chain_num=1, sequence=seq)])
    UnitTyper(geom.dir, "gaff2").type()
    build = Path(geom.dir).parent / "build" / "gaff2"
    assert _chain_totals(build, geom.dir) == [0]


def test_analog_types_are_neutralized_with_a_warning(tmp_path, caplog):
    # hexamethyldisiloxane: oplsaa.lt has no siloxane O, the silyl-ether
    # types leave -0.05 e
    geom = _geometry(tmp_path, [Molecule(Count=1, Smiles="C[Si](C)(C)O[Si](C)(C)C",
                                         Name="hmds")])
    with caplog.at_level(logging.INFO, logger="AutoPoly.core.logger"):
        UnitTyper(geom.dir, "oplsaa").type()
    charges = _lt_charges(Path(geom.dir).parent / "build" / "oplsaa" / "hmds.lt")
    assert sum(charges) == 0
    assert "not group-neutral" in caplog.text


def test_charge_file_is_replaced_when_it_contradicts_system_data(tmp_path):
    packer = BoxPacker.__new__(BoxPacker)
    packer.moltemplate_dir = tmp_path
    (tmp_path / "system.in.init").write_text("atom_style full\n")
    (tmp_path / "system.data").write_text(
        "LAMMPS data\n\n2 atoms\n\nAtoms  # full\n\n"
        "1 1 1 -0.1500 0 0 0\n2 1 2 0.1500 1 0 0\n")
    charges = tmp_path / "system.in.charges"
    charges.write_text("    set type 1 charge -0.15\n    set type 2 charge 0.15\n")
    packer._reconcile_charges_file("oplsaa")
    assert "set type" in charges.read_text()          # consistent: kept
    charges.write_text("    set type 1 charge -0.18\n    set type 2 charge 0.15\n")
    packer._reconcile_charges_file("oplsaa")
    assert "set " not in charges.read_text()          # contradicts: replaced
    charges.unlink()
    packer._reconcile_charges_file("compass")
    assert charges.read_text().startswith("# Partial charges are in system.data")
    charges.unlink()
    packer._reconcile_charges_file("gaff2")
    assert not charges.exists()

