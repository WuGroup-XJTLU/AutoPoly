"""
Data Atoms order of monomer variants (compute_lt_atom_order).

Stage 2 bonds consecutive monomers through read_lt_end_atoms(), which takes
the first two Data Atoms lines of each variant: line 2 of a 'first' variant
must be its connection atom.  For a head fragment with a single heavy atom
("C[*]") line 2 used to be a hydrogen, so the chain was bonded through
that H and moltemplate failed ("No bond types defined for the bond
between ... (type h1) and ... (type os)").
"""

import json

import pytest
from rdkit import Chem

from AutoPoly import generate
from AutoPoly.core.system import System
from AutoPoly.models.polymer import Polymer
from AutoPoly.monomers.monomer_generator import compute_lt_atom_order
from AutoPoly.pipeline.geometry import GeometryBuilder, GeometryConfig


class TestSingleHeavyAtomHead:
    def test_connection_atom_is_second(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("C"))
        order = compute_lt_atom_order(mol, "first", 0, 0)
        assert sorted(order) == list(range(mol.GetNumAtoms()))
        assert mol.GetAtomWithIdx(order[0]).GetSymbol() == "H"
        assert mol.GetAtomWithIdx(order[1]).GetSymbol() == "C"

    def test_multi_heavy_atom_head_unchanged(self):
        """Heads with two or more heavy atoms keep a heavy placeholder."""
        mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
        order = compute_lt_atom_order(mol, "first", 0, 1)
        assert order[:2] == [0, 1]

    def test_geometry_head_variant(self, tmp_path):
        sequence = (["C[*]"] + ["[*]OCCOC(=O)c1ccc(cc1)C(=O)[*]"] * 2
                    + ["[*]OC"])
        result = GeometryBuilder(
            System(out=str(tmp_path / "out")), "head",
            GeometryConfig(use_mc_chain_growth=False),
        ).build([Polymer(chain_num=1, sequence=sequence)])
        data = json.loads(result.json_path.read_text())
        head = next(v for v in data["variants"].values()
                    if v["variant_type"] == "first")
        assert head["atoms"][1]["element"] == "C"
        assert head["connection_atoms"]["right"] == 1
        assert [a["element"] for a in head["atoms"]].count("C") == 1


@pytest.mark.integration
def test_single_heavy_atom_head_end_to_end(tmp_path):
    """PET-like chain with a "C[*]" head through moltemplate (failed before)."""
    sequence = (["C[*]"] + ["[*]OCCOC(=O)c1ccc(cc1)C(=O)[*]"] * 3
                + ["[*]OC"])
    generate(System(out=str(tmp_path / "out")), "head",
             [Polymer(chain_num=1, sequence=sequence)], force_field="oplsaa",
             geometry_config=GeometryConfig(use_mc_chain_growth=False),
             rng_seed=3, box_size=60.0)
    project = tmp_path / "out" / "head"
    assert (project / "system.data").is_file()
    poly_lt = next(project.rglob("poly_1.lt")).read_text()
    assert "$atom:monomer[0]/C2  $atom:monomer[1]/O1" in poly_lt
