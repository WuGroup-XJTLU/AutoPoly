#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Partial charges for the table force fields (stage 2).

Where the charges come from:

* OPLS-AA / L-OPLS: per-type charges of the force field (``<fdefn>_dict.pkl``).
* COMPASS: bond increments (the "Data Charge By Bond" table of the .lt file),
  summed per atom here so they end up in the Data Atoms section.
* GAFF / GAFF2 / DREIDING: computed per molecule or per full chain, with
  ``charge_method`` "gasteiger" (RDKit, default), "nagl" (OpenFF NAGL GNN,
  AM1-BCC quality) or "am1bcc" (AmberTools through the OpenFF toolkit).

``neutralize_composition`` then makes the charges that are *written* sum
exactly to the formal charge of each chain or molecule.  Monomer variants are
shared between positions of a chain, so the written chain is a composition of
variant files; the uniform shift is computed for that composition and the
rounding to the written precision is done in integer units, so the written
totals are exact rather than off by the accumulated rounding error.
"""
import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem

from ..core.exceptions import GenerationError
from ..core.system import logger

#: Charge methods for the force fields without a charge table.
CHARGE_METHODS = ("gasteiger", "nagl", "am1bcc")

#: Decimals of the charges written to the Data Atoms sections.
CHARGE_DECIMALS = 4
_SCALE = 10 ** CHARGE_DECIMALS


# ----------------------------------------------------------------------
# Computed charges
# ----------------------------------------------------------------------
def compute_partial_charges(
    mol: Chem.Mol, method: str, nagl_model: Optional[str] = None
) -> List[float]:
    """
    Partial charges (e) of an RDKit molecule with explicit hydrogens.

    Args:
        mol: Sanitized molecule (a whole chain or a small molecule).
        method: "gasteiger", "nagl" or "am1bcc".
        nagl_model: NAGL model file; None tries the known models newest-first.

    Raises:
        GenerationError: Unknown method, or the OpenFF backend is missing or
            fails.
    """
    if method == "gasteiger":
        AllChem.ComputeGasteigerCharges(mol)
        charges, undefined = [], []
        for atom in mol.GetAtoms():
            q = atom.GetDoubleProp("_GasteigerCharge")
            if not math.isfinite(q):
                undefined.append(f"{atom.GetSymbol()}{atom.GetIdx()}")
                q = 0.0
            charges.append(q)
        if undefined:
            logger.warning(
                f"RDKit has no Gasteiger parameters for {', '.join(undefined[:10])}"
                f"{' ...' if len(undefined) > 10 else ''}: charge set to 0 before "
                "neutralization"
            )
        return charges
    if method not in CHARGE_METHODS:
        raise GenerationError(
            f"Unknown charge_method {method!r}; use one of {list(CHARGE_METHODS)}"
        )

    from .openff_typing import OPENFF_INSTALL_HINT, assign_nagl_charges

    try:
        from openff.toolkit import Molecule
        from openff.units import unit
    except ImportError as e:
        raise GenerationError(
            f"charge_method={method!r} needs openff-toolkit ({e}). "
            f"{OPENFF_INSTALL_HINT}"
        ) from e
    offmol = Molecule.from_rdkit(
        mol, allow_undefined_stereo=True, hydrogens_are_explicit=True
    )
    if offmol.n_atoms != mol.GetNumAtoms() or any(
        a.GetAtomicNum() != offmol.atom(i).atomic_number
        for i, a in enumerate(mol.GetAtoms())
    ):
        raise GenerationError(
            "OpenFF conversion changed the atom order; cannot map charges back"
        )
    if method == "nagl":
        assign_nagl_charges(offmol, nagl_model)
    else:
        if mol.GetNumAtoms() > 300:
            logger.warning(
                f"AM1-BCC on {mol.GetNumAtoms()} atoms (a whole chain) runs "
                "sqm on the full molecule and can take very long; "
                "charge_method='nagl' gives AM1-BCC-like charges in seconds"
            )
        try:
            offmol.assign_partial_charges(partial_charge_method="am1bcc")
        except Exception as e:
            raise GenerationError(
                f"AM1-BCC charge assignment failed: {e}. It needs AmberTools "
                "(antechamber/sqm) or OpenEye; charge_method='nagl' or "
                "'gasteiger' do not."
            ) from e
    return [float(q) for q in offmol.partial_charges.m_as(unit.elementary_charge)]


# ----------------------------------------------------------------------
# COMPASS bond increments
# ----------------------------------------------------------------------
class BondIncrementCharges:
    """
    Per-atom charges from the bond increments of a moltemplate .lt file.

    Each bond i-j adds dq_i to atom i and dq_j = -dq_i to atom j; the
    increments are looked up by the bond-equivalence names ("~b<name>~") of
    the two atom types, as moltemplate's charge_by_bond.py does.  Bonds
    without an increment contribute nothing (also as in moltemplate) and are
    reported.
    """

    _REPLACE = re.compile(r"replace\{\s*@atom:(\S+)\s+@atom:\S*?~b(\S+?)~a")
    _SECTION = re.compile(r'write_once\("Data Charge By Bond"\)\s*\{(.*?)\n\s*\}', re.S)
    _ENTRY = re.compile(r"@atom:\S*?~b(\S+?)~a\S*\s+@atom:\S*?~b(\S+?)~a\S*\s+(\S+)\s+(\S+)")

    def __init__(self, lt_path: Path) -> None:
        text = Path(lt_path).read_text()
        self.bond_name = {m[1]: m[2] for m in self._REPLACE.finditer(text)}
        self.increments: Dict[Tuple[str, str], Tuple[float, float]] = {}
        for section in self._SECTION.findall(text):
            for line in section.splitlines():
                m = self._ENTRY.search(line.split("#", 1)[0])
                if m:
                    self.increments[(m[1], m[2])] = (float(m[3]), float(m[4]))
        if not self.increments:
            raise GenerationError(f"No bond increments found in {lt_path}")

    def charges(self, mol: Chem.Mol) -> Tuple[List[float], Set[Tuple[str, str]]]:
        """(per-atom charges, bond-name pairs without an increment)."""
        def bname(atom):
            atype = atom.GetProp("AtomType")[len("@atom:"):]
            return self.bond_name.get(atype, atype)

        charges = [0.0] * mol.GetNumAtoms()
        missing = set()
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bi, bj = bname(mol.GetAtomWithIdx(i)), bname(mol.GetAtomWithIdx(j))
            if (bi, bj) in self.increments:
                dqi, dqj = self.increments[(bi, bj)]
            elif (bj, bi) in self.increments:
                dqj, dqi = self.increments[(bj, bi)]
            else:
                missing.add(tuple(sorted((bi, bj))))
                continue
            charges[i] += dqi
            charges[j] += dqj
        return charges, missing


# ----------------------------------------------------------------------
# Neutralization of the written charges
# ----------------------------------------------------------------------
def round_charges(charges: Sequence[float], total_units: int) -> List[int]:
    """
    Charges in units of 10**-CHARGE_DECIMALS e that sum to ``total_units``.

    Nearest rounding, then the remaining difference is assigned one unit at
    a time to the atoms whose rounding error points the other way the most
    (largest-remainder method; ties by atom order).
    """
    scaled = [q * _SCALE for q in charges]
    units = [int(round(s)) for s in scaled]
    missing = total_units - sum(units)
    if missing and units:
        sign = 1 if missing > 0 else -1
        base, extra = divmod(abs(missing), len(units))
        order = sorted(range(len(units)),
                       key=lambda i: (-sign * (scaled[i] - units[i]), i))
        for rank, i in enumerate(order):
            units[i] += sign * (base + (1 if rank < extra else 0))
    return units


def neutralize_composition(
    charges: Mapping[str, Sequence[float]],
    formal: Mapping[str, int],
    counts: Mapping[str, int],
) -> Tuple[Dict[str, List[float]], float, float]:
    """
    Shift and round per-unit charges so the composition is exactly neutral.

    A composition is ``counts[u]`` copies of unit ``u`` (e.g. the variant
    files of one chain, or one molecule).  Every atom is shifted by the same
    amount so that the total equals the summed formal charges, then each
    unit is rounded to CHARGE_DECIMALS such that the copies add up exactly.

    Returns:
        (rounded charges per unit, excess charge of the composition before
        the shift, residual of the rounded composition (0 unless the unit
        counts make an exact split impossible)).
    """
    names = sorted(counts)
    n_atoms = sum(counts[u] * len(charges[u]) for u in names)
    target = sum(counts[u] * int(formal[u]) for u in names)
    excess = math.fsum(counts[u] * math.fsum(charges[u]) for u in names) - target
    shift = excess / n_atoms if n_atoms and abs(excess) > 1e-9 else 0.0
    shifted = {u: [q - shift for q in charges[u]] for u in names}

    unit_totals = {u: int(round(math.fsum(shifted[u]) * _SCALE)) for u in names}
    left = target * _SCALE - sum(counts[u] * unit_totals[u] for u in names)
    for u in sorted(names, key=lambda u: (counts[u], u)):  # fewest copies first
        if left == 0:
            break
        step = int(left / counts[u])  # toward zero
        unit_totals[u] += step
        left -= step * counts[u]

    rounded = {
        u: [k / _SCALE for k in round_charges(shifted[u], unit_totals[u])]
        for u in names
    }
    return rounded, excess, left / _SCALE
