#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optional GAFF/GAFF2 atom typing through an external AmberTools antechamber.

AutoPoly does not ship AmberTools. This backend runs an ``antechamber`` the
user installed (for example ``conda install -c conda-forge ambertools``) and
copies its atom types onto the RDKit molecule. It is opt-in:

    UnitTyper(geom_dir, "gaff2",
              typer_options={"typing_backend": "antechamber"})

The executable is looked up in this order: the ``antechamber`` option (an
explicit path), ``$AMBERHOME/bin/antechamber``, then ``antechamber`` on
``PATH``. If none is found, typing fails; there is no silent fallback to the
SMARTS tables.

Only the atom types come from antechamber. Charges stay Gasteiger (computed
by the pipeline, as for the SMARTS backend), and the bonded and nonbonded
parameters still come from the bundled ``gaff.lt`` / ``gaff2.lt``. Every type
antechamber returns is therefore checked against the matching ``.lt`` file.
"""

import math
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import FrozenSet, List, Optional, Tuple, Union

from rdkit import Chem

from ..core.exceptions import ValidationError
from ..core.system import logger
from ..monomers.monomer_generator import AtomTypingError

#: Bundled moltemplate parameter file for each supported force field.
LT_FILES = {"gaff": "gaff.lt", "gaff2": "gaff2.lt"}

_FF_DIR = Path(__file__).resolve().parent.parent / "extern" / "moltemplate" / "force_fields"

_INSTALL_HINT = (
    "Install AmberTools (e.g. 'conda install -c conda-forge ambertools'), "
    "set AMBERHOME, or pass the executable path as "
    "typer_options={'typing_backend': 'antechamber', "
    "'antechamber': '/path/to/antechamber'}."
)


def find_antechamber(path: Optional[Union[str, Path]] = None) -> str:
    """
    Locate an antechamber executable.

    Args:
        path: Explicit path to the executable. When given, it must exist.

    Returns:
        Absolute path of the executable.

    Raises:
        ValidationError: No usable antechamber was found.
    """
    if path is not None:
        exe = Path(path).expanduser()
        if exe.is_file() and os.access(exe, os.X_OK):
            return str(exe.resolve())
        raise ValidationError(
            f"antechamber executable not found or not executable: {path}"
        )
    amberhome = os.environ.get("AMBERHOME")
    if amberhome:
        exe = Path(amberhome) / "bin" / "antechamber"
        if exe.is_file() and os.access(exe, os.X_OK):
            return str(exe.resolve())
    found = shutil.which("antechamber")
    if found:
        return str(Path(found).resolve())
    raise ValidationError(
        "typing_backend='antechamber' was requested but no antechamber "
        f"executable was found. {_INSTALL_HINT}"
    )


@lru_cache(maxsize=None)
def lt_atom_types(force_field: str) -> FrozenSet[str]:
    """Atom types declared in the ``Data Masses`` block of the bundled .lt."""
    path = _FF_DIR / LT_FILES[force_field]
    types = set()
    in_masses = False
    with open(path) as f:
        for line in f:
            stripped = line.strip()
            if 'write_once("Data Masses")' in stripped:
                in_masses = True
                continue
            if in_masses:
                if stripped.startswith("}"):
                    break
                if stripped.startswith("@atom:"):
                    types.add(stripped.split()[0][len("@atom:"):])
    return frozenset(types)


def _atom_name(atom: Chem.Atom) -> str:
    # antechamber keeps at most 4 characters of a name and renames duplicates
    return f"{atom.GetSymbol()}{atom.GetIdx() + 1}"[:4]


def mol_to_mol2(mol: Chem.Mol) -> Tuple[str, List[Tuple[float, float, float]]]:
    """
    Serialize ``mol`` (explicit hydrogens) to Tripos MOL2 for antechamber.

    Bonds are written in Kekulé form (1/2/3). The charge column holds the
    formal charges, so their sum is the net charge. antechamber's GAFF
    typing uses only the bond graph, so the atoms are placed on a cubic
    grid (3 A spacing) instead of a real geometry: this is instant for
    long chains (a 2D depiction takes ~17 s for 1600 atoms) and gives
    every atom distinct coordinates for the order check.

    Returns:
        The MOL2 text and the coordinates written for each atom, used to
        check that antechamber kept the atom order.
    """
    work = Chem.Mol(mol)
    Chem.Kekulize(work, clearAromaticFlags=True)
    n = work.GetNumAtoms()
    side = max(1, math.ceil(n ** (1.0 / 3.0) - 1e-9))
    coords = [
        (3.0 * (i % side), 3.0 * ((i // side) % side), 3.0 * (i // side ** 2))
        for i in range(n)
    ]

    lines = [
        "@<TRIPOS>MOLECULE",
        "MOL",
        f"{work.GetNumAtoms()} {work.GetNumBonds()} 1 0 0",
        "SMALL",
        "USER_CHARGES",
        "",
        "@<TRIPOS>ATOM",
    ]
    for atom in work.GetAtoms():
        x, y, z = coords[atom.GetIdx()]
        lines.append(
            f"{atom.GetIdx() + 1:7d} {_atom_name(atom):<6s} "
            f"{x:10.4f} {y:10.4f} {z:10.4f} {atom.GetSymbol():<5s} "
            f"1 MOL {float(atom.GetFormalCharge()):8.4f}"
        )
    lines.append("@<TRIPOS>BOND")
    orders = {
        Chem.BondType.SINGLE: "1",
        Chem.BondType.DOUBLE: "2",
        Chem.BondType.TRIPLE: "3",
    }
    for i, bond in enumerate(work.GetBonds(), 1):
        order = orders.get(bond.GetBondType())
        if order is None:
            raise ValidationError(
                f"Cannot write bond {bond.GetBeginAtomIdx() + 1}-"
                f"{bond.GetEndAtomIdx() + 1} ({bond.GetBondType()}) to MOL2."
            )
        lines.append(
            f"{i:6d} {bond.GetBeginAtomIdx() + 1:5d} "
            f"{bond.GetEndAtomIdx() + 1:5d} {order}"
        )
    lines += ["@<TRIPOS>SUBSTRUCTURE", "     1 MOL         1 ****", ""]
    return "\n".join(lines), coords


def parse_mol2_atoms(text: str) -> List[tuple]:
    """Return ``(name, (x, y, z), atom_type)`` per ``@<TRIPOS>ATOM`` row."""
    rows = []
    in_atoms = False
    for line in text.splitlines():
        if line.startswith("@<TRIPOS>"):
            in_atoms = line.startswith("@<TRIPOS>ATOM")
            continue
        if in_atoms and line.strip():
            parts = line.split()
            if len(parts) < 6:
                raise AtomTypingError(f"Malformed antechamber MOL2 row: {line!r}")
            try:
                xyz = tuple(float(v) for v in parts[2:5])
            except ValueError as e:
                raise AtomTypingError(
                    f"Malformed antechamber MOL2 row: {line!r}"
                ) from e
            rows.append((parts[1], xyz, parts[5]))
    return rows


class AntechamberTyper:
    """
    Assign GAFF/GAFF2 atom types with an external antechamber.

    Drop-in replacement for :class:`SMARTSTyper` in the GAFF pipeline: it
    sets ``AtomType = '@atom:<type>'`` on every atom and leaves charges to
    the caller.
    """

    def __init__(
        self,
        force_field: str = "gaff2",
        antechamber: Optional[Union[str, Path]] = None,
        timeout: float = 600.0,
        verbose: bool = False,
    ) -> None:
        """
        Args:
            force_field: "gaff" or "gaff2".
            antechamber: Explicit path to the antechamber executable.
            timeout: Seconds allowed for one antechamber run.
            verbose: Log the types assigned to each molecule.

        Raises:
            ValidationError: Unsupported force field or antechamber not found.
        """
        if force_field not in LT_FILES:
            raise ValidationError(
                f"AntechamberTyper supports {sorted(LT_FILES)}, got '{force_field}'"
            )
        self.force_field = force_field
        self.executable = find_antechamber(antechamber)
        self.timeout = float(timeout)
        self.verbose = verbose
        # Same attribute as SMARTSTyper; GAFF charges are Gasteiger.
        self.charge_dict = {}

    def _env(self) -> dict:
        env = dict(os.environ)
        # antechamber runs helper programs and reads its DEF files from
        # $AMBERHOME. Point it at the installation the executable is in.
        env["AMBERHOME"] = str(Path(self.executable).parent.parent)
        return env

    def run(self, mol2_text: str) -> str:
        """Run antechamber on MOL2 text and return the typed MOL2 text."""
        with tempfile.TemporaryDirectory(prefix="autopoly_ac_") as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "in.mol2").write_text(mol2_text)
            cmd = [
                self.executable,
                "-i", "in.mol2", "-fi", "mol2",
                "-o", "out.mol2", "-fo", "mol2",
                "-at", self.force_field,
                "-dr", "no", "-pf", "y",
            ]
            try:
                proc = subprocess.run(
                    cmd, cwd=tmp, env=self._env(), capture_output=True,
                    text=True, timeout=self.timeout,
                )
            except subprocess.TimeoutExpired as e:
                raise AtomTypingError(
                    f"antechamber timed out after {self.timeout:g} s"
                ) from e
            out = tmp_path / "out.mol2"
            if proc.returncode != 0 or not out.is_file():
                tail = (proc.stdout + proc.stderr).strip()[-2000:]
                raise AtomTypingError(
                    f"antechamber failed (exit {proc.returncode}):\n{tail}"
                )
            return out.read_text()

    def assign_atom_types(self, mol: Chem.Mol) -> Chem.Mol:
        """
        Set ``AtomType`` on every atom of ``mol`` (in place).

        Raises:
            AtomTypingError: antechamber failed, changed the atom order, left
                an atom untyped (DU), or returned a type that the bundled
                .lt file does not define.
        """
        if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            raise AtomTypingError(
                "antechamber typing does not support dummy atoms"
            )
        mol2_text, coords = mol_to_mol2(mol)
        rows = parse_mol2_atoms(self.run(mol2_text))
        if len(rows) != mol.GetNumAtoms():
            raise AtomTypingError(
                f"antechamber returned {len(rows)} atoms for a "
                f"{mol.GetNumAtoms()}-atom molecule"
            )
        known = lt_atom_types(self.force_field)
        lt_name = LT_FILES[self.force_field]
        types = []
        for atom, xyz, (name, out_xyz, atype) in zip(mol.GetAtoms(), coords, rows):
            # antechamber renames duplicate (4-character) names, so the order
            # is checked by coordinates, and the element by the type (GAFF
            # types start with the element symbol: c3, cl, br, i, ...).
            if max(abs(a - b) for a, b in zip(xyz, out_xyz)) > 2e-3:
                raise AtomTypingError(
                    f"antechamber changed the atom order at atom "
                    f"{atom.GetIdx() + 1} (expected {xyz}, got {name} at "
                    f"{out_xyz})"
                )
            if atype.upper() == "DU" or atype not in known:
                raise AtomTypingError(
                    f"antechamber assigned '{atype}' to {atom.GetSymbol()}"
                    f"{atom.GetIdx() + 1}, which {lt_name} does not define"
                )
            if not atype.lower().startswith(atom.GetSymbol().lower()):
                raise AtomTypingError(
                    f"antechamber typed {atom.GetSymbol()}{atom.GetIdx() + 1} "
                    f"as '{atype}', which is not a type for that element"
                )
            types.append(atype)
        for atom, atype in zip(mol.GetAtoms(), types):
            atom.SetProp("AtomType", f"@atom:{atype}")
        if self.verbose:
            logger.info(
                f"antechamber ({self.force_field}) typed "
                f"{mol.GetNumAtoms()} atoms: {sorted(set(types))}"
            )
        return mol
