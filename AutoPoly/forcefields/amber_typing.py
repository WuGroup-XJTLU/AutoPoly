#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GAFF2 atom typing through the bundled AmberTools ``antechamber``.

The bundled executables are AmberTools 26.0 (linux-x86_64) and are shipped
under ``AutoPoly/extern/ambertools``.  Input is serialized to MOL2 inside
this module and passed to the official ``antechamber -> bondtype -> atomtype``
chain with the GAFF2 type set (``ATOMTYPE_GFF2.DEF``).  Charges are
deliberately not handled here: AutoPoly's ``UnitTyper`` keeps computing
Gasteiger charges for GAFF/GAFF2.

:class:`~AutoPoly.monomers.monomer_generator.SMARTSTyper` delegates its
``gaff2`` path to :class:`AmberToolsTyper`; GAFF and the other force fields
keep their existing SMARTS tables.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

from rdkit import Chem

from ..core.exceptions import ValidationError

logger = logging.getLogger(__name__)

# Package-relative bundle, force-field file, and manifest contract.
DEFAULT_BUNDLE_DIR = (
    Path(__file__).resolve().parent.parent / "extern" / "ambertools"
)
GAFF2_LT_PATH = (
    Path(__file__).resolve().parent.parent
    / "extern"
    / "moltemplate"
    / "force_fields"
    / "gaff2.lt"
)
MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA = "autopoly.ambertools_bundle/1"
BUNDLE_PLATFORM = "linux-x86_64"
AMBERTOOLS_VERSION = "26.0"
EXPECTED_DEF_SHA256 = (
    "7a076ac2e667ab87057befc7a5985be4cead83e01ff5d2d3dab9f1d65bff637e"
)

_ANTECHAMBER_REL = Path("bin") / "wrapped_progs" / "antechamber"
_RUNTIME_FILES = (
    "bin/wrapped_progs/antechamber",
    "bin/atomtype",
    "bin/bondtype",
    "lib/libcifparse.so",
    "dat/antechamber/APS.DAT",
    "dat/antechamber/ATOMTYPE_GFF2.DEF",
    "dat/antechamber/CORR_NAME_TYPE.DAT",
)
_LICENSE_FILES = (
    "licenses/AmberTools-LICENSE",
    "licenses/cifparse-README",
)
_SAFE_AMBERHOME_RE = re.compile(r"^[A-Za-z0-9_./+-]+$")
_MOL2_ATOM_ID_RE = re.compile(r"^[A-Z][a-z]?[0-9]+$")

# Parsed once per process; the parameter file is static package data.
_GAFF2_TYPES_CACHE: Optional[Set[str]] = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _short(text: object, limit: int = 4000) -> str:
    """Bound subprocess output included in error messages."""
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = str(text)
    if len(text) > limit:
        return text[:limit] + "... [truncated]"
    return text


def _gaff2_atom_types() -> Set[str]:
    """Return the ``@atom:`` names declared by the bundled ``gaff2.lt``."""
    global _GAFF2_TYPES_CACHE
    if _GAFF2_TYPES_CACHE is not None:
        return _GAFF2_TYPES_CACHE
    if not GAFF2_LT_PATH.is_file():
        raise ValidationError(
            f"GAFF2 force-field file not found: {GAFF2_LT_PATH}. "
            "Cannot validate AmberTools atom types."
        )
    types: Set[str] = set()
    for line in GAFF2_LT_PATH.read_text(encoding="utf-8").splitlines():
        declaration = line.split("#", 1)[0]
        types.update(re.findall(r"@atom:([A-Za-z0-9_+\-]+)", declaration))
    if not types:
        raise ValidationError(
            f"No @atom: declarations found in {GAFF2_LT_PATH}."
        )
    _GAFF2_TYPES_CACHE = types
    return types


def _element_from_mol2_atom_name(name: str) -> Optional[str]:
    """Extract the element symbol from an antechamber atom name (``C12``)."""
    if not _MOL2_ATOM_ID_RE.match(name):
        return None
    match = re.match(r"^([A-Z][a-z]?)", name)
    if match is None:
        return None
    symbol = match.group(1)
    try:
        if Chem.GetPeriodicTable().GetAtomicNumber(symbol) > 0:
            return symbol
    except (RuntimeError, ValueError):
        return None
    return None


def _mol2_atom_type(atom: Chem.Atom) -> str:
    """Return the element symbol used in the MOL2 atom-type column."""
    symbol = atom.GetSymbol()
    if not re.match(r"^[A-Z][a-z]?$", symbol):
        raise ValidationError(
            f"Cannot serialize atom {atom.GetIdx() + 1} with unsupported "
            f"element symbol {symbol!r} to MOL2."
        )
    return symbol


def _mol2_bond_order(bond: Chem.Bond) -> str:
    """Map an RDKit bond to a MOL2 order, rejecting anything ambiguous."""
    if bond.GetIsAromatic() or bond.GetBondType() == Chem.BondType.AROMATIC:
        return "ar"
    bond_type = bond.GetBondType()
    if bond_type == Chem.BondType.SINGLE:
        return "1"
    if bond_type == Chem.BondType.DOUBLE:
        return "2"
    if bond_type == Chem.BondType.TRIPLE:
        return "3"
    raise ValidationError(
        f"Cannot serialize bond {bond.GetBeginAtomIdx() + 1}-"
        f"{bond.GetEndAtomIdx() + 1} with unsupported RDKit bond type "
        f"{bond_type}; MOL2 output maps only single, double, triple, and "
        "aromatic bonds."
    )


def _serialize_mol2(mol: Chem.Mol) -> str:
    """
    Serialize an RDKit molecule to strict MOL2 text.

    This is a private format conversion only.  Atom order, names, and the
    bond graph follow the input molecule; coordinates come from its
    conformer.  Atom-type fields carry element symbols, and charges are
    zero placeholders (``antechamber`` reassigns types with ``-j 4``).
    """
    conformer = mol.GetConformer() if mol.GetNumConformers() else None
    lines = [
        "@<TRIPOS>MOLECULE",
        "molecule",
        f"{mol.GetNumAtoms()} {mol.GetNumBonds()} 0 0 0",
        "SMALL",
        "USER_CHARGES",
        "@<TRIPOS>ATOM",
    ]
    for atom in mol.GetAtoms():
        index = atom.GetIdx()
        if conformer is None:
            x = y = z = 0.0
        else:
            position = conformer.GetAtomPosition(index)
            x, y, z = position.x, position.y, position.z
            if not all(math.isfinite(value) for value in (x, y, z)):
                raise ValidationError(
                    f"Cannot serialize atom {index + 1}: its conformer has "
                    "non-finite coordinates."
                )
        name = f"{atom.GetSymbol()}{index + 1}"
        lines.append(
            f"{index + 1} {name} {x:.4f} {y:.4f} "
            f"{z:.4f} {_mol2_atom_type(atom)} 1 MOL 0.0000"
        )
    lines.append("@<TRIPOS>BOND")
    for bond_index, bond in enumerate(mol.GetBonds(), 1):
        lines.append(
            f"{bond_index} {bond.GetBeginAtomIdx() + 1} "
            f"{bond.GetEndAtomIdx() + 1} {_mol2_bond_order(bond)}"
        )
    lines.extend([
        "@<TRIPOS>SUBSTRUCTURE",
        "1 MOL 1 TEMP 0 **** **** 0 ROOT",
    ])
    return "\n".join(lines) + "\n"


class AmberToolsTyper:
    """
    Assign GAFF2 atom types with the bundled AmberTools ``antechamber``.

    The input molecule must already carry explicit hydrogens and the atom-map
    numbers used by the AutoPoly pipeline.  A conformer is optional: when one
    is present its coordinates are serialized, and when it is absent every
    atom is written with zero coordinates.  Typing is graph-only with respect
    to AutoPoly state: every atom receives ``AtomType='@atom:<gaff2 type>'``
    in place, while atoms, bonds, coordinates, atom-map numbers, and charges
    are left untouched.

    Args:
        verbose: Log command details and parsed types at INFO level.
        timeout_s: Wall-clock limit for one ``antechamber`` run.
        bundle_dir: AmberTools bundle root (default: package ``extern``
            directory).  The directory must contain the manifest and the
            seven runtime files listed in it.

    Raises:
        ValidationError: The bundle is missing/tampered with, the platform is
            unsupported, the molecule is unsuitable, or ``antechamber``
            fails, times out, or returns unusable output.
    """

    def __init__(
        self,
        verbose: bool = False,
        timeout_s: float = 120.0,
        bundle_dir: Optional[object] = None,
    ) -> None:
        self.verbose = bool(verbose)
        try:
            self.timeout_s = float(timeout_s)
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"timeout_s must be a positive number, got {timeout_s!r}."
            ) from exc
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0.0:
            raise ValidationError(
                f"timeout_s must be a positive finite number, got {timeout_s!r}."
            )

        if bundle_dir is None:
            self.bundle_dir = DEFAULT_BUNDLE_DIR.resolve()
        else:
            self.bundle_dir = Path(bundle_dir).expanduser().resolve()

        # Public compatibility attribute: GAFF2 charges remain UnitTyper's
        # Gasteiger responsibility, so this backend has no charge table.
        self.charge_dict: Dict[str, float] = {}

        self._manifest = self._validate_bundle()
        self._antechamber = self.bundle_dir / _ANTECHAMBER_REL

    # ------------------------------------------------------------------
    # Bundle validation
    # ------------------------------------------------------------------
    def _validate_bundle(self) -> Dict[str, object]:
        """Validate platform, manifest, file presence, modes, and hashes."""
        if sys.platform != "linux":
            raise ValidationError(
                "The vendored AmberTools bundle supports linux-x86_64 only; "
                f"current platform is {sys.platform!r}."
            )
        machine = platform.machine().lower()
        if machine not in ("x86_64", "amd64"):
            raise ValidationError(
                "The vendored AmberTools bundle supports linux-x86_64 only; "
                f"current machine is {platform.machine()!r}."
            )

        manifest_path = self.bundle_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise ValidationError(
                f"AmberTools bundle manifest not found: {manifest_path}."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValidationError(
                f"Could not read AmberTools bundle manifest {manifest_path}: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise ValidationError(
                f"AmberTools bundle manifest {manifest_path} is not a JSON object."
            )
        if manifest.get("schema") != MANIFEST_SCHEMA:
            raise ValidationError(
                f"Unsupported AmberTools bundle schema in {manifest_path}: "
                f"{manifest.get('schema')!r} (expected {MANIFEST_SCHEMA!r})."
            )
        if manifest.get("platform") != BUNDLE_PLATFORM:
            raise ValidationError(
                f"AmberTools bundle platform mismatch: "
                f"{manifest.get('platform')!r} (expected {BUNDLE_PLATFORM!r})."
            )
        if manifest.get("ambertools_version") != AMBERTOOLS_VERSION:
            raise ValidationError(
                f"AmberTools bundle version mismatch: "
                f"{manifest.get('ambertools_version')!r} "
                f"(expected {AMBERTOOLS_VERSION!r})."
            )
        if manifest.get("atomtype_gff2_def_sha256") != EXPECTED_DEF_SHA256:
            raise ValidationError(
                "AmberTools bundle manifest does not pin the expected "
                f"ATOMTYPE_GFF2.DEF SHA-256 {EXPECTED_DEF_SHA256}."
            )

        files = manifest.get("files")
        licenses = manifest.get("licenses")
        if not isinstance(files, dict):
            raise ValidationError(
                f"AmberTools bundle manifest {manifest_path} has no 'files' object."
            )
        if not isinstance(licenses, dict):
            raise ValidationError(
                f"AmberTools bundle manifest {manifest_path} has no 'licenses' "
                "object."
            )
        missing = [rel for rel in _RUNTIME_FILES if rel not in files]
        missing += [rel for rel in _LICENSE_FILES if rel not in licenses]
        if missing:
            raise ValidationError(
                "AmberTools bundle manifest is missing entries: "
                + ", ".join(missing)
            )

        for rel, spec in files.items():
            self._verify_file_entry(rel, spec)
        for rel, spec in licenses.items():
            self._verify_file_entry(rel, spec)

        def_entry = files["dat/antechamber/ATOMTYPE_GFF2.DEF"]
        if def_entry.get("sha256") != EXPECTED_DEF_SHA256:
            raise ValidationError(
                "AmberTools bundle ATOMTYPE_GFF2.DEF hash does not match the "
                f"pinned SHA-256 {EXPECTED_DEF_SHA256}."
            )
        return manifest

    def _verify_file_entry(self, rel: str, spec: object) -> None:
        """Check one manifest-listed file, rejecting path traversal."""
        rel_path = Path(rel)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            raise ValidationError(
                f"AmberTools bundle manifest contains an unsafe path: {rel!r}."
            )
        path = self.bundle_dir / rel_path
        if not path.is_file():
            raise ValidationError(
                f"AmberTools bundle file missing: {path}."
            )
        if not os.access(str(path), os.R_OK):
            raise ValidationError(
                f"AmberTools bundle file is not readable: {path}."
            )
        if not isinstance(spec, dict):
            raise ValidationError(
                f"AmberTools bundle manifest entry for {rel!r} is not an object."
            )
        expected_size = spec.get("size")
        if not isinstance(expected_size, int) or expected_size < 0:
            raise ValidationError(
                f"AmberTools bundle manifest entry for {rel!r} has an invalid size."
            )
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValidationError(
                f"AmberTools bundle file size mismatch for {path}: "
                f"{actual_size} != {expected_size}."
            )
        expected_hash = spec.get("sha256")
        if not isinstance(expected_hash, str) or not re.match(
            r"^[0-9a-f]{64}$", expected_hash
        ):
            raise ValidationError(
                f"AmberTools bundle manifest entry for {rel!r} has an invalid "
                "SHA-256."
            )
        actual_hash = _sha256(path)
        if actual_hash != expected_hash:
            raise ValidationError(
                f"AmberTools bundle file hash mismatch for {path}: "
                f"{actual_hash} != {expected_hash}."
            )
        executable = bool(spec.get("executable"))
        if executable and not os.access(str(path), os.X_OK):
            raise ValidationError(
                f"AmberTools bundle file is not executable: {path}. "
                "Restore the executable permission bit."
            )

    # ------------------------------------------------------------------
    # Runtime isolation
    # ------------------------------------------------------------------
    @contextmanager
    def _isolated_workdir(self) -> Iterator[Tuple[Path, Path]]:
        """
        Yield a private working directory and a space-free AMBERHOME link.

        ``antechamber`` launches ``$AMBERHOME/bin/atomtype`` and
        ``$AMBERHOME/bin/bondtype`` through the shell.  A symlink inside a
        temporary directory keeps the AMBERHOME value free of spaces and
        shell metacharacters even when the package was unpacked under such a
        path.  All intermediate files stay in the temporary directory.
        """
        with tempfile.TemporaryDirectory(prefix="autopoly-ambertools-") as td:
            workdir = Path(td).resolve()
            if not _SAFE_AMBERHOME_RE.match(str(workdir)):
                raise ValidationError(
                    "Cannot create a shell-safe temporary directory for "
                    f"antechamber: {workdir!r} contains unsupported characters. "
                    "Set TMPDIR to a path using only letters, digits, '_', "
                    "'.', '/', '+', or '-'."
                )
            amberhome = workdir / "AMBERHOME"
            try:
                amberhome.symlink_to(self.bundle_dir, target_is_directory=True)
            except OSError as exc:
                raise ValidationError(
                    f"Could not create the AMBERHOME symlink {amberhome} -> "
                    f"{self.bundle_dir}: {exc}"
                ) from exc
            yield workdir, amberhome

    def _run_antechamber(self, mol2_input: str) -> str:
        """Run antechamber on a MOL2 input; return the typed MOL2 text."""
        with self._isolated_workdir() as (workdir, amberhome):
            input_path = workdir / "molecule.mol2"
            output_path = workdir / "typed.mol2"
            input_path.write_text(mol2_input, encoding="utf-8")

            env = {
                "AMBERHOME": str(amberhome),
                "PATH": os.defpath,
                "LC_ALL": "C",
                "LANG": "C",
                "LD_LIBRARY_PATH": str(amberhome / "lib"),
                "HOME": str(workdir),
                "TMPDIR": str(workdir),
            }
            command = [
                str(self._antechamber),
                "-fi",
                "mol2",
                "-fo",
                "mol2",
                "-at",
                "gaff2",
                "-j",
                "4",
                "-s",
                "0",
                "-i",
                input_path.name,
                "-o",
                output_path.name,
            ]
            if self.verbose:
                logger.info("Running AmberTools antechamber: %s", command)
            try:
                proc = subprocess.run(
                    command,
                    cwd=str(workdir),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise ValidationError(
                    f"antechamber timed out after {self.timeout_s:.1f} s. "
                    f"stdout: {_short(exc.stdout)}; stderr: {_short(exc.stderr)}"
                ) from exc
            except OSError as exc:
                raise ValidationError(
                    f"Could not execute the bundled antechamber "
                    f"{self._antechamber}: {exc}"
                ) from exc

            if proc.returncode != 0:
                raise ValidationError(
                    "antechamber failed with exit code "
                    f"{proc.returncode}.\n"
                    f"command: {' '.join(command)}\n"
                    f"stdout: {_short(proc.stdout)}\n"
                    f"stderr: {_short(proc.stderr)}"
                )
            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise ValidationError(
                    "antechamber reported success but produced no MOL2 output.\n"
                    f"stdout: {_short(proc.stdout)}\n"
                    f"stderr: {_short(proc.stderr)}"
                )
            return output_path.read_text(encoding="utf-8", errors="replace")

    # ------------------------------------------------------------------
    # MOL2 parsing and validation
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_mol2_atoms(
        mol2_text: str, input_mol: Chem.Mol
    ) -> List[Tuple[int, str, str]]:
        """
        Parse and validate the ``@<TRIPOS>ATOM`` rows in input order.

        Returns:
            ``(atom_id, atom_name, atom_type)`` rows.

        The output must contain exactly the input atom count, numbered
        1..N in the same order, and each atom name must identify the same
        element as the input atom.  A reordered or renumbered output is
        rejected rather than guessed at.
        """
        rows: List[Tuple[int, str, str]] = []
        in_atoms = False
        for raw_line in mol2_text.splitlines():
            line = raw_line.strip()
            if line.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                continue
            if line.startswith("@<TRIPOS>"):
                if in_atoms:
                    break
                continue
            if not in_atoms or not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                raise ValidationError(
                    "antechamber MOL2 atom row has fewer than six columns: "
                    f"{raw_line!r}"
                )
            try:
                atom_id = int(parts[0])
            except ValueError as exc:
                raise ValidationError(
                    f"antechamber MOL2 atom row has a non-integer ID: {raw_line!r}"
                ) from exc
            rows.append((atom_id, parts[1], parts[5]))

        expected = input_mol.GetNumAtoms()
        if len(rows) != expected:
            raise ValidationError(
                "antechamber returned a different number of atoms than the "
                f"input ({len(rows)} != {expected})."
            )
        for index, (atom_id, atom_name, _atom_type) in enumerate(rows):
            if atom_id != index + 1:
                raise ValidationError(
                    "antechamber output atom IDs are not in input order "
                    f"(row {index + 1} has ID {atom_id}). Refusing to guess "
                    "an atom mapping."
                )
            element = _element_from_mol2_atom_name(atom_name)
            if element is None:
                raise ValidationError(
                    "Could not determine the element from antechamber atom "
                    f"name {atom_name!r} (row {index + 1})."
                )
            input_element = input_mol.GetAtomWithIdx(index).GetSymbol()
            if element != input_element:
                raise ValidationError(
                    "antechamber atom order does not match the input: "
                    f"row {index + 1} is {atom_name!r} ({element}), "
                    f"input atom {index} is {input_element}."
                )
        return rows

    @staticmethod
    def _validate_types(
        rows: List[Tuple[int, str, str]], input_mol: Chem.Mol
    ) -> List[str]:
        """Reject DU and any type not declared by the bundled ``gaff2.lt``."""
        if len(rows) != input_mol.GetNumAtoms():
            raise ValidationError(
                "antechamber returned a different number of types than the "
                f"input atoms ({len(rows)} != {input_mol.GetNumAtoms()})."
            )
        allowed = _gaff2_atom_types()
        types: List[str] = []
        for index, (_atom_id, atom_name, atom_type) in enumerate(rows):
            if atom_type.upper() == "DU":
                raise ValidationError(
                    f"antechamber left atom {index + 1} ({atom_name}) untyped "
                    "as DU; GAFF2 typing is incomplete."
                )
            if atom_type not in allowed:
                raise ValidationError(
                    f"antechamber assigned atom type {atom_type!r} to atom "
                    f"{index + 1} ({atom_name}), but that type is not declared "
                    "in the bundled gaff2.lt."
                )
            types.append(atom_type)
        return types

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def assign_atom_types(self, mol: Chem.Mol) -> Chem.Mol:
        """
        Assign GAFF2 atom types to ``mol`` in place.

        Args:
            mol: RDKit molecule with explicit hydrogens and the atom-map
                numbers used by the AutoPoly pipeline.  A conformer is used
                when present; missing coordinates are serialized as zero
                placeholders for antechamber.

        Returns:
            The same molecule, with ``AtomType='@atom:<type>'`` on every
            atom.  Atom order, bonds, coordinates, atom-map numbers, and
            charges are unchanged.

        Raises:
            ValidationError: The molecule is unsuitable, the bundle fails
                validation, or antechamber fails/returns invalid output.
        """
        if not isinstance(mol, Chem.Mol):
            raise ValidationError(
                f"AmberToolsTyper requires an RDKit Mol, got {type(mol)!r}."
            )
        if mol.GetNumAtoms() == 0:
            raise ValidationError("Cannot type an empty molecule.")
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                raise ValidationError(
                    "AmberToolsTyper does not support dummy atoms; remove "
                    "wildcard/dummy atoms before GAFF2 typing."
                )

        try:
            mol2_input = _serialize_mol2(mol)
        except ValidationError:
            raise
        except Exception as exc:  # RDKit raises several exception types
            raise ValidationError(
                f"Could not serialize the input molecule to MOL2: {exc}"
            ) from exc

        try:
            mol2_text = self._run_antechamber(mol2_input)
        except ValidationError:
            raise
        except OSError as exc:
            raise ValidationError(
                f"AmberTools typing failed while preparing or reading its "
                f"temporary files: {exc}"
            ) from exc
        rows = self._parse_mol2_atoms(mol2_text, mol)
        types = self._validate_types(rows, mol)

        for atom, atom_type in zip(mol.GetAtoms(), types):
            atom.SetProp("AtomType", f"@atom:{atom_type}")
        if self.verbose:
            logger.info(
                "AmberTools typed %d atoms with GAFF2 types: %s",
                mol.GetNumAtoms(),
                sorted(set(types)),
            )
        return mol
