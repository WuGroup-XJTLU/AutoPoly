#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chain Growth Monte Carlo Module for Self-Avoiding Random Walk

This module implements self-avoiding random walk (SAW) for building polymer chains
monomer-by-monomer with collision detection. The chain grows by aligning each new
monomer's left connection point to the previous monomer's right connection point.

Key Features:
- Parse monomer templates from .lt files
- 3D transformation (rotation + translation) for monomer alignment
- Self-avoiding random walk with dihedral angle sampling
- Generation of moltemplate .rot().move() commands

Connection Point Convention (from .lt files):
- First atom in "Data Atoms": Left connection point (C1)
- Second atom in "Data Atoms": Right connection point (C2)

Junction geometry: templates that carry junction data (bonds, connection
atom indices and the open-valence direction of each connection atom, i.e.
the direction of the bond cut at the "[*]" -- GeometryBuilder fills them
from geometry.json) are joined chemically: the new monomer's left atom sits
one covalent bond length along the previous monomer's right open valence,
its own left open valence points back along that bond, and only the
torsion about the junction bond is free: drawn from the junction's torsion
distribution by the MC (mc.junction_torsions: trans amides and esters,
rotational-isomeric states at sp3-sp3 junctions, uniform otherwise; all
uniform without distributions), most likely first by
grow_chain_deterministic.  Both junction atoms then keep
their embedded (tetrahedral/trigonal) bond angles.  Every trial is also
checked atom by atom against the chain's earlier atoms.  Templates without
junction data (e.g. parsed from legacy .lt files) keep the original
connection-axis alignment with a sampled deflection angle.

Created on 2026-01-29
@author: zwu
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
from pathlib import Path
import re
import logging

from .collision import CollisionDetector
from .junction_torsions import JunctionTorsion

# Set up module logger
logger = logging.getLogger(__name__)


@dataclass
class AtomData:
    """
    Data for a single atom parsed from .lt file.

    Attributes:
        atom_id: Atom identifier (e.g., "C1", "H3")
        element: Element symbol (e.g., "C", "H")
        coords: 3D coordinates as numpy array
        atom_type: Force field atom type
        charge: Partial charge
    """
    atom_id: str
    element: str
    coords: np.ndarray
    atom_type: str
    charge: float


@dataclass
class MonomerTemplate:
    """
    Template for a monomer parsed from .lt file.

    Attributes:
        lt_file: Path to the .lt file
        monomer_name: Name of the monomer (e.g., "monomer_0_1i")
        monomer_type: Type of monomer ("first", "middle", "last", or "ring")
        atoms: List of all atoms with local coordinates
        left_conn_coords: Coordinates of left connection atom (first atom, C1)
        right_conn_coords: Coordinates of right connection atom (second atom, C2)
        left_conn_id: Atom ID of left connection (e.g., "C1") or None for first monomer
        right_conn_id: Atom ID of right connection (e.g., "C2") or None for last monomer
        bond_vector: Vector from left to right connection (for middle monomers)
        bonds: Optional intra-monomer bonds as (i, j) atom index pairs.
        left_index / right_index: Optional atom indices of the connection
            atoms (for first/last variants the non-connecting end atom).
        left_valence / right_valence: Optional unit vectors (template frame)
            of the open valence of a real connection atom: the direction
            of the bond cut at its "[*]".  None for a chain end.
    """
    lt_file: str
    monomer_name: str
    monomer_type: str  # "first", "middle", "last", "ring"
    atoms: List[AtomData]
    left_conn_coords: Optional[np.ndarray]
    right_conn_coords: Optional[np.ndarray]
    left_conn_id: Optional[str]
    right_conn_id: Optional[str]
    bond_vector: Optional[np.ndarray] = None
    bonds: Optional[List[Tuple[int, int]]] = None
    left_index: Optional[int] = None
    right_index: Optional[int] = None
    left_valence: Optional[np.ndarray] = None
    right_valence: Optional[np.ndarray] = None
    #: Derived data (junction sites, backbone neighbours, coordinates,
    #: radii) computed once: chain growth asks for them in every junction
    #: trial.  A template is not changed after it is built.
    _cache: Dict[Any, Any] = field(default_factory=dict, init=False,
                                   repr=False, compare=False)

    def __post_init__(self):
        """Calculate bond vector if both connection points exist."""
        if self.left_conn_coords is not None and self.right_conn_coords is not None:
            self.bond_vector = self.right_conn_coords - self.left_conn_coords

    def junction_site(self, side: str) -> Optional[Tuple[int, np.ndarray]]:
        """
        (connection atom index, unit open-valence vector) of one side, or
        None when the template has no junction data for that side.
        """
        key = ("site", side)
        if key not in self._cache:
            self._cache[key] = self._junction_site(side)
        return self._cache[key]

    def _junction_site(self, side: str) -> Optional[Tuple[int, np.ndarray]]:
        index = self.left_index if side == "left" else self.right_index
        valence = self.left_valence if side == "left" else self.right_valence
        if index is None or valence is None or self.bonds is None:
            return None
        v = np.asarray(valence, dtype=float)
        norm = np.linalg.norm(v)
        if norm < 1e-8:
            return None
        v = v / norm
        v.flags.writeable = False
        return int(index), v

    def neighbors(self, index: int) -> List[int]:
        """Atoms bonded to ``index`` (requires ``bonds``)."""
        return sorted({j if i == index else i for i, j in (self.bonds or ())
                       if index in (i, j)})

    def backbone_neighbor(self, side: str) -> Optional[int]:
        """
        Neighbor of a connection atom on the path to the monomer's other end
        (the torsion reference atom across the junction).  Falls back to the
        lowest-index heavy neighbor, then to any neighbor; None if isolated.
        """
        key = ("backbone", side)
        if key not in self._cache:
            self._cache[key] = self._backbone_neighbor(side)
        return self._cache[key]

    def _backbone_neighbor(self, side: str) -> Optional[int]:
        start = self.left_index if side == "left" else self.right_index
        goal = self.right_index if side == "left" else self.left_index
        if start is None or self.bonds is None:
            return None
        nbrs = self.neighbors(start)
        if goal is not None and goal != start:
            adjacency: Dict[int, List[int]] = {}
            for i, j in self.bonds:
                adjacency.setdefault(i, []).append(j)
                adjacency.setdefault(j, []).append(i)
            parent = {start: None}
            queue = [start]
            while queue:
                node = queue.pop(0)
                if node == goal:
                    break
                for nxt in sorted(adjacency.get(node, ())):
                    if nxt not in parent:
                        parent[nxt] = node
                        queue.append(nxt)
            if goal in parent:
                node = goal
                while parent[node] != start:
                    node = parent[node]
                return node
        heavy = [n for n in nbrs if self.atoms[n].element != "H"]
        if heavy:
            return heavy[0]
        return nbrs[0] if nbrs else None

    def get_center(self) -> np.ndarray:
        """Calculate the geometric center of all atoms."""
        if not self.atoms:
            return np.zeros(3)
        coords = np.array([a.coords for a in self.atoms])
        return np.mean(coords, axis=0)

    def get_all_coords(self) -> np.ndarray:
        """Get array of all atom coordinates (a copy)."""
        if "coords" not in self._cache:
            self._cache["coords"] = np.array([a.coords for a in self.atoms])
        return self._cache["coords"].copy()


@dataclass
class MonomerPlacement:
    """
    Represents a placed monomer with its transformation.

    Attributes:
        template: The monomer template used
        position: Translation vector applied
        rotation_matrix: 3x3 rotation matrix applied
        rotation_axis_angle: (angle_deg, ax, ay, az) for moltemplate .rot() command
        monomer_index: Index in the chain
        world_coords: Atom coordinates after transformation
        world_left_conn: Left connection point after transformation
        world_right_conn: Right connection point after transformation
    """
    template: MonomerTemplate
    position: np.ndarray
    rotation_matrix: np.ndarray
    rotation_axis_angle: Tuple[float, float, float, float]
    monomer_index: int
    world_coords: np.ndarray = field(default_factory=lambda: np.array([]))
    world_left_conn: Optional[np.ndarray] = None
    world_right_conn: Optional[np.ndarray] = None


def parse_lt_file(lt_file: str) -> MonomerTemplate:
    """
    Parse a monomer .lt file to extract atom coordinates and connection points.

    The .lt file format has atoms in the "Data Atoms" block with the format:
    $atom:ID $mol:... @atom:TYPE CHARGE X Y Z

    Connection point convention:
    - First atom (C1): Left connection point
    - Second atom (C2): Right connection point

    Args:
        lt_file: Path to the .lt file

    Returns:
        MonomerTemplate with parsed data

    Raises:
        FileNotFoundError: If the .lt file doesn't exist
        ValueError: If the file format is invalid
    """
    lt_path = Path(lt_file)
    if not lt_path.exists():
        raise FileNotFoundError(f"Monomer .lt file not found: {lt_file}")

    # Extract monomer name from file
    monomer_name = lt_path.stem

    atoms = []
    in_atoms_block = False

    with open(lt_path, 'r') as f:
        for line in f:
            line_stripped = line.strip()

            # Detect start of Data Atoms block
            if line_stripped == 'write("Data Atoms") {':
                in_atoms_block = True
                continue
            elif line_stripped == '}':
                if in_atoms_block:
                    in_atoms_block = False
                continue

            if in_atoms_block and line_stripped:
                atom = _parse_atom_line(line_stripped)
                if atom:
                    atoms.append(atom)

    if len(atoms) < 2:
        raise ValueError(f"Expected at least 2 atoms in {lt_file}, found {len(atoms)}")

    # Determine monomer type from filename
    monomer_type = _determine_monomer_type(monomer_name)

    # Connection points are first two atoms
    left_conn_coords = atoms[0].coords
    right_conn_coords = atoms[1].coords

    left_conn_id = atoms[0].atom_id
    right_conn_id = atoms[1].atom_id

    # For first/last monomers, one connection is "virtual" (used only for chain bonding)
    if monomer_type == "first":
        # First monomer has no left connection to previous
        left_conn_id = None
        left_conn_coords = None
    elif monomer_type == "last":
        # Last monomer has no right connection to next
        right_conn_id = None
        right_conn_coords = None

    return MonomerTemplate(
        lt_file=str(lt_path),
        monomer_name=monomer_name,
        monomer_type=monomer_type,
        atoms=atoms,
        left_conn_coords=left_conn_coords,
        right_conn_coords=right_conn_coords,
        left_conn_id=left_conn_id,
        right_conn_id=right_conn_id
    )


def _parse_atom_line(line: str) -> Optional[AtomData]:
    """
    Parse a single atom line from the Data Atoms block.

    Format: $atom:ID $mol:... @atom:TYPE CHARGE X Y Z

    Args:
        line: The line to parse

    Returns:
        AtomData if successfully parsed, None otherwise
    """
    parts = line.split()
    if len(parts) < 7:
        return None

    # Extract atom ID (e.g., "$atom:C1" -> "C1")
    atom_id_match = re.match(r'\$atom:(\w+)', parts[0])
    if not atom_id_match:
        return None
    atom_id = atom_id_match.group(1)

    # Extract element from atom ID (e.g., "C1" -> "C", "H16" -> "H")
    element_match = re.match(r'([A-Z][a-z]?)', atom_id)
    element = element_match.group(1) if element_match else "X"

    # Extract atom type (e.g., "@atom:81" -> "81")
    atom_type_match = re.match(r'@atom:(\w+)', parts[2])
    atom_type = atom_type_match.group(1) if atom_type_match else ""

    try:
        charge = float(parts[3])
        x = float(parts[4])
        y = float(parts[5])
        z = float(parts[6])
    except (ValueError, IndexError):
        return None

    return AtomData(
        atom_id=atom_id,
        element=element,
        coords=np.array([x, y, z]),
        atom_type=atom_type,
        charge=charge
    )


def _determine_monomer_type(monomer_name: str) -> str:
    """
    Determine monomer type from filename convention.

    Conventions:
    - "*le*" or "*_0le*": Left-end (first monomer)
    - "*re*" or "*_re*": Right-end (last monomer)
    - "*i*" or "*_i*": Internal (middle monomer)
    - Otherwise: middle (default)

    Args:
        monomer_name: Name of the monomer file (without extension)

    Returns:
        Monomer type: "first", "last", "middle", or "ring"
    """
    name_lower = monomer_name.lower()

    # Strip tacticity marker so it can't shadow the position suffix
    # (e.g. "monomer_0_49re_T1" must still match the "re" right-end rule)
    if name_lower.endswith("_t1"):
        name_lower = name_lower[:-3]

    if "le" in name_lower and ("0le" in name_lower or "_le" in name_lower or name_lower.endswith("le")):
        return "first"
    elif "re" in name_lower and ("_re" in name_lower or name_lower.endswith("re")):
        return "last"
    elif "_i" in name_lower or name_lower.endswith("i"):
        return "middle"
    else:
        return "middle"


def rotation_matrix_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """
    Create a 3x3 rotation matrix from axis-angle representation.

    Uses Rodrigues' rotation formula.

    Args:
        axis: Unit vector defining rotation axis
        angle_rad: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    axis = axis / np.linalg.norm(axis)
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    t = 1 - c

    x, y, z = axis

    return np.array([
        [t*x*x + c,    t*x*y - s*z,  t*x*z + s*y],
        [t*x*y + s*z,  t*y*y + c,    t*y*z - s*x],
        [t*x*z - s*y,  t*y*z + s*x,  t*z*z + c]
    ])


def rotation_matrix_align_vectors(
    v1: np.ndarray,
    v2: np.ndarray,
    rng: Any = None,
) -> np.ndarray:
    """
    Create rotation matrix that aligns vector v1 to vector v2.

    Args:
        v1: Source vector
        v2: Target vector
        rng: Optional NumPy Generator / RandomState-like object. None uses
            the legacy global ``np.random`` stream.

    Returns:
        3x3 rotation matrix R such that R @ v1 is parallel to v2
    """
    random = np.random if rng is None else rng
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)

    # Check if vectors are already aligned or opposite
    dot = np.dot(v1, v2)

    # For nearly parallel vectors, add small perturbation for numerical stability
    if dot > 0.9999:
        # Add tiny random perturbation to break symmetry and avoid numerical issues
        perturbation = random.standard_normal(3) * 1e-6
        v2_perturbed = v2 + perturbation
        v2_perturbed = v2_perturbed / np.linalg.norm(v2_perturbed)
        dot = np.dot(v1, v2_perturbed)
        if dot > 0.9999:
            return np.eye(3)
        v2 = v2_perturbed
    elif dot < -0.9999:
        # Find a perpendicular axis
        perp = np.array([1, 0, 0]) if abs(v1[0]) < 0.9 else np.array([0, 1, 0])
        axis = np.cross(v1, perp)
        axis = axis / np.linalg.norm(axis)
        return rotation_matrix_from_axis_angle(axis, np.pi)

    # Rotation axis is cross product
    axis = np.cross(v1, v2)
    axis_norm = np.linalg.norm(axis)

    # Handle edge case where cross product is very small
    if axis_norm < 1e-10:
        return np.eye(3)

    axis = axis / axis_norm

    # Rotation angle from dot product
    angle = np.arccos(np.clip(dot, -1, 1))

    return rotation_matrix_from_axis_angle(axis, angle)


def rotation_matrix_to_axis_angle(R: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Convert a 3x3 rotation matrix to axis-angle representation.

    Returns format suitable for moltemplate: (angle_degrees, ax, ay, az)

    Args:
        R: 3x3 rotation matrix

    Returns:
        Tuple of (angle_degrees, axis_x, axis_y, axis_z)
    """
    # Handle identity matrix
    trace = np.trace(R)
    if np.isclose(trace, 3.0):
        return (0.0, 1.0, 0.0, 0.0)

    # Handle 180 degree rotation: R + I = 2 n n^T, so every column of
    # R + I is parallel to the axis n (take the longest one).  (The axis is
    # generally not a coordinate axis.)
    if np.isclose(trace, -1.0):
        S = R + np.eye(3)
        col = S[:, int(np.argmax(np.linalg.norm(S, axis=0)))]
        axis = col / np.linalg.norm(col)
        return (180.0, axis[0], axis[1], axis[2])

    # General case
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))

    # Axis from skew-symmetric part
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ])

    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-10:
        return (0.0, 1.0, 0.0, 0.0)

    axis = axis / axis_norm
    angle_deg = np.degrees(angle)

    return (angle_deg, axis[0], axis[1], axis[2])


def random_rotation_matrix(rng: Any = None) -> np.ndarray:
    """
    Generate a uniformly distributed random rotation matrix.

    Uses the algorithm from Graphics Gems III for uniform random rotations
    based on quaternion sampling.

    Args:
        rng: Optional NumPy Generator / RandomState-like object. None uses
            the legacy global ``np.random`` stream.

    Returns:
        3x3 rotation matrix
    """
    # Generate uniform random quaternion
    random = np.random if rng is None else rng
    u1, u2, u3 = random.random(3)

    q = np.array([
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3)
    ])

    # Convert quaternion to rotation matrix
    q0, q1, q2, q3 = q
    return np.array([
        [1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
        [2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1)],
        [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)]
    ])


#: Single-bond covalent radii (Angstrom; Cordero et al. 2008, sp3 C) used
#: for junction bond lengths (C-C 1.52, C-N 1.47, C-O 1.42, C-S 1.81).
COVALENT_RADII = {
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ge": 1.20, "Se": 1.20,
    "Br": 1.20, "Sn": 1.39, "I": 1.39,
}

#: van der Waals radii (Angstrom; Bondi 1964, H 1.20) for the atom-level
#: overlap test of chain growth.
VDW_RADII = {
    "H": 1.20, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "Si": 2.10, "P": 1.80, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
}

#: Atom pairs closer than this fraction of their van der Waals contact
#: distance count as overlapping (H-H 1.56 A, C-H 1.89 A, C-C 2.21 A).
DEFAULT_CONTACT_SCALE = 0.65

#: Torsion trials per visit of a monomer in junction MC growth (capped by
#: max_attempts) before the chain backtracks: the torsion is the only
#: degree of freedom, so a few hundred trials find any usable window.
JUNCTION_TRIALS_PER_VISIT = 200

#: Backtrack budget of junction MC growth, per monomer of the chain.
MAX_BACKTRACKS_PER_MONOMER = 10

#: Trials for the next monomer that a placement must leave room for
#: (look-ahead of growth with conformer alternatives).
LOOKAHEAD_TRIALS = 100

#: Junction torsions (deg) tried in order by deterministic placement:
#: trans first, then the gauche pair, then the remaining staggered/eclipsed
#: values when the side groups clash, then a 5 deg grid (nearest to trans
#: first) for bulky monomers that clash at all six (PMMA's neighbouring
#: ester groups did: O-O 1.44 A).
_PREFERRED_TORSIONS = (180.0, 60.0, -60.0, 120.0, -120.0, 0.0)
DETERMINISTIC_TORSIONS = _PREFERRED_TORSIONS + tuple(sorted(
    (float(t) for t in range(-175, 180, 5)
     if float(t) not in _PREFERRED_TORSIONS),
    key=lambda t: (180.0 - abs(t), t)))


def junction_bond_length(element_a: str, element_b: str) -> float:
    """Single-bond length between two connection atoms (covalent radii)."""
    return (COVALENT_RADII.get(element_a, 0.77)
            + COVALENT_RADII.get(element_b, 0.77))


def _align_unit_vectors(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Deterministic rotation matrix taking unit vector v1 onto unit vector v2."""
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    c = float(np.dot(v1, v2))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        axis = np.cross(v1, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(v1, [0.0, 1.0, 0.0])
        return rotation_matrix_from_axis_angle(axis, np.pi)
    return rotation_matrix_from_axis_angle(np.cross(v1, v2), np.arccos(c))


def dihedral_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                   d: np.ndarray) -> float:
    """Dihedral angle a-b-c-d in radians (IUPAC sign convention)."""
    b1, b2, b3 = b - a, c - b, d - c
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    return float(np.arctan2(np.linalg.norm(b2) * np.dot(b1, n2),
                            np.dot(n1, n2)))


def junction_ready(prev: MonomerTemplate, cur: MonomerTemplate) -> bool:
    """True when two templates carry the junction data to be joined chemically."""
    return (prev.junction_site("right") is not None
            and cur.junction_site("left") is not None)


def junction_frame(
    prev: MonomerTemplate,
    prev_rotation: np.ndarray,
    prev_translation: np.ndarray,
    cur: MonomerTemplate,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[float], np.ndarray]:
    """
    The torsion-independent part of junction_transform: (junction bond
    direction d, position of the new left atom, rotation R0 that points
    the left open valence of ``cur`` back along d, backbone torsion at
    zero spin (None without reference atoms), local coordinates of the
    left atom).  Chain growth computes it once per placement and template
    and tries many torsions with it.
    """
    right, d_prev = prev.junction_site("right")
    left, v_left = cur.junction_site("left")
    prev_coords = prev.get_all_coords()
    coords = cur.get_all_coords()

    b_pos = prev_rotation @ prev_coords[right] + prev_translation
    d = prev_rotation @ d_prev
    d = d / np.linalg.norm(d)
    length = junction_bond_length(prev.atoms[right].element,
                                  cur.atoms[left].element)
    c_pos = b_pos + length * d

    R0 = _align_unit_vectors(v_left, -d)
    base = None
    a_idx = prev.backbone_neighbor("right")
    d_idx = cur.backbone_neighbor("left")
    if a_idx is not None and d_idx is not None:
        a_pos = prev_rotation @ prev_coords[a_idx] + prev_translation
        d0 = R0 @ (coords[d_idx] - coords[left]) + c_pos
        base = dihedral_angle(a_pos, b_pos, c_pos, d0)
    return d, c_pos, R0, base, coords[left]


def junction_transform(
    prev: MonomerTemplate,
    prev_rotation: np.ndarray,
    prev_translation: np.ndarray,
    cur: MonomerTemplate,
    torsion: float,
    frame: Optional[tuple] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rigid transform (R, t), world = R @ local + t, joining ``cur`` to the
    placed monomer ``prev`` across one junction bond.

    The left connection atom of ``cur`` is put one covalent bond length
    along the previous right open valence; ``cur`` is rotated so that its
    left open valence points back along the junction bond; the remaining
    spin about the bond is chosen so that the backbone torsion
    A-B-C-D (A = backbone neighbor of the previous right atom B, D =
    backbone neighbor of the new left atom C) equals ``torsion`` (radians).
    ``frame`` is junction_frame() of the same arguments, if already known.
    """
    d, c_pos, R0, base, left_xyz = frame if frame is not None else \
        junction_frame(prev, prev_rotation, prev_translation, cur)
    spin = torsion if base is None else torsion - base
    R = rotation_matrix_from_axis_angle(d, spin) @ R0
    t = c_pos - R @ left_xyz
    return R, t


class _ChainAtoms:
    """
    World coordinates and bonds of the atoms of one chain grown so far,
    for the atom-level overlap test of the next monomer.

    Pairs within two bonds across the new junction (1-2, 1-3) are exempt;
    every other pair must be at least ``contact_scale`` times the sum of
    the two van der Waals radii apart.
    """

    def __init__(self, contact_scale: float = DEFAULT_CONTACT_SCALE) -> None:
        self.contact_scale = float(contact_scale)
        self.coords = np.zeros((0, 3))
        self.radii = np.zeros(0)
        self.max_radius = 0.0
        self.adjacency: Dict[int, set] = {}
        self.offsets: List[int] = []

    @staticmethod
    def _extent(template: MonomerTemplate) -> float:
        """Largest distance of an atom of ``template`` from its centroid
        (the same for every placement of the rigid template)."""
        if "extent" not in template._cache:
            local = template.get_all_coords()
            template._cache["extent"] = float(np.max(np.linalg.norm(
                local - local.mean(axis=0), axis=1)))
        return template._cache["extent"]

    @staticmethod
    def _radii(template: MonomerTemplate) -> np.ndarray:
        if "radii" not in template._cache:
            radii = np.array([VDW_RADII.get(a.element, 1.70)
                              for a in template.atoms])
            radii.flags.writeable = False
            template._cache["radii"] = radii
        return template._cache["radii"]

    def add(self, template: MonomerTemplate, world: np.ndarray,
            junction: Optional[Tuple[int, int]] = None) -> None:
        """Append a placed monomer; ``junction`` = (global prev atom, local left atom)."""
        offset = len(self.coords)
        self.offsets.append(offset)
        self.coords = np.vstack([self.coords, world])
        radii = self._radii(template)
        self.radii = np.concatenate([self.radii, radii])
        if len(radii):
            self.max_radius = max(self.max_radius, float(radii.max()))
        for i, j in template.bonds or ():
            self.adjacency.setdefault(offset + i, set()).add(offset + j)
            self.adjacency.setdefault(offset + j, set()).add(offset + i)
        if junction is not None:
            b, c = junction[0], offset + junction[1]
            self.adjacency.setdefault(b, set()).add(c)
            self.adjacency.setdefault(c, set()).add(b)

    def pop(self) -> None:
        """Remove the last added monomer (backtracking)."""
        offset = self.offsets.pop()
        self.coords = self.coords[:offset]
        self.radii = self.radii[:offset]
        self.max_radius = float(self.radii.max()) if len(self.radii) else 0.0
        for atom in [a for a in self.adjacency if a >= offset]:
            del self.adjacency[atom]
        for atom, partners in self.adjacency.items():
            partners.difference_update({p for p in partners if p >= offset})

    def global_index(self, monomer: int, local: int) -> int:
        return self.offsets[monomer] + local

    def worst_overlap(self, template: MonomerTemplate, world: np.ndarray,
                      junction: Optional[Tuple[int, int]] = None) -> float:
        """
        Smallest distance / contact-distance ratio between the candidate
        monomer and the chain's atoms (>= 1.0: no overlap).
        """
        if len(self.coords) == 0:
            return np.inf
        radii = self._radii(template)
        center = world.mean(axis=0)
        # a margin over the largest atom-atom contact distance: atoms
        # farther from the centroid cannot touch the candidate
        reach = (self._extent(template) + 1e-6
                 + self.contact_scale * (float(radii.max()) + self.max_radius))
        near = np.nonzero(
            np.linalg.norm(self.coords - center, axis=1) <= reach)[0]
        if len(near) == 0:
            return np.inf
        dist = np.linalg.norm(world[:, None, :] - self.coords[None, near, :],
                              axis=2)
        limit = self.contact_scale * (radii[:, None] + self.radii[None, near])
        if junction is not None:
            b, c = junction
            exempt = [(c, g) for g in [b, *self.adjacency.get(b, ())]]
            exempt += [(i, b) for i in template.neighbors(c)]
            for i, g in exempt:
                k = int(np.searchsorted(near, g))
                if k < len(near) and near[k] == g:
                    limit[i, k] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(limit > 0, dist / np.where(limit > 0, limit, 1.0),
                             np.inf)
        return float(ratio.min())


def grow_chain_deterministic(
    templates: List[MonomerTemplate],
    torsions: Tuple[float, ...] = DETERMINISTIC_TORSIONS,
    contact_scale: float = DEFAULT_CONTACT_SCALE,
    junction_torsions: Optional[List[Optional[JunctionTorsion]]] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Deterministic chain with chemically sensible junctions.

    The first monomer keeps its template frame (identity transform); each
    further monomer is joined with :func:`junction_transform` using the
    first torsion of ``torsions`` (degrees; trans first) whose atoms do not
    overlap the chain grown so far.  If every torsion overlaps, the least
    overlapping one is used.  ``junction_torsions`` (per junction, None =
    free) reorder the torsions of planar junctions: their state and up to
    30 deg either side first (JunctionTorsion.ordered).  Requires junction
    data on every template (see :func:`junction_ready`).

    Returns:
        Per-monomer (R, t) with world = R @ local + t.
    """
    chain = _ChainAtoms(contact_scale)
    transforms = [(np.eye(3), np.zeros(3))]
    chain.add(templates[0], templates[0].get_all_coords())
    for k in range(1, len(templates)):
        prev, cur = templates[k - 1], templates[k]
        if not junction_ready(prev, cur):
            raise ValueError(
                f"Monomer templates {prev.monomer_name} -> {cur.monomer_name} "
                "carry no junction data"
            )
        junction = (chain.global_index(k - 1, prev.junction_site("right")[0]),
                    cur.junction_site("left")[0])
        best = None
        model = (junction_torsions[k - 1]
                 if junction_torsions is not None
                 and k - 1 < len(junction_torsions) else None)
        order = torsions if model is None else model.ordered(torsions)
        for torsion in order:
            R, t = junction_transform(prev, *transforms[-1], cur,
                                      np.radians(torsion))
            world = cur.get_all_coords() @ R.T + t
            score = chain.worst_overlap(cur, world, junction)
            if best is None or score > best[0]:
                best = (score, R, t, world)
            if score >= 1.0:
                break
        if best[0] < 1.0:
            logger.debug(
                "Deterministic placement: monomer %d (%s) overlaps at every "
                "trial torsion (closest contact %.2f of the vdW limit)",
                k, cur.monomer_name, best[0])
        transforms.append((best[1], best[2]))
        chain.add(cur, best[3], junction)
    return transforms


#: Crown heights tried by ring closure, as fractions of the largest one
#: (half the shortest edge of the ring polygon).
RING_CROWN_FRACTIONS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75)

#: Spins of a monomer about its chord tried on the crown.
RING_SPIN_STEPS = 72

#: Ring energy: weights of the overlap penalty (per A^2 of overlap) and of
#: the junction bond-length error (per A^2), against the misalignment of
#: the open valences with the junction bonds (1 - cos, per valence).
RING_OVERLAP_WEIGHT = 10.0
RING_BOND_WEIGHT = 10.0

#: Ring relaxation: sweeps over the monomers at most, the energy gain of a
#: sweep below which it stops, and the spin step (deg) of its trial moves.
RING_RELAX_SWEEPS = 300
RING_RELAX_TOL = 1e-4
RING_SPIN_STEP = 10.0


def _crown_vertices(edges: np.ndarray, height: float) -> Optional[np.ndarray]:
    """
    Vertices of a closed polygon with the given edge lengths on a crown:
    a circle about the z axis, even vertices at z = +height, odd ones at
    z = -height.  None if the edges cannot close (one edge longer than the
    rest together) or the height is too large.
    """
    proj = edges ** 2 - 4.0 * height ** 2
    if proj.min() <= 1e-6:
        return None
    proj = np.sqrt(proj)

    def turn(radius: float) -> float:
        return float(2.0 * np.arcsin(np.minimum(1.0, proj / (2.0 * radius))).sum())

    lo = float(proj.max()) / 2.0
    if turn(lo) < 2.0 * np.pi:
        return None
    hi = 2.0 * lo
    while turn(hi) > 2.0 * np.pi:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if turn(mid) > 2.0 * np.pi:
            lo = mid
        else:
            hi = mid
    radius = 0.5 * (lo + hi)
    steps = 2.0 * np.arcsin(np.minimum(1.0, proj / (2.0 * radius)))
    theta = np.concatenate([[0.0], np.cumsum(steps)[:-1]])
    z = np.where(np.arange(len(edges)) % 2 == 0, height, -height)
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])


def _kabsch(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rigid (R, t) with R @ P[i] + t closest to Q[i] (least squares)."""
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def _rotation_fraction(R: np.ndarray, fraction: float) -> np.ndarray:
    """The rotation by ``fraction`` of the angle of R about its axis."""
    w = np.sqrt(max(0.0, 1.0 + np.trace(R))) / 2.0
    if w > 1e-6:
        v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                      R[1, 0] - R[0, 1]]) / (4.0 * w)
    else:   # half turn: the axis is the eigenvector of eigenvalue 1
        vals, vecs = np.linalg.eigh(R + R.T)
        v = vecs[:, int(np.argmax(vals))]
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.eye(3)
    angle = 2.0 * np.arctan2(norm, w)
    return rotation_matrix_from_axis_angle(v / norm, fraction * angle)


class _Ring:
    """
    Monomers being closed into a ring: per-monomer poses (R, t) and the
    ring energy of :func:`ring_transforms`.  Junction k joins the right
    atom of monomer k to the left atom of monomer k + 1 (mod n).
    """

    def __init__(self, templates: List[MonomerTemplate],
                 contact_scale: float) -> None:
        self.templates = templates
        self.n = n = len(templates)
        self.contact_scale = contact_scale
        self.coords = [tpl.get_all_coords() for tpl in templates]
        self.radii = [_ChainAtoms._radii(tpl) for tpl in templates]
        self.left = [tpl.junction_site("left") for tpl in templates]
        self.right = [tpl.junction_site("right") for tpl in templates]
        self.bond = [junction_bond_length(
            templates[k].atoms[self.right[k][0]].element,
            templates[(k + 1) % n].atoms[self.left[(k + 1) % n][0]].element)
            for k in range(n)]
        # Atom pairs within two bonds across a junction (exempt from the
        # overlap penalty), keyed by (monomer, monomer).
        self.exempt: Dict[Tuple[int, int], set] = {}
        for k in range(n):
            nxt = (k + 1) % n
            b, c = self.right[k][0], self.left[nxt][0]
            pairs = {(b, c)}
            pairs |= {(b, x) for x in templates[nxt].neighbors(c)}
            pairs |= {(x, c) for x in templates[k].neighbors(b)}
            self.exempt.setdefault((k, nxt), set()).update(pairs)
            self.exempt.setdefault((nxt, k), set()).update(
                (j, i) for i, j in pairs)
        self.extent = np.array([float(np.linalg.norm(c - c.mean(axis=0),
                                                     axis=1).max())
                                for c in self.coords])
        self.reach = 2.0 * contact_scale * max(VDW_RADII.values())
        self.poses: List[Tuple[np.ndarray, np.ndarray]] = []
        self.worlds: List[np.ndarray] = []

    def set_poses(self, poses: List[Tuple[np.ndarray, np.ndarray]]) -> None:
        self.poses = [(R.copy(), t.copy()) for R, t in poses]
        self.worlds = [c @ R.T + t for c, (R, t) in zip(self.coords, poses)]

    def partners(self, mids: np.ndarray,
                 extent: np.ndarray) -> List[List[int]]:
        """Per monomer, the others whose atoms can come within contact
        (atoms within ``extent`` of the points ``mids``)."""
        gap = np.linalg.norm(mids[:, None] - mids[None], axis=-1)
        touch = gap < extent[:, None] + extent[None] + self.reach
        np.fill_diagonal(touch, False)
        return [np.nonzero(row)[0].tolist() for row in touch]

    def context(self, k: int, partners: List[int]) -> tuple:
        """Atoms of the ``partners`` of monomer k as placed now: coordinates
        and contact limits with k's atoms (zero for exempt pairs); None
        without partners."""
        if not partners:
            return None
        xyz = np.vstack([self.worlds[j] for j in partners])
        radii = np.concatenate([self.radii[j] for j in partners])
        limit = self.contact_scale * (self.radii[k][:, None] + radii[None, :])
        rows, cols, offset = [], [], 0
        for j in partners:
            for a, b in self.exempt.get((k, j), ()):
                rows.append(a)
                cols.append(offset + b)
            offset += len(self.worlds[j])
        limit[rows, cols] = 0.0
        return xyz, limit

    @staticmethod
    def overlap(worlds: np.ndarray, ctx: Optional[tuple]) -> np.ndarray:
        """Overlap penalty (A^2) of trial atoms (T, m, 3) with a context."""
        if ctx is None:
            return np.zeros(len(worlds))
        xyz, limit = ctx
        d2 = ((worlds ** 2).sum(axis=-1)[:, :, None] - 2.0 * worlds @ xyz.T
              + (xyz ** 2).sum(axis=-1)[None, None])
        short = limit - np.sqrt(np.maximum(d2, 0.0))
        return (np.maximum(short, 0.0) ** 2).sum(axis=(1, 2))

    @staticmethod
    def _junction(b_pos, v_b, c_pos, v_c, length) -> np.ndarray:
        """Junction energy (batched over the leading axis)."""
        d = c_pos - b_pos
        dist = np.linalg.norm(d, axis=-1)
        u = d / np.maximum(dist, 1e-9)[..., None]
        return (RING_BOND_WEIGHT * (dist - length) ** 2
                + (1.0 - (v_b * u).sum(axis=-1)) + (1.0 + (v_c * u).sum(axis=-1)))

    def energies(self, k: int, Rs: np.ndarray, worlds: np.ndarray,
                 ctx: Optional[tuple]) -> np.ndarray:
        """Energy of monomer k at trial poses Rs (T, 3, 3) with atoms
        ``worlds`` (T, m, 3): its two junctions and its overlaps."""
        prv, nxt = (k - 1) % self.n, (k + 1) % self.n
        (b, v_b), (c, v_c) = self.right[prv], self.left[k]
        e = self._junction(self.worlds[prv][b], self.poses[prv][0] @ v_b,
                           worlds[:, c], Rs @ v_c, self.bond[prv])
        (b, v_b), (c, v_c) = self.right[k], self.left[nxt]
        e = e + self._junction(worlds[:, b], Rs @ v_b, self.worlds[nxt][c],
                               self.poses[nxt][0] @ v_c, self.bond[k])
        return e + RING_OVERLAP_WEIGHT * self.overlap(worlds, ctx)

    def crown(self, edges: np.ndarray, height: float
              ) -> Optional[Tuple[float, List[Tuple[np.ndarray, np.ndarray]]]]:
        """
        (score, poses) of the monomers on the crown of ``height``: chords
        on the polygon, each spin pointing the open valences along the
        junction bonds without overlaps (higher score = better).
        """
        verts = _crown_vertices(edges, height)
        if verts is None:
            return None
        n = self.n
        spins = 2.0 * np.pi * np.arange(RING_SPIN_STEPS) / RING_SPIN_STEPS
        frames, align = [], []
        for k in range(n):
            (left, v_left), (right, v_right) = self.left[k], self.right[k]
            xyz = self.coords[k]
            p_left, p_right = verts[2 * k], verts[2 * k + 1]
            axis = (p_right - p_left) / edges[2 * k]
            base = _align_unit_vectors((xyz[right] - xyz[left]) / edges[2 * k],
                                       axis)
            rots = np.array([rotation_matrix_from_axis_angle(axis, s)
                             for s in spins]) @ base
            w_left = verts[2 * k - 1] - p_left
            w_right = verts[(2 * k + 2) % (2 * n)] - p_right
            align.append(rots @ v_left @ (w_left / np.linalg.norm(w_left))
                         + rots @ v_right @ (w_right / np.linalg.norm(w_right)))
            trans = p_left - rots @ xyz[left]
            frames.append((rots, trans,
                           np.einsum("sij,mj->smi", rots, xyz) + trans[:, None]))
        choice = [int(np.argmax(a)) for a in align]
        self.worlds = [f[2][c] for f, c in zip(frames, choice)]
        # Atom distances from the chord midpoint do not change with spin.
        extent = np.array([float(np.linalg.norm(
            xyz - 0.5 * (xyz[l] + xyz[r]), axis=1).max())
            for xyz, (l, _), (r, _) in zip(self.coords, self.left, self.right)])
        partners = self.partners(0.5 * (verts[0::2] + verts[1::2]), extent)
        for _ in range(3):
            changed = False
            for k in range(n):
                score = align[k] - RING_OVERLAP_WEIGHT * self.overlap(
                    frames[k][2], self.context(k, partners[k]))
                pick = int(np.argmax(score))
                if pick != choice[k]:
                    choice[k], changed = pick, True
                    self.worlds[k] = frames[k][2][pick]
            if not changed:
                break
        total = sum(float(align[k][choice[k]]) for k in range(n))
        for k in range(n):
            # every overlapping pair is counted from both sides
            total -= 0.5 * RING_OVERLAP_WEIGHT * float(self.overlap(
                self.worlds[k][None], self.context(k, partners[k]))[0])
        return total, [(f[0][c], f[1][c]) for f, c in zip(frames, choice)]

    def _moved(self, k: int, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pose of monomer k turned by x[:3] / extent (rad, about its
        centroid) and shifted by x[3:] (A)."""
        R0, t0 = self.poses[k]
        pivot = self.worlds[k].mean(axis=0)
        w = x[:3] / max(self.extent[k], 1.0)
        angle = float(np.linalg.norm(w))
        turn = (np.eye(3) if angle < 1e-12
                else rotation_matrix_from_axis_angle(w / angle, angle))
        return turn @ R0, turn @ (t0 - pivot) + pivot + x[3:]

    def _evaluate(self, k: int, poses: List[Tuple[np.ndarray, np.ndarray]],
                  ctx: Optional[tuple]) -> Tuple[np.ndarray, np.ndarray,
                                                 np.ndarray]:
        Rs = np.array([R for R, _ in poses])
        ts = np.array([t for _, t in poses])
        worlds = np.einsum("tij,mj->tmi", Rs, self.coords[k]) + ts[:, None]
        return self.energies(k, Rs, worlds, ctx), Rs, worlds

    def relax(self, sweeps: Optional[int] = None) -> None:
        """
        Lower the ring energy monomer by monomer: each monomer tries the
        pose that puts its connection atoms and open valences where its
        neighbours' junctions want them (least squares), a quarter and half
        of the way there, spins of RING_SPIN_STEP about its chord and
        steepest-descent steps, and keeps the best if it lowers its energy.
        """
        n = self.n
        step = np.radians(RING_SPIN_STEP)
        h = 1e-4
        for _ in range(RING_RELAX_SWEEPS if sweeps is None else sweeps):
            partners = self.partners(
                np.array([w.mean(axis=0) for w in self.worlds]), self.extent)
            gain = 0.0
            for k in range(n):
                ctx = self.context(k, partners[k])
                prv, nxt = (k - 1) % n, (k + 1) % n
                (left, v_left), (right, v_right) = self.left[k], self.right[k]
                b, v_b = self.right[prv]
                c, v_c = self.left[nxt]
                xyz = self.coords[k]
                R0, t0 = self.poses[k]
                # current energy and finite-difference gradient
                probes = [(R0, t0)] + [self._moved(k, h * e) for e in np.eye(6)]
                e_probe = self._evaluate(k, probes, ctx)[0]
                e0, grad = float(e_probe[0]), (e_probe[1:] - e_probe[0]) / h
                trials = []
                norm = float(np.linalg.norm(grad))
                if norm > 1e-9:
                    trials += [self._moved(k, -a * grad / norm)
                               for a in (0.2, 0.05, 0.0125)]
                b_pos = self.worlds[prv][b]
                c_pos = self.worlds[nxt][c]
                P = np.array([xyz[left], xyz[left] + self.bond[prv] * v_left,
                              xyz[right], xyz[right] + self.bond[k] * v_right])
                Q = np.array([b_pos + self.bond[prv] * (self.poses[prv][0] @ v_b),
                              b_pos,
                              c_pos + self.bond[k] * (self.poses[nxt][0] @ v_c),
                              c_pos])
                R1, t1 = _kabsch(P, Q)
                pc = P.mean(axis=0)
                c0, c1 = R0 @ pc + t0, R1 @ pc + t1
                for f in (1.0, 0.5, 0.25):
                    R = _rotation_fraction(R1 @ R0.T, f) @ R0
                    trials.append((R, c0 + f * (c1 - c0) - R @ pc))
                axis = self.worlds[k][right] - self.worlds[k][left]
                axis = axis / np.linalg.norm(axis)
                pivot = self.worlds[k][left]
                for s in (step, -step):
                    spin = rotation_matrix_from_axis_angle(axis, s)
                    trials.append((spin @ R0, spin @ (t0 - pivot) + pivot))
                energy, Rs, worlds = self._evaluate(k, trials, ctx)
                pick = int(np.argmin(energy))
                if energy[pick] < e0 - 1e-9:
                    gain += e0 - float(energy[pick])
                    self.poses[k] = (Rs[pick], trials[pick][1])
                    self.worlds[k] = worlds[pick]
            if gain < RING_RELAX_TOL:
                break


def ring_transforms(
    templates: List[MonomerTemplate],
    contact_scale: float = DEFAULT_CONTACT_SCALE,
) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Close ``templates`` (in ring order) into a ring with chemically sensible
    junctions, the closing one included.

    Start: the connection atoms are the vertices of a polygon whose edges
    alternate between each monomer's chord (left to right connection atom)
    and the junction bonds at their covalent lengths.  The polygon lies on a
    crown, a circle about the z axis with left atoms at z = +h and right
    atoms at z = -h, whose radius closes it.  Each monomer's spin about its
    chord points its open valences along the junction bonds as closely as
    the polygon allows while keeping its atoms clear of the others (pairs
    within two bonds across a junction exempt, others at least
    ``contact_scale`` times their van der Waals contact distance apart).
    The best crown of RING_CROWN_FRACTIONS is kept.

    A polygon cannot match every monomer's own geometry (monomers whose
    chord is one bond, as in polyethylene, keep valences 50 deg off), so
    the ring is then relaxed: monomer by monomer, poses that lower the ring
    energy (open-valence misalignment, junction bond-length error, overlaps)
    are kept.  Polyethylene rings of six or more monomers close with
    junction angles of 106-116 deg; bulky monomers and smaller rings keep
    some junctions strained.

    Returns per-monomer (R, t) with world = R @ local + t, or None when a
    template lacks junction data or the chords cannot close (one longer
    than all other edges together).
    """
    n = len(templates)
    if n < 2:
        return None
    for tpl in templates:
        if tpl.junction_site("left") is None or tpl.junction_site("right") is None:
            return None
    ring = _Ring(templates, contact_scale)
    edges = []
    for k in range(n):
        chord = float(np.linalg.norm(ring.coords[k][ring.right[k][0]]
                                     - ring.coords[k][ring.left[k][0]]))
        if chord < 1e-3:
            return None
        edges += [chord, ring.bond[k]]
    edges = np.array(edges)
    best = None
    for fraction in RING_CROWN_FRACTIONS:
        found = ring.crown(edges, fraction * float(edges.min()) / 2.0)
        if found is not None and (best is None or found[0] > best[0] + 1e-9):
            best = found
    if best is None:
        return None
    ring.set_poses(best[1])
    ring.relax()
    return ring.poses


class ChainGrowthMC:
    """
    Self-Avoiding Random Walk chain growth using Monte Carlo.

    This class builds polymer chains by placing monomers one at a time,
    using collision detection to ensure self-avoiding conformations.

    The algorithm:
    1. Place first monomer at origin with random orientation
    2. For each subsequent monomer:
       a. Join it to the previous monomer's right connection: with junction
          data, across a chemically oriented junction bond (see the module
          docstring); otherwise by aligning its connection axis to a cone
          around the previous one (legacy)
       b. Sample the junction torsion (and, legacy, the deflection angle)
       c. Check for collisions (atoms with junction data, else monomer
          spheres)
       d. Accept if no collision, retry otherwise

    Attributes:
        collision_detector: CollisionDetector for checking overlaps
        max_attempts: Maximum placement attempts per monomer
        templates: Cache of loaded monomer templates
    """

    def __init__(
        self,
        collision_detector: CollisionDetector,
        max_attempts: int = 1000,
        bond_angle_min: float = 95.0,
        bond_angle_max: float = 150.0,
        intrachain_exclude_neighbors: int = 2,
        junction_bond_length: float = 1.54,
        rng: Any = None,
        contact_scale: float = DEFAULT_CONTACT_SCALE,
    ):
        """
        Initialize the chain growth Monte Carlo sampler.

        Args:
            collision_detector: CollisionDetector instance for checking overlaps
            max_attempts: Maximum number of placement attempts per monomer
            bond_angle_min: Minimum deflection angle in degrees between the
                previous monomer's connection axis (left -> right atom) and
                the junction bond.  Legacy templates only: the new monomer's
                connection axis is then collinear with the junction bond, so
                this is NOT a C-C-C bond angle.  Templates with junction
                data take the junction bond angles from the embedded
                monomer geometry and ignore this range.
            bond_angle_max: Maximum deflection angle in degrees (see
                bond_angle_min).
            intrachain_exclude_neighbors: Number of neighbors to exclude from intra-chain collision detection.
                                         0 = exclude only current monomer (maximum collision checking)
                                         1 = exclude i-1, i, i+1 (immediate neighbors)
                                         2 = exclude i-2, i-1, i, i+1, i+2 (default, recommended)
                                         3 = exclude i-3 through i+3
                                         Higher values allow tighter packing but must maintain zero self-intersections.
            junction_bond_length: Equilibrium bond length (Angstrom) of the
                                         inter-monomer bond formed at each junction.
                                         The incoming monomer's left connection is
                                         placed this far beyond the previous right
                                         connection (previously it was placed exactly
                                         ON it, giving zero-length junction bonds).
                                         Legacy templates only; junctions with
                                         junction data use the covalent radii of
                                         the two connection atoms.
            rng: Optional NumPy Generator. None uses the legacy global
                ``np.random`` stream.
            contact_scale: Atom pairs closer than this fraction of their van
                der Waals contact distance count as overlapping (atom-level
                test, templates with junction data only).
        """
        self.collision_detector = collision_detector
        self.max_attempts = max_attempts
        self.bond_angle_min = bond_angle_min
        self.bond_angle_max = bond_angle_max
        self.intrachain_exclude_neighbors = intrachain_exclude_neighbors
        self.junction_bond_length = junction_bond_length
        self.rng = np.random if rng is None else rng
        self.contact_scale = contact_scale
        self.templates: Dict[str, MonomerTemplate] = {}
        self._chain_atoms: Optional[_ChainAtoms] = None
        # torsion distribution per junction of the chain being grown
        self._junction_torsions: Optional[List[Optional[JunctionTorsion]]] = None
        # growth budgets (module defaults; lowered for quick test chains)
        self.lookahead_trials = LOOKAHEAD_TRIALS
        self.max_backtracks_per_monomer = MAX_BACKTRACKS_PER_MONOMER

    def load_monomer_template(self, lt_file: str) -> MonomerTemplate:
        """
        Load and cache a monomer template from .lt file.

        Args:
            lt_file: Path to the .lt file

        Returns:
            MonomerTemplate with parsed data
        """
        if lt_file not in self.templates:
            self.templates[lt_file] = parse_lt_file(lt_file)
        return self.templates[lt_file]

    def align_monomer_to_connection(
        self,
        template: MonomerTemplate,
        target_position: np.ndarray,
        incoming_direction: np.ndarray,
        dihedral_angle: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align monomer so its left connection is at target position.

        Note: In the new bond angle implementation, incoming_direction already
        includes both bond angle bend and dihedral rotation. The dihedral_angle
        parameter is kept for backward compatibility with legacy mode.

        Steps:
        1. Translate monomer so left_conn is at origin
        2. Rotate to align bond_vector with incoming_direction
        3. (Legacy) Apply dihedral rotation around backbone axis
        4. Translate so left_conn is at target_position

        Args:
            template: MonomerTemplate to align
            target_position: Where left_conn should be placed
            incoming_direction: Direction the backbone is coming from
                              (already includes bond angle and dihedral)
            dihedral_angle: (Deprecated) Dihedral angle in radians

        Returns:
            Tuple of (3x3 rotation matrix, translation vector)
        """
        if template.left_conn_coords is None:
            raise ValueError("Cannot align monomer without left connection point")

        # Get the bond vector (direction from left to right connection)
        if template.bond_vector is not None:
            bond_vec = template.bond_vector
        else:
            # Use a default direction if no bond vector
            bond_vec = np.array([1.0, 0.0, 0.0])

        # Normalize incoming direction
        incoming_dir = incoming_direction / np.linalg.norm(incoming_direction)

        # Align bond_vector with incoming_direction
        # (incoming_dir already includes bond angle and dihedral from _apply_bond_angle_bend)
        R_align = rotation_matrix_align_vectors(
            bond_vec, incoming_dir, rng=self.rng
        )

        # Apply additional dihedral rotation only if provided (legacy compatibility)
        if dihedral_angle != 0.0:
            R_dihedral = rotation_matrix_from_axis_angle(incoming_dir, dihedral_angle)
            R_total = R_dihedral @ R_align
        else:
            R_total = R_align

        # Calculate translation
        # After rotation, left_conn moves to: R_total @ left_conn_coords
        rotated_left_conn = R_total @ template.left_conn_coords
        translation = target_position - rotated_left_conn

        return R_total, translation

    def sample_bond_angle(self) -> float:
        """
        Sample a bond angle randomly within the configured range.

        Returns:
            Bond angle in radians (C-C-C angle between consecutive monomers)
        """
        # Uniform random sampling within range
        angle_deg = self.rng.uniform(self.bond_angle_min, self.bond_angle_max)
        return np.radians(angle_deg)

    def _apply_bond_angle_bend(
        self,
        prev_bond_dir: np.ndarray,
        bond_angle: float,
        dihedral: float
    ) -> np.ndarray:
        """
        Apply bond angle bend to previous bond direction using spherical coordinates.

        Constructs direction on a cone around prev_bond_dir:
        - Cone half-angle = bond_angle (angle between consecutive bonds)
        - Azimuthal position = dihedral

        Args:
            prev_bond_dir: Normalized direction of previous bond
            bond_angle: C-C-C bond angle in radians (e.g., 109.5° for tetrahedral)
            dihedral: Dihedral rotation angle in radians

        Returns:
            Normalized incoming direction vector for new monomer
        """
        # The angle between consecutive bond vectors equals the bond angle
        # (not the supplement)

        # Find two orthogonal vectors perpendicular to prev_bond_dir
        if abs(prev_bond_dir[2]) < 0.9:
            u = np.cross(prev_bond_dir, np.array([0, 0, 1]))
        else:
            u = np.cross(prev_bond_dir, np.array([1, 0, 0]))
        u = u / np.linalg.norm(u)

        v = np.cross(prev_bond_dir, u)
        v = v / np.linalg.norm(v)

        # Construct direction on cone using spherical coordinates
        incoming_dir = (
            np.cos(bond_angle) * prev_bond_dir +
            np.sin(bond_angle) * (np.cos(dihedral) * u + np.sin(dihedral) * v)
        )

        return incoming_dir / np.linalg.norm(incoming_dir)

    def _transform_coords(
        self,
        coords: np.ndarray,
        rotation: np.ndarray,
        translation: np.ndarray
    ) -> np.ndarray:
        """Apply rotation and translation to coordinates."""
        return (rotation @ coords.T).T + translation

    def _estimate_monomer_radius(self, template: MonomerTemplate) -> float:
        """Estimate collision radius using backbone atoms only (C, O, N, S).

        Using backbone-only atoms produces a smaller radius (~1.0-1.5 Å) than
        the full bounding sphere (~3-5 Å). This keeps the radius below the
        monomer connection distance (~2.35 Å for PEO), so the auto-calibration
        condition ``collision_diameter > conn_dist`` stays false and intra-chain
        collision detection remains active.
        """
        backbone_elements = {'C', 'O', 'N', 'S'}
        backbone_coords = [a.coords for a in template.atoms if a.element in backbone_elements]

        if not backbone_coords:
            # Fallback to all heavy atoms
            backbone_coords = [a.coords for a in template.atoms if a.element != 'H']

        if not backbone_coords:
            return 1.5  # Minimum default

        coords = np.array(backbone_coords)
        center = np.mean(coords, axis=0)
        distances = np.linalg.norm(coords - center, axis=1)
        max_distance = np.max(distances) if len(distances) > 0 else 0

        # Small buffer (0.3 Å) — backbone-only radius should be smaller than
        # the connection distance to keep intra-chain collision active
        radius = max_distance + 0.3
        logger.debug(f"Monomer {template.monomer_name}: backbone-only radius = {radius:.2f} Å")
        return radius

    def grow_chain(
        self,
        monomer_lt_files: List[str],
        chain_id: int = 0,
        start_position: Optional[np.ndarray] = None
    ) -> List[MonomerPlacement]:
        """
        Build a polymer chain using self-avoiding random walk.

        Algorithm:
        1. Place first monomer at start_position with random 3D orientation
        2. For each subsequent monomer:
           - Get right_conn of previous monomer as target for left_conn
           - Sample random dihedral angles
           - Check collision with all placed atoms
           - Accept if no collision, retry otherwise

        Args:
            monomer_lt_files: List of .lt file paths for each monomer in sequence
            chain_id: Unique identifier for this chain
            start_position: Starting position (default: origin)

        Returns:
            List of MonomerPlacement objects for each placed monomer

        Raises:
            RuntimeError: If chain growth fails after max_attempts
        """
        if start_position is None:
            start_position = np.zeros(3)

        templates = [self.load_monomer_template(f) for f in monomer_lt_files]
        return self.grow_chain_from_templates(
            templates, chain_id=chain_id, start_position=start_position
        )

    def grow_chain_from_templates(
        self,
        templates: List[MonomerTemplate],
        chain_id: int = 0,
        start_position: Optional[np.ndarray] = None,
        alternatives: Optional[List[Optional[
            Tuple[List[MonomerTemplate], List[float]]]]] = None,
        junction_torsions: Optional[List[Optional[JunctionTorsion]]] = None,
    ) -> List[MonomerPlacement]:
        """
        Build a polymer chain from pre-built monomer templates.

        Same algorithm as grow_chain(), but takes MonomerTemplate objects
        directly instead of parsing them from .lt files. This lets the
        force-field-agnostic geometry stage grow chains before any typed
        .lt file exists.

        Args:
            templates: MonomerTemplate for each monomer in sequence
            chain_id: Unique identifier for this chain
            start_position: Starting position (default: origin)
            alternatives: Optional, per position, None or (templates,
                weights): conformations of that position's monomer (same
                atoms in the same order).  Every placement trial there
                draws one of them with these probabilities, together with
                its junction torsion; the placement records the template
                drawn.  Positions without alternatives use ``templates``.
                With alternatives, a junction placement is accepted only
                if the next monomer then fits in one of LOOKAHEAD_TRIALS
                trials: the first trial that fits favours conformations
                with wide torsion windows, and in crowded chains (PMMA)
                those were dead ends for the next monomer.
            junction_torsions: Optional torsion distribution of each
                junction (junction k joins monomers k and k+1; None or
                missing = uniform), used by every torsion trial and the
                look-ahead.  The reference atoms of the torsion are the
                templates' backbone neighbours (see junction_transform).

        Returns:
            List of MonomerPlacement objects for each placed monomer

        Raises:
            RuntimeError: If chain growth fails after max_attempts
        """
        if start_position is None:
            start_position = np.zeros(3)

        placements = []
        # atom-level bookkeeping of this chain (templates with junction data)
        self._chain_atoms = _ChainAtoms(self.contact_scale)
        self._junction_torsions = junction_torsions
        backtracks_left = self.max_backtracks_per_monomer * len(templates)

        i = 0
        while i < len(templates):
            template = templates[i]
            choices = alternatives[i] if alternatives is not None else None
            monomer_radius = self._estimate_monomer_radius(template)

            placement = None

            if i == 0:
                # First monomer: random orientation at start position
                if choices is not None:
                    template = choices[0][self._draw(choices[1])]
                    monomer_radius = self._estimate_monomer_radius(template)
                placement = self._place_first_monomer(
                    template, start_position, chain_id, monomer_radius
                )
            else:
                # Subsequent monomers: align to previous
                prev_placement = placements[-1]
                ahead = None
                if alternatives is not None and i + 1 < len(templates):
                    ahead = (alternatives[i + 1]
                             or ([templates[i + 1]], [1.0]))
                placement = self._place_subsequent_monomer(
                    template, prev_placement, i, chain_id, monomer_radius,
                    choices=choices, ahead=ahead,
                )

            if placement is None:
                # Junction growth has a single degree of freedom per
                # monomer (the torsion), so dead ends are resolved by
                # removing the last 1-3 monomers and regrowing them.
                if (i >= 2 and backtracks_left > 0
                        and junction_ready(templates[i - 1], template)):
                    back = min(i - 1, int(self.rng.uniform(1, 4)))
                    for _ in range(back):
                        i -= 1
                        placements.pop()
                        self._chain_atoms.pop()
                        self.collision_detector.remove_monomer(
                            chain_id * 10000 + i)
                    backtracks_left -= 1
                    continue
                raise RuntimeError(
                    f"Failed to place monomer {i} ({template.monomer_name}) "
                    f"after {self.max_attempts} attempts"
                )

            placements.append(placement)
            i += 1

        return placements

    def _place_first_monomer(
        self,
        template: MonomerTemplate,
        position: np.ndarray,
        chain_id: int,
        radius: float
    ) -> Optional[MonomerPlacement]:
        """Place the first monomer with random orientation."""
        for _ in range(self.max_attempts):
            # Random orientation
            R = random_rotation_matrix(self.rng)

            # Transform coordinates
            coords = template.get_all_coords()
            center = template.get_center()

            # Rotate around center, then translate to position
            rotated_coords = (R @ (coords - center).T).T + position

            # Calculate world connection points
            world_left_conn = None
            world_right_conn = None
            if template.left_conn_coords is not None:
                world_left_conn = R @ (template.left_conn_coords - center) + position
            if template.right_conn_coords is not None:
                world_right_conn = R @ (template.right_conn_coords - center) + position

            # Check collision
            monomer_center = np.mean(rotated_coords, axis=0)
            if not self.collision_detector.check_collision(monomer_center, radius):
                # Add to collision detector
                mon_id = chain_id * 10000  # Unique ID scheme
                self.collision_detector.add_monomer(mon_id, monomer_center, radius)
                if self._chain_atoms is not None:
                    self._chain_atoms.add(template, rotated_coords)

                axis_angle = rotation_matrix_to_axis_angle(R)

                return MonomerPlacement(
                    template=template,
                    position=position - R @ center,  # Offset for moltemplate
                    rotation_matrix=R,
                    rotation_axis_angle=axis_angle,
                    monomer_index=0,
                    world_coords=rotated_coords,
                    world_left_conn=world_left_conn,
                    world_right_conn=world_right_conn
                )

        return None

    def _draw(self, weights: List[float]) -> int:
        """Index drawn with probabilities proportional to ``weights``."""
        cumulative = np.cumsum(weights)
        u = self.rng.uniform(0, cumulative[-1])
        return min(int(np.searchsorted(cumulative, u, side="right")),
                   len(weights) - 1)

    def _place_subsequent_monomer(
        self,
        template: MonomerTemplate,
        prev_placement: MonomerPlacement,
        monomer_index: int,
        chain_id: int,
        radius: float,
        choices: Optional[Tuple[List[MonomerTemplate], List[float]]] = None,
        ahead: Optional[Tuple[List[MonomerTemplate], List[float]]] = None,
    ) -> Optional[MonomerPlacement]:
        """
        Place a subsequent monomer aligned to the previous one (``choices``:
        conformations drawn per trial; ``ahead``: those of the next
        monomer, which must still fit; junction growth only).
        """
        if junction_ready(prev_placement.template, template):
            return self._place_junction_monomer(
                template, prev_placement, monomer_index, chain_id, radius,
                choices=choices, ahead=ahead,
            )

        if prev_placement.world_right_conn is None:
            raise ValueError("Previous monomer has no right connection point")

        # Target position for this monomer's left connection
        target_pos = prev_placement.world_right_conn

        # Previous bond direction (to apply bend angle to)
        if prev_placement.world_left_conn is not None:
            prev_bond_dir = prev_placement.world_right_conn - prev_placement.world_left_conn
        else:
            prev_bond_dir = prev_placement.world_right_conn - np.mean(prev_placement.world_coords, axis=0)

        prev_bond_dir = prev_bond_dir / np.linalg.norm(prev_bond_dir)

        # Build exclusion set for selective intra-chain collision detection
        # Exclude only nearby neighbors (±intrachain_exclude_neighbors) - this prevents
        # the chain from folding back on itself while allowing realistic bond angles
        exclude_ids = set()
        for offset in range(-self.intrachain_exclude_neighbors,
                           self.intrachain_exclude_neighbors + 1):
            neighbor_idx = monomer_index + offset
            if 0 <= neighbor_idx < monomer_index:  # Only exclude already-placed monomers
                exclude_ids.add(chain_id * 10000 + neighbor_idx)

        # Always exclude current monomer
        exclude_ids.add(chain_id * 10000 + monomer_index)

        for attempt in range(self.max_attempts):
            # 1. Sample bond angle
            bond_angle = self.sample_bond_angle()

            # 2. Sample dihedral angle — uniform sampling for generic SAW.
            # Uniform dihedral + excluded volume naturally produces the correct
            # Flory exponent (ν ≈ 0.588) for self-avoiding walks.
            dihedral = self.rng.uniform(0, 2 * np.pi)

            # 3. Construct incoming direction with bond angle bend
            incoming_dir = self._apply_bond_angle_bend(prev_bond_dir, bond_angle, dihedral)

            # 4. Align monomer (dihedral=0 since already applied in incoming_dir)
            #    The left connection is placed one equilibrium bond length
            #    BEYOND the previous right connection, along the growth
            #    direction — otherwise the junction atoms coincide exactly
            #    and the inter-monomer bond written into the .lt has zero length.
            junction_target = target_pos + self.junction_bond_length * incoming_dir
            R, translation = self.align_monomer_to_connection(
                template, junction_target, incoming_dir, 0.0
            )

            # Transform all coordinates
            coords = template.get_all_coords()
            world_coords = self._transform_coords(coords, R, translation)

            # Calculate world connection points
            world_left_conn = None
            world_right_conn = None
            if template.left_conn_coords is not None:
                world_left_conn = R @ template.left_conn_coords + translation
            if template.right_conn_coords is not None:
                world_right_conn = R @ template.right_conn_coords + translation

            # Check collision
            monomer_center = np.mean(world_coords, axis=0)

            # Check bounds
            if not self.collision_detector.check_bounds(monomer_center, radius):
                continue

            if not self.collision_detector.check_collision(
                monomer_center, radius, exclude_ids=exclude_ids
            ):
                # Add to collision detector
                mon_id = chain_id * 10000 + monomer_index
                self.collision_detector.add_monomer(mon_id, monomer_center, radius)

                axis_angle = rotation_matrix_to_axis_angle(R)

                # Enhanced logging with collision info
                logger.debug(
                    f"Chain {chain_id} monomer {monomer_index}: placed after {attempt + 1} attempts, "
                    f"bond_angle = {np.degrees(bond_angle):.1f}°, dihedral = {np.degrees(dihedral):.1f}°, "
                    f"excluded {len(exclude_ids)} neighbors"
                )

                return MonomerPlacement(
                    template=template,
                    position=translation,
                    rotation_matrix=R,
                    rotation_axis_angle=axis_angle,
                    monomer_index=monomer_index,
                    world_coords=world_coords,
                    world_left_conn=world_left_conn,
                    world_right_conn=world_right_conn
                )

        # Log failure for diagnostic purposes
        logger.debug(
            f"Chain {chain_id} monomer {monomer_index}: FAILED after {self.max_attempts} attempts"
        )
        return None

    def _junction_fit(self, prev: MonomerTemplate, prev_rotation: np.ndarray,
                      prev_translation: np.ndarray, template: MonomerTemplate,
                      coords: np.ndarray, radius: float, torsion: float,
                      junction: Tuple[int, int], frames: Optional[dict] = None):
        """
        (R, t, world coordinates, center) of ``template`` joined to ``prev``
        at ``torsion`` if it passes the bounds and atom-level overlap
        tests, else None.

        The monomer-sphere test of the legacy placement is not applied:
        the atom-level test is exact, and spheres around whole repeat units
        (about 10 A in radius for a polyurethane unit) kept monomers three
        apart from approaching even where no atoms overlap, which made
        chains of long or bulky units too stiff.  ``frames`` caches the
        junction_frame() of each template for one placement of ``prev``.
        """
        frame = None
        if frames is not None:
            frame = frames.get(id(template))
            if frame is None:
                frame = frames[id(template)] = junction_frame(
                    prev, prev_rotation, prev_translation, template)
        R, translation = junction_transform(
            prev, prev_rotation, prev_translation, template, torsion, frame)
        world_coords = self._transform_coords(coords, R, translation)
        monomer_center = np.mean(world_coords, axis=0)
        if not self.collision_detector.check_bounds(monomer_center, radius):
            return None
        if self._chain_atoms.worst_overlap(template, world_coords,
                                           junction) < 1.0:
            return None
        return R, translation, world_coords, monomer_center

    def _sample_torsion(self, junction: int) -> float:
        """Torsion (radians) of junction ``junction`` (uniform if free)."""
        models = self._junction_torsions
        if models is None or junction >= len(models) \
                or models[junction] is None:
            return float(self.rng.uniform(0, 2 * np.pi))
        return models[junction].sample(self.rng)

    def _options(self, choices) -> List[Tuple[MonomerTemplate, np.ndarray, float]]:
        """(template, local coordinates, sphere radius) per alternative."""
        return [(t, t.get_all_coords(), self._estimate_monomer_radius(t))
                for t in choices[0]]

    def _leaves_room(self, template: MonomerTemplate, R: np.ndarray,
                     translation: np.ndarray, monomer_index: int,
                     chain_id: int, ahead) -> bool:
        """
        Whether the next monomer (one of ``ahead``) fits after ``template``
        has been placed at (R, translation) -- the placement must already
        be added to the chain atoms and the collision detector.
        """
        options = self._options(ahead)
        if not junction_ready(template, options[0][0]):
            return True
        junction = (self._chain_atoms.offsets[-1]
                    + template.junction_site("right")[0],
                    options[0][0].junction_site("left")[0])
        frames: dict = {}
        for _ in range(self.lookahead_trials):
            nxt, coords, radius = options[self._draw(ahead[1])]
            torsion = self._sample_torsion(monomer_index)
            if self._junction_fit(template, R, translation, nxt, coords,
                                  radius, torsion, junction,
                                  frames) is not None:
                return True
        return False

    def _place_junction_monomer(
        self,
        template: MonomerTemplate,
        prev_placement: MonomerPlacement,
        monomer_index: int,
        chain_id: int,
        radius: float,
        choices: Optional[Tuple[List[MonomerTemplate], List[float]]] = None,
        ahead: Optional[Tuple[List[MonomerTemplate], List[float]]] = None,
    ) -> Optional[MonomerPlacement]:
        """
        Place a monomer across a chemically oriented junction bond (both
        templates carry junction data): the junction torsion is sampled
        (and, with ``choices``, the conformation of the monomer); the trial
        must pass the bounds and atom-level overlap tests, and with
        ``ahead`` leave room for the next monomer.
        """
        prev = prev_placement.template
        chain = self._chain_atoms
        if chain is None:
            chain = self._chain_atoms = _ChainAtoms(self.contact_scale)
            chain.add(prev, prev_placement.world_coords)
        # the previous monomer is the last one added to the chain atoms
        junction = (chain.offsets[-1] + prev.junction_site("right")[0],
                    template.junction_site("left")[0])
        coords = template.get_all_coords()
        if choices is not None:
            options = self._options(choices)
        trials = min(self.max_attempts, JUNCTION_TRIALS_PER_VISIT)
        mon_id = chain_id * 10000 + monomer_index
        frames: dict = {}

        for attempt in range(trials):
            if choices is not None:
                template, coords, radius = options[self._draw(choices[1])]
            torsion = self._sample_torsion(monomer_index - 1)
            fit = self._junction_fit(
                prev, prev_placement.rotation_matrix, prev_placement.position,
                template, coords, radius, torsion, junction, frames)
            if fit is None:
                continue
            R, translation, world_coords, monomer_center = fit

            self.collision_detector.add_monomer(mon_id, monomer_center, radius)
            chain.add(template, world_coords, junction)
            if ahead is not None and not self._leaves_room(
                    template, R, translation, monomer_index, chain_id, ahead):
                chain.pop()
                self.collision_detector.remove_monomer(mon_id)
                continue
            logger.debug(
                f"Chain {chain_id} monomer {monomer_index}: placed after "
                f"{attempt + 1} attempts, junction torsion = "
                f"{np.degrees(torsion):.1f} deg"
            )
            return MonomerPlacement(
                template=template,
                position=translation,
                rotation_matrix=R,
                rotation_axis_angle=rotation_matrix_to_axis_angle(R),
                monomer_index=monomer_index,
                world_coords=world_coords,
                world_left_conn=(None if template.left_conn_coords is None
                                 else R @ template.left_conn_coords + translation),
                world_right_conn=(None if template.right_conn_coords is None
                                  else R @ template.right_conn_coords + translation),
            )

        logger.debug(
            f"Chain {chain_id} monomer {monomer_index}: FAILED after "
            f"{trials} junction torsion trials"
        )
        return None

    def generate_lt_commands(
        self,
        placements: List[MonomerPlacement],
        use_rotation: bool = True
    ) -> List[str]:
        """
        Generate moltemplate instantiation commands from placements.

        Output format:
        monomer[0] = new MonomerA.rot(angle,ax,ay,az).move(x,y,z)

        Args:
            placements: List of MonomerPlacement from grow_chain()
            use_rotation: Whether to include .rot() commands

        Returns:
            List of moltemplate command strings
        """
        commands = []

        for placement in placements:
            monomer_name = placement.template.monomer_name
            idx = placement.monomer_index
            pos = placement.position

            if use_rotation and not np.allclose(placement.rotation_matrix, np.eye(3)):
                angle, ax, ay, az = placement.rotation_axis_angle
                cmd = (
                    f"    monomer[{idx}] = new {monomer_name}"
                    f".rot({angle:.4f},{ax:.4f},{ay:.4f},{az:.4f})"
                    f".move({pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f})"
                )
            else:
                cmd = (
                    f"    monomer[{idx}] = new {monomer_name}"
                    f".move({pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f})"
                )

            commands.append(cmd)

        return commands
