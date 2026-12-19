#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Find angles and dihedrals that moltemplate silently left out.

moltemplate's "By Type" rules only create an angle or dihedral when some
rule matches its atom types; when the force field has no parameter for a
combination, the term is simply missing from system.data. This module
compares the angles/dihedrals in a LAMMPS data file with those implied by
its bonds and reports the type combinations that were left out.
"""

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional, Set, Tuple

_SECTIONS = ("Masses", "Atoms", "Velocities", "Bonds", "Angles",
             "Dihedrals", "Impropers")

# moltemplate's replace{} names of OPLS-AA/COMPASS-style force fields:
# "55_bCT_aCT_dCT_iCT" is atom type 55 with its bonded classes appended.
_BONDED_SUFFIX = re.compile(r"^(.+?)_b[^_\s]*_a[^_\s]*_d[^_\s]*_i[^_\s]*$")


def _base_name(name: str) -> str:
    match = _BONDED_SUFFIX.match(name)
    return match.group(1) if match else name


def missing_bonded_terms(
    data_path: Path,
    type_names: Optional[Iterable[str]] = None,
) -> Dict[str, Counter]:
    """
    Angles and dihedrals implied by the bonds but absent from a data file.

    Args:
        data_path: LAMMPS data file (atom style full/molecular/angle/bond,
            i.e. atom type in the third column) with type names as comments
            in the Masses section, as moltemplate writes them.
        type_names: Only consider terms whose atoms all have one of these
            type names (e.g. the organic force field's types, to leave out
            an inorganic slab that intentionally has no dihedrals). Names
            are compared without moltemplate's bonded-class suffix
            ("55_bCT_aCT_dCT_iCT" -> "55").

    Returns:
        {"angle": Counter, "dihedral": Counter} of missing terms keyed by
        their atom type names (canonical direction).
    """
    names: Dict[str, str] = {}
    atom_type: Dict[str, str] = {}
    adj: Dict[str, Set[str]] = defaultdict(set)
    present = {"angle": set(), "dihedral": set()}
    section = None
    for raw in Path(data_path).read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        head = line.split()[0]
        if head in _SECTIONS:
            section = head
            continue
        if re.match(r"^[A-Za-z]", line):
            section = None
            continue
        f = line.split()
        if section == "Masses":
            names[f[0]] = raw.split("#", 1)[1].strip() if "#" in raw else f[0]
        elif section == "Atoms":
            atom_type[f[0]] = f[2]
        elif section == "Bonds":
            adj[f[2]].add(f[3])
            adj[f[3]].add(f[2])
        elif section == "Angles":
            a = tuple(f[2:5])
            present["angle"].add(min(a, a[::-1]))
        elif section == "Dihedrals":
            d = tuple(f[2:6])
            present["dihedral"].add(min(d, d[::-1]))

    allowed = None if type_names is None else set(type_names)

    def type_of(atom: str) -> str:
        t = atom_type.get(atom, "?")
        return _base_name(names.get(t, t))

    def considered(atoms: Tuple[str, ...]) -> bool:
        return allowed is None or all(type_of(a) in allowed for a in atoms)

    def key(atoms: Tuple[str, ...]) -> Tuple[str, ...]:
        t = tuple(type_of(a) for a in atoms)
        return min(t, t[::-1])

    missing = {"angle": Counter(), "dihedral": Counter()}
    for j, neighbors in adj.items():
        nb = sorted(neighbors)
        for x in range(len(nb)):
            for y in range(x + 1, len(nb)):
                a = (nb[x], j, nb[y])
                if considered(a) and min(a, a[::-1]) not in present["angle"]:
                    missing["angle"][key(a)] += 1
    for j in adj:
        for k in adj[j]:
            if k < j:
                continue
            for i in adj[j] - {k}:
                for m in adj[k] - {j, i}:
                    d = (i, j, k, m)
                    if considered(d) and min(d, d[::-1]) not in present["dihedral"]:
                        missing["dihedral"][key(d)] += 1
    return missing


def format_missing(missing: Dict[str, Counter], limit: int = 10) -> str:
    """One line per kind: total count and the most common type combos."""
    parts = []
    for kind, counts in missing.items():
        if not counts:
            continue
        top = ", ".join(f"{'-'.join(k)} x{n}" for k, n in counts.most_common(limit))
        more = "" if len(counts) <= limit else f", ... ({len(counts)} combinations)"
        parts.append(f"{sum(counts.values())} {kind}s ({top}{more})")
    return "; ".join(parts)
