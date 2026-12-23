#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GAFF Force Field Analysis Module for AutoPoly Package

This module provides the GAFFAnalyzer class for analyzing and filtering
GAFF (General Amber Force Field) parameters based on molecular topology.
It extracts relevant force field parameters from monomer structures and
creates optimized subsets of the full GAFF parameter set.

The GAFFAnalyzer class handles:
- Extraction of atom types from monomer templates
- Parsing and filtering GAFF force field files
- Creating GAFF parameter subsets: masses and pair coefficients of the
  used atom types, plus every bonded rule whose atom types all occur in
  the system, so the subset yields the same bonded terms as the full file
  (including the terms between monomers)

Dependencies:
- Moltemplate .lt files for monomer definitions
- GAFF/GAFF2 force field parameters (gaff.lt for GAFF, gaff2.lt for GAFF2)
- Standard library modules for file parsing

Created on 2025-01-06
@author: AutoPy Development Team
"""
import itertools
import shutil
from pathlib import Path
from typing import Set, Dict, List, Tuple, Optional
from ..core.system import logger
from ..core.conf import FORCE_FIELD_REGISTRY
from ..core.exceptions import GenerationError
from ..monomers.monomer_processing import (
    collect_monomer_files,
    extract_atom_types_from_lt,
    parse_bond_graph,
)



#: Equivalent atom types of AmberTools parmchk2 (the "EQUA" entries of
#: dat/antechamber/PARMCHK.DAT, AmberTools 26): a type that has no
#: parameter of its own for some bond/angle/dihedral/improper uses the
#: parameter of its equivalent type, in this order of preference. Most of
#: these are the GAFF2 types (c5, c6, ns, nt, n7, n8, ...), whose torsions
#: gaff2.dat mostly leaves to parmchk2.
EQUIVALENT_TYPES: Dict[str, Tuple[str, ...]] = {
    "hw": ("ho",), "c5": ("c3",), "c6": ("c3",), "cs": ("c",),
    "ns": ("n",), "nt": ("n",), "n7": ("n3",), "n8": ("n3",), "n9": ("n3",),
    "nx": ("n4",), "ny": ("n4",), "nz": ("n4",), "n+": ("n4",),
    "nu": ("nh",), "nv": ("nh",), "ni": ("n",), "nj": ("n",),
    "nk": ("nx", "n4", "ny"), "nl": ("nx", "n4", "ny"),
    "nm": ("nh",), "nn": ("nh",), "n5": ("n7", "n3"), "n6": ("n7", "n3"),
    "np": ("n3",), "nq": ("n3",), "o2": ("o",), "op": ("os",), "oq": ("os",),
    "sp": ("ss",), "sq": ("ss",),
}

#: Corresponding atom types of parmchk2 (the "CORR" entries of
#: PARMCHK.DAT, AmberTools 26) for the GAFF/GAFF2 types whose angles and
#: torsions gaff.dat/gaff2.dat often lack: small-ring sp3 carbons (cx, cy),
#: the conjugated pairs (cc/cd, ce/cf, cg/ch, cp/cq, nc/nd, ne/nf, pc/pd,
#: pe/pf), small-ring sp2 carbons (cu, cv) and conjugated S (sx, sy).
#: Unlike an equivalent type, a corresponding type is only similar, so it
#: is used just for terms the file has no rule for (see
#: GAFFAnalyzer.corresponding_type_rules). Each list is ordered by
#: parmchk2's torsion penalty, lowest first.
CORRESPONDING_TYPES: Dict[str, Tuple[str, ...]] = {
    "cx": ("c3", "cy"), "cy": ("c3", "cx"),
    "cc": ("cd", "ce", "cf", "c2", "ca", "cp", "cq"),
    "cd": ("cc", "cf", "ce", "c2", "ca", "cp", "cq"),
    "ce": ("cc", "cd", "c2", "cf", "ca", "cp", "cq"),
    "cf": ("cd", "cc", "c2", "ce", "ca", "cp", "cq"),
    "cp": ("cq", "ca", "c2"), "cq": ("cp", "ca", "c2"),
    "cg": ("ch", "c1"), "ch": ("cg", "c1"),
    "cu": ("c2", "ce", "cf", "cc", "cd", "ca"),
    "cv": ("c2", "ce", "cf", "cc", "cd", "ca"),
    "nc": ("nd", "nb", "n2", "ne", "nf"), "nd": ("nc", "nb", "n2", "nf", "ne"),
    "ne": ("nb", "nf", "n2", "nc", "nd"), "nf": ("nb", "ne", "n2", "nd", "nc"),
    "pc": ("pd", "pb", "p2", "pe", "pf"), "pd": ("pc", "pb", "p2", "pf", "pe"),
    "pe": ("pb", "pf", "p2", "pc", "pd"), "pf": ("pb", "pe", "p2", "pd", "pc"),
    "sx": ("s4", "s2", "s6", "sy"), "sy": ("s2", "s6", "sx", "s4"),
}


class GAFFAnalyzer:
    """
    Analyzer for GAFF force field parameters and molecular topology.

    This class provides methods to analyze molecular structures from
    monomer .lt files, extract relevant force field parameters, and
    create optimized subsets of the full GAFF parameter set.

    Attributes:
        path_cwd (str): Current working directory for the project
        path_master (str): Path to external dependencies
    """

    def __init__(self, path_cwd: str, path_master: str, force_field: str = "gaff"):
        """
        Initialize the GAFFAnalyzer class.

        Args:
            path_cwd (str): Current working directory for the project
            path_master (str): Path to external dependencies directory
            force_field (str): Force field type ("gaff" or "gaff2")
        """
        self.path_cwd = path_cwd
        self.path_master = path_master
        self.force_field = force_field

    def extract_atom_types(self, model=None, monomer_files: Optional[List[str]] = None) -> Set[str]:
        """Extract unique GAFF atom types used in monomer files.

        Parses monomer .lt files to find atom type references (e.g., @atom:c3, @atom:ce)
        and returns the set of unique type names.

        Args:
            model: Model object containing sequence information with monomer file names
            monomer_files: Explicit list of monomer .lt file paths (takes
                precedence over model-derived paths)

        Returns:
            Set[str]: Set of atom type names (e.g., {'c3', 'ce', 'hc', 'o'})
        """
        atom_types = set()

        if monomer_files is None:
            monomer_files = collect_monomer_files(model, self.path_cwd, on_missing='error')
        for filepath in monomer_files:
            try:
                atom_types.update(extract_atom_types_from_lt(filepath))
            except GenerationError:
                raise
            except Exception as e:
                logger.warning(f"Error reading monomer file {filepath}: {str(e)}")
                continue

        return atom_types

    def parse_gaff_lt_sections(self, gaff_file: str) -> Dict[str, List[str]]:
        """Parse a GAFF/GAFF2 parameter file (gaff.lt or gaff2.lt) into sections.

        Args:
            gaff_file: Path to the parameter file

        Returns:
            Dict with section names as keys and list of lines as values:
            {
                'header': [...],
                'masses': [],      # write_once("Data Masses")
                'pair_coeffs': [], # First write_once("In Settings")
                'bond_coeffs': [], # Second write_once("In Settings")
                'bond_definitions': [], # write_once("Data Bonds By Type")
                'angle_definitions': [], # write_once("Data Angles By Type")
                'angle_coeffs': [], # Third write_once("In Settings")
                'dihedral_definitions': [],
                'dihedral_coeffs': [],
                'improper_definitions': [],
                'improper_coeffs': [],
                'init': [],        # write_once("In Init")
            }
        """
        sections = {
            'header': [],
            'masses': [],
            'pair_coeffs': [],
            'bond_coeffs': [],
            'bond_definitions': [],
            'angle_definitions': [],
            'angle_coeffs': [],
            'dihedral_definitions': [],
            'dihedral_coeffs': [],
            'improper_definitions': [],
            'improper_coeffs': [],
            'init': []
        }

        current_section = 'header'
        in_settings_count = 0
        braces_depth = 0

        with open(gaff_file, 'r') as f:
            for line in f:
                stripped = line.strip()

                # Track braces to determine section boundaries
                if '{' in stripped:
                    braces_depth += 1
                if '}' in stripped:
                    braces_depth -= 1
                    if braces_depth == 0:
                        # End of force field namespace, don't include this brace in section
                        current_section = 'header'
                        continue
                    # Include the closing brace in the current section
                    # (This closes write_once sections like "In Init")
                    if current_section in sections and current_section != 'header':
                        sections[current_section].append(line)

                # Section detection
                if 'write_once("Data Masses")' in stripped:
                    current_section = 'masses'
                elif 'write_once("In Settings")' in stripped:
                    in_settings_count += 1
                    if in_settings_count == 1:
                        current_section = 'pair_coeffs'
                    elif in_settings_count == 2:
                        current_section = 'bond_coeffs'
                    elif in_settings_count == 3:
                        current_section = 'angle_coeffs'
                    elif in_settings_count == 4:
                        current_section = 'dihedral_coeffs'
                    elif in_settings_count == 5:
                        current_section = 'improper_coeffs'
                elif 'write_once("Data Bonds By Type")' in stripped:
                    current_section = 'bond_definitions'
                elif 'write_once("Data Angles By Type")' in stripped:
                    current_section = 'angle_definitions'
                elif 'write_once("Data Dihedrals By Type")' in stripped:
                    current_section = 'dihedral_definitions'
                elif 'write_once("Data Impropers By Type' in stripped:
                    current_section = 'improper_definitions'
                elif 'write_once("In Init")' in stripped:
                    current_section = 'init'

                # Add line to current section
                if current_section in sections:
                    sections[current_section].append(line)

        return sections

    # Helper methods for extracting names and filtering sections
    @staticmethod
    def _extract_reference_name(line: str, prefix: str) -> Optional[str]:
        """
        Extract a reference name from a line (e.g., @bond:c3-ce -> c3-ce).

        Args:
            line: The line to extract from
            prefix: The prefix to look for (e.g., '@bond:', '@angle:')

        Returns:
            The extracted name or None
        """
        for part in line.split():
            if part.startswith(prefix):
                return part.split(':')[1]
        return None

    @staticmethod
    def _extract_atom_types(line: str) -> List[str]:
        """
        Extract atom types from a line.

        Args:
            line: The line to parse

        Returns:
            List of atom type strings
        """
        atom_types = []
        for part in line.split():
            if part.startswith('@atom:'):
                atom_types.append(part.split(':')[1])
        return atom_types

    @staticmethod
    def _should_keep_header_line(line: str) -> bool:
        """
        Determine if a header/footer line should be kept.

        Args:
            line: The line to check

        Returns:
            True if the line should be kept
        """
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.startswith('}'):
            return False
        if stripped.startswith('#') and 'end of' in stripped.lower():
            return False
        return True

    def _filter_section_by_atom_types(
        self,
        lines: List[str],
        atom_types: Set[str],
        keyword: str
    ) -> List[str]:
        """
        Filter a section keeping only lines with specified atom types.

        Args:
            lines: Lines to filter
            atom_types: Set of atom type names to keep
            keyword: Keyword that must be present (e.g., 'pair_coeff')

        Returns:
            Filtered lines
        """
        filtered = []
        for line in lines:
            if keyword in line and '@atom:' in line:
                atom_type = self._extract_reference_name(line, '@atom:')
                if atom_type in atom_types:
                    filtered.append(line)
            elif self._should_keep_header_line(line):
                filtered.append(line)
        return filtered

    def _filter_masses_section(self, masses_lines: List[str], atom_types: Set[str]) -> List[str]:
        """Filter Data Masses section to keep only used atom types.

        Args:
            masses_lines: Lines from Data Masses section
            atom_types: Set of atom type names (e.g., {'c3', 'ce'})

        Returns:
            Filtered lines
        """
        filtered = []
        for line in masses_lines:
            if '@atom:' in line:
                atom_type = self._extract_reference_name(line, '@atom:')
                if atom_type in atom_types:
                    filtered.append(line)
            elif self._should_keep_header_line(line):
                filtered.append(line)
        return filtered

    def _filter_pair_coeffs_section(self, pair_lines: List[str], atom_types: Set[str]) -> List[str]:
        """Filter In Settings (pair_coeff) section.

        Keeps pair_coeff for atom types in atom_types set.

        Args:
            pair_lines: Lines from pair_coeff In Settings section
            atom_types: Set of used atom types

        Returns:
            Filtered lines
        """
        return self._filter_section_by_atom_types(pair_lines, atom_types, 'pair_coeff')

    def _filter_bonded_section(
        self,
        coeff_lines: List[str],
        def_lines: List[str],
        atom_types: Set[str],
        reference_prefix: str,
    ) -> Tuple[List[str], List[str]]:
        """
        Keep the bonded rules that can match the system's atom types.

        A "By Type" rule is kept when each of its atom types is either the
        wildcard '*' or one of ``atom_types``; a rule naming any other type
        can never match. The subset therefore generates exactly the same
        bonds, angles, dihedrals and impropers as the full parameter file,
        including those that span two monomers (source line order, which
        decides which rule wins in moltemplate, is preserved).

        Args:
            coeff_lines: Lines from the coefficient (In Settings) section
            def_lines: Lines from the "Data ... By Type" section
            atom_types: Atom types used in the system
            reference_prefix: '@bond:', '@angle:', '@dihedral:' or '@improper:'

        Returns:
            Tuple of (filtered_coeff_lines, filtered_def_lines)
        """
        keep_refs = set()
        for line in def_lines:
            if reference_prefix in line and '@atom:' in line:
                types = self._extract_atom_types(line)
                if all(t == '*' or t in atom_types for t in types):
                    ref_name = self._extract_reference_name(line, reference_prefix)
                    if ref_name:
                        keep_refs.add(ref_name)
        return (
            self._filter_lines_by_reference(coeff_lines, keep_refs, reference_prefix),
            self._filter_lines_by_reference(def_lines, keep_refs, reference_prefix),
        )

    def _equivalent_type_rules(
        self,
        coeff_lines: List[str],
        def_lines: List[str],
        atom_types: Set[str],
        reference_prefix: str,
    ) -> Tuple[List[str], List[str]]:
        """
        parmchk2-style rules for the used types that have equivalents.

        For each "By Type" rule naming an equivalent type (e.g. X-c-n-X for
        ns -> n), a copy with that type replaced by the used type
        (X-c-ns-X) is made, carrying the same coefficients. The caller
        puts these copies before the original rules: moltemplate lets later
        rules override earlier ones, so a parameter the file defines for
        the type itself always wins, and the copies only fill the gaps, as
        parmchk2 does. Copies that would only use less preferred
        equivalents come first.

        Returns:
            Tuple of (coefficient lines, definition lines) for the copies.
        """
        # base type -> [(preference rank, used type)]
        base_to_used: Dict[str, List[Tuple[int, str]]] = {}
        for used in sorted(atom_types):
            for rank, base in enumerate(EQUIVALENT_TYPES.get(used, ())):
                base_to_used.setdefault(base, []).append((rank, used))
        if not base_to_used:
            return [], []

        coeff_by_ref: Dict[str, List[str]] = {}
        for line in coeff_lines:
            ref = self._extract_reference_name(line, reference_prefix)
            if ref:
                coeff_by_ref.setdefault(ref, []).append(line)

        rules = []
        for line in def_lines:
            if reference_prefix in line and '@atom:' in line:
                rules.append((line, self._extract_reference_name(line, reference_prefix),
                              tuple(self._extract_atom_types(line))))
        existing = {types for _, _, types in rules}

        derived = []  # (worst rank, source position, coeff lines, def line)
        names = set()
        for pos, (line, ref, types) in enumerate(rules):
            if ref not in coeff_by_ref:
                continue
            options = [[(0, t)] + base_to_used.get(t, []) for t in types]
            for combo in itertools.product(*options):
                new_types = tuple(t for _, t in combo)
                if new_types == types or new_types in existing:
                    continue
                if not all(t == '*' or t in atom_types for t in new_types):
                    continue
                label = '-'.join('X' if t == '*' else t for t in new_types)
                name = f"{label}_eq_{ref}"
                if name in names:
                    continue
                names.add(name)
                new_atoms = iter(new_types)
                tokens = []
                for tok in line.split():
                    if tok == f'{reference_prefix}{ref}':
                        tokens.append(f'{reference_prefix}{name}')
                    elif tok.startswith('@atom:'):
                        tokens.append(f'@atom:{next(new_atoms)}')
                    else:
                        tokens.append(tok)
                new_def = line[:len(line) - len(line.lstrip())] + ' '.join(tokens) + '\n'
                coeffs = [' '.join(f'{reference_prefix}{name}'
                                   if tok == f'{reference_prefix}{ref}' else tok
                                   for tok in c.split())
                          for c in coeff_by_ref[ref]]
                coeffs = [c_old[:len(c_old) - len(c_old.lstrip())] + c_new + '\n'
                          for c_old, c_new in zip(coeff_by_ref[ref], coeffs)]
                derived.append((max(r for r, _ in combo), pos, coeffs, new_def))

        derived.sort(key=lambda d: (-d[0], d[1]))
        return ([c for d in derived for c in d[2]], [d[3] for d in derived])

    def corresponding_type_rules(
        self, missing: Dict[str, Dict[Tuple[str, ...], int]]
    ) -> Tuple[str, List[Tuple[str, Tuple[str, ...], str]]]:
        """
        parmchk2-style parameters for angles and dihedrals with no rule.

        For each missing term (e.g. the dihedral cc-cd-os-cd of furan, for
        which gaff.dat has no X-cd-os-X), the rule of the full parameter
        file that matches it best is chosen, where each position matches
        exactly, through an equivalent type, through a corresponding type
        (CORRESPONDING_TYPES) or through a wildcard.  Candidates are
        ranked by
        1. the number of corresponding types at the central position(s)
           (the atoms that define the term most);
        2. the number of corresponding types and wildcards at the outer
           positions (a specific rule beats a generic one);
        3. how far down the correspondence lists the types are;
        4. the position in the file (later rules are the more specific).
        For example cx-cx-c3-hc takes hc-c3-c3-c3, and cc-cd-os-cd takes
        X-c2-os-X, as parmchk2 does.  parmchk2 weighs further penalties
        (and its choice can depend on the order it meets the terms), so a
        few choices can differ from its frcmod.

        Args:
            missing: {"angle"/"dihedral": {atom types: count}} as returned
                by pipeline.topology_check.missing_bonded_terms.

        Returns:
            (moltemplate text that adds one rule per filled term to the
            force-field object, [(kind, atom types, source rule name)]).
        """
        entry = FORCE_FIELD_REGISTRY[self.force_field]
        src = Path(self.path_master) / "moltemplate" / "force_fields" / entry["lt_file"]
        sections = self.parse_gaff_lt_sections(str(src))
        settings, by_type, filled = [], {}, []
        for kind, n_atoms in (("angle", 3), ("dihedral", 4)):
            targets = sorted(missing.get(kind) or ())
            if not targets:
                continue
            prefix = f"@{kind}:"
            coeffs: Dict[str, List[str]] = {}
            for line in sections[f"{kind}_coeffs"]:
                ref = self._extract_reference_name(line, prefix)
                if ref and f"{kind}_coeff" in line:
                    coeffs.setdefault(ref, []).append(line.strip())
            rules = []
            for line in sections[f"{kind}_definitions"]:
                ref = self._extract_reference_name(line, prefix)
                types = tuple(self._extract_atom_types(line))
                if ref in coeffs and len(types) == n_atoms:
                    rules.append((ref, types))
            for target in targets:
                best = None
                for index, (ref, types) in enumerate(rules):
                    for oriented in (types, types[::-1]):
                        score = self._correspondence_score(target, oriented)
                        if score is not None:
                            key = score + (-index,)
                            if best is None or key < best[0]:
                                best = (key, ref)
                if best is None:
                    continue
                ref = best[1]
                name = f"{'-'.join(target)}_corr_{ref}"
                settings += [line.replace(f"{prefix}{ref}", f"{prefix}{name}", 1)
                             for line in coeffs[ref]]
                atoms = " ".join(f"@atom:{t}" for t in target)
                by_type.setdefault(kind, []).append(f"{prefix}{name} {atoms}")
                filled.append((kind, tuple(target), ref))
        if not filled:
            return "", []
        out = [f"# parmchk2-style parameters from corresponding atom types "
               f"(written by AutoPoly; see GAFFAnalyzer.corresponding_type_rules)",
               f"{entry['inherits']} {{", '  write_once("In Settings") {']
        out += [f"    {line}" for line in settings]
        out.append("  }")
        for kind, lines in by_type.items():
            out.append(f'  write_once("Data {kind.capitalize()}s By Type") {{')
            out += [f"    {line}" for line in lines]
            out.append("  }")
        out.append("}")
        return "\n".join(out) + "\n", filled

    @staticmethod
    def _correspondence_score(
        target: Tuple[str, ...], rule: Tuple[str, ...]
    ) -> Optional[Tuple[int, int, int]]:
        """
        (central corresponding types, outer corresponding types plus
        wildcards, summed correspondence ranks) of matching ``rule`` to
        ``target`` position by position, or None if it does not match.
        """
        central = {1} if len(target) == 3 else {1, 2}
        n_central = n_outer = rank = 0
        for pos, (t, r) in enumerate(zip(target, rule)):
            if r == t or r in EQUIVALENT_TYPES.get(t, ()):
                continue
            if r == "*":
                if pos in central:
                    return None
                n_outer += 1
                continue
            corr = CORRESPONDING_TYPES.get(t, ())
            if r not in corr:
                return None
            rank += corr.index(r) + 1
            if pos in central:
                n_central += 1
            else:
                n_outer += 1
        return (n_central, n_outer, rank)

    def _filter_lines_by_reference(
        self,
        lines: List[str],
        keep_refs: Set[str],
        reference_prefix: str
    ) -> List[str]:
        """
        Filter lines keeping only those with references in keep_refs.

        Args:
            lines: Lines to filter
            keep_refs: Set of reference names to keep
            reference_prefix: Reference prefix to check (e.g., '@bond:')

        Returns:
            Filtered lines
        """
        filtered = []
        for line in lines:
            if reference_prefix in line:
                ref_name = self._extract_reference_name(line, reference_prefix)
                if ref_name and ref_name in keep_refs:
                    filtered.append(line)
            elif self._should_keep_header_line(line):
                filtered.append(line)
        return filtered

    def _extract_bonds_from_monomers(self, monomer_files: List[str]) -> Set[str]:
        """Extract bond type pairs from monomer .lt files.

        Parses the 'Data Bond List' sections to find which atom type pairs
        are actually bonded in the monomers.

        Args:
            monomer_files: List of paths to monomer .lt files

        Returns:
            Set of bond type strings like "c2-c3", "ce-c2", etc.
            Normalized alphabetically for consistency.
        """
        used_bonds = set()

        for filepath in monomer_files:
            try:
                graph = parse_bond_graph(filepath)
                for atom_id, (atom_type, neighbors) in graph.items():
                    for neighbor_id in neighbors:
                        neighbor_type = graph[neighbor_id][0]
                        # Normalize alphabetically for consistency
                        bond_type = '-'.join(sorted([atom_type, neighbor_type]))
                        used_bonds.add(bond_type)
            except Exception as e:
                logger.warning(f"  Warning: Could not parse bonds from {filepath}: {e}")
                continue

        return used_bonds

    def _get_available_bond_types(self, gaff_file: str) -> Set[str]:
        """
        Parse the parameter file to get all available bond types.

        Args:
            gaff_file: Path to gaff.lt or gaff2.lt

        Returns:
            Set of available bond type strings (normalized alphabetically)
        """
        available = set()
        in_bond_section = False

        with open(gaff_file, 'r') as f:
            for line in f:
                if 'write_once("Data Bonds By Type")' in line:
                    in_bond_section = True
                    continue
                if in_bond_section and '}' in line and not line.strip().startswith('#'):
                    break

                if in_bond_section and '@bond:' in line and '@atom:' in line:
                    atom_types = self._extract_atom_types(line)
                    if len(atom_types) == 2:
                        # Normalize alphabetically
                        bond_type = '-'.join(sorted(atom_types))
                        available.add(bond_type)

        return available

    def _suggest_similar_types(self, missing_type: str, available_types: Set[str]) -> List[str]:
        """
        Suggest similar parameter types that might be alternatives.

        Args:
            missing_type: The missing bond/angle/etc type string
            available_types: Set of available types

        Returns:
            List of up to 3 suggested alternatives
        """
        suggestions = []
        parts = missing_type.split('-')

        for avail in available_types:
            avail_parts = avail.split('-')
            if len(avail_parts) != len(parts):
                continue

            # Count matching positions
            matches = sum(1 for a, b in zip(parts, avail_parts) if a == b)

            # If only one atom type differs, it might be a related type
            if matches == len(parts) - 1:
                suggestions.append(avail)

        return sorted(suggestions)[:3]

    def validate_parameter_coverage(
        self,
        used_bond_types: Set[str],
        gaff_file: str
    ) -> Tuple[bool, List[str]]:
        """
        Validate that all required bond types exist in the GAFF parameter file.

        This method checks if the force field has parameters for all bonds
        that will be created during polymerization. Missing parameters will
        cause moltemplate to fail with cryptic errors.

        Args:
            used_bond_types: Set of bond type strings needed (e.g., "c3-nh")
            gaff_file: Path to gaff.lt file

        Returns:
            Tuple of (is_valid, error_messages)
            - is_valid: True if all parameters are present
            - error_messages: List of error/warning messages if any missing
        """
        available_bonds = self._get_available_bond_types(gaff_file)
        errors = []

        # Check bond types
        missing_bonds = used_bond_types - available_bonds
        if missing_bonds:
            for bond in sorted(missing_bonds):
                suggestions = self._suggest_similar_types(bond, available_bonds)
                msg = f"Missing bond parameters for: {bond}"
                if suggestions:
                    msg += f" (similar available: {', '.join(suggestions)})"
                errors.append(msg)

        is_valid = len(errors) == 0
        return is_valid, errors

    @staticmethod
    def _write_section_lines(f, lines: List[str]) -> None:
        """Write filtered section lines, skipping embedded headers/closing
        braces/section-marker comments from the parsed source file."""
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('}'):
                continue
            if stripped.startswith('write_once('):
                continue
            if stripped.startswith('#') and ('once' in stripped or 'end of' in stripped.lower()):
                continue
            f.write(f"{line}")

    @staticmethod
    def _read_declared_class(gaff_src: str) -> Optional[str]:
        """Return the moltemplate class name declared by a parameter file.

        The declaration is the first non-comment line of the form "CLASS {"
        (e.g. "GAFF {" in gaff.lt or "GAFF2 {" in gaff2.lt).
        """
        with open(gaff_src, 'r') as f:
            for line in f:
                stripped = line.strip()
                if not stripped or stripped.startswith('#'):
                    continue
                if stripped.endswith('{') and ' ' not in stripped[:-1].strip():
                    return stripped[:-1].strip()
        return None

    def _install_full_fallback(self, gaff_src: str) -> None:
        """Install the unfiltered parameter file when subsetting is not possible.

        The fallback has to satisfy the same contract the monomer .lt files were
        written against (see write_lt_header / FORCE_FIELD_REGISTRY): a
        force_field="gaff" monomer says 'import "gaff.lt"' and 'inherits GAFF',
        while a force_field="gaff2" monomer says 'import "gaff2.lt"' and
        'inherits GAFF2'. The file is therefore written under the name the
        monomers import. If the source file declares a different class name
        than the registry's "inherits" entry, the class declaration is renamed
        so the build can resolve both the import and the inheritance.

        Args:
            gaff_src: Path to the registry-selected full parameter file.

        Raises:
            GenerationError: If the source file is missing.
        """
        if not Path(gaff_src).exists():
            raise GenerationError(
                f"GAFF/GAFF2 force field file not found: {gaff_src}. "
                f"Please ensure {Path(gaff_src).name} is installed in moltemplate/"
            )

        entry = FORCE_FIELD_REGISTRY[self.force_field]
        dst = Path(self.path_cwd) / entry["lt_file"]
        dst_class = entry["inherits"]
        source_class = self._read_declared_class(gaff_src) or dst_class

        # A previous run can leave this name as a symlink to gaff_subset.lt;
        # copying onto it would write through the link instead of replacing it.
        if dst.is_symlink() or dst.exists():
            dst.unlink()

        if dst_class == source_class:
            shutil.copy(gaff_src, str(dst))
        else:
            open_brace = f"{source_class} {{"
            close_comment = f"}} # {source_class}"
            with open(gaff_src, 'r') as fin, open(dst, 'w') as fout:
                for line in fin:
                    if line.startswith(open_brace):
                        line = line.replace(
                            open_brace, f"{dst_class} {{", 1)
                    elif line.startswith(close_comment):
                        line = f"}} # {dst_class}\n"
                    fout.write(line)

        logger.info(f"  Installed full parameter set as {dst.name} "
                    f"(class {dst_class})")

    def create_gaff_subset(self, model=None, monomer_files: Optional[List[str]] = None) -> None:
        """Create a subset of GAFF/GAFF2 parameters based on the models.

        This method collects the atom types used in the monomer files and
        creates a filtered version of the force field's parameter file
        (gaff.lt for GAFF, gaff2.lt for GAFF2) containing only the parameters
        that can apply to those atom types.

        Process:
            1. Extract monomer file paths from model
            2. Extract the atom types used in the monomer files
            3. Warn about intra-monomer bonds without parameters
            4. Parse the full parameter file into sections
            5. Keep the masses/pair coefficients of the used atom types and
               every bonded rule whose atom types all occur in the system
               (wildcards allowed), so the subset gives the same bonded
               terms as the full file, including those between monomers
            6. Write gaff_subset.lt to working directory and symlink to the
               registered lt_file (gaff.lt or gaff2.lt)

        Falls back to the full parameter file if no parameters found or
        errors occur.

        Args:
            model: Model object containing sequence information with monomer file names
            monomer_files: Explicit list of monomer .lt file paths (takes
                precedence over model-derived paths)
        """
        # Use this force field's own parameter file, as recorded in the
        # registry: gaff.lt for GAFF and gaff2.lt for GAFF2. (assigned outside
        # the try so the fallback handler can always read it)
        entry = FORCE_FIELD_REGISTRY[self.force_field]
        gaff_src = str(Path(self.path_master) / "moltemplate" / "force_fields"
                       / entry["lt_file"])

        try:
            # Use gaff_subset.lt as output for both (symlink will handle naming)
            gaff_dst = str(Path(self.path_cwd) / "gaff_subset.lt")

            # Check if source file exists
            if not Path(gaff_src).exists():
                raise GenerationError(
                    f"GAFF/GAFF2 force field file not found: {gaff_src}. "
                    f"Please ensure {Path(gaff_src).name} is installed in moltemplate/"
                )

            logger.info("Creating GAFF parameter subset...")

            # Step 1: Collect monomer file paths
            logger.info("  Collecting monomer files...")
            if monomer_files is None:
                monomer_files = collect_monomer_files(model, self.path_cwd)

            if not monomer_files:
                logger.warning("  No monomer files found!")
                logger.warning(f"  Falling back to full {Path(gaff_src).name}")
                self._install_full_fallback(gaff_src)
                return

            logger.info(f"  Found {len(monomer_files)} monomer files")

            # Step 2: Extract atom types (still needed for masses and pair coeffs)
            logger.info("  Extracting atom types from monomers...")
            atom_types = self.extract_atom_types(model, monomer_files=monomer_files)
            logger.info(f"  Found {len(atom_types)} unique atom types: {sorted(atom_types)}")

            if not atom_types:
                logger.warning("  No atom types found in monomers!")
                logger.warning(f"  Falling back to full {Path(gaff_src).name}")
                self._install_full_fallback(gaff_src)
                return

            # Step 3: Check that the bonds inside the monomers have parameters
            explicit_bonds = self._extract_bonds_from_monomers(monomer_files)
            logger.info(f"  Found {len(explicit_bonds)} unique intra-monomer bond types: {sorted(explicit_bonds)}")
            is_valid, errors = self.validate_parameter_coverage(explicit_bonds, gaff_src)
            if not is_valid:
                logger.warning("  Parameter validation warnings:")
                for err in errors:
                    logger.warning(f"    {err}")
                logger.warning("  Some bond types may cause moltemplate errors.")

            # Step 4: Parse the parameter file
            logger.info("  Parsing the parameter file structure...")
            sections = self.parse_gaff_lt_sections(gaff_src)

            # Step 5: Filter each section
            logger.info("  Filtering parameter sections...")

            # Filter masses (still needs atom_types)
            filtered_masses = self._filter_masses_section(sections['masses'], atom_types)
            logger.info(f"    Masses: {len([l for l in filtered_masses if '@atom:' in l])} entries "
                       f"(from {len([l for l in sections['masses'] if '@atom:' in l])})")

            # Filter pair coefficients (still needs atom_types)
            filtered_pairs = self._filter_pair_coeffs_section(sections['pair_coeffs'], atom_types)
            logger.info(f"    Pair coeffs: {len([l for l in filtered_pairs if 'pair_coeff' in l])} entries")

            # Filter bonded terms: keep every rule whose atom types all occur
            # in the system (terms spanning two monomers included)
            filtered = {}
            for kind in ("bond", "angle", "dihedral", "improper"):
                coeffs, defs = self._filter_bonded_section(
                    sections[f'{kind}_coeffs'], sections[f'{kind}_definitions'],
                    atom_types, f'@{kind}:'
                )
                # parmchk2-style copies for equivalent types (before the
                # original rules, so the file's own parameters win)
                eq_coeffs, eq_defs = self._equivalent_type_rules(
                    sections[f'{kind}_coeffs'], sections[f'{kind}_definitions'],
                    atom_types, f'@{kind}:'
                )
                filtered[kind] = (coeffs + eq_coeffs, eq_defs + defs)
                logger.info(
                    f"    {kind.capitalize()}s: "
                    f"{len([l for l in coeffs if f'{kind}_coeff' in l])} coeffs, "
                    f"{len([l for l in defs if f'@{kind}:' in l])} defs, "
                    f"{len(eq_defs)} from equivalent types"
                )
            filtered_bond_coeffs, filtered_bond_defs = filtered["bond"]
            filtered_angle_coeffs, filtered_angle_defs = filtered["angle"]
            filtered_dihedral_coeffs, filtered_dihedral_defs = filtered["dihedral"]
            filtered_improper_coeffs, filtered_improper_defs = filtered["improper"]

            # Step 6: Write gaff_subset.lt
            logger.info(f"  Writing {gaff_dst}...")

            with open(gaff_dst, 'w') as f:
                # Header
                ff_name = entry["inherits"]
                f.write(f"# {ff_name} Force Field Subset\n")
                f.write(f"# Generated by AutoPoly from {gaff_src}\n")
                f.write(f"# Atom types used: {', '.join(sorted(atom_types))}\n")
                f.write(f"# Total atom types: {len(atom_types)}\n")
                f.write("\n")
                f.write(f"{ff_name} {{\n\n")

                # Masses
                f.write("  write_once(\"Data Masses\") {\n")
                self._write_section_lines(f, filtered_masses)
                f.write("  } # (end of masses)\n\n")

                # Pair coeffs
                f.write("  write_once(\"In Settings\") {\n")
                self._write_section_lines(f, filtered_pairs)
                f.write("  } # (end of pair_coeffs)\n\n")

                # Bond definitions and coeffs
                if filtered_bond_defs:
                    f.write("  write_once(\"Data Bonds By Type\") {\n")
                    self._write_section_lines(f, filtered_bond_defs)
                    f.write("  } # (end of bonds by type)\n\n")

                if filtered_bond_coeffs:
                    f.write("  write_once(\"In Settings\") {\n")
                    self._write_section_lines(f, filtered_bond_coeffs)
                    f.write("  } # (end of bond_coeffs)\n\n")

                # Angle definitions and coeffs
                if filtered_angle_defs:
                    f.write("  write_once(\"Data Angles By Type\") {\n")
                    self._write_section_lines(f, filtered_angle_defs)
                    f.write("  } # (end of angles by type)\n\n")

                if filtered_angle_coeffs:
                    f.write("  write_once(\"In Settings\") {\n")
                    self._write_section_lines(f, filtered_angle_coeffs)
                    f.write("  } # (end of angle_coeffs)\n\n")

                # Dihedral definitions and coeffs
                if filtered_dihedral_defs:
                    f.write("  write_once(\"Data Dihedrals By Type\") {\n")
                    self._write_section_lines(f, filtered_dihedral_defs)
                    f.write("  } # (end of Dihedrals by type)\n\n")

                if filtered_dihedral_coeffs:
                    f.write("  write_once(\"In Settings\") {\n")
                    self._write_section_lines(f, filtered_dihedral_coeffs)
                    f.write("  } # (end of dihedral_coeffs)\n\n")

                # Improper definitions and coeffs
                if filtered_improper_defs:
                    f.write("  write_once(\"Data Impropers By Type (gaff_imp.py)\") {\n")
                    self._write_section_lines(f, filtered_improper_defs)
                    f.write("  } # (end of impropers by type)\n\n")

                if filtered_improper_coeffs:
                    f.write("  write_once(\"In Settings\") {\n")
                    self._write_section_lines(f, filtered_improper_coeffs)
                    f.write("  } # (end of improp_coeffs)\n\n")

                # Init section (unchanged)
                if sections['init']:
                    f.write("  write_once(\"In Init\") {\n")
                    self._write_section_lines(f, sections['init'])
                    f.write("  } #end of init parameters\n\n")

                ff_name = entry["inherits"]
                f.write(f"}} # {ff_name}\n")

            # Calculate file size reduction
            original_size = Path(gaff_src).stat().st_size
            subset_size = Path(gaff_dst).stat().st_size
            reduction = (1 - subset_size / original_size) * 100

            logger.info(f"  Successfully created gaff_subset.lt")
            logger.info(f"  File size: {original_size} -> {subset_size} bytes ({reduction:.1f}% reduction)")

            # Create symlink from the registered lt_file (gaff.lt or gaff2.lt)
            # to gaff_subset.lt for monomer compatibility
            gaff_link_name = entry["lt_file"]
            gaff_link = str(Path(self.path_cwd) / gaff_link_name)
            if Path(gaff_link).exists():
                Path(gaff_link).unlink()
            Path(gaff_link).symlink_to("gaff_subset.lt")
            logger.info(f"  Created symlink: {gaff_link_name} -> gaff_subset.lt")

        except Exception as e:
            logger.error(f"Error in create_gaff_subset: {str(e)}")
            import traceback
            traceback.print_exc()
            if not Path(gaff_src).exists():
                # Nothing to fall back to; let the real error surface instead of
                # masking it with a copy failure.
                raise
            logger.warning(f"Falling back to full {Path(gaff_src).name}")
            self._install_full_fallback(gaff_src)
