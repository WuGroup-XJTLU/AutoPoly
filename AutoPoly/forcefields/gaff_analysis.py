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
- Building bond connectivity graphs
- Inferring angles, dihedrals, and impropers from molecular topology
- Creating optimized GAFF parameter subsets

Key Features:
- Analyzes molecular topology from moltemplate .lt files
- Builds bond graphs to infer force field parameters
- Filters GAFF parameters to only those used in the system
- Significantly reduces parameter file size for improved performance
- Handles inter-monomer bond formation during polymerization

Dependencies:
- Moltemplate .lt files for monomer definitions
- GAFF/GAFF2 force field parameters (gaff.lt for GAFF, gaff2.lt for GAFF2)
- Standard library modules for file parsing

Created on 2025-01-06
@author: AutoPy Development Team
"""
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

    def _filter_section_by_topology(
        self,
        coeff_lines: List[str],
        def_lines: List[str],
        used_types: Set[str],
        reference_prefix: str,
        normalize_func: callable = None
    ) -> Tuple[List[str], List[str]]:
        """
        Generic filter for coefficients and definitions based on topology types.

        Args:
            coeff_lines: Lines from coefficient section
            def_lines: Lines from definition section
            used_types: Set of used topology type strings
            reference_prefix: Reference prefix (e.g., '@bond:', '@angle:')
            normalize_func: Optional function to normalize type strings for comparison

        Returns:
            Tuple of (filtered_coeff_lines, filtered_def_lines)
        """
        # Identify which references to keep
        keep_refs = set()

        for line in def_lines:
            if reference_prefix in line and '@atom:' in line:
                atom_types = self._extract_atom_types(line)
                type_str = normalize_func(atom_types) if normalize_func else '-'.join(atom_types)

                if type_str in used_types:
                    ref_name = self._extract_reference_name(line, reference_prefix)
                    if ref_name:
                        keep_refs.add(ref_name)

        # Filter using the common filtering logic
        filtered_coeffs = self._filter_lines_by_reference(coeff_lines, keep_refs, reference_prefix)
        filtered_defs = self._filter_lines_by_reference(def_lines, keep_refs, reference_prefix)

        return filtered_coeffs, filtered_defs

    def _normalize_bond_type(self, atom_types: List[str]) -> str:
        """Normalize bond type by sorting atom types alphabetically."""
        if len(atom_types) == 2:
            return '-'.join(sorted(atom_types))
        return '-'.join(atom_types)

    def _normalize_angle_type(self, atom_types: List[str]) -> str:
        """Normalize angle type with sorted outer atoms."""
        if len(atom_types) == 3:
            center = atom_types[1]
            outer1, outer2 = atom_types[0], atom_types[2]
            if outer1 > outer2:
                outer1, outer2 = outer2, outer1
            return f"{outer1}-{center}-{outer2}"
        return '-'.join(atom_types)

    def _normalize_dihedral_type(self, atom_types: List[str]) -> str:
        """Normalize dihedral type (order matters for dihedrals)."""
        return '-'.join(atom_types)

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

    def _filter_bond_section(self,
                            bond_coeff_lines: List[str],
                            bond_def_lines: List[str],
                            used_bond_types: Set[str]) -> Tuple[List[str], List[str]]:
        """Filter bond coefficients and definitions.

        Keep bond if it's in the used_bond_types set.

        Args:
            bond_coeff_lines: Lines from bond_coeff In Settings section
            bond_def_lines: Lines from Data Bonds By Type section
            used_bond_types: Set of explicitly used bond type strings (e.g., "c2-c3", "ce-c2")

        Returns:
            Tuple of (filtered_coeff_lines, filtered_def_lines)
        """
        return self._filter_section_by_topology(
            bond_coeff_lines, bond_def_lines, used_bond_types,
            '@bond:', self._normalize_bond_type
        )

    def _filter_angle_section(self,
                             angle_coeff_lines: List[str],
                             angle_def_lines: List[str],
                             used_angle_types: Set[str]) -> Tuple[List[str], List[str]]:
        """Filter angle coefficients and definitions.

        Keep angle if it's in the used_angle_types set.

        Args:
            angle_coeff_lines: Lines from angle_coeff In Settings section
            angle_def_lines: Lines from Data Angles By Type section
            used_angle_types: Set of explicitly used angle type strings (e.g., "c2-c3-c", "ce-c2-o")

        Returns:
            Tuple of (filtered_coeff_lines, filtered_def_lines)
        """
        return self._filter_section_by_topology(
            angle_coeff_lines, angle_def_lines, used_angle_types,
            '@angle:', self._normalize_angle_type
        )

    def _filter_dihedral_section(self,
                                dihedral_coeff_lines: List[str],
                                dihedral_def_lines: List[str],
                                used_dihedral_types: Set[str]) -> Tuple[List[str], List[str]]:
        """Filter dihedral coefficients and definitions with wildcard support.

        GAFF states many torsions with wildcard end atoms, e.g.
        '@dihedral:X-ca-ca-X @atom:* @atom:ca @atom:ca @atom:*'. For many
        molecules (benzene, every c3-c3 backbone) they are the *only*
        torsions available. Exact string matching drops them all, so the
        subset must match patterns the same way the improper filter does.

        Dihedrals also read the same forwards and backwards: the pattern
        'ca-ca-os-p5' describes the same torsion as 'p5-os-ca-ca'. Each
        candidate is therefore tested against the inferred type and its
        reverse.

        Line order from the source parameter file is preserved, so wildcard
        and specific rules reach moltemplate in their original relative order
        and resolve exactly as they would against the unfiltered file.

        Args:
            dihedral_coeff_lines: Lines from dihedral_coeff In Settings section
            dihedral_def_lines: Lines from Data Dihedrals By Type section
            used_dihedral_types: Set of explicitly used dihedral type strings (e.g., "hc-c3-c2-o")

        Returns:
            Tuple of (filtered_coeff_lines, filtered_def_lines)
        """
        # Parse used dihedral types into lists for wildcard matching
        used_dihedral_lists = [t.split('-') for t in used_dihedral_types]

        # Identify which references to keep
        keep_refs = set()

        for line in dihedral_def_lines:
            if '@dihedral:' in line and '@atom:' in line:
                pattern_types = self._extract_atom_types(line)

                # Check if this pattern matches any inferred dihedral type,
                # in either direction
                for actual_types in used_dihedral_lists:
                    if (self._matches_with_wildcards(pattern_types, actual_types)
                            or self._matches_with_wildcards(
                                pattern_types, actual_types[::-1])):
                        ref_name = self._extract_reference_name(line, '@dihedral:')
                        if ref_name:
                            keep_refs.add(ref_name)
                        break  # Found a match, no need to check more

        # Filter using the common filtering logic
        filtered_coeffs = self._filter_lines_by_reference(
            dihedral_coeff_lines, keep_refs, '@dihedral:')
        filtered_defs = self._filter_lines_by_reference(
            dihedral_def_lines, keep_refs, '@dihedral:')

        return filtered_coeffs, filtered_defs

    def _matches_with_wildcards(self, pattern_types: List[str], actual_types: List[str]) -> bool:
        """Check if actual atom types match a pattern that may contain wildcards.

        GAFF improper definitions use '*' as wildcards that match any atom type.
        For example, pattern ['*', '*', 'ca', 'ha'] should match ['ca', 'ca', 'ca', 'ha'].

        Args:
            pattern_types: List of atom types from GAFF definition (may contain '*' wildcards)
            actual_types: List of actual atom types from molecule topology

        Returns:
            True if the actual types match the pattern (wildcards match anything)
        """
        if len(pattern_types) != len(actual_types):
            return False
        for pattern, actual in zip(pattern_types, actual_types):
            if pattern == '*':
                continue  # Wildcard matches anything
            if pattern != actual:
                return False
        return True

    def _filter_improper_section(self,
                                improper_coeff_lines: List[str],
                                improper_def_lines: List[str],
                                used_improper_types: Set[str]) -> Tuple[List[str], List[str]]:
        """Filter improper coefficients and definitions with wildcard support.

        GAFF defines impropers with wildcards like '@improper:X-X-ca-ha @atom:* @atom:* @atom:ca @atom:ha'.
        This method matches these wildcard patterns against actual improper types from topology.

        Args:
            improper_coeff_lines: Lines from improper_coeff In Settings section
            improper_def_lines: Lines from Data Impropers By Type section
            used_improper_types: Set of explicitly used improper type strings (e.g., "ca-ca-ca-ha")

        Returns:
            Tuple of (filtered_coeff_lines, filtered_def_lines)
        """
        # Parse used improper types into lists for wildcard matching
        used_improper_lists = [t.split('-') for t in used_improper_types]

        # Identify which references to keep
        keep_refs = set()

        for line in improper_def_lines:
            if '@improper:' in line and '@atom:' in line:
                pattern_types = self._extract_atom_types(line)

                # Check if this pattern matches any inferred improper type
                for actual_types in used_improper_lists:
                    if self._matches_with_wildcards(pattern_types, actual_types):
                        ref_name = self._extract_reference_name(line, '@improper:')
                        if ref_name:
                            keep_refs.add(ref_name)
                        break  # Found a match, no need to check more

        # Filter using the common filtering logic
        filtered_coeffs = self._filter_lines_by_reference(improper_coeff_lines, keep_refs, '@improper:')
        filtered_defs = self._filter_lines_by_reference(improper_def_lines, keep_refs, '@improper:')

        return filtered_coeffs, filtered_defs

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

    def _build_bond_graph(self, filepath: str) -> Dict[str, Tuple[str, List[str]]]:
        """Build a bond connectivity graph from a monomer .lt file.

        Args:
            filepath: Path to monomer .lt file

        Returns:
            Dictionary mapping atom_id -> (atom_type, [neighbor_atom_ids])
        """
        try:
            return parse_bond_graph(filepath)
        except Exception as e:
            logger.warning(f"  Warning: Could not build bond graph from {filepath}: {e}")
            return {}

    def _infer_angles_from_graph(self, bond_graph: Dict) -> Set[str]:
        """Infer angle types from bond connectivity graph.

        For each atom with 2+ neighbors, generates all angle combinations
        with that atom as the center.

        Args:
            bond_graph: Dict mapping atom_id -> (atom_type, [neighbor_ids])

        Returns:
            Set of angle type strings like "c2-c3-c", "ce-c2-o", etc.
        """
        angles = set()

        for center_id, (center_type, neighbors) in bond_graph.items():
            if len(neighbors) >= 2:
                # Generate all angle combinations with this central atom
                for i in range(len(neighbors)):
                    for j in range(i+1, len(neighbors)):
                        atom1_type = bond_graph[neighbors[i]][0]
                        atom2_type = bond_graph[neighbors[j]][0]

                        # Create angle type string (atom1-center-atom2)
                        # Normalize: put smaller (alphabetically) atom type first
                        if atom1_type <= atom2_type:
                            angle_type = f"{atom1_type}-{center_type}-{atom2_type}"
                        else:
                            angle_type = f"{atom2_type}-{center_type}-{atom1_type}"
                        angles.add(angle_type)

        return angles

    def _infer_dihedrals_from_graph(self, bond_graph: Dict) -> Set[str]:
        """Infer dihedral types from bond connectivity graph.

        For each bond as the central bond, finds all atoms bonded to each end
        and generates dihedral combinations.

        Args:
            bond_graph: Dict mapping atom_id -> (atom_type, [neighbor_ids])

        Returns:
            Set of dihedral type strings like "hc-c3-c2-o", etc.
        """
        dihedrals = set()

        # For each bond as central bond
        for atom1_id, (atom1_type, neighbors1) in bond_graph.items():
            for atom2_id in neighbors1:
                atom2_type = bond_graph[atom2_id][0]

                # Find atoms bonded to atom1 (excluding atom2)
                outer_atoms_1 = [n for n in neighbors1 if n != atom2_id]

                # Find atoms bonded to atom2 (excluding atom1)
                neighbors2 = bond_graph[atom2_id][1]
                outer_atoms_2 = [n for n in neighbors2 if n != atom1_id]

                # Generate all dihedrals: outer1-atom1-atom2-outer2
                for outer1 in outer_atoms_1:
                    outer1_type = bond_graph[outer1][0]
                    for outer2 in outer_atoms_2:
                        outer2_type = bond_graph[outer2][0]
                        dihedral_type = f"{outer1_type}-{atom1_type}-{atom2_type}-{outer2_type}"
                        dihedrals.add(dihedral_type)

        return dihedrals

    def _infer_impropers_from_graph(self, bond_graph: Dict) -> Set[str]:
        """Infer improper types from bond connectivity graph.

        For each atom with 3+ neighbors (central atom of improper),
        generates all improper combinations.

        GAFF improper convention: atom1-atom2-CENTER-atom4
        The central trigonal atom is at position 3 (index 2).
        Example: @improper:X-X-ca-ha has ca as the central atom at position 3.

        Args:
            bond_graph: Dict mapping atom_id -> (atom_type, [neighbor_ids])

        Returns:
            Set of improper type strings like "ca-ca-ca-ha", etc.
        """
        impropers = set()

        # For each atom with 3+ neighbors as central atom
        for center_id, (center_type, neighbors) in bond_graph.items():
            if len(neighbors) >= 3:
                # Generate all improper combinations (3 neighbors at a time)
                for i in range(len(neighbors)):
                    for j in range(i+1, len(neighbors)):
                        for k in range(j+1, len(neighbors)):
                            # Get the three connected atom types
                            atom1_type = bond_graph[neighbors[i]][0]
                            atom2_type = bond_graph[neighbors[j]][0]
                            atom3_type = bond_graph[neighbors[k]][0]

                            # Create improper type: atom1-atom2-CENTER-atom3
                            # GAFF convention: central atom is at position 3 (index 2)
                            improper_type = f"{atom1_type}-{atom2_type}-{center_type}-{atom3_type}"
                            impropers.add(improper_type)

        return impropers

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

        This method analyzes the topology used in the monomer files and
        creates a filtered version of the force field's parameter file
        (gaff.lt for GAFF, gaff2.lt for GAFF2) containing only the parameters
        relevant to those specific bond/angle/dihedral/improper types.

        Process:
            1. Extract monomer file paths from model
            2. Extract actual bond types from monomer files
            3. Build bond graphs and infer angle/dihedral/improper types
            4. Parse the full parameter file into sections
            5. Filter each section to keep only used parameter types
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

            # Step 3: Extract bond types from monomers and add inter-monomer possibilities
            logger.info("  Extracting bond types from monomers...")
            used_bond_types = self._extract_bonds_from_monomers(monomer_files)
            logger.info(f"  Found {len(used_bond_types)} unique intra-monomer bond types: {sorted(used_bond_types)}")

            # For bonds, include all possible atom type combinations to handle inter-monomer connections
            # This is conservative but ensures we don't miss bonds formed during polymerization
            all_atom_type_pairs = set()
            atom_list = sorted(atom_types)
            for i in range(len(atom_list)):
                for j in range(i, len(atom_list)):
                    all_atom_type_pairs.add(f"{atom_list[i]}-{atom_list[j]}")

            # Merge: explicit intra-monomer bonds + all possible combinations for inter-monomer
            used_bond_types.update(all_atom_type_pairs)
            logger.info(f"  Total bond types (including inter-monomer possibilities): {len(used_bond_types)}")

            # Step 4: Build bond graphs and infer angles/dihedrals/impropers
            logger.info("  Inferring angles, dihedrals, and impropers from bond connectivity...")
            used_angle_types = set()
            used_dihedral_types = set()
            used_improper_types = set()

            for monofile in monomer_files:
                try:
                    graph = self._build_bond_graph(monofile)
                    if graph:
                        # Infer angles
                        angles = self._infer_angles_from_graph(graph)
                        used_angle_types.update(angles)

                        # Infer dihedrals
                        dihedrals = self._infer_dihedrals_from_graph(graph)
                        used_dihedral_types.update(dihedrals)

                        # Infer impropers
                        impropers = self._infer_impropers_from_graph(graph)
                        used_improper_types.update(impropers)
                except Exception as e:
                    logger.warning(f"    Warning: Could not process {monofile}: {e}")
                    continue

            logger.info(f"  Found {len(used_angle_types)} unique angle types")

            # Validate that required bond parameters exist in GAFF
            # Only check the explicitly used bonds (not all possible combinations)
            explicit_bonds = self._extract_bonds_from_monomers(monomer_files)
            is_valid, errors = self.validate_parameter_coverage(explicit_bonds, gaff_src)
            if not is_valid:
                logger.warning("  Parameter validation warnings:")
                for err in errors:
                    logger.warning(f"    {err}")
                logger.warning("  Some bond types may cause moltemplate errors.")
            logger.info(f"  Found {len(used_dihedral_types)} unique dihedral types")
            logger.info(f"  Found {len(used_improper_types)} unique improper types")

            # Step 5: Parse the parameter file
            logger.info("  Parsing the parameter file structure...")
            sections = self.parse_gaff_lt_sections(gaff_src)

            # Step 6: Filter each section
            logger.info("  Filtering parameter sections...")

            # Filter masses (still needs atom_types)
            filtered_masses = self._filter_masses_section(sections['masses'], atom_types)
            logger.info(f"    Masses: {len([l for l in filtered_masses if '@atom:' in l])} entries "
                       f"(from {len([l for l in sections['masses'] if '@atom:' in l])})")

            # Filter pair coefficients (still needs atom_types)
            filtered_pairs = self._filter_pair_coeffs_section(sections['pair_coeffs'], atom_types)
            logger.info(f"    Pair coeffs: {len([l for l in filtered_pairs if 'pair_coeff' in l])} entries")

            # Filter bonds (now uses explicit bond types)
            filtered_bond_coeffs, filtered_bond_defs = self._filter_bond_section(
                sections['bond_coeffs'], sections['bond_definitions'], used_bond_types
            )
            logger.info(f"    Bonds: {len([l for l in filtered_bond_coeffs if 'bond_coeff' in l])} coeffs, "
                       f"{len([l for l in filtered_bond_defs if '@bond:' in l])} defs")

            # Filter angles (now uses explicit angle types)
            filtered_angle_coeffs, filtered_angle_defs = self._filter_angle_section(
                sections['angle_coeffs'], sections['angle_definitions'], used_angle_types
            )
            logger.info(f"    Angles: {len([l for l in filtered_angle_coeffs if 'angle_coeff' in l])} coeffs, "
                       f"{len([l for l in filtered_angle_defs if '@angle:' in l])} defs")

            # Filter dihedrals (now uses explicit dihedral types)
            filtered_dihedral_coeffs, filtered_dihedral_defs = self._filter_dihedral_section(
                sections['dihedral_coeffs'], sections['dihedral_definitions'], used_dihedral_types
            )
            logger.info(f"    Dihedrals: {len([l for l in filtered_dihedral_coeffs if 'dihedral_coeff' in l])} coeffs, "
                       f"{len([l for l in filtered_dihedral_defs if '@dihedral:' in l])} defs")

            # Filter impropers (now uses explicit improper types)
            filtered_improper_coeffs, filtered_improper_defs = self._filter_improper_section(
                sections['improper_coeffs'], sections['improper_definitions'], used_improper_types
            )
            logger.info(f"    Impropers: {len([l for l in filtered_improper_coeffs if 'improper_coeff' in l])} coeffs, "
                       f"{len([l for l in filtered_improper_defs if '@improper:' in l])} defs")

            # Step 4: Write gaff_subset.lt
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
