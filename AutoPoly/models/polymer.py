#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Polymer Definition Module

This module provides the Polymer class for defining polymer properties,
sequences, and structural characteristics for molecular dynamics simulations.

The Polymer class handles:
- Polymer chain definitions with various topologies (linear, ring)
- Tacticity control (atactic, isotactic, syndiotactic)
- Monomer sequence management
- Chain generation with proper bonding patterns

Created on Fri Dec 21 12:19:08 2018
@author: zwu
"""
import random
from typing import List, Optional, Union

from ..core.system import logger
from ..core.exceptions import ValidationError
from ..core.conf import MAX_DOP, MAX_SEQUENCE_LENGTH, MAX_UNIQUE_MONOMERS
from ..core.validation import validate_smiles


def _wildcards_share_an_atom(smiles: str) -> bool:
    """Whether the [*] atoms of a monomer SMILES are bonded to one atom."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False  # reported by validate_smiles
    anchors = [nb.GetIdx() for atom in mol.GetAtoms()
               if atom.GetAtomicNum() == 0 for nb in atom.GetNeighbors()]
    return len(anchors) != len(set(anchors))


class Polymer:
    """
    Polymer class for defining polymer structures and properties.
    
    This class manages polymer chain definitions including topology, tacticity,
    monomer sequences, and chain generation for molecular dynamics simulations.
    
    Attributes:
        chain_num (int): Number of polymer chains to generate
        sequence (list): Explicit monomer sequence (pSMILES strings)
        dop (int): Degree of polymerization (derived from sequence length)
        topology (str): Polymer topology ('linear' or 'ring')
        tacticity (str): Polymer tacticity ('atactic', 'isotactic', 'syndiotactic')
        sequenceSet (list): List of monomer identifiers for each chain (includes _T1 markers)
        sequenceName (list): List of monomer names for each chain
        tacticity_set (list): List of tacticity choices (bool) for each position in each chain
        mer_set (list): Unique set of monomers used
    """

    def __init__(self, chain_num: int = None, sequence: list = None,
                 topology: str = "linear", tacticity: str = 'atactic') -> None:
        """
        Initialize the Polymer with explicit monomer sequence.

        Args:
            chain_num (int): Number of polymer chains to generate
            sequence (list): List of pSMILES strings specifying exact monomer at each position.
                           Example: ["[*]CC[*]", "[*]C=C[*]", "[*]CC[*]"] for ABA copolymer
            topology (str): Polymer topology, either "linear" (default) or "ring"
            tacticity (str): Polymer tacticity ('atactic', 'isotactic', or 'syndiotactic')

        Note:
            DOP is automatically derived from len(sequence). No separate DOP parameter needed.
            This is a BREAKING CHANGE from the old API.

        Raises:
            ValueError: If topology or tacticity is invalid
            ValidationError: If sequence is empty or exceeds limits

        Examples:
            >>> # Block copolymer (ABA triblock)
            >>> poly = Polymer(
            ...     chain_num=5,
            ...     sequence=["[*]CC[*]", "[*]CC[*]", "[*]C=C[*]", "[*]C=C[*]", "[*]C=C[*]", "[*]CC[*]", "[*]CC[*]"],
            ...     topology="linear",
            ...     tacticity="atactic"
            ... )
        """
        self.chain_num = chain_num
        # Handle None, empty sequences, and nested lists properly
        if sequence and isinstance(sequence[0], list):
            self.sequence = sequence[0]
        elif sequence:
            self.sequence = sequence
        else:
            raise ValidationError("sequence cannot be empty")
        self.topology = topology
        self.tacticity = tacticity

        # Initialize empty lists with Pythonic naming
        self.sequenceSet = []
        self.sequenceName = []
        self.tacticity_set = []  # Store tacticity choices separately
        self.mer_set = []

        # Validate topology
        if topology not in ["linear", "ring"]:
            raise ValueError("topology must be either 'linear' or 'ring'")

        # Validate tacticity
        if tacticity not in ["isotactic", "syndiotactic", "atactic"]:
            raise ValueError("tacticity must be 'isotactic', 'syndiotactic', or 'atactic'")

        # Set up unique monomers
        self.set_merSet(self.sequence)

        # Validate sequence length
        sequence_length = len(self.sequence)
        if sequence_length > MAX_SEQUENCE_LENGTH:
            raise ValidationError(
                f"Sequence length ({sequence_length}) exceeds maximum {MAX_SEQUENCE_LENGTH}. "
                f"This limit prevents resource exhaustion."
            )

        # Validate unique monomer count
        if len(self.mer_set) > MAX_UNIQUE_MONOMERS:
            raise ValidationError(
                f"Number of unique monomers ({len(self.mer_set)}) exceeds maximum {MAX_UNIQUE_MONOMERS}. "
                f"This limit prevents resource exhaustion."
            )

        # Validate all unique SMILES in the sequence (only if they look like SMILES)
        # Skip validation for monomer names (like "PE", "PS") that don't contain wildcards
        for smiles in self.mer_set:
            try:
                # Remove .lt extension if present before validation
                smiles_clean = smiles.replace('.lt', '')
                # Only validate if it looks like a SMILES string (contains wildcards or brackets)
                # Monomer names like "PE", "PS" will skip validation
                if "[" in smiles_clean:  # Looks like a SMILES string
                    validate_smiles(smiles_clean, allow_wildcards=True)
            except ValidationError as e:
                raise ValidationError(
                    f"Invalid monomer SMILES in sequence: {e}"
                ) from e

        # DOP is derived from sequence length (single source of truth)
        self.dop = sequence_length

        # Validate DOP
        if self.dop > MAX_DOP:
            raise ValidationError(
                f"DOP ({self.dop}) exceeds maximum {MAX_DOP}. "
                f"This limit prevents resource exhaustion."
            )

        # Validate complement SMILES wildcard pattern
        self._validate_complement_smiles(self.sequence)

        self.set_Sequence()

    def _validate_complement_smiles(self, sequence: list) -> None:
        """
        Validate wildcard pattern for complement SMILES.

        Rules:
        - First monomer: Exactly 1 wildcard (right side connection)
        - Middle monomers: Exactly 2 wildcards (left and right connections),
          on different atoms
        - Last monomer: Exactly 1 wildcard (left side connection)
        - Single monomer (DOP=1): Zero wildcards (complete molecule)

        Args:
            sequence: List of SMILES strings

        Raises:
            ValidationError: If wildcard pattern doesn't match expected format
        """
        n = len(sequence)

        if n == 1:
            # Single monomer: no wildcards needed (complete molecule)
            wildcard_count = sequence[0].count('[*]')
            if wildcard_count != 0:
                raise ValidationError(
                    f"Single monomer must have 0 wildcards, got {wildcard_count}"
                )
            return

        for i, smiles in enumerate(sequence):
            wildcard_count = smiles.count('[*]')

            if i == 0:  # First monomer
                if wildcard_count != 1:
                    raise ValidationError(
                        f"First monomer must have exactly 1 wildcard (right side), "
                        f"got {wildcard_count} in '{smiles}'"
                    )
            elif i == n - 1:  # Last monomer
                if wildcard_count != 1:
                    raise ValidationError(
                        f"Last monomer must have exactly 1 wildcard (left side), "
                        f"got {wildcard_count} in '{smiles}'"
                    )
            else:  # Middle monomers
                if wildcard_count != 2:
                    raise ValidationError(
                        f"Middle monomer at position {i} must have exactly 2 wildcards, "
                        f"got {wildcard_count} in '{smiles}'"
                    )
                if _wildcards_share_an_atom(smiles):
                    raise ValidationError(
                        f"Middle monomer at position {i} ('{smiles}') has both "
                        f"wildcards on the same atom. AutoPoly needs the left "
                        f"and right connections on different atoms: write two "
                        f"repeat units as one (e.g. '[*]CC[*]' for '[*]C[*]', "
                        f"'[*][Si](C)(C)[Si](C)(C)[*]' for "
                        f"'[*][Si]([*])(C)C'), with half the number of "
                        f"middle monomers."
                    )

    def set_merSet(self, merSet: Union[List[str], str]) -> None:
        """
        Set the unique set of monomers used in the polymer.

        Args:
            merSet (Union[List[str], str]): List of monomers or single monomer
        """
        if isinstance(merSet, list):
            self.mer_set = list(dict.fromkeys(merSet))  # Remove duplicates
        else:
            self.mer_set = [merSet]

    def set_dop(self, dop: int) -> None:
        """
        Set the degree of polymerization.

        Note: This method is kept for backward compatibility but should not be used
        in new code. DOP is automatically derived from sequence length.

        Args:
            dop (int): Degree of polymerization
        """
        self.dop = dop

    def set_Sequence(self, rng: Optional[random.Random] = None) -> None:
        """
        Generate monomer identifier sequences using explicit sequence (no cycling).

        This method generates identifier sequences for each chain. Each identifier
        consists of the base SMILES and a tacticity marker (_T1) if applicable.

        The identifiers are NOT pure SMILES - they are strings used by the workflow
        to determine which variant files to use:
        - Base identifier: exact SMILES from the sequence at each position
        - Tacticity marker: "_T1" suffix indicates use of T1 chirality variant

        Key changes from old API:
        - NO CYCLING: Each position in the sequence is used exactly once
        - DOP is len(sequence), not independently specified
        - Use explicit sequences for block copolymers and arbitrary patterns

        Handles:
        - Linear vs ring topology
        - Atactic, isotactic, and syndiotactic tacticity
        - Block copolymers and arbitrary sequences

        Args:
            rng: Optional ``random.Random`` drawing the atactic/isotactic
                choices (the isotactic chirality is then re-drawn too).
                Defaults to the global ``random`` module (unseeded).

        Raises:
            ValidationError: If chain_num is 0 (no chains specified)
        """
        # Clear existing sequences before regenerating
        self.sequenceSet = []
        self.sequenceName = []
        self.tacticity_set = []

        sequence = self.sequence
        self.set_merSet(sequence)

        if self.chain_num == 0:
            raise ValidationError("chain_num must be greater than 0")

        # For isotactic polymers, make the chirality choice once per polymer
        # instance (or once per explicitly seeded re-draw)
        if self.tacticity == 'isotactic' and (
            rng is not None or not hasattr(self, '_isotactic_use_t1')
        ):
            self._isotactic_use_t1 = (rng or random).choice([True, False])

        for chain_idx in range(self.chain_num):
            identifier_sequence = []
            tacticity_choices = []

            for position in range(self.dop):
                # Get monomer at position (explicit sequence - NO CYCLING)
                base_smiles = sequence[position]

                # Remove any existing .lt extension if present
                base_smiles = base_smiles.replace('.lt', '')

                # Determine tacticity for this position
                use_t1 = self._get_tacticity_choice(position, rng)
                tacticity_choices.append(use_t1)

                # Create identifier with tacticity marker
                # Note: This is an identifier string, not a pure SMILES
                identifier = base_smiles + ("_T1" if use_t1 else "")
                identifier_sequence.append(identifier)

            self.sequenceSet.append(identifier_sequence)
            self.sequenceName.append(identifier_sequence)
            self.tacticity_set.append(tacticity_choices)

        logger.debug(f"Generated {len(self.sequenceSet)} chains with DOP={self.dop}")

    def _get_tacticity_choice(
        self, position: int, rng: Optional[random.Random] = None
    ) -> bool:
        """
        Determine tacticity (T1 variant) choice for a given position.

        Args:
            position: Position in the polymer chain (0-based)
            rng: Optional ``random.Random`` for atactic draws (default: the
                global ``random`` module)

        Returns:
            bool: True if T1 variant should be used, False otherwise

        Tacticity rules:
        - Isotactic: All monomers have same chirality (decided once per instance)
        - Syndiotactic: Alternating chirality (regular, T1, regular, T1, ...)
        - Atactic: Random chirality assignment
        """
        if self.tacticity == 'isotactic':
            return self._isotactic_use_t1

        elif self.tacticity == 'syndiotactic':
            return position % 2 == 1

        else:  # atactic
            return (rng or random).choice([True, False])

    def get_tacticity_for_chain(self, chain_idx: int) -> List[bool]:
        """
        Get tacticity choices for a specific chain.

        Args:
            chain_idx: Index of the chain (0-based)

        Returns:
            List[bool]: List of T1 choices for each position in the chain
        """
        if 0 <= chain_idx < len(self.tacticity_set):
            return self.tacticity_set[chain_idx]
        return []

    def get_sequenceSet(self) -> List[List[str]]:
        """
        Get the sequence set for all chains.

        Returns:
            List[List[str]]: List of monomer identifiers for each chain
        """
        return self.sequenceSet

    def get_sequenceNames(self) -> List[List[str]]:
        """
        Get the sequence names for all chains.

        Returns:
            List[List[str]]: List of monomer names for each chain
        """
        return self.sequenceName
    
    def get_mer_set(self) -> List[str]:
        """
        Get the unique set of monomers used.

        Returns:
            List[str]: Unique list of monomers
        """
        return self.mer_set
    
    def get_chain_info(self) -> dict:
        """
        Get comprehensive information about the polymer.

        Returns:
            dict: Dictionary containing polymer properties with Pythonic naming
        """
        return {
            'chain_num': self.chain_num,
            'sequence': self.sequence,
            'dop': self.dop,
            'topology': self.topology,
            'tacticity': self.tacticity,
            'mer_set': self.mer_set,
            'sequenceSet': self.sequenceSet,
            'sequenceNames': self.sequenceName,
            'tacticity_set': self.tacticity_set
        }
