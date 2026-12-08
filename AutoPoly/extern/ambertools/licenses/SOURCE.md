# Vendored AmberTools runtime provenance

This directory contains an unmodified linux-x86_64 runtime copied from the
locally installed conda-forge AmberTools package:

- AmberTools version: 26.0
- Conda build: `cuda_None_nompi_py312hd652fd9_100`
- Runtime files and SHA-256 hashes: `../manifest.json`
- GAFF2 atom-type definition SHA-256:
  `7a076ac2e667ab87057befc7a5985be4cead83e01ff5d2d3dab9f1d65bff637e`

The GAFF2 parameter file used to generate `gaff2.lt` is a separate input:
`AMBER General Force Field for organic molecules (Version 2.2.30, Oct 2025)`,
SHA-256 `2244b58627a85693776d12a0155a292f72b65b4398a03b87958136ad7460c67f`.
AmberTools 26.0 and GAFF2 2.2.30 are different version labels.

## Source and license references

- AmberTools source used by the conda-forge recipe:
  https://ambermd.org/downloads/ambertools26_rc7.tar.bz2
- Source tarball SHA-256 recorded by that recipe:
  `5d46eef3c2bb7d5bf9e8c0c38add34406ea67e3f0e4097ac9d11d8a544538c9c`
- Conda recipe and build patches:
  https://github.com/conda-forge/ambertools-feedstock/tree/main/recipe
- AmberTools licensing: https://ambermd.org/GetAmber.php

`AmberTools-LICENSE` is the verbatim license notice from the installed
package and includes the GPLv3 text. The antechamber, atomtype, bondtype, and
antechamber data files are handled as GPL components, not as MIT or public
domain code. `cifparse-README` is the separate redistribution notice for
`libcifparse.so`. AutoPoly's own Python source remains under the repository's
MIT license; these bundled components retain their original terms.

## Distribution status

This bundle is integrated for private use on the current machine. This
snapshot does not include the complete corresponding AmberTools source or a
written source offer. Do not publish or distribute AutoPoly sdists, wheels, or
this runtime bundle until the applicable GPLv3 corresponding-source and other
distribution obligations have been addressed. Building a local artifact for
verification is not a statement that those obligations have been satisfied.
