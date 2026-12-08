"""Packaging invariants for the vendored AmberTools bundle."""

import hashlib
import json
import stat

from AutoPoly.forcefields.amber_typing import DEFAULT_BUNDLE_DIR

RUNTIME_FILES = (
    "bin/wrapped_progs/antechamber",
    "bin/atomtype",
    "bin/bondtype",
    "lib/libcifparse.so",
    "dat/antechamber/APS.DAT",
    "dat/antechamber/ATOMTYPE_GFF2.DEF",
    "dat/antechamber/CORR_NAME_TYPE.DAT",
)
LICENSE_FILES = (
    "licenses/AmberTools-LICENSE",
    "licenses/cifparse-README",
    "licenses/SOURCE.md",
)
EXECUTABLE_FILES = frozenset({
    "bin/wrapped_progs/antechamber",
    "bin/atomtype",
    "bin/bondtype",
    "lib/libcifparse.so",
})


def _manifest():
    return json.loads((DEFAULT_BUNDLE_DIR / "manifest.json").read_text())


def test_manifest_pins_every_runtime_and_license_file():
    manifest = _manifest()
    assert set(manifest["files"]) == set(RUNTIME_FILES)
    assert set(manifest["licenses"]) == set(LICENSE_FILES)

    for section, entries in (
        ("files", RUNTIME_FILES),
        ("licenses", LICENSE_FILES),
    ):
        for rel in entries:
            spec = manifest[section][rel]
            path = DEFAULT_BUNDLE_DIR / rel
            assert path.is_file(), rel
            assert path.stat().st_size == spec["size"], rel
            assert (
                hashlib.sha256(path.read_bytes()).hexdigest()
                == spec["sha256"]
            ), rel
            expected_mode = "0755" if rel in EXECUTABLE_FILES else "0644"
            assert spec["mode"] == expected_mode, rel


def test_source_permissions_match_manifest_modes():
    manifest = _manifest()
    for section, entries in (
        ("files", RUNTIME_FILES),
        ("licenses", LICENSE_FILES),
    ):
        for rel in entries:
            mode = stat.S_IMODE((DEFAULT_BUNDLE_DIR / rel).stat().st_mode)
            expected = 0o755 if rel in EXECUTABLE_FILES else 0o644
            assert mode == expected, (rel, oct(mode))
            assert manifest[section][rel]["mode"] == f"{expected:04o}", rel
