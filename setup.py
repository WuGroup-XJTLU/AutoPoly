# Package metadata lives in pyproject.toml (PEP 621).
# This shim keeps legacy setup.py tooling working and tags the wheel for the
# vendored Linux x86_64 AmberTools runtime.
from __future__ import annotations

import platform
import sys

from setuptools import Distribution, setup

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # setuptools < 70.1
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

_WHEEL_TAG = ("py3", "none", "manylinux_2_17_x86_64")


class BinaryDistribution(Distribution):
    """Install the vendored Linux binaries into platlib, not purelib."""

    def has_ext_modules(self) -> bool:
        return True


class bdist_wheel(_bdist_wheel):
    """Tag the wheel for the bundled Linux x86_64 AmberTools binaries."""

    def finalize_options(self) -> None:
        super().finalize_options()
        if not sys.platform.startswith("linux") or platform.machine().lower() not in (
            "x86_64",
            "amd64",
        ):
            raise RuntimeError(
                "AutoPoly vendors linux-x86_64 AmberTools binaries and can only "
                "build its wheel on Linux x86_64."
            )
        self.root_is_pure = False

    def get_tag(self):
        return _WHEEL_TAG


setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": bdist_wheel})
