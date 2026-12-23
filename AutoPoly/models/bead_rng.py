#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Random source of the bead-spring and coarse-grained generators.

The generators draw every random number through :func:`rng`.  By default
that is numpy's global RNG, so ``np.random.seed(...)`` makes a run
reproducible as before.  A model built with ``seed=...``
(BeadSpringPolymer, BeadSpringSystem) owns a ``np.random.RandomState`` and
runs its generation methods with :func:`using` it: the run is then
reproducible on its own, whatever else uses numpy's global RNG, and the
global state is left untouched.
"""

import contextvars
import functools
from contextlib import contextmanager
from typing import Iterator, Optional

import numpy as np

_SOURCE: contextvars.ContextVar = contextvars.ContextVar(
    "bead_spring_random_source", default=None)


def rng():
    """
    The active random source: the running model's RandomState, or numpy's
    global RNG (whose module functions have the same interface).
    """
    source = _SOURCE.get()
    return np.random if source is None else source


@contextmanager
def using(source: Optional[np.random.RandomState]) -> Iterator[None]:
    """Make ``source`` the active random source (None: numpy's global RNG)."""
    token = _SOURCE.set(source)
    try:
        yield
    finally:
        _SOURCE.reset(token)


def make_source(seed: Optional[int]) -> Optional[np.random.RandomState]:
    """A model's own random source for ``seed`` (None: no own source)."""
    return None if seed is None else np.random.RandomState(seed)


def with_own_source(method):
    """
    Run a model method with the model's own random source (``self._rng``)
    active, when it has one.  Nested calls (generate -> saw_generate) keep
    drawing from the same stream.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        source = getattr(self, "_rng", None)
        if source is None:
            return method(self, *args, **kwargs)
        with using(source):
            return method(self, *args, **kwargs)
    return wrapper
