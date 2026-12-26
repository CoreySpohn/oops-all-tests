"""Other random numbers: every fixed seed that a test file writes down is moved by SEED.

A pytest plugin that ``run.py`` loads when SEED is set.
"""

import os
import sys

import jax
import numpy as np


def moved(make):
    """The same generator, with another seed when a test file asks for it."""

    def one(seed=None, *rest, **more):
        if isinstance(seed, int) and "/tests/" in sys._getframe(1).f_code.co_filename:
            seed += int(os.environ["SEED"])
        return make(seed, *rest, **more)

    return one


jax.random.key = moved(jax.random.key)
jax.random.PRNGKey = moved(jax.random.PRNGKey)
np.random.default_rng = moved(np.random.default_rng)
