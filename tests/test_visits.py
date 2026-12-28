"""The law of a visit against frames from the camera, and visits one after the other.

The law and the camera share the optic and the detector and not the path: the camera
draws one history of the drift in short windows, a slew, a star image and one read.
"""

from functools import cache

import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.visit import Shared, settled
from priorities import Gaussian

SKY = {"a": world.scene()}
DRAWS = 60
IMAGE = Leftover(("one", "two"), EvenLight(1e-7))
KICK = Gaussian(("defocus",), [0.4], [[0.2]])
TWO = (
    world.visit("one", 0.0, 0.0),
    world.visit("two", 1100.0, 30.0, slew_kick_nm=KICK),
)


def observatory(kind="plain", sigma_nm=0.3):
    return world.observatory(detector=world.chip(kind), sigma_nm=sigma_nm)


@cache
def draws(kind):
    obs = observatory(kind)
    return obs, world.frames_of(SKY, obs, TWO, DRAWS, image=IMAGE, windows=4)


@pytest.mark.parametrize("kind", ["plain", "coupled", "ramp"])
def test_the_frames_scatter_as_the_law_says(kind):
    """Fails if the law and the camera differ in noise, drift, slew or star image.

    ``r' C^-1 r`` of normal data has the mean of the number of pixels. Over 60 draws
    of 512 pixels its mean is known to 0.8 percent. 5 percent leaves room for the
    scatter within a window, which the camera lacks, and for the linear expansion.
    """
    obs, frames = draws(kind)
    one = world.law_of(SKY, obs, TWO, image=IMAGE)
    residuals = jnp.stack(
        [jnp.stack([f.data for f in pair]) - one.pixels.center for pair in frames],
        axis=-1,
    )
    scored, _ = world.given(one, frames[0])
    chi2 = jnp.sum(residuals * scored.solve(residuals), axis=(0, 1, 2))
    np.testing.assert_allclose(chi2.mean() / one.pixels.center.size, 1.0, rtol=0.05)


def test_the_error_of_a_planet_is_its_scatter():
    """Fails if the flux that the law fits is biased or its error is not the scatter.

    The planet's flux starts at a width of 100 times its value, so the frames fix it.
    The mean of 60 pulls is known to 0.13 and their variance to 0.18.
    """
    obs, frames = draws("plain")
    planet = Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 100.0)
    one = world.law_of(SKY, obs, TWO, settled(SKY, obs, [planet]), image=IMAGE)
    pulls = []
    for pair in frames:
        scored, _ = world.given(one, pair)
        at = scored.belief.names.index("planet[0]")
        sd = np.linalg.norm(scored.belief.root[at])
        pulls.append(float((scored.belief.mean[at] - 1.0) / sd))
    assert abs(np.mean(pulls)) < 0.5
    assert 0.5 < np.var(pulls) < 1.6


def test_a_flat_star_can_be_freed():
    """Fails if a fit cannot find a star's flux that it starts too low."""
    obs, drawn = draws("plain")
    start = {"a": world.scene(star=1.5e3)}
    star = Shared("star", lambda sky, _: sky["a"].star.flux_phot_per_nm_m2, 2e3)
    one = world.law_of(start, obs, TWO, settled(start, obs, [star]))
    scored, _ = world.given(one, drawn[0])
    at = scored.belief.names.index("star")
    sd = np.linalg.norm(scored.belief.root[at])
    assert 0 < sd < 100
    assert abs(float(scored.belief.mean[at]) - 2e3) < 5 * sd
