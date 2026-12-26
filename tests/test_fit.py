"""The fit of photomancy on frames of the camera.

The frames share the optic and the detector with the law and not the path, so a fit
has to find in them what the sky holds.
"""

import jax
import jax.numpy as jnp
import numpy as np
import small_world as world
from photomancy.infer import Fit, Importance, StudentProposal, maximize, run
from photomancy.infer.climb import REASONS, ClimbState, Peak
from photomancy.records import Images, World
from priorities import Normal

SKY = {"a": world.scene()}
VISITS = (world.visit("one", 0.0, 0.0), world.visit("two", 1100.0, 30.0))


def test_a_fit_finds_the_planets_in_frames_of_the_camera():
    """Fails if the fit reads frames of the camera, with their drift, wrongly."""
    obs = world.observatory(sigma_nm=0.3)
    [frames] = world.frames_of(SKY, obs, VISITS, windows=2)
    path = "sky[a].planets[0].flux_scale"
    flux = Normal(SKY["a"].planets[0].flux_scale, 1.0)
    images = Images("hwo", VISITS, frames, coarse_nodes=1)
    best = maximize(Fit(World(SKY, {"hwo": obs}), {path: flux}, (images,)),
                    {path: flux.loc.at[0].set(0.6)})  # fmt: skip
    assert isinstance(best, Peak) and isinstance(best.state, ClimbState)
    assert best.reason in REASONS and best.reason == "converged"
    mean, width = best.mean[path], best.sd[path]
    assert np.all(np.abs(mean - 1) < 4 * width) and width[0] < 0.2, (mean, width)
    # The frames of a sampler: the light of their noise is that of the end.
    fit = best.fit.expose("observers[hwo].telescope.drift")
    draws = Importance(StudentProposal.about(best, fit), 200)
    drawn = run(fit, draws, jax.random.key(0), batch_size=16)
    weights, values = jnp.exp(drawn.log_weights), drawn.samples[path]
    mean = weights @ values
    sd = jnp.sqrt(weights @ (values - mean) ** 2)
    assert np.all(np.abs(np.asarray(mean) - 1) < 4 * np.asarray(sd)), (mean, sd)
