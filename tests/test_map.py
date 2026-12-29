"""The maps of photomancy on frames of the camera.

The frames share the optic and the detector with the law and not the path, so a map
has to find in them what the sky holds.
"""

import jax.numpy as jnp
import numpy as np
import small_world as world
from coronagraphoto.exposure import prepare_all
from coronagraphoto.visit import law
from hwoutils.status import MISFIT_LEFT_OUT
from optixstuff.toy_optics import ToyCoronagraph
from photomancy import Responses, log_ratio_of_visits, point_evidence
from skyscapes import light

SKY = {"a": world.scene()}
VISITS = (world.visit("one", 0.0, 0.0), world.visit("two", 1100.0, 30.0))


def test_a_map_reads_the_planet_in_frames_of_the_camera():
    """Fails if a map reads frames of the camera wrongly.

    The map is made of a sky without the first planet (the other stays), so at that
    planet's place it gives the planet's flux over its true one. A table of responses
    goes further out than the sum over the stop of the world's toy converges, so this
    one takes more points.
    """
    optic = ToyCoronagraph(
        world.BAND,
        world.DIAMETER_M,
        world.PERIOD,
        stop=0.6,
        order=60,
        wavefront_nm=jnp.asarray(world.STATIC_NM),
    )
    obs = world.observatory(optic, sigma_nm=0.0)
    [frames] = world.frames_of(SKY, obs, VISITS)
    empty = {"a": world.scene(contrast=(0.0, 1e-3))}
    ready = prepare_all(SKY, obs, VISITS)
    seen = light.sources(
        ready[0].scene, ready[0].passband, ready[0].start_s, ready[0].stop_s
    )
    place = seen.offset_arcsec[1]
    reach = float(np.hypot(*place)) * 1.2
    table = Responses.tabulate(ready[0], seen.flux[1], reach)
    maps = point_evidence(
        law(empty, obs, VISITS),
        table,
        {e.identity: one for e, one in zip(VISITS, ready, strict=True)},
        frames,
        reach_arcsec=reach,
    )
    b, A, status = maps.at(place)
    # The law holds no photons of a planet that its sky lacks. This one stands far above
    # the noise, so the map says that its quoted error is too small, and nothing else.
    assert int(status) == MISFIT_LEFT_OUT
    found, error = float(b[0] / A[0, 0]), float(A[0, 0]) ** -0.5
    # tol: algorithm, a map read between the points of its table is good to 1%
    assert abs(found - 1) < 4 * error + 0.01 and error < 0.2, (found, error)
    ratio = log_ratio_of_visits([maps], {maps.parents: place}, {maps.parents: found})
    np.testing.assert_allclose(ratio, 0.5 * found**2 / error**2, rtol=1e-3)
