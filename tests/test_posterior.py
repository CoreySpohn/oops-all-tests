"""A dispersed frame, the spectrum measured from it, and a posterior that reads it.
"""

import math
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import small_world as world
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronachrome import (
    LensletSpectrograph,
    RoundSpots,
    SpotPlaces,
    extract_cube,
    lenslet_response,
    measure_spectrum,
)
from coronagraphoto.exposure import prepare
from coronagraphoto.observation import collect, source_response
from coronagraphoto.visit import law
from hwoutils.status import is_unknown
from optixstuff.spectral import Band
from photomancy.posterior import StarLikelihood, Validity

# -- a spectrograph, a measured spectrum and a posterior ---------------------

SPECTRAL = Band(600.0, 720.0)


EDGES = [600.0, 640.0, 680.0, 720.0]
FLUX = 2000.0
"""Photons/s/m^2/nm of the planet, a tenth of its star."""


def dispersed():
    """Five by five lenslets behind a coronagraph, and a bright planet in front."""
    camera = LensletSpectrograph(
        SPECTRAL,
        5,
        0.01,
        math.atan(0.5),
        SpotPlaces.straight(174 / 13, (0.0, 100.0), 660.0),
        RoundSpots(11 / 13, 660.0),
    )
    rule = camera.rule(SPECTRAL)
    lod = math.degrees(660e-9 / 6.0) * 3600
    optic = world.toy().__class__(
        SPECTRAL, 6.0, 4.0 * lod, stop=0.4, order=34, wavefront_nm=jnp.zeros(3)
    )
    chip = IntegratingDetector(
        Hardware(
            pixel_scale_arcsec=camera.pixel_arcsec,
            shape=(88, 102),
            qe=0.8,
            read_noise_e_rms=1.0,
        ),
        oversample=2,
    )
    obs = world.observatory(
        optic, chip, camera=camera, rule=rule, band=SPECTRAL, sigma_nm=0.0, area=30.0
    )
    sky = {
        "a": world.scene(
            star=10 * FLUX,
            contrast=(0.1,),
            dust=0.0,
            zodi=0.0,
            axes=(0.015 * world.DIST_PC,),
            span=(590.0, 730.0),
        )
    }
    return obs, sky, world.visit()


def test_the_cube_of_a_frame_makes_the_frame_again():
    """Fails if a cube has another unit than a sky, or if light is lost on the way.

    The library that observes draws the charge, and the cube comes from the response
    that coronachrome makes of the same parts. Within a channel the light of a lenslet
    is taken as flat, and the image of a planet grows with the wavelength: so a pixel
    may miss by 1 percent of the brightest one, and all light by a thousandth. The
    fluxes are compared with the optics alone, without a gain and a detector.
    """
    obs, sky, visit = dispersed()
    ready = prepare(sky, obs, visit)
    part, chip = ready.instrument, ready.detector
    gain = part.response(ready.telescope, chip) * part.rule.weights_nm
    response = lenslet_response(
        part.camera,
        chip,
        ready.passband,
        gain * visit.plan.live_time_s,
        visit.plan,
        edges_nm=np.linspace(600.0, 720.0, 10),
    )
    charge = collect(ready).total().data
    law_ = chip.law(charge, visit.plan, 0)
    dark = chip.read_out(jnp.zeros(charge.shape), visit.plan)
    law_ = replace(law_, mean=dark[None])
    data = chip.read_out(charge, visit.plan)
    words = jnp.zeros(charge.shape, jnp.int32)
    cube = extract_cube(law_, data, words, response)
    again, light = response.frame(cube.flux), data - dark
    np.testing.assert_allclose(again, light, atol=0.01 * light.max())
    np.testing.assert_allclose(again.sum(), light.sum(), rtol=1e-3)
    # The unit: the flux of the planet times what the optics alone put on the lenslets.
    at = jnp.stack(visit.pointing.detector_offsets_arcsec(0.015, 0.0, parity=-1))
    nm = np.linspace(600.0, 720.0, 10)
    images = part.optics.columns(
        at,
        None,
        jnp.asarray((nm[1:] + nm[:-1]) / 2),
        part.camera.cells(),
        None,
        part.pose,
    )
    on, _ = part.camera.collect(images.data, images.status)
    bright = np.asarray(on) > 0.1 * float(on.max())
    np.testing.assert_allclose(cube.flux[bright], FLUX * on[bright], rtol=0.02)
    assert np.all(cube.status == 0)


def test_a_planet_in_a_dispersed_frame_is_measured_and_handed_on():
    """Fails if the spectrum or the posterior differs from the planet in the frames.

    The law is taken at a model of the planet; the camera draws the frame.
    ``measure_spectrum`` returns its flux, and a posterior reads the same likelihood.
    """
    obs, sky, visit = dispersed()
    # The noise of the law is that of a model of the planet, not of these data.
    one = law(sky, obs, [visit])
    [[frame]] = world.frames_of(sky, obs, [visit])
    response = source_response(sky, obs, visit, planet=0)
    spectrum = measure_spectrum(
        one.pixels,
        frame.data[None],
        frame.status[None],
        [response],
        name="a",
        edges_nm=EDGES,
    )
    [measured] = spectrum.measurements
    factor = measured.factor
    belief = factor.gaussian()
    errors = np.sqrt(np.sum(np.asarray(belief.root) ** 2, axis=1))
    truth = FLUX
    assert np.all(errors < 0.3 * truth)
    np.testing.assert_allclose((belief.mean - truth) / errors, 0, atol=4.0)

    names = factor.names
    posterior = StarLikelihood(
        factor=factor,
        validity=Validity(
            {name: (-1e6, 1e6) for name in names},
            seen_fixed=True,
            misfit_included=True,
        ),
        parents=list(measured.parents),
    )

    def score(values):
        found = posterior.evidence(
            shared=dict(zip(names, values, strict=True)), min_draws=1, max_khat=jnp.inf
        )
        assert not is_unknown(found.status)
        return float(found.log_prob)

    best = np.asarray(belief.mean)
    worse = best + np.array([errors[0], 0, 0])
    precision = np.linalg.inv(np.asarray(belief.root) @ np.asarray(belief.root).T)
    np.testing.assert_allclose(
        score(best) - score(worse), 0.5 * errors[0] ** 2 * precision[0, 0], rtol=1e-6
    )
