"""One planet and one star behind a filter: every route against one integral.

The filter has ripples, the star thousands of lines (``made_up_light``), the planet
absorption bands, and the detector's yield has a kink. The integral is made here with NumPy, from
the tables: the light of each of 200 strips of the band, and where in the strip it lies.
Only the image at one wavelength and the pixels are those of the libraries.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.aperture_counts import collect_background, reduce_to_apertures
from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect, expected, source_response
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import arcsec2rad
from jaxedith import PublishedCoronagraph, counts
from made_up_light import EDGES_NM, FILTER_NM, FLUX_JY, PASSED
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.disk import AYOExozodi
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import Planet, PrecomputedZodi, Scene, Star

BAND = Band(FILTER_NM[0], FILTER_NM[-1])
YIELD_NM, YIELD = np.array([2500.0, 3300.0, 4500.0]), np.array([0.9, 0.8, 0.3])
PLANET_NM = np.linspace(2900.0, 3940.0, 2081)
BANDS = [
    (3050, 6, 0.8),
    (3200, 15, 0.6),
    (3315, 4, 0.9),
    (3400, 25, 0.7),
    (3490, 3, 0.9),
]
CONTRAST = 1e-3 * np.prod(
    [1 - d * np.exp(-0.5 * ((PLANET_NM - c) / w) ** 2) for c, w, d in BANDS], axis=0
)
DIAMETER_M, AREA_M2, LIVE_S, NPIX = 6.0, 25.0, 1000.0, 16
LOD = math.degrees(BAND.center_nm * 1e-9 / DIAMETER_M) * 3600.0
PIXEL = 0.4 * LOD
PLANCK_J_S = 6.62607015e-34


def strips(contrast):
    """Electrons in 200 strips of the band with nothing lost, and their mean wavelength."""
    yields = YIELD_NM[1:-1]
    knots = np.concatenate([EDGES_NM, FILTER_NM, PLANET_NM, yields])
    cuts = np.linspace(BAND.low_nm, BAND.high_nm, 201)
    edges = np.unique(np.concatenate([knots, cuts]))
    edges = edges[(edges >= BAND.low_nm) & (edges <= BAND.high_nm)]
    unit, weight = np.polynomial.legendre.leggauss(4)
    half = np.diff(edges)[:, None] / 2
    nm = edges[:-1, None] + half * (unit + 1)
    middle = (EDGES_NM[1:] + EDGES_NM[:-1]) / 2
    photons = FLUX_JY * 1e-26 / (PLANCK_J_S * middle * 1e-9) * 1e-9
    light = photons[np.searchsorted(EDGES_NM, nm, side="right") - 1]
    light = light * np.interp(nm, FILTER_NM, PASSED) * np.interp(nm, YIELD_NM, YIELD)
    light = light * (np.interp(nm, PLANET_NM, CONTRAST) if contrast else 1.0)
    light = light * half * weight * AREA_M2 * LIVE_S
    where = np.searchsorted(cuts, nm, side="right") - 1
    total = np.bincount(where.ravel(), light.ravel(), 200)
    return total, np.bincount(where.ravel(), (light * nm).ravel(), 200) / total


def scene():
    """The sky, with gray dust."""
    star = Star(
        wavelengths_nm=EDGES_NM,
        times_d=jnp.zeros(1),
        flux_density_jy=FLUX_JY[:, None],
        held="bins",
    )
    model = GridPhysicalModel(
        PLANET_NM,
        [0.0, 180.0],
        CONTRAST[None, :, None] * jnp.ones((1, 1, 2)),
        held="linear",
    )
    return Scene.from_classical(
        star,
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([20.0 * LOD]),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=jnp.array([math.pi / 2]),
        disk=AYOExozodi(30.0, inner_radius_AU=0.3),
        local_zodi=PrecomputedZodi(
            [2800.0, 4000.0], jnp.full(2, 3.0 / arcsec2rad**2), held="linear"
        ),
    )


def observatory(optics):
    """The camera. Its rule says nothing about the filter."""
    chip = IntegratingDetector(
        Hardware(
            shape=(NPIX, NPIX),
            pixel_scale_arcsec=PIXEL,
            qe=None,
            qe_curve=(YIELD_NM, YIELD),
            read_noise_e_rms=1.0,
        ),
        2,
    )
    rule, gain = BandRule.from_band(BAND), Transmission(FILTER_NM, PASSED)
    camera = Instrument(optics, "chip", rule, gain)
    return Observatory(Telescope(AREA_M2), {"chip": chip}, {"cam": camera})


def toy():
    """A star that leaks through a wavefront error."""
    return ToyCoronagraph(
        BAND, DIAMETER_M, 8 * LOD, stop=0.6, order=40, wavefront_nm=[0.0, 40.0, 50.0]
    )


@pytest.fixture(scope="module")
def camera():
    """The exposure, and the pixels of star and planet from the integral."""
    sky, obs = {"a": scene()}, observatory(toy())
    ready = prepare(sky, obs, world.visit(target="a"))
    assert float(ready.plan.live_time_s) == LIVE_S
    seen = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
    optics, detector = ready.instrument.optics, ready.detector
    x, y = ready.pointing.detector_offsets_arcsec(*seen.offset_arcsec[1], -1)
    truth = []
    for contrast, at in ((False, (0.0, 0.0)), (True, (x, y))):
        electrons, nm = strips(contrast)

        def draw(node, at=jnp.asarray(at)):
            image = optics.columns(at, None, node[0][None], detector.cells())
            return detector.gather(image.weigh("node", node[1][None])).data

        images = jax.lax.map(draw, (jnp.asarray(nm), jnp.asarray(electrons)))
        truth.append(np.asarray(images.sum(axis=0)))
    return sky, obs, ready, seen, truth


def test_an_image_is_the_integral(camera):
    """Star and planet, pixel by pixel, to 1e-4 of the brightest pixel of each."""
    _, _, ready, _, truth = camera
    parts = np.asarray(collect(ready).charge.data)
    for part, want in zip(parts[:2], truth, strict=True):
        np.testing.assert_allclose(part, want, rtol=0, atol=1e-4 * want.max())
        np.testing.assert_allclose(part.sum(), want.sum(), rtol=1e-4)


def test_every_route_counts_the_same_planet(camera):
    """Response, law, frames, aperture and published numbers hold the integral.

    Frames are the mean of 400 draws without the star's light, within five of their
    errors. The published numbers take a core of 0.3 of the light at any wavelength.
    """
    sky, obs, ready, seen, truth = camera
    planet, exposure = truth[1], world.visit(target="a")
    peak = planet.max()
    found = source_response(sky, obs, exposure, planet=0)
    image = found.image.weigh("node", found.held).data
    np.testing.assert_allclose(image, planet, rtol=0, atol=1e-4 * peak)

    record, _ = expected(sky, obs, exposure)
    dark = jax.tree.map(lambda x: x, sky["a"])
    dark = {"a": world.eqx.tree_at(lambda s: s.valid, dark, jnp.zeros(1, bool))}
    empty, _ = expected(dark, obs, exposure)
    np.testing.assert_allclose(
        record.data - empty.data, planet, rtol=0, atol=1e-4 * peak
    )
    mean = law(sky, obs, [exposure]).pixels.center[0]
    np.testing.assert_allclose(mean, record.data, rtol=1e-9)

    keys = jax.random.split(jax.random.key(0), 400)
    drawn = jax.lax.map(lambda key: simulate(sky, obs, [exposure], key)[0].data, keys)
    whole = np.asarray(record.data).sum()
    totals = np.asarray(drawn).sum(axis=(1, 2))
    assert abs(totals.mean() - whole) < 5 * totals.std() / 20
    sky_light = np.asarray(empty.data).sum()
    np.testing.assert_allclose(whole - sky_light, planet.sum(), rtol=1e-4)

    lod = ready.instrument.optics.lod_arcsec(BAND.center_nm)
    places = PixelGrid.regular(
        (25, 25),
        lod / 4,
        "arcsec",
        frame=Frame(BAND.center_nm, DIAMETER_M, "circumscribed"),
    )
    table = reduce_to_apertures(ready, Circular(0.7), places)
    around = collect_background(ready, 0)
    here = around.counts(table, around.offset_arcsec, world.alone("a test"))
    x, y = ready.pointing.detector_offsets_arcsec(*seen.offset_arcsec[1], -1)
    share = world.share_in_circle((float(x), float(y)), 0.7 * lod, NPIX, PIXEL)
    counted = float(here.response[0] @ around.flux)
    np.testing.assert_allclose(counted, np.sum(share * planet), rtol=3e-3)


def test_published_numbers_count_the_same_light():
    """jaxedith against the integral: planet, star and gray dust, in one core."""
    design = PublishedCoronagraph(
        separation_lod=[1.0, 6.0],
        core_throughput=[0.3, 0.3],
        core_area_lod2=1.5,
        core_contrast=[1e-3, 1e-3],
        sky_transmission=0.6,
        diameter_m=DIAMETER_M,
        basis="a test",
    )
    sky = scene()
    ready = prepare({"a": sky}, observatory(design), world.visit(target="a"))
    seen = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
    here = counts(ready, seen.offset_arcsec[1], world.alone("a test"))
    star, planet = strips(False)[0].sum(), strips(True)[0].sum()
    np.testing.assert_allclose(here.response[0] @ seen.flux[1], 0.3 * planet, rtol=1e-5)
    np.testing.assert_allclose(here.background[0, 0], 0.3e-3 * star, rtol=1e-5)
    # Gray dust is a fixed share of the star at every wavelength.
    at = {"star": sky.star, "dist_pc": 10.0}
    at |= {"inclination_deg": 0.0, "position_angle_deg": 0.0}
    nm = jnp.array([3333.3])
    dust = sky.disk.photon_radiance_at(nm, 0.0, *seen.offset_arcsec[1], **at)
    share = float(dust[0] / sky.star.photon_flux_density(nm, 0.0, dist_pc=10.0)[0])
    core_sr = 1.5 * (BAND.center_nm * 1e-9 / DIAMETER_M) ** 2
    due = 0.6 * core_sr * share * star
    np.testing.assert_allclose(here.background[0, 2], due, rtol=1e-4)
