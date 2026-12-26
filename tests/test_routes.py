"""Every route from a sky to numbers must see the same light and the same hardware.

The routes are the mean record (``expected``), the law of a visit, a frame of the
camera (``simulate``), the counts in an aperture and published numbers. A route may
refuse an effect.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from chargedup import ChargeResponse
from coronagraphoto.aperture_counts import (
    reduce_to_apertures,
)
from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect, expected, read
from coronagraphoto.visit import law
from hwoutils.status import BLUR_LEFT_OUT, is_unknown
from jaxedith import PublishedCoronagraph, counts
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import Pose

SKY = {"a": world.scene()}
ONE = {"a": world.scene(contrast=(2e-3,))}
FRAME = Frame(510.0, world.DIAMETER_M, "circumscribed")
CIRCLE = Circular(0.7)
# The first planet is east of the star, which is left on the detector.
PLACE = np.array([-2.5 * world.LOD, 0.0])
# The optical axis of a grid is given in its own pixels.
STEP = world.PIXEL / 8
TABLE = PixelGrid.regular(
    (9, 9), STEP, "arcsec", center=tuple(4 - PLACE / STEP), frame=FRAME
)
EVEN = 1 + 0.02 * np.sin(np.arange(world.NPIX**2).reshape(world.NPIX, -1))


def install(**parts):
    """An observatory without drift, with something installed in its pixels."""
    parts = {"flat": np.ones((world.NPIX,) * 2), **parts}
    pose = parts.pop("pose", (0.0, 0.0))
    kind = parts.pop("kind", "plain")
    if kind == "coupled":
        parts.pop("flat")
    return world.observatory(
        detector=world.chip(kind, **parts), pose=Pose(jnp.asarray(pose)), sigma_nm=0.0
    )


BASE = install()
EFFECTS = {
    "dark current": {"dark_current_e_per_pixel_s": 0.2},
    "read noise": {"read_noise_e_rms": 6.0},
    "clock charge": {"clock_induced_charge_e_per_pixel_frame": 0.5},
    "quantum efficiency": {"qe": 0.4},
    "charge survival": {"survival_fraction": 0.5},
    "flat field": {"flat": EVEN / EVEN.mean()},
    "electronic offset": {"offset_e": 30.0},
    "place of the detector": {"pose": (0.3 * world.PIXEL, -0.2 * world.PIXEL)},
    "pixel coupling": {"kind": "coupled"},
    "charge diffusion": {
        "response": ChargeResponse(4.0, max_sigma_um=4.0),
        "pixel_pitch_um": (10.0, 10.0),
    },
    "ramp readout": {"kind": "ramp"},
}


def by_image(obs):
    ready = prepare(SKY, obs, world.visit())
    charge = collect(ready).charge
    total = charge.data.sum(0)
    return read(ready, charge).data, ready.detector.variance(total, ready.plan)


def by_law(obs):
    pixels = law(SKY, obs, [world.visit()]).pixels
    return pixels.center, pixels.variance


def by_camera(obs):
    [frame] = simulate(SKY, obs, [world.visit()], jax.random.key(0), windows=1)
    return (frame.data,)


def by_counts(obs):
    ready = prepare(SKY, obs, world.visit())
    table = reduce_to_apertures(ready, CIRCLE, TABLE)
    found, _ = world.counts_of(SKY, obs, world.visit(), table)
    assert not is_unknown(found.status) and np.all(np.asarray(found.response) > 0)
    return found.background, found.response, found.read


DESIGN = PublishedCoronagraph(
    separation_lod=[2.0, 3.0],
    core_throughput=0.3,
    core_area_lod2=1.5,
    sky_transmission=0.6,
    intensity_lod2=1e-6,
    diameter_m=world.DIAMETER_M,
    basis="round numbers",
)


def by_published(obs):
    """Numbers of a paper on the same hardware, at the place of the planet."""
    imager = obs.instruments["cam"]
    # A detector that is not moved has no place of its own.
    pose = imager.pose if np.any(np.asarray(imager.pose.shift_arcsec)) else None
    imager = replace(imager, optics=DESIGN, pose=pose)
    obs = replace(obs, instruments={"cam": imager})
    ready = prepare(SKY, obs, world.visit())
    # The sky is read east of the star, which the detector shows on the left.
    here = counts(ready, -PLACE, world.alone("a test"))
    if int(here.status) & BLUR_LEFT_OUT:
        raise ValueError(
            "marked: the numbers leave out how the detector spreads charge"
        )
    assert not is_unknown(here.status)
    return here.background, here.response, here.read


ROUTES = {
    "image": by_image,
    "law": by_law,
    "camera": by_camera,
    "counts": by_counts,
    "published": by_published,
}
# A count is of light above the background, which an offset does not move.
UNAFFECTED = {("electronic offset", r) for r in ("counts", "published")}


@pytest.fixture(scope="module")
def before():
    """Each route once on the hardware without the effect."""
    found = {}

    def of(route):
        if route not in found:
            found[route] = [np.asarray(a) for a in ROUTES[route](BASE)]
        return found[route]

    return of


@pytest.mark.parametrize(
    "effect, route",
    [(e, r) for e in EFFECTS for r in ROUTES if (e, r) not in UNAFFECTED],
)
def test_an_installed_effect_is_seen_or_refused(before, effect, route):
    """Fails if a route gives the same numbers with and without an effect."""
    obs = install(**EFFECTS[effect])
    try:
        after = ROUTES[route](obs)
    except (ValueError, TypeError, NotImplementedError) as refusal:
        print("refused:", effect, route, str(refusal)[:80])
        return
    shift = max(
        np.inf
        if a.shape != b.shape
        else float(np.abs(np.asarray(a) - b).max() / np.abs(b).max())
        for a, b in zip(after, before(route), strict=True)
    )
    assert shift > 1e-6, f"{route} gives the same answer with and without {effect}"


def test_the_law_takes_coupled_pixels():
    law(SKY, install(kind="coupled"), [world.visit()])


def test_charge_diffusion_spreads_light_and_keeps_it():
    """Fails if diffusion makes or loses charge, or does nothing to a sharp image."""
    sharp, spread = (
        np.asarray(expected(ONE, obs, world.visit())[1].charge.data[1])
        for obs in (BASE, install(**EFFECTS["charge diffusion"]))
    )
    # The planet is near an edge, over which more charge leaves than comes in.
    np.testing.assert_allclose(spread.sum(), sharp.sum(), rtol=2e-2)
    assert spread.max() < 0.999 * sharp.max()


def test_the_counts_in_an_aperture_are_the_sum_of_the_image():
    """Fails if the table, its interpolation or its place differs from the image.

    The planet stands where the sky puts it: 2.5 lambda/D east, which is to the left.
    """
    weights = world.share_in_circle(PLACE, 0.7 * world.LOD)
    ready = prepare(ONE, BASE, world.visit())
    table = reduce_to_apertures(ready, CIRCLE, TABLE)
    found, flux = world.counts_of(ONE, BASE, world.visit(), table)
    signal, _ = found.moments(flux, found.live_time_s)
    image = np.asarray(collect(ready).charge.data)
    np.testing.assert_allclose(signal, (weights * image[1]).sum(), rtol=1e-2)
    star = found.background[0, 0]
    np.testing.assert_allclose(star, (weights * image[0]).sum(), rtol=1e-2)


@pytest.mark.parametrize("roll_deg", [0.0, 25.0])
def test_the_background_is_read_at_the_place_of_the_planet(roll_deg):
    """Fails if the counts look at another side of the star than the image does.

    The planet is north-east of the star and a neighbor five times as bright is
    south-east of it, so a place turned over or not rolled finds the neighbor's light.
    """
    node = np.radians(-45.0)
    pair = {"a": world.scene(contrast=(2e-3, 1e-2), node_rad=node)}
    alone = {"a": world.scene(contrast=(2e-3,), node_rad=node)}
    angle = np.radians(45.0 - roll_deg)
    place = 2.5 * world.LOD * np.array([-np.sin(angle), np.cos(angle)])
    lattice = PixelGrid.regular(
        (9, 9), STEP, "arcsec", center=tuple(4 - place / STEP), frame=FRAME
    )
    visit = world.visit(roll=roll_deg)
    ready = prepare(pair, BASE, visit)
    found, _ = world.counts_of(
        pair, BASE, visit, reduce_to_apertures(ready, CIRCLE, lattice)
    )
    image = np.array(collect(ready).charge.data)
    image[1] -= np.asarray(collect(prepare(alone, BASE, visit)).charge.data[1])
    weights = world.share_in_circle(place, 0.7 * world.LOD)
    np.testing.assert_allclose(
        found.background[0, :4], (weights * image[:4]).sum((1, 2)), rtol=2e-2
    )


# Why a number of the sky or the observatory may leave the record and its variance alone.
LISTED = {
    "Rp_Rearth": "the planet's brightness is given as a contrast",
    "Ag": "the planet's brightness is given as a contrast",
    "midplane": "the dust disk is seen as delivered at this order",
    "gain_e_per_dn": "electrons are recorded, not data numbers",
    "mass": "the orbits are given by size, so a mass moves nothing at one time",
    "ra_deg": "nothing in this sky depends on where it is on the celestial sphere",
    "dec_deg": "as ra_deg",
    "pm_": "as ra_deg",
}


def test_every_number_reaches_the_record():
    """Fails if a number that a fit may move changes neither the record nor its noise.

    One exposure that starts a month after the epoch, on a flat that is not even.
    """
    obs = install(flat=EVEN / EVEN.mean(), pose=(0.001, -0.002))
    visit = world.visit(start_s=2.6e6, roll=20.0)
    live, rest = eqx.partition((SKY["a"], obs, visit), eqx.is_inexact_array)
    weights = jax.random.normal(jax.random.key(0), (2, world.NPIX, world.NPIX))

    @eqx.filter_jit
    def mix(live):
        scene, obs, visit = eqx.combine(live, rest)
        ready = prepare({"a": scene}, obs, visit)
        charge = collect(ready).charge
        total = charge.data.sum(0)
        return jnp.sum(weights[0] * read(ready, charge).data) + jnp.sum(
            weights[1] * ready.detector.variance(total, ready.plan)
        )

    slopes = eqx.filter_grad(mix)(live)
    leaves = jax.tree_util.tree_leaves_with_path(slopes)
    bad = {
        jax.tree_util.keystr(path)
        for path, x in leaves
        if x.size and (not np.any(x) or not np.all(np.isfinite(x)))
    }
    print(sorted(bad))
    assert not sorted(n for n in bad if not any(part in n for part in LISTED))


def test_a_setting_holds_for_the_exposures_that_name_it():
    """Fails if a setting is dropped, leaks, or does not carry a derivative."""
    obs = BASE.with_setting(
        "warm", lambda o: o.detectors["chip"].hardware.dark_current_e_per_pixel_s, 0.5
    )
    plain, warm = world.visit(), world.visit(settings=("warm",))
    a, b = (np.asarray(expected(SKY, obs, v)[0].data) for v in (plain, warm))
    np.testing.assert_allclose(b - a, (0.5 - 0.02) * 1000.0, rtol=1e-9)

    def total(obs, visit):
        return expected(SKY, obs, visit)[0].data.sum()

    slope = eqx.filter_grad(total)(obs, warm)
    dark = "dark_current_e_per_pixel_s"
    np.testing.assert_allclose(
        getattr(slope.settings["warm"].detectors["chip"].hardware, dark),
        1000.0 * world.NPIX**2,
    )
    assert not np.any(getattr(slope.detectors["chip"].hardware, dark))
