"""What the light has to satisfy whatever the optic: sums, turns, marks."""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import small_world as world
from coronagraphoto.aperture_counts import (
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import for_each, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observation import COMPONENTS, collect, expected, read
from coronagraphoto.visit import law
from hwoutils.status import PIXEL_UNKNOWN, SOURCE_LEFT_OUT, is_unknown
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid

SKY = {"a": world.scene()}
OBS = world.observatory()


@eqx.filter_jit
def charge(ready):
    """Electrons by component, shape (4, y, x), one program for every test here."""
    return collect(ready).charge.data


def light(scene=None, obs=OBS, **parts):
    """The charge of one exposure of one sky."""
    sky = SKY if scene is None else {"a": scene}
    return np.asarray(charge(prepare(sky, obs, world.visit(**parts))))


def close(a, b, rel=1e-10):
    np.testing.assert_allclose(a, b, rtol=0, atol=rel * np.abs(b).max())


def test_the_record_is_the_sum_of_its_parts():
    """Fails if a component is lost or counted twice between the light and the read."""
    ready = prepare(SKY, OBS, world.visit())
    collected = collect(ready)
    detector, plan = ready.detector, ready.plan
    total = collected.charge.data.sum(0)
    close(read(ready, collected.charge).data, detector.read_out(total, plan))
    without = light(world.scene(dust=0.0, zodi=0.0))
    close(without[:2], light()[:2])
    assert np.all(without[3] == 0)
    assert np.abs(without[2]).max() == 0


def test_two_planets_give_the_sum_of_each_alone_in_either_order():
    """Fails if planets share a place, or if the order of the sky changes the image."""
    both = light()[1]
    one = world.scene(contrast=(2e-3, 0.0))
    two = world.scene(contrast=(0.0, 1e-3))
    close(both, light(one)[1] + light(two)[1])
    assert both.sum() > 0


def test_twice_the_star_gives_twice_its_light_and_not_more_local_sky():
    """Fails if a component follows the wrong source."""
    once, twice = light(), light(world.scene(star=4e3))
    close(twice[:3], 2 * once[:3], rel=1e-9)
    close(twice[3], once[3])


def test_sky_and_telescope_turned_together_give_the_same_image():
    """Fails on a sign between the roll of the telescope and the angles of the sky.

    The turn of the sky is that of the node of the orbit, which moves a planet of an
    orbit seen face on from north toward east, as the roll does.
    """
    turned = world.scene(node_rad=math.radians(40.0))
    close(light(turned, roll=40.0)[1], light()[1], rel=1e-9)
    assert np.abs(light(turned)[1] - light()[1]).max() > 0.1 * light()[1].max()


def test_an_even_sky_gives_the_light_of_the_closed_form():
    """Fails on a factor in the area, the throughput, the yield, a pixel or a unit.

    Outside the libraries: an even sky of surface brightness B (photons/s/m^2/nm per
    square arcsec) behind a mask ``(1 - cos(2 pi x / P)) / 2`` and a stop of relative
    size s is, on the detector, the mask squared blurred by the stop. Each cosine of
    the mask squared is damped by the overlap of two discs displaced by its frequency.
    """
    zodi, area, throughput, qe, stop = 3.0, 28.0, 0.5, 0.8, 0.6
    band = world.BAND.high_nm - world.BAND.low_nm
    flat_sky = zodi * world.PIXEL**2 * area * throughput * qe * band * 1000.0 * stop**2
    x = (np.arange(world.NPIX) - (world.NPIX - 1) / 2) * world.PIXEL

    def overlap(d):
        return 2 / np.pi * (np.arccos(d) - d * np.sqrt(1 - d**2))

    shift = world.LOD / world.PERIOD / stop
    wave, smear = 2 * np.pi / world.PERIOD, np.sinc(world.PIXEL / world.PERIOD)
    row = (
        3 / 8
        - 0.5 * overlap(shift) * smear * np.cos(wave * x)
        + 0.125
        * overlap(2 * shift)
        * np.sinc(2 * world.PIXEL / world.PERIOD)
        * np.cos(2 * wave * x)
    )
    found = light()[3]
    # East is to the left, and the mask is even, so both ways read the same. The
    # optic sums the sky on cells and lambda grows over the band: 0.5 percent.
    np.testing.assert_allclose(
        found, flat_sky * np.tile(row, (world.NPIX, 1)), rtol=5e-3
    )


def test_plain_compiled_and_mapped_agree():
    """Fails if a transformation changes a result or a list of exposures mixes them."""
    ready = [
        prepare(SKY, OBS, world.visit(f"v{i}", 1100.0 * i, 30.0 * i)) for i in range(2)
    ]
    one_by_one = [np.asarray(charge(r)) for r in ready]
    together = for_each(lambda r: collect(r).charge.data, ready)
    mapped = jax.vmap(
        lambda s: collect(dataclasses.replace(ready[0], start_s=s)).charge.data
    )(jnp.array([0.0, 0.0]))
    for i in range(2):
        close(together[i], one_by_one[i])
    close(mapped[1], one_by_one[0])


def test_a_source_that_the_optics_cannot_place_is_left_out_and_said():
    """Fails if it is silently zero, or if it changes the light of the others."""
    far = world.scene(axes=(world.AXES_AU[0], 8.0 * world.LOD * world.DIST_PC))
    image, collected = expected({"a": far}, OBS, world.visit())
    assert np.all(np.asarray(image.status) & SOURCE_LEFT_OUT)
    assert np.all(np.asarray(collected.missing_e)[COMPONENTS.index("planets")] > 0)
    at = COMPONENTS.index("planets")
    close(collected.charge.data[at], light(world.scene(contrast=(2e-3, 0.0)))[at])


def test_the_counts_of_a_source_that_has_no_place_are_unknown():
    """Fails if an aperture count of a source beyond the optic is a number."""
    place = np.array([-8.0 * world.LOD, 0.0])
    step = world.PIXEL / 2
    lattice = PixelGrid.regular(
        (5, 5),
        step,
        "arcsec",
        center=tuple(2 - place / step),
        frame=Frame(510.0, world.DIAMETER_M, "circumscribed"),
    )
    far = {"a": world.scene(axes=(world.AXES_AU[0], 8.0 * world.LOD * world.DIST_PC))}
    ready = prepare(far, OBS, world.visit())
    around = collect_background(ready, 1)
    reduced = reduce_to_apertures(ready, Circular(0.7), lattice)
    found = around.counts(
        reduced,
        around.offset_arcsec,
        world.alone("a test"),
    )
    signal, variance = found.moments(around.flux, 1000.0)
    assert is_unknown(found.status) and np.isnan(signal) and np.isnan(variance)


def test_an_unknown_pixel_stays_unknown_in_the_data():
    """Fails if a word of the optic is lost on the way to a frame, a law or a score.

    A toy with a smaller ``order`` cannot place the outer pixels.
    """
    short = world.observatory(
        world.toy().__class__(
            world.BAND,
            world.DIAMETER_M,
            world.PERIOD,
            stop=0.6,
            order=24,
            wavefront_nm=jnp.asarray(world.STATIC_NM),
        ),
        sigma_nm=0.0,
    )
    visit = world.visit()
    image, _ = expected(SKY, short, visit)
    unknown = np.asarray(image.status) & PIXEL_UNKNOWN != 0
    assert 0 < unknown.sum() < unknown.size
    frames = simulate(SKY, short, [visit], jax.random.key(0), windows=1)
    one = law(SKY, short, [visit])
    for words in (frames[0].status, one.pixels.status[0]):
        np.testing.assert_array_equal(np.asarray(words) & PIXEL_UNKNOWN != 0, unknown)
    scored, _ = one.given(frames)
    # An unknown pixel is left out and the rest is scored.
    assert np.isfinite(scored.log_prob) and not is_unknown(scored.status)
    spoiled = [dataclasses.replace(frames[0], data=frames[0].data + 1e9 * unknown)]
    np.testing.assert_allclose(one.given(spoiled)[0].log_prob, scored.log_prob)
