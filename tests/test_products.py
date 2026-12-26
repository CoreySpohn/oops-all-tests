"""The products, on the toy: an exposure time, and counted frames in an aperture."""

import numpy as np
import small_world as world
from coronagraphoto.aperture_counts import (
    reduce_to_apertures,
)
from coronagraphoto.exposure import prepare
from coronagraphoto.observation import expected
from hwoutils.status import is_unknown
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid

SKY = {"a": world.scene()}

# -- an exposure time, and a counting detector in an aperture ----------------

PLACE = np.array([-2.5 * world.LOD, 0.0])


def lattice():
    step = world.PIXEL / 8
    frame = Frame(510.0, world.DIAMETER_M, "circumscribed")
    return PixelGrid.regular(
        (9, 9), step, "arcsec", center=tuple(4 - PLACE / step), frame=frame
    )


def in_aperture(sky, obs, visit, draws):
    """The counts of the aperture, and frames of the camera summed under it."""
    ready = prepare(sky["planet"], obs, visit)
    table = reduce_to_apertures(ready, Circular(0.7), lattice())
    found, flux = world.counts_of(sky["planet"], obs, visit, table)
    weights = world.share_in_circle(PLACE, 0.7 * world.LOD)
    empty = np.asarray(expected(sky["without"], obs, visit)[0].data)
    drawn = world.frames_of(sky["planet"], obs, [visit], draws)
    data = np.stack([np.asarray(f.data) for [f] in drawn])
    sums = ((data - empty) * np.asarray(weights)).sum((1, 2))
    return found, flux, sums


def pair(**parts):
    return {
        "planet": {"a": world.scene(contrast=(parts.pop("contrast"),), **parts)},
        "without": {"a": world.scene(contrast=(0.0,), **parts)},
    }


def test_a_detection_scatters_as_the_exposure_time_says():
    """Fails if the time to a signal to noise of 5 is not that of the camera's frames.

    300 frames fix the mean to 6 percent of the noise and the variance to 8 percent.
    """
    sky = pair(contrast=1e-5)
    obs = world.observatory(sigma_nm=0.0)
    visit = world.visit()
    ready = prepare(sky["planet"], obs, visit)
    table = reduce_to_apertures(ready, Circular(0.7), lattice())
    found, flux = world.counts_of(sky["planet"], obs, visit, table)
    needed = float(found.visit_time_s(flux, 5.0))
    assert 100.0 < needed < 1e7
    np.testing.assert_allclose(found.snr(flux, needed), 5.0, rtol=1e-9)
    visit = world.visit(frames=max(1, round(needed / world.FRAME_S)))
    found, flux, sums = in_aperture(sky, obs, visit, 300)
    mean, variance = found.moments(flux, found.live_time_s)
    assert abs(sums.mean() - mean) < 4 * np.sqrt(variance / len(sums)) + 0.01 * mean
    np.testing.assert_allclose(sums.var(ddof=1) / variance, 1.0, atol=0.25)


def test_the_counts_of_a_counting_detector_are_those_of_its_frames():
    """Fails if the aperture route takes counted frames for electrons.

    The planet gives under 0.1 electron in a pixel and frame: the route takes its
    light as faint, and counts about a third of that share too many.
    """
    sky = pair(contrast=0.002, star=0.2, zodi=0.3)
    chip = world.chip("counting", dark_current_e_per_pixel_s=1e-4)
    obs = world.observatory(detector=chip, sigma_nm=0.0)
    found, flux, sums = in_aperture(sky, obs, world.visit(frames=100), 100)
    mean, variance = found.moments(flux, found.live_time_s)
    assert abs(sums.mean() - mean) < 4 * np.sqrt(variance / len(sums)) + 0.03 * mean
    np.testing.assert_allclose(sums.var(ddof=1) / variance, 1.0, atol=0.5)


def test_the_variance_of_saturated_counts_is_not_negative():
    """Fails if more light on a full counting detector takes noise away from a sum."""
    sky = pair(contrast=0.05, star=0.2, zodi=0.3)
    obs = world.observatory(detector=world.chip("counting"), sigma_nm=0.0)
    visit = world.visit(frames=100)
    ready = prepare(sky["planet"], obs, visit)
    table = reduce_to_apertures(ready, Circular(0.7), lattice())
    found, flux = world.counts_of(sky["planet"], obs, visit, table)
    _, variance = found.moments(flux, found.live_time_s)
    assert is_unknown(found.status) or variance > 0
