"""Visits one after the other, and a detector that counts.

Exposures must not share noise. A counting detector has a camera and a law of one
read, and the law of a visit holds its moments.
"""

import numpy as np
import pytest
import small_world as world
from coronagraphoto.exposure import check_exposures, prepare
from coronagraphoto.observation import collect, expected

SKY = {"a": world.scene()}


def observatory(sigma_nm=0.0):
    return world.observatory(sigma_nm=sigma_nm)


def noise_of(obs, frames, exposures):
    """What a frame holds beyond the mean record of a telescope that holds still."""
    return [
        np.asarray(f.data - expected(SKY, obs, e)[0].data)
        for f, e in zip(frames, exposures, strict=True)
    ]


ALIKE = (world.visit("one", 0.0), world.visit("two", 1100.0))


def test_two_visits_of_one_call_have_different_noise():
    """Fails if exposures share their draws."""
    obs = observatory()
    first, second = noise_of(obs, world.frames_of(SKY, obs, ALIKE, windows=4)[0], ALIKE)
    assert np.abs(np.corrcoef(first.ravel(), second.ravel())[0, 1]) < 0.25


@pytest.mark.parametrize(
    "second, words",
    [(world.visit("one", 2000.0), "identity"), (world.visit("two", 500.0), "overlap")],
)
def test_two_exposures_that_cannot_both_be_taken_are_refused(second, words):
    """Fails if one detector takes two exposures at once, or a name stands for two."""
    obs = observatory()
    both = [world.visit("one", 0.0), second]
    with pytest.raises(Exception, match=words):
        check_exposures(SKY, obs, both)


def low_light(sigma_nm=0.0):
    """A counting detector at about 0.1 electrons per pixel and frame."""
    sky = {"a": world.scene(star=0.2, dust=300.0, zodi=0.3)}
    obs = world.observatory(
        detector=world.chip("counting", dark_current_e_per_pixel_s=1e-4),
        sigma_nm=sigma_nm,
    )
    return sky, obs, world.visit()


def test_counted_frames_scatter_as_their_law_says():
    """Fails if the camera of a counting detector and its law differ.

    Outside the libraries: an electron passes a threshold of 0.3 of the mean gain with
    the chance exp(-0.3) = 0.741 (Basden et al. 2003, MNRAS 345, 985), so a frame of
    faint light counts that share of its electrons.
    """
    sky, obs, visit = low_light()
    ready = prepare(sky, obs, visit)
    charge = collect(ready).charge.data.sum(0)
    detector, plan = ready.detector, ready.plan
    mean = np.asarray(detector.read_out(charge, plan))
    variance = np.asarray(detector.variance(charge, plan))
    drawn = world.frames_of(sky, obs, [visit], 300)
    data = np.stack([np.asarray(f.data) for [f] in drawn])
    assert np.all(data == np.round(data))
    pulls = (data.mean(0) - mean) / np.sqrt(variance / len(data))
    assert abs(pulls.mean()) < 4 / np.sqrt(pulls.size)
    np.testing.assert_allclose((data.var(0, ddof=1) / variance).mean(), 1, rtol=0.05)
    electrons = np.asarray(charge + detector.dark_charge(plan)) / int(plan.n_frames)
    faint = electrons < 0.1
    assert faint.sum() > 100
    share = mean[faint] / int(plan.n_frames) / electrons[faint]
    np.testing.assert_allclose(share, np.exp(-0.3), rtol=0.08)
    read = detector.law(charge, plan, 0)
    scored = read.given(data[:1], np.zeros(data[:1].shape, np.int32))
    assert np.isfinite(scored.log_prob)
