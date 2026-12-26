"""What a survey reports about a visit follows from the light of the exposure time.

The count table of a report is written from the numbers of a paper, one separation at a
time, and is read by the report term of photomancy.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from coronagraphoto.exposure import prepare
from jaxedith import PublishedCoronagraph, counts
from optixstuff.spectral import Band, Quadrature, Resolution, Transmission
from photomancy import (
    CountRateTable,
    PrecomputedReportPredictor,
    ReportData,
    ReportRule,
    ReportTerm,
)
from skyscapes import light

SKY = {"a": world.scene()}
DESIGN = PublishedCoronagraph(
    separation_lod=[2.0, 2.5, 3.0],
    core_throughput=[0.2, 0.3, 0.35],
    core_area_lod2=1.5,
    sky_transmission=0.6,
    intensity_lod2=1e-6,
    diameter_m=world.DIAMETER_M,
    basis="round numbers",
)
KNOTS_LOD = np.array([2.0, 2.3, 2.5, 3.0])


def exposure_counts(angle_of):
    """The sums of one exposure at a place, and the light of the sky's sources."""
    ready = prepare(
        SKY, world.observatory(DESIGN, area=28.0, sigma_nm=0.0), world.visit()
    )
    seen = light.sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
    place = angle_of(seen.offset_arcsec[1])
    return counts(ready, place, world.alone("a test")), seen.flux


def report(limit=None):
    """A visit whose count table is computed from the published numbers."""
    rates = []
    for knot in KNOTS_LOD:
        here, flux = exposure_counts(lambda at: at / jnp.hypot(*at) * knot * world.LOD)
        # Electrons per second for a planet of the star's own flux.
        rates.append(here.response[0] @ flux[0] / here.live_time_s)
    band = Transmission.from_band(world.BAND)
    rule = Quadrature.build((Band(world.BAND.low_nm, world.BAND.high_nm),), band)
    table = CountRateTable(
        KNOTS_LOD[None, :] * world.LOD,
        jnp.stack(rates)[None, :],
        jnp.array([world.LOD]),
        rule,
        (band,),
        SKY["a"].epoch,
        Resolution.build((rule,), *SKY["a"].spectral_tables()),
    )
    live_s = world.FRAMES * world.FRAME_S
    spread = 60.0 if limit is None else limit
    rows = ReportData.planned(jnp.zeros(1), [live_s], [spread], [0])
    return ReportTerm(ReportRule(), rows, PrecomputedReportPredictor(table, 0))


def test_a_report_counts_the_light_of_the_published_numbers():
    here, flux = exposure_counts(lambda at: at)
    due = float(here.response[0] @ flux[1] / here.live_time_s)
    found = float(jnp.squeeze(report().predict(SKY["a"]).counts))
    assert found == pytest.approx(due * world.FRAMES * world.FRAME_S, rel=1e-3)


def test_detections_happen_as_often_as_predicted():
    """With the noise such that the planet is at threshold, half the visits see it."""
    threshold = 5.0
    counts_due = float(jnp.squeeze(report().predict(SKY["a"]).counts))
    term = report(limit=counts_due / threshold)
    seen = jax.vmap(lambda k: jnp.squeeze(term.draw(k, SKY["a"]).data.is_detected))(
        jax.random.split(jax.random.key(2), 4000)
    )
    assert float(seen.mean()) == pytest.approx(0.5, abs=5 * 0.5 / np.sqrt(4000))
