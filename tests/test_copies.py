"""One fact stated in two places: copies that differ are refused or marked.

Left out: the radius of a planet beside a tabulated brightness and the distance of a
star beside its spectrum, which the models define so.
"""

import math

import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from coronagraphoto.aperture_counts import collect_background, reduce_to_apertures
from coronagraphoto.exposure import prepare
from coronagraphoto.observation import collect
from hwoutils.status import is_unknown
from optixstuff import Pointing
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Band
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from priorities import Gaussian
from skyscapes.scene import LeinertZodi

SKY = {"a": world.scene()}
BASE = world.observatory(sigma_nm=0.0)


def table_of(obs):
    lattice = PixelGrid.regular(
        (41, 41),
        world.LOD / 4,
        "arcsec",
        frame=Frame(510.0, world.DIAMETER_M, "circumscribed"),
    )
    ready = prepare(SKY, obs, world.visit())
    return reduce_to_apertures(ready, Circular(0.7), lattice)


def counts_with(table):
    around = collect_background(prepare(SKY, BASE, world.visit()), 0)
    return around.counts(table, around.offset_arcsec, world.alone("a test"))


@pytest.mark.parametrize(
    "other",
    [
        {"optics": world.toy(stop=0.4)},
        {"optics": world.toy(wavefront_nm=(30.0, 4.0, 6.0))},
        {"detector": world.chip(pixel_scale_arcsec=world.PIXEL / 2, npix=31)},
    ],
    ids=["stop", "wavefront", "pixels"],
)
def test_a_table_of_another_instrument_is_refused(other):
    table = table_of(world.observatory(sigma_nm=0.0, **other))
    try:
        found = counts_with(table)
    except ValueError:
        return
    assert is_unknown(found.status)


def test_a_table_for_other_wavelengths_is_refused():
    rule = BandRule.from_band(Band(504.0, 520.0), order=1)
    table = table_of(world.observatory(sigma_nm=0.0, rule=rule))
    with pytest.raises(ValueError, match="other wavelengths"):
        counts_with(table)


def test_a_band_beyond_that_of_the_optic_is_refused():
    with pytest.raises(ValueError, match="outside the optic.s band"):
        world.observatory(sigma_nm=0.0, band=Band(520.0, 560.0))


def test_a_local_sky_that_depends_on_the_date_needs_one():
    from skyscapes.physical_model import LambertianPhysicalModel
    from skyscapes.scene import FlatStar, Planet, Scene

    with pytest.raises(Exception, match="no date"):
        scene = Scene.from_classical(
            FlatStar(2e3, 0.0),
            Planet(jnp.ones(1), LambertianPhysicalModel(jnp.full(1, 0.3))),
            star_mass_Msun=1.0,
            planet_mass_Msun=0.0,
            dist_pc=world.DIST_PC,
            a_AU=jnp.asarray(world.AXES_AU[:1]),
            e=0.0,
            i_rad=0.0,
            W_rad=0.0,
            w_rad=0.0,
            M0_rad=0.0,
            ra_deg=200.0,
            dec_deg=10.0,
            local_zodi=LeinertZodi(),
            dust_free=True,
        )
        collect(prepare({"a": scene}, BASE, world.visit()))


# -- a pupil of samples -------------------------------------------------------

PUPIL = PixelGrid.pupil(32)
X, Y = PUPIL.coordinates()
X, Y = jnp.broadcast_arrays(X, Y)


def disk(radius):
    r = jnp.hypot(X, Y)
    return (1 / (1 + jnp.exp(-96 * (radius - r)))) * (r < 0.5)


def live(tilt_nm=0.0):
    """A clear pupil and a soft stop, with a static tilt of the telescope."""
    lit = Field(disk(0.47).astype(complex), PUPIL, PlaneKind.PUPIL)
    stop = Stage("stop", SampledOptic(disk(0.4), PUPIL, PlaneKind.PUPIL))
    modes = ModeBasis(
        jnp.stack([X, Y]), jnp.array([tilt_nm, 0.0]), names=("tip", "tilt")
    )
    return LiveOptics(
        lit, OpticalPath((stop,)), world.BAND, world.DIAMETER_M, modes=modes
    )


def test_an_area_larger_than_the_pupil_of_the_optic_is_refused():
    open_m2 = float(jnp.sum(disk(0.47) ** 2)) * (world.DIAMETER_M / 32) ** 2
    try:
        obs = world.observatory(live(), area=10 * open_m2, sigma_nm=0.0)
        collected = collect(prepare(SKY, obs, world.visit()))
    except ValueError:
        return
    assert np.all(is_unknown(collected.charge.status))


def test_one_motion_in_three_forms_is_one_motion():
    """Fails if a pointing, a drift and a tilt in the optic move light differently."""
    nm = math.radians(10e-3 / 3600) * world.DIAMETER_M * 1e9
    obs, tilted = (world.observatory(live(t), sigma_nm=0.0) for t in (0.0, nm))

    def light(observatory, wavefront=None, **pointing):
        ready = prepare(SKY, observatory, world.visit(**pointing))
        return np.asarray(collect(ready, wavefront).charge.data[:2])

    still = light(obs)
    pointed = light(obs, pointing=Pointing(0.0, [10.0, 0.0]))
    drifted = light(obs, Wavefront(("tip",), jnp.array([nm])))
    for other in (drifted, light(tilted)):
        for part in (0, 1):
            moved = np.abs(still[part] - pointed[part]).max()
            np.testing.assert_allclose(
                other[part], pointed[part], rtol=0, atol=1e-6 * moved
            )


# -- what moves the telescope, and the counts ---------------------------------


@pytest.mark.parametrize(
    "observatory,exposure",
    [
        ({"sigma_nm": 20.0}, {}),
        (
            {"sigma_nm": 0.0},
            {
                "slew_kick_nm": Gaussian(
                    world.MODES, jnp.full(2, 25.0), jnp.zeros((2, 0))
                )
            },
        ),
    ],
    ids=["drift", "slew"],
)
def test_what_moves_the_telescope_reaches_the_counts_or_is_said(observatory, exposure):
    try:
        table = table_of(BASE)
        still, moved = (
            world.counts_of(SKY, world.observatory(**kind), world.visit(**part), table)[
                0
            ]
            for kind, part in ((dict(sigma_nm=0.0), {}), (observatory, exposure))
        )
    except ValueError:
        return
    change = np.abs(np.asarray(moved.background) - np.asarray(still.background))
    said = is_unknown(moved.status)
    assert said or change.max() > 1e-6 * np.abs(still.background).max()
