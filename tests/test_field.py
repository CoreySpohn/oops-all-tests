"""Stars and galaxies behind the target, through every kind of optic.

The truth is the bare optic of the libraries at places and wavelengths that are worked
out here. The target stands still and the telescope is at the barycenter of the solar
system, so what is behind it stays where it is put.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
import test_filter as filtered
from coronagraphoto.exposure import prepare
from coronagraphoto.observation import COMPONENTS, collect
from hwoutils.status import SOURCE_LEFT_OUT
from optixstuff.light import Image
from orbix.testing import FixedObserver
from scipy.special import gammainc
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar
from test_instruments import live_optic, write_spots
from yippy import open_yip
from yippy.table import TableOptics

FIELD = COMPONENTS.index("field")
ROLL_DEG = 20.0


def behind(scene, **field):
    """The same target with a field, a place on the sky and no motion."""
    names = ("ra_deg", "dec_deg", "pm_east_mas_per_yr", "pm_north_mas_per_yr")
    frame = replace(
        scene.sky_frame, epoch=world.Epoch(2466154.5), **dict.fromkeys(names, 0.0)
    )
    return eqx.tree_at(
        lambda s: (s.dynamics.frame, *(getattr(s, name) for name in field)),
        scene,
        (frame, *field.values()),
        is_leaf=lambda x: x is None,
    )


def seen_from_the_middle(obs):
    """The observatory with its telescope at the barycenter of the solar system."""
    where = FixedObserver(jnp.zeros(3))
    return replace(obs, telescope=replace(obs.telescope, observer=where))


def by_hand(ready, points, light, nm, electrons):
    """Charge of points east and north of the target, each a share of the light."""
    optics, detector = ready.instrument.optics, ready.detector
    cells, roll = detector.cells(), np.radians(ROLL_DEG)
    east, north = np.asarray(points).T
    x = -east * np.cos(roll) + north * np.sin(roll)
    y = east * np.sin(roll) + north * np.cos(roll)

    def one(place):
        image = optics.columns(place, None, jnp.asarray(nm), cells)
        return image.weigh("node", jnp.asarray(electrons))

    @eqx.filter_jit
    def together(xy):
        kind = eqx.filter_eval_shape(one, xy[0])
        images = jax.lax.map(lambda at: one(at).data, xy)
        total = jnp.tensordot(jnp.asarray(light), images, 1)
        words = jnp.zeros(total.shape, jnp.int32)
        return detector.gather(
            Image(total, words, cells, (), "density", kind.cutoff)
        ).data

    return np.asarray(together(jnp.stack((x, y), axis=-1)))


@pytest.fixture(scope="module", params=["vortex", "table"])
def optic(request, tmp_path_factory):
    """Two optics: one that propagates, and a delivered package.

    With each go the bound of a galaxy over its peak, its place and its radius in
    lambda/D. The package takes extended light from within 2.2 lambda/D only.
    """
    if request.param == "vortex":
        return live_optic(), 2e-4, (2.0, 1.0), 0.35
    folder = write_spots(tmp_path_factory.mktemp("spots"), reach=10)
    return TableOptics(open_yip(folder).prepare()), 1e-3, (1.0, 0.5), 0.2


def test_a_star_and_a_galaxy_are_those_of_the_bare_optic(optic):
    """Fails if an optic sees the field at another place, turn, size or light."""
    optics, bound, place, radius = optic
    obs = seen_from_the_middle(world.observatory(optics, sigma_nm=0.0))
    place = np.array(place) * world.LOD
    sky = world.scene(contrast=(0.0,), zodi=0.0)
    where = dict(east_arcsec=place[:1], north_arcsec=place[1:])
    star = FieldSources.from_sources(**where, spectra=[FlatStar(4.0)])
    radius, ratio = radius * world.LOD, 0.6
    galaxy = FieldGalaxies.from_galaxies(
        **where,
        half_light_radius_arcsec=radius,
        axis_ratio=ratio,
        position_angle_deg=40.0,
        spectra=[FlatStar(4.0)],
    )
    visit = world.visit(roll=ROLL_DEG)
    nm = np.linspace(500.0, 520.0, 81)[1::2]
    if not optics.varies_with_wavelength:
        nm = np.array([510.0])
    shares, w = np.polynomial.legendre.leggauss(24)
    radii = np.geomspace(1e-9, 1e3, 40001)
    inside = gammainc(2.0, 1.6783469900166605 * radii)
    radii = radius * np.interp((shares + 1) / 2, inside, radii)
    turn, angle = np.arange(16) * 2 * np.pi / 16, np.radians(40.0)
    along, across = np.outer(radii, np.cos(turn)), ratio * np.outer(radii, np.sin(turn))
    east = place[0] + along * np.sin(angle) - across * np.cos(angle)
    north = place[1] + along * np.cos(angle) + across * np.sin(angle)
    ring = np.stack((east.ravel(), north.ravel()), axis=-1)

    for field, points, light in (
        ({"field_sources": star}, place[None], np.ones(1)),
        ({"field_galaxies": galaxy}, ring, np.repeat(w / 2 / 16, 16)),
    ):
        ready = prepare({"a": behind(sky, **field)}, obs, visit)
        got = np.asarray(collect(ready).charge.data[FIELD])
        area = float(ready.instrument.collecting_area_m2(ready.telescope))
        electrons = 4.0 * area * 0.5 * 0.8 * 1000.0 * 20.0 / nm.size
        want = by_hand(ready, points, light, nm, np.full(nm.size, electrons))
        exact = bound if points is ring else 1e-5
        np.testing.assert_allclose(got, want, rtol=0, atol=exact * want.max())


def test_a_galaxy_beyond_the_room_of_a_table_is_marked(tmp_path):
    """Fails if a package that takes extended light from close by hides that."""
    optics = TableOptics(open_yip(write_spots(tmp_path)).prepare())
    obs = seen_from_the_middle(world.observatory(optics, sigma_nm=0.0))
    galaxy = FieldGalaxies.from_galaxies(
        east_arcsec=[3.0 * world.LOD],
        north_arcsec=[0.0],
        half_light_radius_arcsec=0.3 * world.LOD,
        spectra=[FlatStar(4.0)],
    )
    sky = world.scene(contrast=(0.0,), dust=0.0, zodi=0.0)
    ready = prepare({"a": behind(sky, field_galaxies=galaxy)}, obs, world.visit())
    charge = collect(ready).charge
    x, y = ready.detector.charge_grid.coordinates()
    core = np.hypot(np.asarray(x) + 3.0 * world.LOD, np.asarray(y)) < world.LOD
    assert core.sum() > 10 and np.all(charge.status[FIELD][core] & SOURCE_LEFT_OUT)


def test_a_star_with_lines_behind_a_filter_with_ripples():
    """Fails if the light of a field star is read at the nodes and not over the band.

    The star and the filter of ``made_up_light``, in 200 strips of the band.
    """
    alone = filtered.scene()
    place = np.array([-2.0, 1.5]) * filtered.LOD
    spectrum = eqx.tree_at(lambda s: s.flux_scale, alone.star, jnp.asarray(1e-3))
    star = FieldSources.from_sources(
        east_arcsec=place[:1], north_arcsec=place[1:], spectra=[spectrum]
    )
    obs = seen_from_the_middle(filtered.observatory(filtered.toy()))
    sky = {"a": behind(alone, field_sources=star)}
    ready = prepare(sky, obs, world.visit(roll=ROLL_DEG))
    electrons, nm = filtered.strips(False)
    want = by_hand(ready, place[None], np.ones(1), nm, 1e-3 * electrons)
    got = np.asarray(collect(ready).charge.data[FIELD])
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-4 * want.max())
    np.testing.assert_allclose(got.sum(), want.sum(), rtol=1e-4)
