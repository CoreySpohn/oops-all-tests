"""One number from outside for each instrument and part, with its source.

The law and the camera share the optics, the detector and the sky, so a mistake in any
of them agrees with itself. The numbers here are not from the libraries. Others are in
the other files: the closed form of an even sky (``test_light``), the threshold
of a counting detector (``test_visits``), the vortex and the AAVC contrast
(``test_instruments``).
"""

import dataclasses
import math

import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from coronachrome import LensletSpectrograph, RoundSpots, SpotPlaces
from coronagraphoto.exposure import prepare
from coronagraphoto.observation import collect
from hwoutils.constants import rad2arcsec
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from instrumentarium import NRCALONG_F444W_MASK335R_HEADER, SUB320A335R
from instrumentarium.nircam_frames import nircam_detector, nircam_zero_point
from optixstuff.spectral import Band, Transmission
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene


def test_a_source_of_ab_magnitude_zero():
    """3631 Jy at 550 nm is 9.963e7 photons/s/m^2/nm (Oke and Gunn 1983)."""
    np.testing.assert_allclose(
        jy_to_photons_per_nm_per_m2(3631.0, 550.0), 9.963e7, rtol=1e-3
    )


@pytest.mark.parametrize(
    "angle_deg, roll_deg, x_sign, y_sign",
    [(45, 0, -1, 1), (135, 0, -1, -1), (45, 90, 1, 1), (135, 90, -1, 1)],
)
def test_a_planet_falls_where_north_up_east_left_puts_it(
    angle_deg, roll_deg, x_sign, y_sign
):
    """A planet at a position angle, on a telescope rolled by ``roll``.

    Outside the libraries: with no roll north is up and east is left (the JWST pipeline
    delivers i2d and rateints images so, VPARITY -1), and the roll is the position
    angle of the detector's up direction, east of north.
    """
    node = math.radians(angle_deg - 90.0)
    sky = {"a": world.scene(contrast=(2e-3,), node_rad=node)}
    obs = world.observatory(sigma_nm=0.0)
    ready = prepare(sky, obs, world.visit(roll=roll_deg))
    image = np.asarray(collect(ready).charge.data[1])
    at = (np.arange(world.NPIX) - (world.NPIX - 1) / 2) * world.PIXEL
    rows, columns = np.indices(image.shape)
    core = image > 0.3 * image.max()
    found = [
        (at[columns] * image)[core].sum() / image[core].sum(),
        (at[rows] * image)[core].sum() / image[core].sum(),
    ]
    # The mask varies along x and pulls the peak outward, so the signs and the
    # height are read, which it does not move.
    np.testing.assert_array_equal(np.sign(found), [x_sign, y_sign])
    height = 2.5 * world.LOD * math.sin(math.pi / 4)
    np.testing.assert_allclose(abs(found[1]), height, atol=0.4 * world.LOD)


@pytest.mark.parametrize(
    "from_node_deg, phase", [(30.0, 0.60900), (330.0, 0.10899)], ids=["far", "near"]
)
def test_a_planet_is_as_bright_as_its_phase(from_node_deg, phase):
    """Fails if the phase of a planet or the size of its reflected light is wrong.

    Outside the libraries: an orbit seen from the side. The planet recedes at the
    ascending node, so 30 degrees later it is behind the star, 60 degrees from full, and
    30 degrees before it, in front, 120 degrees from full, at the same place on the sky.
    A Lambert sphere reflects Ag (R / a)^2 (sin b + (pi - b) cos b) / pi of the star's
    light (Russell 1916). One Earth radius is 6378.1 km and one au 1.49598e8 km.
    """
    reference = 2e-3
    a_AU = world.AXES_AU[0] / math.cos(math.radians(30.0))
    sky = Scene.from_classical(
        FlatStar(2e3, 0.1 * world.LOD),
        Planet(jnp.array([11.2]), LambertianPhysicalModel(jnp.array([0.5]))),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=world.DIST_PC,
        a_AU=a_AU,
        e=0.0,
        i_rad=math.pi / 2,
        W_rad=math.pi / 2,
        w_rad=0.0,
        M0_rad=math.radians(from_node_deg),
        dust_free=True,
    )
    obs = world.observatory(sigma_nm=0.0)
    found, given = (
        np.asarray(collect(prepare({"a": one}, obs, world.visit())).charge.data[1])
        for one in (sky, world.scene(contrast=(reference,)))
    )
    contrast = 0.5 * (11.2 * 6378.1 / (a_AU * 1.49598e8)) ** 2 * phase
    np.testing.assert_allclose(
        found.sum(), given.sum() * contrast / reference, rtol=2e-3
    )


def test_a_planet_is_on_the_other_side_half_a_period_later():
    """Fails if a product reads the sky at another time than the exposure's.

    Outside the libraries: Kepler's third law, a period of ``a^1.5`` years around one
    solar mass, a in AU. The planet starts 2.5 lambda/D east (left) on a circle seen
    face on.
    """
    sky = {"a": world.scene(contrast=(2e-3,))}
    obs = world.observatory(sigma_nm=0.0)
    half_s = 0.5 * world.AXES_AU[0] ** 1.5 * 365.25 * 86400.0
    at = (np.arange(world.NPIX) - (world.NPIX - 1) / 2) * world.PIXEL
    found = []
    for start_s in (0.0, half_s):
        image = np.asarray(
            collect(prepare(sky, obs, world.visit(start_s=start_s))).charge.data[1]
        )
        found.append((image.sum(0) @ at) / image.sum())
    assert found[0] < -world.LOD
    np.testing.assert_allclose(found[1], -found[0], rtol=0.05)


@pytest.mark.parametrize("kind, frames", [("plain", 10), ("ramp", 4)])
def test_the_noise_of_a_detector_is_the_textbook_one(kind, frames):
    """Fails on a factor in photon, dark or read noise.

    Outside the libraries: a sum of ``m`` frames has the variance of its Poisson
    electrons and ``m`` reads. The slope of ``n`` single reads up a ramp, times its
    ``n - 1`` steps, has ``6 (n^2 + 1) / (5 n (n + 1))`` of the variance of the
    electrons and ``12 (n - 1) / (n (n + 1))`` of that of one read (Rauscher et al.
    2007, PASP 119, 768).
    """
    ready = prepare(
        {"a": world.scene()},
        world.observatory(detector=world.chip(kind), sigma_nm=0.0),
        world.visit(frames=frames),
    )
    charge = collect(ready).charge.data.sum(0)
    detector, plan = ready.detector, ready.plan
    variance = np.asarray(detector.variance(charge, plan))
    mean = np.asarray(detector.read_out(charge, plan)) - 3.0
    time_s = frames * world.FRAME_S
    if kind == "plain":
        due = np.asarray(charge) + 0.02 * time_s + 0.01 * frames
        np.testing.assert_allclose(mean, due, rtol=1e-6)
        np.testing.assert_allclose(variance, due + frames * 3.0**2, rtol=1e-6)
    else:
        n = 5
        collected = mean
        photons = 6 * (n**2 + 1) / (5 * n * (n + 1))
        reads = frames * 3.0**2 * 12 * (n - 1) / (n * (n + 1))
        np.testing.assert_allclose(variance, photons * collected + reads, rtol=1e-6)


def test_coupled_charge_lands_on_the_side_that_the_kernel_names():
    """Fails if the kernel of the coupling is transposed or flipped.

    Stated here, not by the library: of the charge of a pixel 2 percent goes to the
    pixel on its left (lower column), 1 percent each to the right, above and below.
    """
    sky = {"a": world.scene()}
    records = []
    for chip in (world.chip("coupled"), world.chip(npix=world.NPIX + 2)):
        obs = world.observatory(detector=chip, sigma_nm=0.0)
        ready = prepare(sky, obs, world.visit())
        charge = collect(ready).charge.data.sum(0)
        records.append(np.asarray(ready.detector.read_out(charge, ready.plan)) - 3.0)
    coupled, q = records
    # The plain chip is the grid on which the coupled one collects its charge.
    inner = slice(1, -1)
    due = (
        0.95 * q
        + 0.02 * np.roll(q, -1, axis=1)
        + 0.01 * np.roll(q, 1, axis=1)
        + 0.01 * (np.roll(q, -1, axis=0) + np.roll(q, 1, axis=0))
    )
    np.testing.assert_allclose(coupled, due[inner, inner], rtol=1e-9)


def test_the_spots_of_a_spectrograph_move_two_pixels_in_one_resolution_element():
    """R = 50 at 660 nm on two pixels: the Roman CGI IFS (CRISPY's prescription)."""
    camera = LensletSpectrograph(
        Band(600.0, 720.0),
        5,
        0.01,
        math.atan(0.5),
        SpotPlaces.straight(174 / 13, (0.0, 100.0), 660.0),
        RoundSpots(11 / 13, 660.0),
    )
    (a, _), (b, _) = camera.spot_centers(660.0), camera.spot_centers(660.0 * 1.02)
    np.testing.assert_allclose((b - a) / camera.pixel_arcsec, 2.0, rtol=0.02)


def nircam_chip():
    return nircam_detector(NRCALONG_F444W_MASK335R_HEADER, SUB320A335R)


def test_the_rate_of_a_star_through_nircam():
    """An 8th magnitude Vega star in F444W gives 5.97e6 electrons per second.

    Outside the libraries: 0.1172 Jy (SVO, JWST/NIRCam.F444W zero point) times the
    throughput of JDox on 25.4 m^2. Without the mask and its stop PHOTMJSR is 0.391
    (jwst_nircam_photom, clear pupil).
    """
    calibration = dataclasses.replace(NRCALONG_F444W_MASK335R_HEADER, photmjsr=0.391)
    flat = Transmission([3800.0, 5000.0], [1.0, 1.0])
    gain = nircam_zero_point(calibration, nircam_chip(), flat, stop_at_calibration=None)
    rate = float(gain.electrons_per_s_per_jy) * 0.1172
    np.testing.assert_allclose(rate, 5.97e6, rtol=0.03)


def test_the_axis_of_nircam_mask_335r_is_where_siaf_puts_it():
    grid = nircam_chip().grid
    x, y = (np.asarray(a) for a in grid.coordinates())
    x, y = np.broadcast_arrays(x, y)
    row, column = np.unravel_index(np.argmin(x**2 + y**2), x.shape)
    # Half a pixel either way for the nearest sample.
    np.testing.assert_allclose([column, row], [149.2, 173.6], atol=1.0)


def test_the_pixels_of_nircam_are_not_square():
    detector = nircam_chip()
    (a, b), (c, d) = np.asarray(detector.grid.basis)
    scale = 1.0 if detector.grid.unit == "arcsec" else rad2arcsec
    np.testing.assert_allclose(
        [np.hypot(a, c) * scale, np.hypot(b, d) * scale],
        [0.062016, 0.062832],
        rtol=1e-3,
    )
