"""Each instrument the libraries ship, met once by each neighbor.

The toy coronagraph is in the other files. Here: a live vortex, a delivered table of
yippy, the NIRCam optic with its detector and reader. The lenslet spectrograph and
the products are in ``test_products``.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import small_world as world
from astropy.io import fits
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronagraphoto.exposure import prepare
from coronagraphoto.observation import collect, expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import rad2arcsec
from hwoutils.status import is_unknown
from instrumentarium import (
    NRCALONG_F444W_MASK335R_HEADER,
    SUB320A335R,
    NIRCamInputs,
)
from instrumentarium.nircam_frames import (
    nircam_detector,
    nircam_zero_point,
    open_nircam_file,
    read_nircam_frame,
)
from instrumentarium.nircam_optics import nircam_optics
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    BandLimitedRoundMask,
    ModeBasis,
    MultiScaleVortex,
    SampledOptic,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from yippy import fetch_yip, open_yip
from yippy.table import TableOptics
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

SKY = {"a": world.scene()}

# -- a live vortex ----------------------------------------------------------


def live_optic(mask=True, stop=0.38, n=24):
    """A vortex of charge 6 with a soft round stop, propagated at every call."""
    pupil = PixelGrid.pupil(n)
    r = jnp.hypot(*pupil.coordinates())
    x = pupil.coordinates()[0]

    def disk(radius):
        return jax.nn.sigmoid(96 * (radius - r)) * (r < 0.5)

    entrance = Field(disk(0.47), pupil, PlaneKind.PUPIL)
    modes = ModeBasis(
        jnp.stack([4 * x, 8 * r**2 - 1]), jnp.zeros(2), names=("tip", "defocus")
    )
    stages = (Stage("stop", SampledOptic(disk(stop), pupil, PlaneKind.PUPIL)),)
    if mask:
        vortex = MultiScaleVortex.build(6, n, q=8, window_size=4)
        stages = (Stage("mask", vortex), *stages)
    return LiveOptics(entrance, OpticalPath(stages), world.BAND, 6.0, modes, 0.0)


@eqx.filter_jit
def parts_of(ready):
    return collect(ready).charge.data


def test_half_the_amplitude_of_a_live_stop_passes_a_quarter():
    """Fails if a change of a live optic misses a part of the light.

    A ramp detector reads it, and the law of the visit is made of it.
    """
    obs = world.observatory(live_optic(), world.chip("ramp"))
    where = "stop"
    dimmed = eqx.tree_at(
        lambda o: o.instruments["cam"].optics.path.stage(where).transmission,
        obs,
        0.5 * obs.instruments["cam"].optics.path.stage(where).transmission,
    )
    full, less = (
        np.asarray(parts_of(prepare(SKY, o, world.visit()))) for o in (obs, dimmed)
    )
    assert np.all(full[:4].sum((1, 2)) > 0)
    np.testing.assert_allclose(less, full / 4, rtol=1e-9)
    one = law(SKY, obs, [world.visit()])
    assert np.all(np.isfinite(one.pixels.center)) and np.all(one.pixels.variance > 0)


def test_the_vortex_removes_a_point_star():
    """Fails if the mask is not where the pupil is, or is no vortex.

    Outside the libraries: a vortex of even charge takes a point source on its axis out
    of a clear round pupil entirely (Mawet et al. 2005, ApJ 633, 1191). On 24 samples
    of a soft edge, a thousandth of the light without the mask is left at most.
    """
    sky = {"a": world.scene(contrast=(0.0,), dust=0.0, zodi=0.0)}
    with_mask, without = (
        float(
            parts_of(prepare(sky, world.observatory(live_optic(mask)), world.visit()))[
                0
            ].sum()
        )
        for mask in (True, False)
    )
    assert 0 <= with_mask < 1e-3 * without


# -- a delivered table of yippy ----------------------------------------------

NPIX = 32


def write_spots(folder, reach=6):
    """A delivery of Gaussian spots that needs no download, in one quadrant."""
    n = 64
    grid = PixelGrid.focal(n, 0.35, Frame(510.0, world.DIAMETER_M, "circumscribed"))
    offsets = np.array(
        [(x, y) for x in range(reach + 1) for y in range(reach + 1)], float
    )
    x, y = map(np.asarray, grid.coordinates())
    psfs = np.array(
        [np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 0.65**2)) for a, b in offsets]
    )
    header = yip_header(
        grid,
        design="spots",
        inscribed_diameter_m=4.7,
        obscured=0.2,
        jitter_mas=0.0,
        low_nm=500.0,
        high_nm=520.0,
        n_wavelengths=1,
        n_pointings=3,
        zernike="none",
        wfe_nm=0.0,
    )
    write_synthetic_yip(
        folder,
        grid=grid,
        offsets_xy_lod=offsets,
        psfs=0.3 * psfs / psfs.sum(axis=(1, 2), keepdims=True),
        stellar=(np.array([0.0, 0.1, 0.2]), np.full((3, n, n), 1e-12)),
        sky=np.full((n, n), 0.3),
        headers=header,
    )
    return folder


@pytest.fixture(scope="module", params=["written", "aavc"])
def table(request, tmp_path_factory):
    """A yippy table, its observatory and its sky: one written here, one delivered."""
    if request.param == "written":
        folder = write_spots(tmp_path_factory.mktemp("spots"))
    else:
        folder = fetch_yip("eac1_aavc_2d")
    optic = TableOptics(open_yip(folder).prepare())
    frame = optic.table.grid.frame
    lod = float(frame.lod_to_arcsec(frame.reference_wavelength_nm))
    band = optic.band
    pixel = 0.45 * lod
    chip = IntegratingDetector(
        Hardware(pixel_scale_arcsec=pixel, shape=(NPIX, NPIX), qe=0.8)
    )
    obs = world.observatory(optic, chip, band=band, sigma_nm=0.0)
    axes = (5.0 * lod * world.DIST_PC,)
    span = (band.low_nm - 10, band.high_nm + 10)
    scene = world.scene(contrast=(1e-6,), dust=0.0, zodi=0.0, axes=axes, span=span)
    return obs, {"a": scene}, lod, pixel


def test_a_table_puts_a_planet_where_it_is_and_keeps_the_star_dark(table):
    """Fails on a factor in the table's unit of length, a flip or a unit of light.

    Outside the libraries: the planet is 5 lambda/D of the table's aperture east of
    the star, which is to the left. HWO asks for a raw contrast of 1e-10. The delivered
    AAVC table aims there and the written one leaks as little, so the star leaves
    between 1e-13 and 1e-9 of the planet's peak per pixel.
    """
    obs, sky, lod, pixel = table
    image, collected = expected(sky, obs, world.visit())
    star, planet = np.asarray(collected.charge.data)[:2]
    x = (np.arange(NPIX) - (NPIX - 1) / 2) * pixel
    core = planet > 0.3 * planet.max()
    rows, columns = np.nonzero(core)
    weight = planet[core]
    np.testing.assert_allclose(
        [x[columns] @ weight / weight.sum(), x[rows] @ weight / weight.sum()],
        [-5.0 * lod, 0.0],
        atol=0.3 * lod,
    )
    band = obs.instruments["cam"].rule.band
    all_light = 2e3 * 28.0 * 0.5 * 0.8 * (band.high_nm - band.low_nm) * 1000.0
    assert 0.1 < planet.sum() / (1e-6 * all_light) < 0.9
    contrast = np.median(star) / (planet.max() / 1e-6)
    assert 1e-13 < contrast < 1e-9


def test_a_table_draws_frames_and_scores_them(table):
    """Fails if a table reaches the image and not the camera or the law of a visit.

    Outside the libraries: the squared distance of a frame from its own law is the
    number of pixels on average. A pixel of mean count m adds 2 + 1/m to its variance.
    """
    obs, sky, _, _ = table
    visits = [world.visit("one"), world.visit("two", 1100.0, 30.0)]
    [frames] = world.frames_of(sky, obs, visits)
    one = world.law_of(sky, obs, visits)
    scored, _ = world.given(one, frames)
    assert np.isfinite(float(scored.log_prob)) and not is_unknown(scored.status)
    mean = np.asarray(one.pixels.center)
    left = np.stack([np.asarray(frame.data) for frame in frames]) - mean
    chi2 = float(np.sum(left * np.asarray(scored.solve(left[..., None]))[..., 0]))
    spread = float(np.sqrt(np.sum(2 + 1 / mean)))
    assert abs(chi2 - mean.size) < 5 * spread, (chi2, mean.size, spread)


def test_a_table_says_what_it_cannot_place(table):
    """Fails if a planet beyond the table is silently dark."""
    obs, _, lod, _ = table
    axes = (80.0 * lod * world.DIST_PC,)
    band = obs.instruments["cam"].rule.band
    span = (band.low_nm - 10, band.high_nm + 10)
    far = {"a": world.scene(contrast=(1e-6,), dust=0.0, zodi=0.0, axes=axes, span=span)}
    image, collected = expected(far, obs, world.visit())
    assert np.all(np.asarray(image.status) != 0)
    assert np.all(np.asarray(collected.missing_e)[1] > 0)


# -- NIRCam: optic, detector, reader, law ------------------------------------

NIRBAND = Band(3000.0, 3600.0)
CALIBRATION = NRCALONG_F444W_MASK335R_HEADER
WINDOW = dict(origin_yx=(166, 141), shape=(16, 16), oversample=2)


def nircam():
    """A round synthetic prescription of 32 samples on the parts of the instrument."""
    at = (np.arange(32) - 15.5) / 32
    r = np.hypot(*np.meshgrid(at, at))
    inputs = NIRCamInputs(
        pupil_amplitude=jnp.asarray((r <= 0.5).astype(float)),
        pupil_diameter_m=6.5,
        focal_mask=BandLimitedRoundMask(sigma_per_arcsec=11.7),
        lyot_amplitude=jnp.asarray((r <= 0.42).astype(float)),
        v3_idl_y_angle_deg=0.0,
    )
    detector = nircam_detector(CALIBRATION, SUB320A335R, **WINDOW)
    # The optic takes the steps of a pixel on the sky from the detector.
    optic = nircam_optics(
        inputs,
        NIRBAND,
        detector.grid.basis,
        si_tilt_reference_nm=None,
        mask_oversample=2,
        point_star_arcsec=None,  # the star of this world has a tenth of its lambda/D
    )
    flat = Transmission([3000.0, 3600.0], [1.0, 1.0])
    gain = nircam_zero_point(CALIBRATION, detector, flat, stop_at_calibration=None)
    rule = BandRule.from_band(NIRBAND, order=2)
    obs = Observatory(
        Telescope(25.4),
        {"chip": detector},
        {"cam": Instrument(optic, "chip", rule, gain)},
    )
    sky = world.scene(
        star=2e2,
        axes=(4.0, 6.0),
        dust=0.0,
        zodi=0.0,
        span=(2900.0, 3700.0),
        epoch=world.Epoch(2460310.75, scale="tdb"),
    )
    return obs, {"a": sky}


def header():
    frame_s = SUB320A335R.frame_time_s
    return {
        "NGROUPS": 8,
        "NINTS": 1,
        "NFRAMES": 4,
        "GROUPGAP": 1,
        "TGROUP": 5 * frame_s,
        "TFRAME": frame_s,
        "READPATT": "SHALLOW4",
        "BUNIT": "MJy/sr",
        "PHOTMJSR": CALIBRATION.photmjsr,
        "S_FLAT": "COMPLETE",
        "CAL_VER": "1.0.0",
        "EXPSTART": 60310.25,
        "ROLL_REF": 0.0,
        "V3I_YANG": 0.0,
        "VPARITY": -1,
        "CRPIX1": SUB320A335R.mask_crpix[0],
        "CRPIX2": SUB320A335R.mask_crpix[1],
    }


def test_a_nircam_file_of_the_image_reads_back_as_the_image(tmp_path):
    """Fails if the reader and the model differ in a unit, a window or a time.

    The model's image goes into a file as the pipeline writes it, in MJy/sr. The
    reader gives the electrons back with the noise of a ramp, coupling included, and
    the law of a visit takes that noise.
    """
    obs, sky = nircam()
    detector = obs.detectors["chip"]
    frame_s = SUB320A335R.frame_time_s
    live_s = 7 * 5 * frame_s + 4 * frame_s
    visit = dataclasses.replace(
        world.visit(frames=1),
        plan=type(world.visit().plan)(live_s, 1),
    )
    image, _ = expected(sky, obs, visit)
    model = np.asarray(image.data)
    assert np.all(np.isfinite(model)) and model.max() > 0
    # A flat-fielded file holds flux per steradian, so a pixel reads it times its area.
    steps = np.asarray(SUB320A335R.pixel_basis_arcsec) / rad2arcsec
    area = abs(np.linalg.det(steps)) / CALIBRATION.pixar_sr
    full = np.zeros(SUB320A335R.shape)
    full[166:182, 141:157] = model / live_s / CALIBRATION.gain_e_per_dn / area
    planes = {
        "sci": full * CALIBRATION.photmjsr,
        "dq": np.zeros(SUB320A335R.shape, np.uint32),
        "var_poisson": np.full(SUB320A335R.shape, 1e-4),
        "var_rnoise": np.full(SUB320A335R.shape, 1e-4),
    }
    path = tmp_path / "one_rateints.fits"
    primary = fits.PrimaryHDU()
    primary.header.update(header())
    fits.HDUList(
        [primary, *(fits.ImageHDU(v, name=k.upper()) for k, v in planes.items())]
    ).writeto(path)
    planes, keywords = open_nircam_file(path)
    exposure, frame = read_nircam_frame(
        planes,
        keywords,
        detector,
        CALIBRATION,
        SUB320A335R,
        identity="one",
        target="a",
        instrument="cam",
        noise_calibration="file",
    )
    np.testing.assert_allclose(float(exposure.plan.live_time_s), live_s, rtol=1e-6)
    np.testing.assert_allclose(frame.data, model, rtol=1e-6)
    one = law(sky, obs, [exposure])
    # A file does not know which pixels the optic cannot predict: the law's marks
    # go onto the frame by hand, or the score is refused.
    marked = dataclasses.replace(frame, status=frame.status | one.pixels.status[0])
    scored, _ = one.given([marked])
    assert np.isfinite(scored.log_prob) and not is_unknown(scored.status)


def test_the_law_takes_a_planned_nircam_exposure():
    """Fails if NIRCam's coupled pixels have no noise before a file has given it."""
    obs, sky = nircam()
    visit = world.visit()
    one = law(sky, obs, [visit])
    [[frame]] = world.frames_of(sky, obs, [visit])
    # The optic's unknown pixels, as for a file.
    marked = dataclasses.replace(frame, status=frame.status | one.pixels.status[0])
    scored, _ = one.given([marked])
    assert np.isfinite(scored.log_prob) and not is_unknown(scored.status)
