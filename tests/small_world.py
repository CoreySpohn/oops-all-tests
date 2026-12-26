"""One small world, built from the parts the libraries ship.

A star at 10 pc with two planets, a dust disk and local zodiacal light, behind the
toy coronagraph on a 6 m telescope, on a 16 by 16 array with pixels just under half a
resolution element. Nothing here is a stand-in: the optic, the four detectors, the
drift and the noise are the ones of the libraries.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup import InterpixelCapacitance, RampReadout
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from coronagraphoto.aperture_counts import Subtraction, collect_background
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
from hwoutils.constants import arcsec2rad
from hwoutils.epoch import Epoch  # noqa: F401
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Process
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

BAND = Band(500.0, 520.0)
DIAMETER_M = 6.0
# Width of lambda/D at 510 nm, in arcsec.
LOD = math.degrees(510e-9 / DIAMETER_M) * 3600.0
PERIOD = 8.0 * LOD
PIXEL = 0.45 * LOD
NPIX = 16
MODES = ("tip", "defocus")
STATIC_NM = (0.0, 4.0, 6.0)
DIST_PC = 10.0
# The first planet is 2.5 lambda/D east of the star, where the mask passes light.
AXES_AU = (2.5 * LOD * DIST_PC, 3.0 * LOD * DIST_PC)
FRAME_S, FRAMES = 100.0, 10
LEAK = ((0.0, 0.01, 0.0), (0.02, 0.0, 0.01), (0.0, 0.01, 0.0))
KINDS = ("plain", "coupled", "ramp", "counting")


def scene(
    star=2e3,
    contrast=(2e-3, 1e-3),
    dust=300.0,
    zodi=3.0,
    node_rad=0.0,
    axes=AXES_AU,
    span=(450.0, 600.0),
    epoch=None,
):
    """The sky of one target."""
    count = len(contrast)
    model = GridPhysicalModel(
        jnp.linspace(*span, 4),
        jnp.array([0.0, 90.0, 180.0]),
        jnp.asarray(contrast)[:, None, None] * jnp.ones((count, 4, 3)),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(star, 0.1 * LOD),
        Planet(jnp.ones(count), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=DIST_PC,
        a_AU=jnp.asarray(axes[:count]),
        e=0.0,
        i_rad=0.0,
        W_rad=node_rad,
        w_rad=0.0,
        M0_rad=jnp.asarray((math.pi / 2, math.pi)[:count]),
        disk=AYOExozodi(dust, inner_radius_AU=0.1),
        local_zodi=PrecomputedZodi(
            jnp.array(span), jnp.full(2, zodi / arcsec2rad**2), held="linear"
        ),
        **({} if epoch is None else {"epoch": epoch}),
    )


def toy(stop=0.6, wavefront_nm=STATIC_NM):
    """The coronagraph with a closed form."""
    return ToyCoronagraph(
        BAND,
        DIAMETER_M,
        PERIOD,
        stop=stop,
        order=34,
        wavefront_nm=jnp.asarray(wavefront_nm, float),
    )


def chip(kind="plain", npix=NPIX, offset_e=3.0, **parts):
    """One of the four detectors, on the same grid of pixels."""
    values = {
        "pixel_scale_arcsec": PIXEL,
        "qe": 0.8,
        "dark_current_e_per_pixel_s": 0.02,
        "read_noise_e_rms": 3.0,
        "clock_induced_charge_e_per_pixel_frame": 0.01,
        **parts,
    }
    shape = (npix, npix)
    if kind == "coupled":
        hardware = Hardware(
            shape=(npix + 4, npix + 4), ipc=InterpixelCapacitance(LEAK), **values
        )
        return IntegratingDetector(
            hardware, origin_yx=(2, 2), shape=shape, offset_e=offset_e
        )
    if kind == "ramp":
        values["clock_induced_charge_e_per_pixel_frame"] = 0.0
        hardware = Hardware(shape=shape, readout=RampReadout(5), **values)
        return IntegratingDetector(hardware, offset_e=offset_e)
    if kind == "counting":
        values["read_noise_e_rms"] = 60.0
        return CountingDetector(
            Hardware(shape=shape, **values), em_gain=1000.0, threshold_e=300.0
        )
    return IntegratingDetector(Hardware(shape=shape, **values), offset_e=offset_e)


def observatory(
    optics=None,
    detector=None,
    *,
    area=None,
    throughput=0.5,
    sigma_nm=2.0,
    camera=None,
    pose=None,
    order=2,
    band=BAND,
    rule=None,
):
    """One instrument, "cam", on one detector, with a drifting telescope."""
    optics = toy() if optics is None else optics
    detector = chip() if detector is None else detector
    if area is None:
        area = optics.open_area_m2() or 28.0
    drift = None
    if sigma_nm:
        drift = Process(
            MODES, jnp.full(2, float(sigma_nm)), jnp.array([1500.0, 3000.0])
        )
    gain = Transmission([band.low_nm, band.high_nm], [throughput, throughput])
    rule = BandRule.from_band(band, order=order) if rule is None else rule
    instrument = Instrument(optics, "chip", rule, gain, pose=pose, camera=camera)
    return Observatory(Telescope(area, drift), {"chip": detector}, {"cam": instrument})


def visit(name="one", start_s=0.0, roll=0.0, target="a", frames=FRAMES, **parts):
    """One coadd."""
    parts = {"pointing": Pointing(float(roll)), **parts}
    return Exposure(
        name,
        target=target,
        instrument="cam",
        start_s=float(start_s),
        plan=FramePlan(FRAME_S, frames),
        **parts,
    )


def ready(sky=None, obs=None, **parts):
    """One exposure as numbers."""
    sky = {"a": scene()} if sky is None else sky
    obs = observatory() if obs is None else obs
    return prepare(sky, obs, visit(**parts))


def share_in_circle(center, radius, npix=NPIX, pixel=PIXEL, per=64):
    """The share of each pixel inside a circle, by points and not by the library."""
    at = ((np.arange(npix * per) + 0.5) / per - npix / 2) * pixel
    inside = (at[None, :] - center[0]) ** 2 + (at[:, None] - center[1]) ** 2
    inside = (inside <= radius**2).reshape(npix, per, npix, per)
    return inside.mean(axis=(1, 3))


def frames_of(sky, obs, exposures, draws=1, image=None, windows=1):
    """Draws of the camera, one tuple of frames per key.

    One draw is called as a user calls it. More are one compiled program over the
    keys: a call of ``simulate`` outside a program takes seconds.
    """
    keys = jax.random.split(jax.random.key(0), draws)

    def one(key):
        return simulate(sky, obs, exposures, key, image=image, windows=windows)

    if draws == 1:
        return [one(keys[0])]
    drawn = eqx.filter_jit(lambda ks: jax.lax.map(one, ks))(keys)
    return [jax.tree.map(lambda x, i=i: x[i], drawn) for i in range(draws)]


# The law and the score as one program each: outside a program they take seconds at
# every call, and a program is reused by every call of the same shapes.
law_of = eqx.filter_jit(law)
given = eqx.filter_jit(lambda one, frames: one.given(frames))


def alone(basis):
    """No reference: photon noise and reads are all that is left."""
    return Subtraction(
        star_residual=0.0, disk_residual=0.0, rolls=1, reference_share=0, basis=basis
    )


def counts_of(sky, obs, exposure, table, planet=0):
    """The counts of a planet of the scene under the aperture, and its flux."""
    around = collect_background(prepare(sky, obs, exposure), planet)
    found = around.counts(table, around.offset_arcsec, alone("a test"))
    return found, around.flux
