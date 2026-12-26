"""What one library says about its numbers, where the next one takes them."""

import math

import jax.numpy as jnp
import pytest
import small_world as world
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from coronachrome import LensletSpectrograph, RoundSpots, SpotPlaces, lenslet_response
from optixstuff import FramePlan
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph


def test_a_spectrograph_is_checked_against_the_pixels_where_they_are():
    """The axis of a detector counts when an instrument puts spectra on it.

    The spectra of 5 by 5 lenslets just fit on 88 by 102 pixels around their middle.
    Around an axis 25 columns to the left some run off the array, and on an array that
    is 50 columns wider they fit only because the axis lies left of its middle.

    Fails if the check asks for the pixels of the hardware, which know of no axis. An
    observatory was then built that lost 8 percent of the light without a mark, or 48
    percent with pixels half as wide.
    """
    band = Band(600.0, 720.0)
    spots = RoundSpots(11 / 13, 660.0)
    places = SpotPlaces.straight(174 / 13, (0.0, 100.0), 660.0)
    camera = LensletSpectrograph(band, 5, 0.01, math.atan(0.5), places, spots)
    optic = ToyCoronagraph(band, 6.0, 0.09, stop=0.4, wavefront_nm=jnp.zeros(3))
    rule, pixel = camera.rule(band), camera.pixel_arcsec

    def chip(columns=102, **parts):
        hardware = Hardware(pixel_scale_arcsec=pixel, shape=(88, columns), qe=0.8)
        return IntegratingDetector(hardware, oversample=2, **parts)

    def observatory(detector):
        world.observatory(
            optic, detector, camera=camera, rule=rule, band=band, sigma_nm=0.0
        )

    def response(detector):
        gain = jnp.ones(rule.nodes_nm.size)
        lenslet_response(camera, detector, rule, gain, FramePlan(1.0, 1))

    half = ((pixel / 2, 0.0), (0.0, pixel / 2))
    for build in (observatory, response):
        build(chip())
        build(chip(152, axis_xy=(50.5, 43.5)))
        for parts in (dict(axis_xy=(25.5, 43.5)), dict(basis_arcsec=half)):
            with pytest.raises(ValueError, match="detector"):
                build(chip(**parts))
