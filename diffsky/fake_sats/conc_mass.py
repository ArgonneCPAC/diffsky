""" """

import numpy as np
from jax import random as jran

CONC_MIN, CONC_MAX = 2.0, 30.0


def mc_conc_mass(
    ran_key, mass, redshift, scatter=0.1, conc_min=CONC_MIN, conc_max=CONC_MAX
):
    """Monte Carlo realization of the concentration-mass relation.
    Use Dutton and Maccio 2014 power-law model for conc--mass and add lognormal scatter.
    """
    conc = dutton_maccio14(mass, redshift, conc_min=conc_min, conc_max=conc_max)
    gnoise = jran.normal(ran_key, shape=conc.shape)

    lgconc = gnoise * scatter + np.log10(conc)
    conc = 10**lgconc

    conc = np.clip(conc, min=conc_min, max=conc_max)

    return conc


def dutton_maccio14(mass, redshift, conc_min=CONC_MIN, conc_max=CONC_MAX):
    """Power-law fit to the concentration-mass relation from
    Equations 12 & 13 of Dutton and Maccio 2014, arXiv:1402.7073.

        lgc = a + b*log10(M/M0)
        a = 0.537 + (1.025 - 0.537)exp(-0.718z^{1.08})
        b = -0.097 + 0.024z
        M0 = 1e12Msun/h

    Parameters
    ----------
    mass : array, shape (n, )

    redshift : array, shape (n, )

    Returns
    -------
    concentration : array, shape (n, )

    Notes
    -----
    This model is based on virial mass definition and
    was only calibrated for the Planck 1-year cosmology.

    This implementation was taken directly from halotools.

    """

    a = 0.537 + (1.025 - 0.537) * np.exp(-0.718 * redshift**1.08)
    b = -0.097 + 0.024 * redshift
    m0 = 1.0e12

    logc = a + b * np.log10(mass / m0)
    conc = 10**logc
    conc = np.clip(conc, min=conc_min, max=conc_max)
    return conc
