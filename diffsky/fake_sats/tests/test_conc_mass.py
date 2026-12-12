""" """

import numpy as np
from jax import random as jran

from .. import conc_mass

fixed_seed = 43


def test_dutton_maccio14_is_bounded():
    Npts = int(1e3)
    mass = 10 ** np.random.uniform(5, 20, Npts)
    z = np.random.uniform(0, 10, Npts)
    conc = conc_mass.dutton_maccio14(mass, z)
    assert np.all(conc >= conc_mass.CONC_MIN)
    assert np.all(conc <= conc_mass.CONC_MAX)
    assert np.any(conc > conc_mass.CONC_MIN)
    assert np.any(conc < conc_mass.CONC_MAX)


def test_mc_conc_mass():
    n = 2_000
    ran_key = jran.key(0)
    mc_key, lgm_key, redshift_key = jran.split(ran_key, 3)
    mass = 10 ** jran.uniform(lgm_key, minval=5, maxval=20, shape=(n,))
    redshift = jran.uniform(redshift_key, minval=0, maxval=10, shape=(n,))
    conc = conc_mass.mc_conc_mass(mc_key, mass, redshift)
    assert np.all(conc >= conc_mass.CONC_MIN)
    assert np.all(conc <= conc_mass.CONC_MAX)
    assert np.any(conc > conc_mass.CONC_MIN)
    assert np.any(conc < conc_mass.CONC_MAX)
