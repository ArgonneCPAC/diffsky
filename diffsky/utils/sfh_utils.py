""" """

from diffstar.utils import cumulative_mstar_formed, cumulative_mstar_formed_galpop
from dsps.imf.surviving_mstar import DEFAULT_PARAMS as DEFAULT_IMF_PARAMS
from dsps.imf.surviving_mstar import surviving_mstar
from jax import jit as jjit
from jax import numpy as jnp
from jax import vmap

_interp_lc_galpop_kern = jjit(vmap(jnp.interp, in_axes=(0, None, 0)))


@jjit
def _logsm_logssfr_at_t_obs_kern(t_obs, t_table, sfh_table):
    lgt_obs = jnp.log10(t_obs)

    lgt_table = jnp.log10(t_table)
    mstar_table = cumulative_mstar_formed(t_table, sfh_table)
    logsm_table = jnp.log10(mstar_table)
    logsfh_table = jnp.log10(sfh_table)
    logsm_obs = jnp.interp(lgt_obs, lgt_table, logsm_table)
    logsfr_obs = jnp.interp(lgt_obs, lgt_table, logsfh_table)
    logssfr_obs = logsfr_obs - logsm_obs
    return logsm_obs, logssfr_obs


_A = (0, None, 0)
_logsm_logssfr_at_t_obs_vmap = jjit(vmap(_logsm_logssfr_at_t_obs_kern, in_axes=_A))


@jjit
def get_logsm_logssfr_at_t_obs(t_obs, t_table, sfh):
    """Compute log10Mstar(t_obs) and log10sSFR(t_obs) for a galaxy population

    Parameters
    ----------
    t_obs : array, shape (n_gals, )

    t_table : array, shape (n_table, )

    sfh : array, shape (n_gals, n_table)

    Returns
    -------
    logsm_obs : array, shape (n_gals, )

    logssfr_obs : array, shape (n_gals, )

    """
    logsm_obs, logssfr_obs = _logsm_logssfr_at_t_obs_vmap(t_obs, t_table, sfh)
    return logsm_obs, logssfr_obs


@jjit
def _get_dt_gyr_table_kern(t_obs_gyr, t_table_gyr, dt_min_gyr=1e-8):
    dt_table_gyr = t_obs_gyr - t_table_gyr
    dt_table_gyr = jnp.clip(dt_table_gyr, min=dt_min_gyr)
    return dt_table_gyr


_get_dt_gyr_table_galpop = jjit(vmap(_get_dt_gyr_table_kern, in_axes=(0, None)))


@jjit
def cumulative_mstar_surv_galpop(
    t_table, sfh_table, t_obs, imf_params=DEFAULT_IMF_PARAMS
):
    dt_gyr_table_galpop = _get_dt_gyr_table_galpop(t_obs, t_table)
    lg_age_yr = jnp.log10(dt_gyr_table_galpop) + 9.0

    frac_msurv = surviving_mstar(lg_age_yr, **imf_params)
    smh_surv_table = cumulative_mstar_formed_galpop(t_table, sfh_table * frac_msurv)
    return smh_surv_table


@jjit
def logsm_surv_obs_galpop(
    t_table, sfh_table, t_obs, logsm_obs, imf_params=DEFAULT_IMF_PARAMS
):
    """Calculate the surviving stellar mass of an SFH population,
    accounting for mass lost due to passive evolution.

    Parameters
    ----------
    t_table : array, shape (nt, )
        Age of the universe in Gyr

    sfh_table : array, shape (ng, nt)
        Star formation history of a galaxy population in units of Msun/yr

    t_obs : array, shape (ng, )
        Age of the universe in Gyr at the redshift of each galaxy

    logsm_obs : array, shape (ng, )
        Base-10 log of the total stellar mass formed in units of Msun

    imf_params : dict
        Dictionary of IMF model parameters.
        See dsps.imf.surviving_mstar for IMF model options.

    Returns
    -------
    logsm_surv_obs : array, shape (ng, )
        Base-10 log of the surviving stellar mass in units of Msun,
        accounting for mass lost due to passive evolution.

    """
    smh_surv_table = cumulative_mstar_surv_galpop(
        t_table, sfh_table, t_obs, imf_params=imf_params
    )
    smh_table = cumulative_mstar_formed_galpop(t_table, sfh_table)
    frac_loss_table = smh_surv_table / smh_table
    frac_loss_obs = _interp_lc_galpop_kern(t_obs, t_table, frac_loss_table)
    logsm_surv_obs = logsm_obs + jnp.log10(frac_loss_obs)
    return logsm_surv_obs
