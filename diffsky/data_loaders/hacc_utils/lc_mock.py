# flake8: noqa: E402
"""Kernels used to produce the SFH mock lightcone"""

import jax

jax.config.update("jax_enable_x64", True)

import os
from collections import namedtuple

import h5py
import numpy as np
from diffmah import DEFAULT_MAH_PARAMS, logmh_at_t_obs
from diffstar import DEFAULT_DIFFSTAR_PARAMS
from diffstar.defaults import T_TABLE_MIN
from dsps.cosmology import flat_wcdm
from dsps.data_loaders import load_transmission_curve
from dsps.data_loaders.load_filter_data import TransmissionCurve
from dsps.sfh.diffburst import DEFAULT_BURST_PARAMS
from jax import jit as jjit
from jax import numpy as jnp
from jax import random as jran
from jax import vmap

from ...ellipsoidal_shapes import mc_disk_bulge_shapes as mcdbs
from ...experimental.black_hole_modeling import black_hole_mass as bhm
from ...experimental.black_hole_modeling.black_hole_accretion_rate import (
    monte_carlo_bh_acc_rate,
)
from ...experimental.black_hole_modeling.utils import approximate_ssfr_percentile
from ...experimental.size_modeling import smzr_bulge, smzr_disk
from ...fake_sats import conc_mass
from ...fake_sats import halo_boundary_functions as hbf
from ...fake_sats import nfw_config_space as nfwcs
from ...fake_sats import vector_utilities as vecu
from ...morphology_models.dbk_model import disk_bulge_kernels as dbk
from ...sed_models.ou26 import diffsky_param_wrapper_merging as dpwm
from ...sed_models.ou26.dustpop.tw_dust import DEFAULT_DUST_PARAMS
from ...sed_models.ou26.kernels import dbk_photline_kernels as gd_dbkspkm
from ...sed_models.ou26.kernels import phot_kernels_in_situ as gd_phkern
from ...utils import cosmo_utils, sfh_utils
from .. import io_utils as iou
from .. import load_ssp_data
from . import lightcone_utils as hlu
from . import load_lc_cf

N_T_TABLE = 100

LC_CORES_BNPAT = "lc_cores-{0}.{1}.hdf5"
LC_CF_BNPAT = "lc_cores-{0}.{1}.diffsky_data.hdf5"
LC_MOCK_BNPAT = LC_CF_BNPAT.replace("diffsky_data", "diffsky_gals")

shapes_1 = [f"infall_fof_halo_eigS1{x}" for x in ("X", "Y", "Z")]
shapes_2 = [f"infall_fof_halo_eigS2{x}" for x in ("X", "Y", "Z")]
shapes_3 = [f"infall_fof_halo_eigS3{x}" for x in ("X", "Y", "Z")]
SHAPE_KEYS = (*shapes_1, *shapes_2, *shapes_3)
TOP_HOST_SHAPE_KEYS = ["top_host_" + key for key in SHAPE_KEYS]

LC_DATA_NFW_KEYS_OUT = (
    "x_nfw",
    "y_nfw",
    "z_nfw",
    "ra_nfw",
    "dec_nfw",
)
LC_DATA_KEYS_OUT = (
    "core_tag",
    "x",
    "y",
    "z",
    "top_host_idx",
    "secondary_top_host_idx",
    "central",
    "redshift_true",
    "stepnum",
    "lc_patch",
)

SIZE_KEYS = (
    "r50_disk_3d",
    "r50_bulge_3d",
    "zscore_r50_disk",
    "zscore_r50_bulge",
    "r50_disk_2d",
    "r50_bulge_2d",
)
_ORIEN_PATS = (
    "b_over_a_{}",
    "c_over_a_{}",
    "beta_{}",
    "alpha_{}",
    "ellipticity_{}",
    "psi_{}",
    "mu_inclination_{}",
)
ORIENTATION_KEYS = [pat.format("disk") for pat in _ORIEN_PATS]
ORIENTATION_KEYS.extend([pat.format("bulge") for pat in _ORIEN_PATS])

DIFFSKY_DATA_NFW_HOST_KEYS_OUT = (
    "x_host",
    "y_host",
    "z_host",
    "logmp_obs_host",
)
DIFFSKY_DATA_KEYS_OUT = (
    "vx",
    "vy",
    "vz",
    "vpec",
    "redshift_obs",
    "msk_v0",
    "has_diffmah_fit",
    "logmp0",
    "logmp_obs",
    *TOP_HOST_SHAPE_KEYS,
    *DEFAULT_MAH_PARAMS._fields,
    "logmp_infall",
    "logmhost_infall",
)

PHOT_INFO_KEYS_OUT = (
    *DEFAULT_DIFFSTAR_PARAMS._fields,
    "logsm_obs",
    "logssfr_obs",
    "uran_av",
    "uran_delta",
    "uran_funo",
    "uran_pburst",
    "delta_mag_ssp_scatter",
    "uran_pmerge",
    "p_merge",
    "logsm_surv",
)

MORPH_KEYS_OUT = ("bulge_to_total", *dbk.DEFAULT_FBULGE_PARAMS._fields)
BLACK_HOLE_KEYS_OUT = (
    "black_hole_mass",
    "black_hole_eddington_ratio",
    "black_hole_accretion_rate",
)

DBK_KEYS = (
    "fknot",
    "uran_fbulge",
    *ORIENTATION_KEYS,
    *SIZE_KEYS,
    *MORPH_KEYS_OUT,
    *BLACK_HOLE_KEYS_OUT,
)

interp_vmap = jjit(vmap(jnp.interp, in_axes=(0, None, 0)))


BNPAT_TCURVES = "diffsky_{0}_transmission_curves.hdf5"
BNPAT_SSP_DATA = "diffsky_{0}_ssp_data.hdf5"
BNPAT_PARAM_COLLECTION = "diffsky_{0}_param_collection.hdf5"


def check_mock_data_file_is_complete(
    fn_lc_mock, cols_to_check=("x_nfw", "dec_nfw", "core_tag")
):
    """Read metadata to determine whether fn_lc_mock finished writing"""
    fn_exists = os.path.exists(fn_lc_mock)

    try:
        with h5py.File(fn_lc_mock, "r") as hdf:
            fn_is_complete = bool(hdf.attrs.get("write_complete", False))
    except OSError:
        fn_is_complete = False

    # Check a few columns for correct shapes
    if fn_exists and fn_is_complete:
        with h5py.File(fn_lc_mock, "r") as hdf:
            try:
                shapes = [hdf["data"][col].shape for col in cols_to_check]
            except:
                fn_is_complete = False
        if len(set(shapes)) == 1:
            fn_is_complete = True
        else:
            fn_is_complete = False

    return fn_exists, fn_is_complete


def get_output_mock_columns(no_dbk, no_sed):
    if no_sed:
        raise NotImplementedError("sfh-only mock")
    else:
        if no_dbk:
            raise NotImplementedError("SED-only mock")
        else:
            raise NotImplementedError("DBK SED mock")


def write_diffsky_ssp_data_to_disk(drn_out, mock_version_name, ssp_data):
    """"""
    bn_ssp_data = BNPAT_SSP_DATA.format(mock_version_name)
    fn_ssp_data = os.path.join(drn_out, bn_ssp_data)
    load_ssp_data.write_ssp_templates_to_disk(fn_ssp_data, ssp_data)


def load_diffsky_ssp_data(drn_mock, mock_version_name):
    bn_ssp_data = BNPAT_SSP_DATA.format(mock_version_name)
    fn_ssp_data = os.path.join(drn_mock, bn_ssp_data)
    ssp_data = load_ssp_data.load_ssp_templates(fn=fn_ssp_data)
    return ssp_data


def write_diffsky_tcurves_to_disk(drn_out, mock_version_name, tcurves):
    """"""
    bn_tcurves = BNPAT_TCURVES.format(mock_version_name)
    with h5py.File(os.path.join(drn_out, bn_tcurves), "w") as hdf_out:
        for tcurve, nickname in zip(tcurves, tcurves._fields):
            tcurve_group = hdf_out.require_group(nickname)
            tcurve_group["wave"] = tcurve.wave
            tcurve_group["transmission"] = tcurve.transmission

        hdf_out.attrs["_fields"] = np.array(tcurves._fields, dtype="S")


def load_diffsky_tcurves(drn_mock, mock_version_name):
    """"""
    bn_tcurves = BNPAT_TCURVES.format(mock_version_name)
    fn = os.path.join(drn_mock, bn_tcurves)
    with h5py.File(fn, "r") as hdf:
        filter_nicknames = [
            f.decode() if isinstance(f, bytes) else f for f in hdf.attrs["_fields"]
        ]
        tcurves = []
        for nickname in filter_nicknames:
            tcurve = TransmissionCurve(
                hdf[nickname]["wave"][:], hdf[nickname]["transmission"][:]
            )
            tcurves.append(tcurve)

        TCurves = namedtuple("TCurves", filter_nicknames)
        tcurves = TCurves(*tcurves)
    return tcurves


def load_diffsky_param_collection(drn_mock, mock_version_name):
    """"""
    bn = BNPAT_PARAM_COLLECTION.format(mock_version_name)
    fn = os.path.join(drn_mock, bn)
    flat_diffsky_params = iou.load_namedtuple_from_hdf5(fn)
    param_collection = dpwm.get_param_collection_from_flat_array(flat_diffsky_params)
    return param_collection


def load_diffsky_param_collection_merging(drn_mock, mock_version_name):
    """"""
    bn = BNPAT_PARAM_COLLECTION.format(mock_version_name)
    fn = os.path.join(drn_mock, bn)
    flat_diffsky_params = iou.load_namedtuple_from_hdf5(fn)
    param_collection = dpwm.get_param_collection_from_flat_array(flat_diffsky_params)
    return param_collection


def infer_lc_patch_stepnum_from_bname(bn_mock):
    stepnum, lc_patch = bn_mock.split("-")[1].split(".")[:2]
    return int(stepnum), int(lc_patch)


def write_diffsky_param_collection(drn_mock, mock_version_name, param_collection):
    """"""
    bn = BNPAT_PARAM_COLLECTION.format(mock_version_name)
    fn_out = os.path.join(drn_mock, bn)
    flat_diffsky_params = dpwm.unroll_param_collection_into_flat_array(
        *param_collection
    )
    DiffskyParams = namedtuple("DiffskyParams", dpwm.get_flat_param_names())
    flat_diffsky_params = DiffskyParams(*flat_diffsky_params)

    iou.write_namedtuple_to_hdf5(flat_diffsky_params, fn_out)


def write_diffsky_param_collection_merging(
    drn_mock, mock_version_name, param_collection
):
    """"""
    bn = BNPAT_PARAM_COLLECTION.format(mock_version_name)
    fn_out = os.path.join(drn_mock, bn)
    flat_diffsky_params = dpwm.unroll_param_collection_into_flat_array(
        *param_collection
    )
    DiffskyParams = namedtuple("DiffskyParams", dpwm.get_flat_param_names())
    flat_diffsky_params = DiffskyParams(*flat_diffsky_params)

    iou.write_namedtuple_to_hdf5(flat_diffsky_params, fn_out)


def load_diffsky_sim_info(fn_mock):
    with h5py.File(fn_mock, "r") as hdf:
        sim_name = hdf["metadata/nbody_info"].attrs["sim_name"]
    sim_info = load_lc_cf.get_diffsky_info_from_hacc_sim(sim_name)
    return sim_info


def write_ancillary_data(
    drn_out, mock_version_name, sim_info, param_collection, tcurves, ssp_data
):
    write_diffsky_t_table(drn_out, mock_version_name, sim_info)
    write_diffsky_param_collection(drn_out, mock_version_name, param_collection)
    write_diffsky_tcurves_to_disk(drn_out, mock_version_name, tcurves)
    write_diffsky_ssp_data_to_disk(drn_out, mock_version_name, ssp_data)


def write_ancillary_data_merging(
    drn_out, mock_version_name, sim_info, param_collection, tcurves, ssp_data
):
    write_diffsky_t_table(drn_out, mock_version_name, sim_info)
    write_diffsky_param_collection_merging(drn_out, mock_version_name, param_collection)
    write_diffsky_tcurves_to_disk(drn_out, mock_version_name, tcurves)
    write_diffsky_ssp_data_to_disk(drn_out, mock_version_name, ssp_data)


def get_dsps_transmission_curves(filter_nicknames, drn=None):
    bn_pat_list = [name + "*" for name in filter_nicknames]
    TCurves = namedtuple("TCurves", filter_nicknames)
    tcurves = TCurves(
        *[load_transmission_curve(bn_pat=bn_pat, drn=drn) for bn_pat in bn_pat_list]
    )
    return tcurves


def write_diffsky_t_table(drn_mock, mock_version_name, sim_info):
    t_table = np.linspace(T_TABLE_MIN, 10**sim_info.lgt0, N_T_TABLE)

    bn_t_table = f"diffsky_{mock_version_name}_t_table.hdf5"
    fn_t_table = os.path.join(drn_mock, bn_t_table)
    with h5py.File(fn_t_table, "w") as hdf_out:
        hdf_out["t_table"] = t_table


def load_diffsky_t_table(drn_mock, mock_version_name):
    bn_t_table = f"diffsky_{mock_version_name}_t_table.hdf5"
    fn_t_table = os.path.join(drn_mock, bn_t_table)
    with h5py.File(fn_t_table, "r") as hdf:
        t_table = hdf["t_table"][:]
    return t_table


def load_diffsky_z_phot_table(fn_mock):
    with h5py.File(fn_mock, "r") as hdf:
        z_phot_table = hdf["metadata/z_phot_table"][:]
    return z_phot_table


def get_imputed_velocity(vx, vy, vz, ran_key, std_v=500.0):
    """Overwrite zero-valued velocities with random normal data"""
    msk_imputed = (vx == 0) & (vy == 0) & (vz == 0)
    vran = jran.normal(ran_key, (vx.size, 3)) * std_v
    v = np.array((vx, vy, vz)).T
    imputed_v = np.where(msk_imputed.reshape((-1, 1)), vran, v)
    vx_imputed = imputed_v[:, 0]
    vy_imputed = imputed_v[:, 1]
    vz_imputed = imputed_v[:, 2]
    return vx_imputed, vy_imputed, vz_imputed, msk_imputed


def write_batched_lc_sfh_mock_to_disk(fnout, lc_data, diffsky_data):
    """"""
    write_batched_mock_data(fnout, lc_data, LC_DATA_KEYS_OUT, dataset="data")
    write_batched_mock_data(fnout, diffsky_data, DIFFSKY_DATA_KEYS_OUT, dataset="data")

    ra, dec = hlu._get_lon_lat_from_theta_phi(lc_data["theta"], lc_data["phi"])
    ra_dec_dict = dict(ra=ra, dec=dec)
    write_batched_mock_data(
        fnout, ra_dec_dict, list(ra_dec_dict.keys()), dataset="data"
    )


def write_batched_lc_sed_mock_to_disk(
    fnout,
    phot_info,
    lc_data,
    diffsky_data,
    filter_nicknames,
    lineflux_nicknames,
    incl_in_situ=False,
):
    write_batched_lc_sfh_mock_to_disk(fnout, lc_data, diffsky_data)

    photline_dict = dict()
    for iband, name in enumerate(filter_nicknames):
        photline_dict[name] = phot_info["obs_mags"][:, iband]
        if incl_in_situ:
            photline_dict[name + "_in_situ"] = phot_info["obs_mags_in_situ"][:, iband]

    if incl_in_situ:
        photline_dict["logsm_obs_in_situ"] = phot_info["logsm_obs_in_situ"]
        assert phot_info["logsm_obs_in_situ"].shape == phot_info["logsm_obs"].shape

    for linename in lineflux_nicknames:
        photline_dict[linename] = phot_info[linename]

    write_batched_mock_data(
        fnout, photline_dict, list(photline_dict.keys()), dataset="data"
    )

    phot_info_colnames = [
        *DEFAULT_BURST_PARAMS._fields,
        *DEFAULT_DUST_PARAMS._fields,
        "mc_sfh_type",
        *PHOT_INFO_KEYS_OUT,
    ]
    write_batched_mock_data(fnout, phot_info, phot_info_colnames, dataset="data")


def write_batched_lc_dbk_sed_mock_to_disk(
    fnout,
    phot_info,
    lc_data,
    diffsky_data,
    filter_nicknames,
    lineflux_nicknames,
    incl_in_situ=False,
):

    write_batched_lc_sed_mock_to_disk(
        fnout,
        phot_info,
        lc_data,
        diffsky_data,
        filter_nicknames,
        lineflux_nicknames,
        incl_in_situ=incl_in_situ,
    )

    dbk_phot_dict = dict()
    for iband, name in enumerate(filter_nicknames):
        dbk_phot_dict[name + "_bulge"] = phot_info["obs_mags_bulge"][:, iband]
        dbk_phot_dict[name + "_disk"] = phot_info["obs_mags_disk"][:, iband]
        dbk_phot_dict[name + "_knots"] = phot_info["obs_mags_knots"][:, iband]
        dbk_phot_dict["fknot"] = phot_info["fknot"]
        dbk_phot_dict["uran_fbulge"] = phot_info["uran_fbulge"]
        if incl_in_situ:
            dbk_phot_dict[name + "_in_situ" + "_bulge"] = phot_info[
                "obs_mags_bulge_in_situ"
            ][:, iband]
            dbk_phot_dict[name + "_in_situ" + "_disk"] = phot_info[
                "obs_mags_disk_in_situ"
            ][:, iband]
            dbk_phot_dict[name + "_in_situ" + "_knots"] = phot_info[
                "obs_mags_knots_in_situ"
            ][:, iband]

    write_batched_mock_data(
        fnout, dbk_phot_dict, list(dbk_phot_dict.keys()), dataset="data"
    )

    diffsky_data_colnames = [
        *MORPH_KEYS_OUT,
        *BLACK_HOLE_KEYS_OUT,
        *ORIENTATION_KEYS,
        *SIZE_KEYS,
    ]
    write_batched_mock_data(fnout, diffsky_data, diffsky_data_colnames, dataset="data")


def add_peculiar_velocity_to_mock(
    lc_data, diffsky_data, ran_key=None, impute_vzero=True
):
    # Patch v==0 galaxies
    if impute_vzero:
        assert ran_key is not None, "Must pass ran_key when impute_vzero=True"

        vx, vy, vz, msk_imputed = get_imputed_velocity(
            diffsky_data["vx"], diffsky_data["vy"], diffsky_data["vz"], ran_key
        )
    else:
        vx = diffsky_data["vx"]
        vy = diffsky_data["vy"]
        vz = diffsky_data["vz"]
        msk_imputed = np.zeros(len(vx)).astype(bool)

    diffsky_data["vx"] = vx
    diffsky_data["vy"] = vy
    diffsky_data["vz"] = vz
    diffsky_data["msk_v0"] = msk_imputed

    X = np.array((lc_data["x"], lc_data["y"], lc_data["z"])).T
    V = np.array((diffsky_data["vx"], diffsky_data["vy"], diffsky_data["vz"])).T
    Xnorm = vecu.normalized_vectors(X)
    diffsky_data["vpec"] = vecu.elementwise_dot(V, Xnorm)
    diffsky_data["redshift_obs"] = cosmo_utils.get_redshift_obs_from_redshift_true(
        lc_data["redshift_true"], diffsky_data["vpec"]
    )

    return diffsky_data


def add_diffmah_properties_to_mock(
    diffsky_data, redshift_true, sim_info, ran_key, halo_indx, sec_halo_indx
):
    diffsky_data["t_obs"] = flat_wcdm.age_at_z(redshift_true, *sim_info.cosmo_params)

    mah_params = DEFAULT_MAH_PARAMS._make(
        [diffsky_data[key] for key in DEFAULT_MAH_PARAMS._fields]
    )

    mah_params, msk_has_diffmah_fit = load_lc_cf.get_imputed_mah_params(
        ran_key, diffsky_data, sim_info.lgt0
    )
    for pname, pval in zip(mah_params._fields, mah_params):
        diffsky_data[pname] = pval
    diffsky_data["has_diffmah_fit"] = msk_has_diffmah_fit

    diffsky_data["logmp0"] = logmh_at_t_obs(
        mah_params,
        np.zeros(mah_params.logm0.size) + 10**sim_info.lgt0,
        sim_info.lgt0,
    )

    diffsky_data["logmp_obs"] = logmh_at_t_obs(
        mah_params,
        np.zeros(mah_params.logm0.size) + diffsky_data["t_obs"],
        sim_info.lgt0,
    )

    diffsky_data = load_lc_cf.compute_additional_haloprops(
        diffsky_data, sim_info, halo_indx=halo_indx, sec_halo_indx=sec_halo_indx
    )

    return diffsky_data


def add_dbk_phot_quantities_to_mock(
    sim_info,
    lc_data,
    diffsky_data,
    ssp_data,
    param_collection,
    precomputed_ssp_mag_table,
    z_phot_table,
    wave_eff_table,
    ran_key,
):
    ran_key, mah_key = jran.split(ran_key, 2)
    diffsky_data = add_diffmah_properties_to_mock(
        diffsky_data,
        lc_data["redshift_true"],
        sim_info,
        mah_key,
        lc_data["top_host_idx_chunk"],
        lc_data["secondary_top_host_idx_chunk"],
    )

    mah_params = DEFAULT_MAH_PARAMS._make(
        [diffsky_data[key] for key in DEFAULT_MAH_PARAMS._fields]
    )

    line_wave_table = np.array(ssp_data.ssp_emline_wave)

    mc_merge = 1
    dbk_phot_info, dbk_weights = gd_dbkspkm._mc_dbk_photline_kern_merging(
        ran_key,
        lc_data["redshift_true"],
        diffsky_data["t_obs"],
        mah_params,
        ssp_data,
        precomputed_ssp_mag_table,
        z_phot_table,
        wave_eff_table,
        line_wave_table,
        param_collection.diffstarpop_params,
        param_collection.mzr_params,
        param_collection.spspop_params,
        param_collection.scatter_params,
        param_collection.ssperr_params,
        param_collection.merging_params,
        sim_info.cosmo_params,
        sim_info.fb,
        diffsky_data["logmp_infall"],
        diffsky_data["logmhost_infall"],
        diffsky_data["t_infall"],
        lc_data["central"],
        diffsky_data["sat_weights"],
        diffsky_data["halo_indx"],
        mc_merge,
    )
    # Store contents of matrices of line luminosities into dict with line names
    linelum_dict = dict()
    for i, name in enumerate(ssp_data.ssp_emline_wave._fields):
        linelum_dict[name] = dbk_phot_info.linelum_gal[:, i]
        linelum_dict[name + "_bulge"] = dbk_phot_info.linelum_bulge[:, i]
        linelum_dict[name + "_disk"] = dbk_phot_info.linelum_disk[:, i]
        linelum_dict[name + "_knots"] = dbk_phot_info.linelum_knots[:, i]

    # Convert to dict
    dbk_phot_info = dbk_phot_info._asdict()

    dbk_phot_info["logsm_surv"] = sfh_utils.logsm_surv_obs_galpop(
        dbk_phot_info["t_table"],
        dbk_phot_info["sfh_table"],
        diffsky_data["t_obs"],
        dbk_phot_info["logsm_obs"],
    )

    # Discard columns storing non-tabular data
    dbk_phot_info.pop("t_table")

    # Discard line luminosity matrices and replace with named lines
    dbk_phot_info.pop("linelum_gal")
    dbk_phot_info.pop("linelum_bulge")
    dbk_phot_info.pop("linelum_disk")
    dbk_phot_info.pop("linelum_knots")
    dbk_phot_info.update(linelum_dict)

    return dbk_phot_info, lc_data, diffsky_data


def add_phot_quantities_to_mock(
    sim_info,
    lc_data,
    diffsky_data,
    ssp_data,
    param_collection,
    precomputed_ssp_mag_table,
    z_phot_table,
    wave_eff_table,
    ran_key,
):
    ran_key, mah_key = jran.split(ran_key, 2)
    diffsky_data = add_diffmah_properties_to_mock(
        diffsky_data,
        lc_data["redshift_true"],
        sim_info,
        mah_key,
        lc_data["top_host_idx_chunk"],
        lc_data["secondary_top_host_idx_chunk"],
    )

    mah_params = DEFAULT_MAH_PARAMS._make(
        [diffsky_data[key] for key in DEFAULT_MAH_PARAMS._fields]
    )

    upid = np.where(lc_data["central"] == 1, -1, lc_data["top_host_idx_chunk"])
    lgmu_infall = diffsky_data["logmp_infall"] - diffsky_data["logmhost_infall"]
    gyr_since_infall = diffsky_data["t_obs"] - diffsky_data["t_infall"]
    phot_info, phot_randoms, diffstarpop_results = gd_phkern._mc_phot_kern(
        ran_key,
        lc_data["redshift_true"],
        diffsky_data["t_obs"],
        mah_params,
        upid,
        lgmu_infall,
        diffsky_data["logmhost_infall"],
        gyr_since_infall,
        ssp_data,
        precomputed_ssp_mag_table,
        z_phot_table,
        wave_eff_table,
        param_collection.diffstarpop_params,
        param_collection.mzr_params,
        param_collection.spspop_params,
        param_collection.scatter_params,
        param_collection.ssperr_params,
        param_collection.merging_params,
        sim_info.cosmo_params,
        sim_info.fb,
    )

    # Discard columns storing non-tabular data
    phot_info = phot_info._asdict()
    phot_info.pop("t_table")

    return phot_info, lc_data, diffsky_data


def add_morphology_quantities_to_diffsky_data(
    sim_info, phot_info, lc_data, diffsky_data, morph_key
):
    for pname in dbk.DEFAULT_FBULGE_PARAMS._fields:
        diffsky_data[pname] = phot_info[pname]

    t_table = np.linspace(T_TABLE_MIN, 10**sim_info.lgt0, N_T_TABLE)

    diffsky_data["bulge_to_total"] = interp_vmap(
        diffsky_data["t_obs"],
        t_table,
        phot_info["bulge_to_total_history"],
    )

    morph_key, disk_size_key, bulge_size_key = jran.split(morph_key, 3)
    r50_disk, zscore_disk = smzr_disk.mc_r50_disk_size(
        phot_info["logsm_obs"], lc_data["redshift_true"], disk_size_key
    )
    r50_bulge, zscore_bulge = smzr_bulge.mc_r50_bulge_size(
        phot_info["logsm_obs"], lc_data["redshift_true"], bulge_size_key
    )

    diffsky_data["r50_disk_3d"] = r50_disk
    diffsky_data["r50_bulge_3d"] = r50_bulge
    diffsky_data["zscore_r50_disk"] = zscore_disk
    diffsky_data["zscore_r50_bulge"] = zscore_bulge

    ellipse2d_disk, ellipse2d_bulge = mcdbs.mc_disk_bulge_ellipsoids(
        morph_key,
        diffsky_data["r50_disk_3d"],
        diffsky_data["r50_bulge_3d"],
        lc_data["x_nfw"],
        lc_data["y_nfw"],
        lc_data["z_nfw"],
        envelope=True,
        ellipticity_type=0,
    )

    diffsky_data["beta_disk"] = ellipse2d_disk.beta
    diffsky_data["alpha_disk"] = ellipse2d_disk.alpha
    diffsky_data["ellipticity_disk"] = ellipse2d_disk.ellipticity
    diffsky_data["psi_disk"] = ellipse2d_disk.psi
    diffsky_data["mu_inclination_disk"] = ellipse2d_disk.mu_inclination
    diffsky_data["b_over_a_disk"] = ellipse2d_disk.b_over_a
    diffsky_data["c_over_a_disk"] = ellipse2d_disk.c_over_a

    diffsky_data["beta_bulge"] = ellipse2d_bulge.beta
    diffsky_data["alpha_bulge"] = ellipse2d_bulge.alpha
    diffsky_data["ellipticity_bulge"] = ellipse2d_bulge.ellipticity
    diffsky_data["psi_bulge"] = ellipse2d_bulge.psi
    diffsky_data["mu_inclination_bulge"] = ellipse2d_bulge.mu_inclination
    diffsky_data["b_over_a_bulge"] = ellipse2d_bulge.b_over_a
    diffsky_data["c_over_a_bulge"] = ellipse2d_bulge.c_over_a

    # Jiachuan Xu:
    # Assuming a Gaussian profile, the 2D half-light radius would be 0.765*alpha
    # the 0.765 factor comes from the dimension decrease from 3D to 2D,
    # where a constant radius encloses more mass in 2D.
    diffsky_data["r50_disk_2d"] = 0.765 * diffsky_data["alpha_disk"]
    diffsky_data["r50_bulge_2d"] = 0.765 * diffsky_data["alpha_bulge"]

    return diffsky_data


def add_black_hole_quantities_to_diffsky_data(lc_data, diffsky_data, phot_info):
    bulge_mass = diffsky_data["bulge_to_total"] * 10 ** phot_info["logsm_obs"]
    diffsky_data["black_hole_mass"] = bhm.bh_mass_from_bulge_mass(bulge_mass)

    p_ssfr = approximate_ssfr_percentile(phot_info["logssfr_obs"])
    z = lc_data["redshift_true"].mean()
    _res = monte_carlo_bh_acc_rate(z, diffsky_data["black_hole_mass"], p_ssfr)
    diffsky_data["black_hole_eddington_ratio"] = _res[0]
    diffsky_data["black_hole_accretion_rate"] = _res[1]

    return diffsky_data


def reposition_satellites(sim_info, lc_data, diffsky_data, ran_key, fixed_conc=5.0):
    pos = np.array((lc_data["x"], lc_data["y"], lc_data["z"])).T
    host_pos = [lc_data[key][lc_data["top_host_idx_chunk"]] for key in ("x", "y", "z")]
    host_pos = np.array(host_pos).T
    host_logmp_obs = diffsky_data["logmp_obs"][lc_data["top_host_idx_chunk"]]

    diffsky_data["logmp_obs_host"] = host_logmp_obs
    diffsky_data["x_host"] = host_pos[:, 0]
    diffsky_data["y_host"] = host_pos[:, 1]
    diffsky_data["z_host"] = host_pos[:, 2]

    args = (
        10**host_logmp_obs,
        sim_info.cosmo_params,
        lc_data["redshift_true"],
        "200m",
    )
    host_radius_mpc_phys = hbf.halo_mass_to_halo_radius(*args) / 1000.0
    # xyz coords of host halos are in comoving units, so convert Rhalo to comoving
    host_radius_mpc_com = host_radius_mpc_phys * (1 + lc_data["redshift_true"])

    x1 = lc_data["top_host_infall_fof_halo_eigS1X"]
    y1 = lc_data["top_host_infall_fof_halo_eigS1Y"]
    z1 = lc_data["top_host_infall_fof_halo_eigS1Z"]
    major_axes = np.array((x1, y1, z1)).T

    x2 = lc_data["top_host_infall_fof_halo_eigS2X"]
    y2 = lc_data["top_host_infall_fof_halo_eigS2Y"]
    z2 = lc_data["top_host_infall_fof_halo_eigS2Z"]
    mid_axes = np.array((x2, y2, z2)).T

    n_cores = host_logmp_obs.shape[0]
    conc_key, nfw_key = jran.split(ran_key, 2)

    b_to_a = np.ones(n_cores)
    c_to_a = np.ones(n_cores)
    conc = conc_mass.mc_conc_mass(conc_key, host_logmp_obs, lc_data["redshift_true"])

    args = (nfw_key, host_radius_mpc_com, conc, major_axes, b_to_a, c_to_a)
    host_centric_pos = nfwcs.mc_ellipsoidal_positions(*args, mid_axes=mid_axes)

    new_pos = host_centric_pos + host_pos
    msk_cen = np.reshape(lc_data["central"] == 1, (n_cores, 1))
    new_pos = np.where(msk_cen, pos, new_pos)
    lc_data["x_nfw"] = new_pos[:, 0]
    lc_data["y_nfw"] = new_pos[:, 1]
    lc_data["z_nfw"] = new_pos[:, 2]

    ra, dec = hlu.get_ra_dec(lc_data["x_nfw"], lc_data["y_nfw"], lc_data["z_nfw"])
    lc_data["ra_nfw"] = ra
    lc_data["dec_nfw"] = dec

    return lc_data, diffsky_data


def get_patch_info_from_mock_basename(bn):
    stepnum, patchnum = bn[: bn.find(".diffsky_gals")].split("-")[1].split(".")
    stepnum = int(stepnum)
    patchnum = int(patchnum)
    return stepnum, patchnum


def concatenate_batched_phot_data(phot_batches):
    phot_info = dict()
    for key in phot_batches[0][0].keys():
        try:
            phot_info[key] = np.concatenate([x[0][key] for x in phot_batches])
        except ValueError:
            raise ValueError(f"Unable to concatenate phot_info['{key}']")

    lc_data = dict()
    for key in phot_batches[0][1].keys():
        try:
            lc_data[key] = np.concatenate([x[1][key] for x in phot_batches])
        except ValueError:
            raise ValueError(f"Unable to concatenate lc_data['{key}']")

    diffsky_data = dict()
    for key in phot_batches[0][2].keys():
        try:
            diffsky_data[key] = np.concatenate([x[2][key] for x in phot_batches])
        except ValueError:
            raise ValueError(f"Unable to concatenate diffsky_data['{key}']")

    return phot_info, lc_data, diffsky_data


def write_batched_mock_data(fn_out, data_batch, colnames_out, dataset="data"):
    with h5py.File(fn_out, "a") as hdf_out:
        if dataset not in hdf_out:
            grp = hdf_out.create_group(dataset)
        else:
            grp = hdf_out[dataset]

        for key in colnames_out:
            # Ensure data_batch[key] is an array
            arr = np.asarray(data_batch[key])
            if arr.ndim == 0:
                arr = np.array([arr])

            if key not in grp:
                maxshape = (None,) + arr.shape[1:]

                # Explicitly set chunk size instead of chunks=True
                chunk_size = min(1000, arr.shape[0])
                chunks = (chunk_size,) + arr.shape[1:]

                grp.create_dataset(key, data=arr, maxshape=maxshape, chunks=chunks)
            else:
                current_size = grp[key].shape[0]
                new_size = current_size + arr.shape[0]
                try:
                    grp[key].resize(new_size, axis=0)
                    grp[key][current_size:new_size] = arr
                except (TypeError, RuntimeError) as e:
                    raise TypeError(
                        f"Tried to resize column `{key}`. "
                        f"Original error: {e}. "
                        f"Dataset chunks: {grp[key].chunks}"
                    )
