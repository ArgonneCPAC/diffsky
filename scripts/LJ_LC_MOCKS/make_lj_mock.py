"""Script to make an SED mock to populate a Last Journey lightcone

To run a unit test of this script:
    python scripts/LJ_LC_MOCKS/make_lj_mock.py scripts/LJ_LC_MOCKS/testing_lj_mock_config.yaml -machine poboy
    python scripts/LJ_LC_MOCKS/add_galaxy_id_to_mock.py scripts/LJ_LC_MOCKS/testing_lj_mock_config.yaml -drn_mock ci_test_output/dummy_version_name
    python scripts/LJ_LC_MOCKS/inspect_lc_mock.py scripts/LJ_LC_MOCKS/testing_lj_mock_config.yaml -ignore_synth

To run a local test on poboy:
    mpiexec -n 2 python scripts/LJ_LC_MOCKS/make_lj_mock.py scripts/LJ_LC_MOCKS/poboy_testing_lj_mock_config.yaml
    python scripts/LJ_LC_MOCKS/inspect_lc_mock.py scripts/LJ_LC_MOCKS/poboy_testing_lj_mock_config.yaml -ignore_synth

"""

import argparse
import gc
import os
import shutil
import sys

# noqa
from glob import glob
from time import sleep, time

import h5py
import jax
import numpy as np
import yaml
from dsps.data_loaders import load_emline_info
from jax import random as jran
from mpi4py import MPI

from diffsky import phot_utils
from diffsky.data_loaders import load_ssp_templates, mpi_utils
from diffsky.data_loaders.hacc_utils import lc_mock as lcmp_repro
from diffsky.data_loaders.hacc_utils import lightcone_utils as hlu
from diffsky.data_loaders.hacc_utils import load_lc_cf
from diffsky.data_loaders.hacc_utils import load_lc_cf_synthetic as llcs
from diffsky.data_loaders.hacc_utils import metadata_mock
from diffsky.data_loaders.mock_utils import get_mock_version_name
from diffsky.experimental import mc_lightcone_halos as mclh
from diffsky.param_utils import DIFFSKY_FIT_PARAMS
from diffsky.sed_models.ou26 import diffsky_param_wrapper_merging as dpwm
from diffsky.sed_models.ou26 import precompute_ssp_phot as psspp

DRN_LJ_CF_LCRC = "/lcrc/group/cosmodata/simulations/LastJourney/coretrees/forest"
DRN_LJ_CF_POBOY = "/Users/aphearin/work/DATA/LastJourney/coretrees"

DRN_LJ_LC_LCRC = "/lcrc/group/cosmodata/simulations/LastJourney/coretrees/core-lc-9"
DRN_LJ_LC_POBOY = "/Users/aphearin/work/DATA/LastJourney/core-lc-9"
DRN_LJ_LC_GITHUB = "LastJourney/core-lc-9"


SIM_NAME = "LastJourney"

LSST_FILTER_NICKNAMES = [f"lsst_{x}" for x in ("u", "g", "r", "i", "z", "y")]

ROMAN_FILTER_NICKNAMES = (
    "roman_F062",
    "roman_F087",
    "roman_F106",
    "roman_F129",
    "roman_F158",
    "roman_F184",
    "roman_F146",
    "roman_F213",
    "roman_Prism",
    "roman_Grism_1stOrder",
    "roman_Grism_0thOrder",
)
OUTPUT_FILTER_NICKNAMES = (*LSST_FILTER_NICKNAMES, *ROMAN_FILTER_NICKNAMES)
OUTPUT_LINE_NICKNAMES = ("Ba_alpha_6563", "Ba_beta_4861")
_THIS_DRNAME = os.path.dirname(os.path.abspath(__file__))
FN_GRS_PIT_EMLINE_INFO = os.path.join(_THIS_DRNAME, "emlines_info_grs_pit.dat")

SSP_SED_BNAME = "fsps_v0.4.7_mist_c3k_a_kroupa_wNE_logGasU-2.0_logGasZ0.0.h5"


if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank, nranks = comm.Get_rank(), comm.Get_size()

    parser = argparse.ArgumentParser()

    parser.add_argument("config_yaml", help="YAML configuration file")
    parser.add_argument(
        "-synthetic_cores",
        help="Make mock with synthetic centrals. Overrides config_yaml when not -1",
        default=-1,
        type=int,
    )
    parser.add_argument(
        "-machine", help="Machine name. Overrides config_yaml.", default=""
    )
    parser.add_argument(
        "-drn_out",
        default="",
        help="Output directory. Overrides config_yaml."
        "If empty, mock_version_name will be appended to drn_out in config_yaml.",
    )
    parser.add_argument(
        "-infer_mockname",
        help="Infer mock_version_name from directory",
        action="store_true",
    )
    parser.add_argument("-resume", action="store_true")
    parser.add_argument("-skip_job", action="store_true")

    cl_args = parser.parse_args()
    config_path = cl_args.config_yaml
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    machine = cl_args.machine
    if machine == "":
        machine = config.get("machine", "lcrc")

    z_min = float(config["z_min"])
    z_max = float(config["z_max"])
    istart = int(config["istart"])
    iend = int(config["iend"])
    fn_patch_list = config.get("fn_patch_list", None)
    mock_nickname = config["mock_nickname"]

    resume = cl_args.resume or config.get("resume", False)
    skip_job = cl_args.skip_job or config.get("skip_job", False)

    mock_version_name_in = config.get("mock_version_name", "")
    lsst_only = config.get("lsst_only", False)
    cosmos_fit = config.get("cosmos_fit", "")
    sfh_model = config.get("sfh_model", "tng")
    itest = config.get("itest", 0)
    sim_name = config.get("sim_name", SIM_NAME)
    synthetic_cores = config.get("synthetic_cores", 0)
    lgmp_min = config.get("lgmp_min", -1.0)
    lgmp_max = config.get("lgmp_max", -1.0)
    batch_size = config.get("batch_size", 10_000)
    no_dbk = config.get("no_dbk", False)
    no_sed = config.get("no_sed", False)
    incl_in_situ = config.get("incl_in_situ", False)
    bn_ssp_data = config.get("bn_ssp_data", SSP_SED_BNAME)
    emline_names = config.get("emline_names", OUTPUT_LINE_NICKNAMES)

    if cl_args.synthetic_cores != -1:
        # override the yaml file (convenient for job submission scripts)
        synthetic_cores = cl_args.synthetic_cores

    if cl_args.infer_mockname:
        _fn_list = glob(os.path.join(config["drn_out"], mock_nickname + "_*"))
        mock_version_name = os.path.basename(_fn_list[0])
    else:
        if mock_version_name_in == "":
            mock_version_name = get_mock_version_name(mock_nickname)
        else:
            mock_version_name = mock_version_name_in

    if cl_args.drn_out == "":
        drn_out = os.path.join(config["drn_out"], mock_version_name)
    else:
        drn_out = cl_args.drn_out

    if rank == 0:
        os.makedirs(drn_out, exist_ok=True)

        yaml_bname = os.path.basename(config_path)
        yaml_outname = os.path.join(drn_out, yaml_bname)
        if os.path.exists(yaml_outname):
            pass
        else:
            shutil.copy2(config_path, drn_out)
    comm.Barrier()

    if lsst_only:
        OUTPUT_FILTER_NICKNAMES = (*LSST_FILTER_NICKNAMES,)

    if synthetic_cores == 1:

        try:
            assert lgmp_min != -1
            assert lgmp_max != -1
        except AssertionError:
            msg = f"When argument synthetic_cores={synthetic_cores} "
            msg += "must specify lgmp_min and lgmp_max"
            raise ValueError(msg)

    if machine == "poboy":
        indir_lc_data = DRN_LJ_LC_POBOY
    elif machine == "lcrc":
        indir_lc_data = DRN_LJ_LC_LCRC
    elif machine == "github":
        indir_lc_data = DRN_LJ_LC_GITHUB

    if emline_names == "roman_grs_pit":
        emline_dict = load_emline_info.read_emlines_info_fsps(FN_GRS_PIT_EMLINE_INFO)
        emline_names = list(emline_dict.keys())

    ran_key = jran.key(rank)

    sim_info = load_lc_cf.get_diffsky_info_from_hacc_sim(sim_name)

    if itest == 1:
        lc_patch_list = [0, 1]
    else:
        if fn_patch_list is not None:
            lc_patch_list = np.loadtxt(fn_patch_list).astype(int)
            msg = f"{fn_patch_list} contains repeated entries"
            assert len(lc_patch_list) == len(np.unique(lc_patch_list)), msg
        else:
            lc_patch_list = np.arange(istart, iend).astype(int)
    if rank == 0:
        print(f"Making mock with lc_patch_list={lc_patch_list}")

    output_timesteps = hlu.get_timesteps_in_zrange(sim_name, z_min, z_max)

    ssp_data = load_ssp_templates(bn=bn_ssp_data)
    ssp_data = load_emline_info.get_subset_emline_data(ssp_data, emline_names)

    # Check that the SSP data includes all necessary lines
    for line_name in emline_names:
        assert line_name in ssp_data.ssp_emline_wave._fields

    param_collection = DIFFSKY_FIT_PARAMS[cosmos_fit]
    dpwm.check_param_collection_is_ok(param_collection)

    n_z_phot_table = 15

    tcurves = lcmp_repro.get_dsps_transmission_curves(OUTPUT_FILTER_NICKNAMES)
    assert len(tcurves) == len(OUTPUT_FILTER_NICKNAMES)

    msg = f"Path to simulation data = {os.path.abspath(indir_lc_data)}"
    if rank == 0:
        print(msg)

    # Get complete list of files to process
    fn_lc_cores_list = []
    for lc_patch in lc_patch_list:
        for stepnum in output_timesteps:
            bn_lc_cores = lcmp_repro.LC_CORES_BNPAT.format(stepnum, lc_patch)
            fn_lc_cores = os.path.join(indir_lc_data, f"step_{stepnum}", bn_lc_cores)
            fn_lc_cores_list.append(fn_lc_cores)

    # Skip already-complete files if running in resume mode
    skipped = 0
    if resume:
        if rank != 0:
            idx_incomplete = None
        elif rank == 0:
            print("\n...Running mock production in resume mode")
            idx_incomplete = []
            for idx, fn_lc_cores in enumerate(fn_lc_cores_list):
                bn_lc_cores = os.path.basename(fn_lc_cores)
                stepnum, lc_patch = hlu.get_stepnum_and_skypatch_from_lc_bname(
                    bn_lc_cores
                )
                bn_out = lcmp_repro.LC_MOCK_BNPAT.format(stepnum, lc_patch)
                if synthetic_cores == 1:
                    bn_out = bn_out.replace(".hdf5", ".synthetic_halos.hdf5")
                fn_out = os.path.join(drn_out, bn_out)
                fn_exists, fn_is_complete = lcmp_repro.check_mock_data_file_is_complete(
                    fn_out
                )
                if not fn_exists:
                    print(f"{fn_out} does not exist")
                else:
                    if not fn_is_complete:
                        print(f"{fn_out} is incomplete")

                if fn_is_complete:
                    skipped += 1
                else:
                    idx_incomplete.append(idx)

        idx_incomplete = comm.bcast(idx_incomplete, root=0)
        fn_lc_cores_list = [fn_lc_cores_list[idx] for idx in idx_incomplete]

    if len(fn_lc_cores_list) == 0:
        if rank == 0:
            print(f"resume=={resume} and all requested files are already complete")
        sys.exit(0)
    else:
        if rank == 0:
            print(f"{skipped} mock files already complete")
            print(f"{len(fn_lc_cores_list)} mock files remaining\n")
        if skip_job:
            sys.exit(0)

    if synthetic_cores == 0:
        fn_sizes = [os.path.getsize(fn) for fn in fn_lc_cores_list]
    else:
        fn_sizes = []
        for fn in fn_lc_cores_list:
            bn = os.path.basename(fn)
            stepnum, lc_patch = [int(x) for x in bn.split("-")[1].split(".")[:2]]
            fn_size = hlu._estimate_nhalos_sky_patch(sim_name, stepnum)
            fn_sizes.append(fn_size)
    rank_assignments, __ = mpi_utils.distribute_files_by_size(fn_sizes, nranks)
    fn_lc_cores_list_for_rank = [fn_lc_cores_list[i] for i in rank_assignments[rank]]

    print(f"\nFor rank = {rank}:")
    print(fn_lc_cores_list_for_rank)
    print("\n")

    start_script = time()
    for fn_lc_cores in fn_lc_cores_list_for_rank:
        gc.collect()

        bn_lc_cores = os.path.basename(fn_lc_cores)
        stepnum, lc_patch = hlu.get_stepnum_and_skypatch_from_lc_bname(bn_lc_cores)

        lc_patch_info = llcs.get_lc_patch_info_from_lc_cores(fn_lc_cores, sim_name)

        bn_out = lcmp_repro.LC_MOCK_BNPAT.format(stepnum, lc_patch)
        if synthetic_cores == 1:
            bn_out = bn_out.replace(".hdf5", ".synthetic_halos.hdf5")

        fn_out = os.path.join(drn_out, bn_out)
        if os.path.exists(fn_out):
            os.remove(fn_out)

        if rank == 0:
            print(f"...working on {os.path.basename(fn_lc_cores)}")

        ran_key, patch_key = jran.split(ran_key, 2)

        if synthetic_cores == 0:
            with h5py.File(fn_lc_cores, "r") as hdf:
                nhalos_estimate = hdf["data"]["core_tag"].shape[0]
                z_min_shell = 1.0 / hdf["data"]["scale_factor"][:].max() - 1
                z_max_shell = 1.0 / hdf["data"]["scale_factor"][:].min() - 1
        elif synthetic_cores == 1:
            mean_nhalos = mclh.estimate_nhalos_in_lightcone(
                lgmp_min,
                lc_patch_info.z_lo,
                lc_patch_info.z_hi,
                lc_patch_info.sky_area_degsq,
                lgmp_max=lgmp_max,
            )
            nhalos_estimate = int(np.round(mean_nhalos))
            z_min_shell = lc_patch_info.z_lo
            z_max_shell = lc_patch_info.z_hi

        # Define redshift table used for magnitude interpolation
        _EPS = 1e-3
        z_min = min(lc_patch_info.z_lo, z_min_shell) - _EPS
        z_max = max(lc_patch_info.z_hi, z_max_shell) + _EPS

        z_min_cutoff = 1e-3
        if z_min < z_min_cutoff:
            z_min = z_min_shell / 2

        z_phot_table = np.linspace(z_min, z_max, n_z_phot_table)

        # Precompute photometry at each element of the redshift table
        wave_eff_table = phot_utils.get_wave_eff_table(z_phot_table, tcurves)

        precomputed_ssp_mag_table = psspp.get_precompute_ssp_mag_redshift_table(
            tcurves, ssp_data, z_phot_table, sim_info.cosmo_params
        )

        if batch_size >= nhalos_estimate:
            nchunks = 1
        else:
            nchunks = nhalos_estimate // batch_size
        msg = f"Loading {nhalos_estimate} halos in {nchunks} chunks with batch_size={batch_size}"
        if rank == 0:
            print(msg)

        n_cuml_fn = 0
        for chunknum in range(0, nchunks):
            jax.clear_caches()
            gc.collect()

            patch_key, batch_key = jran.split(patch_key)

            if synthetic_cores == 0:
                lc_data_batch, diffsky_data_batch = load_lc_cf.load_lc_cf_chunk(
                    fn_lc_cores,
                    nchunks=nchunks,
                    chunknum=chunknum,
                    sim_name=sim_name,
                    convert_mpch_to_mpc=True,
                    convert_vcom_to_vphys=True,
                )
            else:
                downsample_factor = nhalos_estimate / batch_size
                downsample_factor = max(downsample_factor, 1)
                batch_key, synthetic_lc_key = jran.split(batch_key, 2)
                lc_data_batch, diffsky_data_batch = llcs.load_lc_diffsky_patch_data(
                    fn_lc_cores,
                    sim_name,
                    synthetic_lc_key,
                    lgmp_min,
                    lgmp_max,
                    downsample_factor=downsample_factor,
                    read_start=n_cuml_fn,
                )

            n_gals_batch = len(lc_data_batch["core_tag"])
            n_cuml_fn += n_gals_batch
            lc_data_batch["stepnum"] = np.zeros(n_gals_batch).astype(int) + stepnum
            lc_data_batch["lc_patch"] = np.zeros(n_gals_batch).astype(int) + lc_patch

            batch_key, vzero_key = jran.split(batch_key, 2)
            diffsky_data_batch = lcmp_repro.add_peculiar_velocity_to_mock(
                lc_data_batch, diffsky_data_batch, ran_key=vzero_key, impute_vzero=True
            )

            batch_key, phot_key = jran.split(batch_key, 2)
            if no_sed:
                raise NotImplementedError(
                    "SFH-only mock production not implemented yet"
                )
            else:
                args = (
                    sim_info,
                    lc_data_batch,
                    diffsky_data_batch,
                    ssp_data,
                    param_collection,
                    precomputed_ssp_mag_table,
                    z_phot_table,
                    wave_eff_table,
                    phot_key,
                )
                _res = lcmp_repro.add_dbk_phot_quantities_to_mock(*args)
                phot_info_batch, lc_data_batch, diffsky_data_batch = _res

                batch_key, nfw_key = jran.split(batch_key, 2)
                lc_data_batch, diffsky_data_batch = lcmp_repro.reposition_satellites(
                    sim_info, lc_data_batch, diffsky_data_batch, nfw_key
                )

                batch_key, morph_key = jran.split(batch_key, 2)
                diffsky_data_batch = (
                    lcmp_repro.add_morphology_quantities_to_diffsky_data(
                        sim_info,
                        phot_info_batch,
                        lc_data_batch,
                        diffsky_data_batch,
                        morph_key,
                    )
                )

                diffsky_data_batch = (
                    lcmp_repro.add_black_hole_quantities_to_diffsky_data(
                        lc_data_batch, diffsky_data_batch, phot_info_batch
                    )
                )

            if no_sed:
                raise NotImplementedError(
                    "SFH-only mock production not implemented yet"
                )
            else:
                if no_dbk:
                    lcmp_repro.write_batched_lc_sed_mock_to_disk(
                        fn_out,
                        phot_info_batch,
                        lc_data_batch,
                        diffsky_data_batch,
                        OUTPUT_FILTER_NICKNAMES,
                        emline_names,
                        incl_in_situ=incl_in_situ,
                    )
                else:
                    lcmp_repro.write_batched_lc_dbk_sed_mock_to_disk(
                        fn_out,
                        phot_info_batch,
                        lc_data_batch,
                        diffsky_data_batch,
                        OUTPUT_FILTER_NICKNAMES,
                        emline_names,
                        incl_in_situ=incl_in_situ,
                    )

            lcmp_repro.write_batched_mock_data(
                fn_out,
                lc_data_batch,
                lcmp_repro.LC_DATA_NFW_KEYS_OUT,
                dataset="data",
            )
            lcmp_repro.write_batched_mock_data(
                fn_out,
                diffsky_data_batch,
                lcmp_repro.DIFFSKY_DATA_NFW_HOST_KEYS_OUT,
                dataset="data",
            )

        metadata_mock.append_index_metadata(
            fn_out, os.path.join(indir_lc_data, f"step_{stepnum}"), synthetic_cores
        )

        gc.collect()
        jax.clear_caches()

        if no_dbk:
            exclude_colnames = lcmp_repro.DBK_KEYS
        else:
            exclude_colnames = []

        metadata_mock.append_metadata(
            fn_out,
            sim_name,
            mock_version_name,
            z_phot_table,
            OUTPUT_FILTER_NICKNAMES,
            emline_names,
            exclude_colnames=exclude_colnames,
            no_dbk=no_dbk,
            incl_in_situ=incl_in_situ,
        )
        metadata_mock.append_write_complete(fn_out)

        if rank == 0:
            print("All ranks completing file operations...", flush=True)

            bn_sky_decomp = "lc_cores-decomposition.txt"
            fn_sky_decomp = os.path.join(indir_lc_data, bn_sky_decomp)
            if os.path.isfile(fn_sky_decomp):
                shutil.copy2(fn_sky_decomp, drn_out)

            lcmp_repro.write_ancillary_data_merging(
                drn_out,
                mock_version_name,
                sim_info,
                param_collection,
                tcurves,
                ssp_data,
            )

        gc.collect()
        jax.clear_caches()

    end_script = time()
    runtime = (end_script - start_script) / 60.0

    end_script = time()
    n_patches = len(lc_patch_list)
    runtime = (end_script - start_script) / 60.0
    if rank == 0:
        print("All ranks completing script...", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    sleep(1)
    comm.Barrier()
    msg = f"Total runtime for {n_patches} patches = {runtime:.1f} minutes"
    if rank == 0:
        print(msg)
