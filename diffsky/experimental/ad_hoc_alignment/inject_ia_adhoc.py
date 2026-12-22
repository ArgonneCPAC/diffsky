"""
Inject IA into Diffsky Mock Catalog
Author: Jiachuan Xu

This script is a standalone script that injects intrinsic alignment (IA) ad hoc
into a Diffsky mock catalog in the native Diffsky format, by re-drawing the 3D
orientation of every galaxy and re-projecting its disk and bulge onto the sky.

IA strategy:
- resolved central galaxies: align with the host halo major axis (eigS3)
- unresolved central galaxies (e.g. synthetic cores): random orientation
- satellite galaxies: radial alignment to the position vector from the host halo
  center (x_host, y_host, z_host) to the satellite
Alignment strengths are the Dimroth-Watson mu of intrinsic_alignment: 1 = parallel,
0 = random, -1 = perpendicular.

Conventions:
- Positions are comoving Mpc in the lightcone frame: observer at the origin, +z to
  the north celestial pole, +x to RA = 0, Dec = 0. RA/Dec (ra_nfw, dec_nfw) must be
  consistent with the positions under this mapping.
- The disk and bulge of a galaxy share the same 3D orientation. Unlike
  mc_disk_bulge_ellipsoids, no disk-bulge position-angle misalignment is added.
- psi is measured from West toward North, in [-π/2, π/2); see
  ellipse_proj_kernels for the conversion to other position-angle and ellipticity
  conventions.
- The 3D sizes and axis ratios are unchanged; only orientations and the projected
  quantities change.

Native Diffsky format: HDF5 file with filename convention
    lc_cores-aaa.b.diffsky_gals.hdf5
where aaa is the timestep index and b is the lightcone patch index. Redshift
decreases as stepnumber increases. The HDF5 file structure is a flat table, a
"data" group with one 1D dataset per column. Lensed catalogs (after
scripts/LJ_LENSING/lj_lensing_script.py) also hold the sub-groups
unlensed_magnitudes and unlensed_fluxes inside "data"; they are copied to the
output unchanged. Example structure is shown below:
    data
      |- stepnum
      |- ra
      |- dec
      |- ...
      |- central
      |- unlensed_magnitudes  (lensed catalogs only)
      |    |- lsst_g
      |    |- ...
    metadata
The OpenCosmo format (cores/, synth_cores/, header/) is not supported.

Columns read: central, core_tag (optional), ra_nfw, dec_nfw, x_nfw, y_nfw, z_nfw,
x_host, y_host, z_host, top_host_infall_fof_halo_eigS{1,2,3}{X,Y,Z},
r50_disk_3d, r50_bulge_3d, b_over_a_disk, c_over_a_disk, b_over_a_bulge,
c_over_a_bulge.

Columns overwritten, for both _disk and _bulge: alpha, beta, psi, ellipticity
(type 0, 1 - beta/alpha, as in the original catalog), r50 (r50_*_2d) and
mu_inclination. Everything else, including the "metadata" group and the column
attributes, is copied unchanged.
"""

import jax.numpy as jnp
import jax.random as jran

from diffsky.ellipsoidal_shapes import ellipse_proj_kernels as eproj
from diffsky.ellipsoidal_shapes import mc_disk_bulge_shapes as mcdbs
from diffsky.experimental.ad_hoc_alignment.intrinsic_alignment import (
    align_radially,
    align_to_halo,
    get_radial_vector,
)


def alignment_worker(
    dataset,
    mu_central,
    mu_satellite,
    central_mask,
    synthetic_mask,
    box_size_in_cMpc=jnp.inf,
    envelope=True,
    ellipticity_type=0,
    seed=514,
):
    """
    Worker function to align the galaxies in the dataset according to the
    specified alignment parameters.

    The alignment is done in the following way:
    - Central galaxies:
        - Resolved: align to the host halo shape (central_alignment)
        - Unresolved: random orientation
    - Satellite galaxies:
        - Resolved and unresolved: align towards halo center (satellite_alignment)
        - Exactly at the host center (no radial direction): random orientation
    Galaxies given a random orientation are counted and reported before aligning.

    All the galaxies have both disk and bulge components sharing the same 3D
    orientation, so there is no disk-bulge misalignment.

    Parameters
    ----------
    dataset : dict of array_like, shape (N,) each
        The galaxy catalog, with the columns listed in the module docstring.

    mu_central : float or jax.numpy.ndarray, shape (N,)
        The alignment strength mu in [-1, 1] for central galaxies (1 = parallel to
        the halo major axis, 0 = random, -1 = perpendicular). If float, the same
        alignment strength is applied to all central galaxies. If array, it should
        have the same length as the number of galaxies, and each galaxy has
        individual alignment strength. Unresolved (synthetic) centrals are set to
        mu=0 in this function.

    mu_satellite : float or jax.numpy.ndarray, shape (N,)
        The alignment strength mu in [-1, 1] for satellite galaxies (1 = parallel
        to the radial direction, 0 = random, -1 = perpendicular). If float, the
        same alignment strength is applied to all satellite galaxies. If array, it
        should have the same length as the number of galaxies, and each galaxy has
        individual alignment strength.

    central_mask : array-like of bool, shape (N,)
        Boolean mask, 1 = central galaxies, 0 = satellite galaxies.

    synthetic_mask : array-like of bool, shape (N,)
        Boolean mask of the centrals without a measured host halo shape, e.g. from
        get_unresolved_central_mask: 1 = unresolved (e.g. synthetic) central,
        0 = otherwise. It only affects centrals; satellites are always aligned
        radially.

    box_size_in_cMpc : float, optional
        The size of the simulation box in comoving Mpc, for periodic boundary
        conditions of the satellite radial vectors. Default is inf (no periodic
        boundary conditions), appropriate for lightcone positions.

    envelope : bool, optional
        If True (default), project the silhouette of each ellipsoid; if False, its
        central cross-section. See ellipse_proj_kernels.

    ellipticity_type : int, optional
        Definition of the ellipticity, see ellipse_proj_kernels. Default is 0,
        ellipticity = 1 - beta/alpha, which matches the original catalog.

    seed : int, optional
        Random seed for reproducibility. Default is 514.

    Returns
    -------
    Ellipse2D_disk : mc_disk_bulge_shapes.Ellipse2DParams
        The projected 2D ellipse parameters for the disk component of each galaxy,
        with its inclination mu_inclination and 3D axis ratios. alpha and beta are
        in the units of r50_disk_3d (kpc); psi is measured from West toward North.

    Ellipse2D_bulge : mc_disk_bulge_shapes.Ellipse2DParams
        The same for the bulge component of each galaxy.

    galaxy_axes : dict
        Unit vectors of the aligned galaxy axes in the simulation frame, with keys
        "gal_A" (major), "gal_B" (intermediate) and "gal_C" (minor), each of shape
        (N, 3).
    """
    key_central, key_satellite = jran.split(jran.PRNGKey(seed))
    # Get the axes in the observed RA/Dec frame for each galaxy, for shape projection.
    # x_prime = west, y_prime = north, z_prime = -LOS (toward observer)
    x_prime, y_prime, z_prime = eproj.observer_frame_axes_from_ra_dec(
        dataset["ra_nfw"], dataset["dec_nfw"]
    )

    # Get the 3D axes size of disk and bulge for each galaxy
    disk_3D_sizes = jnp.stack(
        [
            dataset["r50_disk_3d"],
            dataset["r50_disk_3d"] * dataset["b_over_a_disk"],
            dataset["r50_disk_3d"] * dataset["c_over_a_disk"],
        ],
        axis=-1,
    )
    bulge_3D_sizes = jnp.stack(
        [
            dataset["r50_bulge_3d"],
            dataset["r50_bulge_3d"] * dataset["b_over_a_bulge"],
            dataset["r50_bulge_3d"] * dataset["c_over_a_bulge"],
        ],
        axis=-1,
    )

    # Get the 3D axes direction of central and satellite galaxies.
    # Every galaxy is run through both strategies at full length (rather than
    # boolean-mask subsetting, which has data-dependent shape and isn't
    # jit-compatible), and the unused branch is discarded below with
    # jnp.where.
    assert_eigS3_is_major_axis(dataset)
    central_mask = jnp.asarray(central_mask, dtype=bool)
    synthetic_mask = jnp.asarray(synthetic_mask, dtype=bool)

    # Galaxies without an alignment direction -- unresolved (e.g. synthetic)
    # centrals with no halo shape, and satellites exactly at their host center
    # with no radial direction -- get a random orientation (mu = 0), and are
    # reported here, before aligning. Every row that has no direction in a
    # strategy (including the rows whose result is discarded, e.g. centrals in
    # the satellite strategy) is given a placeholder reference direction: with
    # mu = 0 its value is irrelevant, and it keeps degenerate (zero-length)
    # vectors out of the alignment functions.
    Lbox = jnp.full(3, box_size_in_cMpc)
    _, r_sat = get_radial_vector(
        dataset["x_host"],
        dataset["y_host"],
        dataset["z_host"],
        dataset["x_nfw"],
        dataset["y_nfw"],
        dataset["z_nfw"],
        Lbox,
    )
    zero_offset_satellites = ~central_mask & ~(r_sat > 0)
    n_zero_offset = int(jnp.sum(zero_offset_satellites))
    if n_zero_offset > 0:
        print(
            f"Warning: {n_zero_offset} satellite(s) sit exactly at their host halo "
            "center, so they have no radial direction; they are given random "
            "orientations."
        )
    n_unresolved = int(jnp.sum(synthetic_mask))
    if n_unresolved > 0:
        print(
            f"Note: {n_unresolved} central(s) have no measured host halo shape "
            "(e.g. synthetic cores); they are given random orientations."
        )

    resolved_central = central_mask & ~synthetic_mask
    has_radial_dir = ~central_mask & ~zero_offset_satellites
    placeholder = jnp.array([1.0, 0.0, 0.0])

    halo_axis = [
        jnp.where(
            resolved_central,
            dataset[f"top_host_infall_fof_halo_eigS3{c}"],
            placeholder[i],
        )
        for i, c in enumerate("XYZ")
    ]
    mu_central_arr = jnp.where(resolved_central, mu_central, 0.0)
    print("Central alignment ...")
    central_axes = central_alignment(key_central, *halo_axis, mu_central_arr)

    sat_pos = [
        jnp.where(
            has_radial_dir, dataset[f"{c}_nfw"], dataset[f"{c}_host"] + placeholder[i]
        )
        for i, c in enumerate("xyz")
    ]
    mu_satellite_arr = jnp.where(has_radial_dir, mu_satellite, 0.0)
    print("Satellite alignment ...")
    satellite_axes = satellite_alignment(
        key_satellite,
        dataset["x_host"],
        dataset["y_host"],
        dataset["z_host"],
        *sat_pos,
        mu_satellite_arr,
        box_size_in_cMpc=box_size_in_cMpc,
    )
    # merge the axes of different types into a single array for each axis
    cmask = central_mask[:, None]
    gals_A = jnp.where(cmask, central_axes[0], satellite_axes[0])
    gals_B = jnp.where(cmask, central_axes[1], satellite_axes[1])
    gals_C = jnp.where(cmask, central_axes[2], satellite_axes[2])

    # Measure the galaxy shapes in RA/Dec frame (disk+bulge and central+satellite)
    Ellipse2D_disk = eproj.compute_ellipse2d_in_sim_frame(
        gals_A,
        gals_B,
        gals_C,
        disk_3D_sizes[:, 0],
        disk_3D_sizes[:, 1],
        disk_3D_sizes[:, 2],
        x_prime,
        y_prime,
        envelope=envelope,
        ellipticity_type=ellipticity_type,
    )

    Ellipse2D_bulge = eproj.compute_ellipse2d_in_sim_frame(
        gals_A,
        gals_B,
        gals_C,
        bulge_3D_sizes[:, 0],
        bulge_3D_sizes[:, 1],
        bulge_3D_sizes[:, 2],
        x_prime,
        y_prime,
        envelope=envelope,
        ellipticity_type=ellipticity_type,
    )

    # Return the same Ellipse2DParams as mc_disk_bulge_ellipsoids, including the
    # inclinations μ = cos(i), which change with the new orientations: the disk's
    # is between its normal (minor axis C) and the LoS, the bulge's between its
    # major axis (A) and the LoS
    Ellipse2D_disk = mcdbs.Ellipse2DParams(
        **Ellipse2D_disk._asdict(),
        mu_inclination=jnp.abs(jnp.sum(gals_C * z_prime, axis=-1)),
        b_over_a=jnp.asarray(dataset["b_over_a_disk"]),
        c_over_a=jnp.asarray(dataset["c_over_a_disk"]),
    )
    Ellipse2D_bulge = mcdbs.Ellipse2DParams(
        **Ellipse2D_bulge._asdict(),
        mu_inclination=jnp.abs(jnp.sum(gals_A * z_prime, axis=-1)),
        b_over_a=jnp.asarray(dataset["b_over_a_bulge"]),
        c_over_a=jnp.asarray(dataset["c_over_a_bulge"]),
    )

    return (
        Ellipse2D_disk,
        Ellipse2D_bulge,
        {"gal_A": gals_A, "gal_B": gals_B, "gal_C": gals_C},
    )


def assert_eigS3_is_major_axis(dataset):
    """Check that eigS3 is the host halo's major axis for every galaxy.

    The halo shape eigenvectors are scaled by their axis lengths (units of Mpc),
    so the major axis is the one with the largest magnitude. Ties are allowed,
    e.g. unresolved halos whose three eigenvectors are all zero, or synthetic
    cores whose eigenvector components are all set to -1.

    Parameters
    ----------
    dataset : dict
        The galaxy catalog, with columns top_host_infall_fof_halo_eigS{1,2,3}{X,Y,Z}.

    Raises
    ------
    AssertionError
        If eigS3 is shorter than eigS1 or eigS2 for any galaxy.
    """
    prefix = "top_host_infall_fof_halo_eig"
    norm_S1, norm_S2, norm_S3 = (
        jnp.sqrt(
            dataset[f"{prefix}S{i}X"] ** 2
            + dataset[f"{prefix}S{i}Y"] ** 2
            + dataset[f"{prefix}S{i}Z"] ** 2
        )
        for i in (1, 2, 3)
    )
    is_major = (norm_S3 >= norm_S1) & (norm_S3 >= norm_S2)
    n_bad = int(jnp.sum(~is_major))
    assert n_bad == 0, (
        f"eigS3 is not the largest halo eigenvector for {n_bad} of "
        f"{is_major.size} galaxies, so it cannot be used as the halo major axis"
    )


def get_unresolved_central_mask(dataset):
    """Central galaxies without a measured host halo shape, which must get a
    random orientation instead of being aligned to their halo.

    Synthetic galaxies (mocks made with -synthetic_cores 1, written to
    *.synthetic_halos.hdf5 files) are flagged by diffsky with core_tag = -1, and
    all nine of their top-host eigenvector components are set to the same
    placeholder value: -1 on disk (see load_lc_cf_synthetic.py), but rescaled
    by unit conversions when read through a reader such as opencosmo, e.g. to
    -1/(1+z) in physical units, or -1/h when converting from Mpc/h. So instead
    of testing for -1, any row whose nine components are all equal is treated
    as a placeholder: genuine eigenvectors are mutually orthogonal, so they can
    never all have identical x, y and z components (unless they are all zero,
    which has no direction either). Aligning to a placeholder would align every
    such galaxy to the same direction. A zero-length eigS3 has no direction
    either.

    Parameters
    ----------
    dataset : dict
        The galaxy catalog, with columns central and
        top_host_infall_fof_halo_eigS{1,2,3}{X,Y,Z}, and optionally core_tag.

    Returns
    -------
    unresolved_central_mask : jax.numpy.ndarray of bool, shape (N,)
        True for centrals without a measured host halo shape
    """
    prefix = "top_host_infall_fof_halo_eig"
    eig = jnp.stack(
        [jnp.asarray(dataset[f"{prefix}S{i}{c}"]) for i in (1, 2, 3) for c in "XYZ"]
    )
    no_shape = jnp.all(eig == eig[0], axis=0) | jnp.all(eig[6:] == 0, axis=0)
    if "core_tag" in dataset:
        no_shape = no_shape | (jnp.asarray(dataset["core_tag"]) == -1)
    return (jnp.asarray(dataset["central"]) == 1) & no_shape


def central_alignment(key, halo_axisA_x, halo_axisA_y, halo_axisA_z, mu):
    """Intrinsic alignment for central galaxies

    This function is designed to support multiple central galaxy alignment
    strategies, but currently only implements the "align to halo" strategy: the
    galaxy major axis is aligned to the host halo major axis.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    halo_axisA_x, halo_axisA_y, halo_axisA_z : array-like, shape (N,)
        The x, y, and z components of the host halo's major axis, for every
        galaxy (not just centrals) -- the caller selects which rows matter. They
        need not be unit length.

    mu : float or array-like, shape (N,)
        The alignment strength mu in [-1, 1] for central galaxies (1 = parallel,
        0 = random, -1 = perpendicular). Pass a per-galaxy array with 0.0 for
        unresolved/synthetic centrals to randomize them.

    Returns
    -------
    gal_A, gal_B, gal_C : jax.numpy.ndarray, shape (N, 3) each
        Unit vectors of the aligned galaxy major, intermediate and minor axes in
        the simulation frame.
    """
    gal_A, gal_B, gal_C = align_to_halo(
        key,
        halo_axisA_x,
        halo_axisA_y,
        halo_axisA_z,
        mu,
        prim_gal_axis="A",
    )
    return gal_A, gal_B, gal_C


def satellite_alignment(
    key, halo_x, halo_y, halo_z, x, y, z, mu, box_size_in_cMpc=jnp.inf
):
    """Intrinsic alignment for satellite galaxies

    This function is designed to support multiple satellite galaxy alignment
    strategies, but currently only implements the "radial alignment" strategy: the
    galaxy major axis is aligned to the direction from the host halo center to the
    galaxy.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    halo_x, halo_y, halo_z : array-like, shape (N,)
        Host halo center position, in comoving Mpc, for every galaxy (not just
        satellites) -- the caller selects which rows matter.

    x, y, z : array-like, shape (N,)
        Galaxy position, in comoving Mpc, for every galaxy.

    mu : float or array-like, shape (N,)
        The alignment strength mu in [-1, 1] for satellite galaxies (1 = parallel,
        0 = random, -1 = perpendicular).

    box_size_in_cMpc : float, optional
        The size of the simulation box in comoving Mpc, for periodic boundary
        conditions. Default is inf (no periodic wrapping, as for lightcones).

    Returns
    -------
    gal_A, gal_B, gal_C : jax.numpy.ndarray, shape (N, 3) each
        Unit vectors of the aligned galaxy major, intermediate and minor axes in
        the simulation frame.
    """
    gal_A, gal_B, gal_C = align_radially(
        key,
        halo_x,
        halo_y,
        halo_z,
        x,
        y,
        z,
        mu,
        jnp.array([box_size_in_cMpc, box_size_in_cMpc, box_size_in_cMpc]),
        prim_gal_axis="A",
    )
    return gal_A, gal_B, gal_C


def main():
    """Command-line entry point: inject IA into one native Diffsky HDF5 file

    Usage: python inject_ia_adhoc.py input_file output_file
               [--mu_central MU] [--mu_satellite MU] [--seed SEED]
    The output is a copy of the input with the shape columns listed in the module
    docstring overwritten.
    """
    import argparse

    import h5py
    import numpy as np

    parser = argparse.ArgumentParser(description="Inject IA into Diffsky Mock Catalog")
    parser.add_argument("input_file", type=str, help="Input HDF5 file")
    parser.add_argument("output_file", type=str, help="Output HDF5 file")
    parser.add_argument(
        "--mu_central",
        type=float,
        default=0.5,
        help="Alignment strength in [-1, 1] for central galaxies (1 = parallel)",
    )
    parser.add_argument(
        "--mu_satellite",
        type=float,
        default=0.5,
        help="Alignment strength in [-1, 1] for satellite galaxies (1 = parallel)",
    )
    parser.add_argument(
        "--seed", type=int, default=514, help="Random seed for reproducibility"
    )
    args = parser.parse_args()

    with h5py.File(args.input_file, "r") as f:
        # "data" is a Group of one 1D Dataset per column, not a single
        # compound-dtype Dataset, so it can't be read with f["data"][:]. Lensed
        # catalogs also hold sub-groups in "data" (unlensed_magnitudes,
        # unlensed_fluxes, written by scripts/LJ_LENSING/lj_lensing_script.py);
        # they are not read here and are copied to the output unchanged.
        dataset = {k: v[:] for k, v in f["data"].items() if isinstance(v, h5py.Dataset)}
        central_mask = dataset["central"] == 1
        # centrals without a measured host halo shape (e.g. synthetic cores) are
        # given random orientations rather than aligned to a placeholder axis
        synthetic_mask = get_unresolved_central_mask(dataset)

        # Calculate the aligned disk and bulge shapes
        # axes_disk is for debug and code comparison purpose, not saved.
        Ellipse2D_disk, Ellipse2D_bulge, axes_disk = alignment_worker(
            dataset,
            args.mu_central,
            args.mu_satellite,
            central_mask,
            synthetic_mask,
            seed=args.seed,
        )

        # overwrite the original dataset with the new shapes
        # involved properties: ("alpha", "beta", "psi", "ellipticity", "r50",
        # "mu_inclination"); the 3D axis ratios are unchanged.
        # r50_*_2d = 0.765 * alpha, as in lc_mock.py: for a Gaussian profile, the
        # 2D (projected) half-light radius is 0.765 times the 3D one; the factor is
        # applied to the projected semi-major axis alpha.
        dataset["alpha_disk"] = Ellipse2D_disk.alpha
        dataset["beta_disk"] = Ellipse2D_disk.beta
        dataset["psi_disk"] = Ellipse2D_disk.psi
        dataset["ellipticity_disk"] = Ellipse2D_disk.ellipticity
        dataset["r50_disk_2d"] = Ellipse2D_disk.alpha * 0.765
        dataset["mu_inclination_disk"] = Ellipse2D_disk.mu_inclination
        dataset["alpha_bulge"] = Ellipse2D_bulge.alpha
        dataset["beta_bulge"] = Ellipse2D_bulge.beta
        dataset["psi_bulge"] = Ellipse2D_bulge.psi
        dataset["ellipticity_bulge"] = Ellipse2D_bulge.ellipticity
        dataset["r50_bulge_2d"] = Ellipse2D_bulge.alpha * 0.765
        dataset["mu_inclination_bulge"] = Ellipse2D_bulge.mu_inclination
        # columns for debug: the axes of the 3D galaxy ellipsoid after alignment
        # dataset["gal_Ax"] = axes_disk["gal_A"][:, 0]
        # dataset["gal_Ay"] = axes_disk["gal_A"][:, 1]
        # dataset["gal_Az"] = axes_disk["gal_A"][:, 2]
        # dataset["gal_Bx"] = axes_disk["gal_B"][:, 0]
        # dataset["gal_By"] = axes_disk["gal_B"][:, 1]
        # dataset["gal_Bz"] = axes_disk["gal_B"][:, 2]
        # dataset["gal_Cx"] = axes_disk["gal_C"][:, 0]
        # dataset["gal_Cy"] = axes_disk["gal_C"][:, 1]
        # dataset["gal_Cz"] = axes_disk["gal_C"][:, 2]

        with h5py.File(args.output_file, "w") as f_out:
            # carry over everything besides the per-galaxy columns unchanged,
            # e.g. the "metadata" group (cosmology, Lbox, software versions)
            f_out.attrs.update(f.attrs)
            for name in f.keys():
                if name != "data":
                    f.copy(f[name], f_out, name=name)

            grp = f_out.create_group("data")
            grp.attrs.update(f["data"].attrs)
            # sub-groups of "data" (e.g. unlensed photometry) are unaffected by IA
            for name, obj in f["data"].items():
                if isinstance(obj, h5py.Group):
                    f.copy(obj, grp, name=name)
            for key, val in dataset.items():
                grp.create_dataset(key, data=np.asarray(val))
                # keep the per-column "unit"/"description" attributes
                if key in f["data"]:
                    grp[key].attrs.update(f["data"][key].attrs)


if __name__ == "__main__":
    main()
