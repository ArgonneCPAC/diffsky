"""Monte Carlo realization of disk and bulge 3D shapes and their projected 2D ellipses

See ellipse_proj_kernels for the coordinate frames and the psi convention.
"""

from collections import namedtuple

from jax import numpy as jnp
from jax import random as jran

from . import bulge_shapes, disk_shapes
from . import ellipse_proj_kernels as epk

Ellipse2DParams = namedtuple(
    "Ellipse2DParams",
    (
        "alpha",
        "beta",
        "psi",
        "ellipticity",
        "e_alpha",
        "e_beta",
        "A",
        "B",
        "C",
        "mu_inclination",
        "b_over_a",
        "c_over_a",
    ),
)
Ellipse2DParams.__doc__ = """Projected 2D ellipse of a disk or bulge, plus its 3D shape

The first nine fields are those of ellipse_proj_kernels.Ellipse2DParams. The
additional fields, arrays of shape (n, ), are:

mu_inclination : |cos(i)|, where i is the angle between the LoS and the disk
    normal (minor axis) for disks, or the bulge major axis for bulges
b_over_a, c_over_a : 3D axis ratios
"""


def mc_disk_bulge_ellipsoids(
    ran_key,
    r50_disk,
    r50_bulge,
    pos_x,
    pos_y,
    pos_z,
    psi_noise_deg=20.0,
    envelope=True,
    ellipticity_type=0,
    disk_params=disk_shapes.DEFAULT_DISK_PARAMS,
    bulge_params=bulge_shapes.DEFAULT_BULGE_PARAMS,
):
    """Monte Carlo realization of disk/bulge axis ratios and orientations

    Each galaxy gets random 3D axis ratios for its disk and its bulge, and one
    uniformly random 3D orientation shared by both components (no intrinsic
    alignment). Both are projected onto the sky plane of an observer at the origin,
    with u = West and v = North (see ellipse_proj_kernels). The bulge position angle
    is then perturbed by a Gaussian disk-bulge misalignment.

    Parameters
    ----------
    ran_key : jax.random.PRNGKey
        Random key

    r50_disk, r50_bulge : arrays, shape (n, )
        3D semi-major axes of the disk and bulge ellipsoids, in kpc (any length unit
        works; the output sizes share it)

    pos_x, pos_y, pos_z : arrays, shape (n, )
        Galaxy positions relative to the observer, in comoving Mpc. The simulation
        frame is assumed to follow the standard mapping
            (x, y, z) = (cos δ cos α, cos δ sin α, sin δ) * chi,
        where α is the right ascension, δ the declination and chi the comoving
        distance: +x points to RA = 0, Dec = 0 and +z to the north celestial pole.

    psi_noise_deg : float, optional
        Standard deviation of the Gaussian misalignment added to the bulge position
        angle, in degrees. Default is 20.

    envelope : bool, optional
        If True (default), project the silhouette of the ellipsoid; if False, its
        central cross-section. See ellipse_proj_kernels.

    ellipticity_type : int, optional
        Definition of the returned ellipticity, see ellipse_proj_kernels. Default
        is 0, ellipticity = 1 - beta/alpha.

    disk_params, bulge_params : namedtuples, optional
        Parameters of the disk and bulge axis-ratio distributions

    Returns
    -------
    disk_ellipse, bulge_ellipse : Ellipse2DParams
        Projected ellipses of the disk and bulge, arrays of shape (n, ). alpha and
        beta are in the units of r50; psi is measured from West toward North, in
        [-π/2, π/2). For the bulge, psi, e_alpha, e_beta and A/B/C all include
        the disk-bulge misalignment.
    """
    n = r50_disk.size

    ran_key, disk_shape_key, bulge_shape_key, los_key = jran.split(ran_key, 4)

    disk_axis_ratios = disk_shapes.sample_disk_axis_ratios(
        disk_shape_key, n, disk_params=disk_params
    )
    bulge_axis_ratios = bulge_shapes.sample_bulge_axis_ratios(
        bulge_shape_key, n, bulge_params=bulge_params
    )

    # The projection works in the following way: we define the directions of the
    # 3D galaxy ellipsoid axes A, B, C in the simulation frame -- uniformly random
    # here, or with a preferred direction when intrinsic alignment is modeled (see
    # diffsky.experimental.ad_hoc_alignment). From the galaxy position we build the
    # West-North-LoS frame in the simulation frame, and project the ellipsoid onto
    # the West-North plane with compute_ellipse2d_in_sim_frame. With no intrinsic
    # alignment the orientation relative to the LoS is uniformly random, so drawing
    # random Euler angles in the body frame would give the same distribution of
    # ellipticities; the full projection is kept so that the position angles are
    # defined on the sky, and so that alignment models can replace A, B, C.
    A, B, C = epk.mc_orthonormal_vectors(los_key, n)

    # Build the West-North-LoS coordinate system in the simulation frame
    obs_x, obs_y, obs_z = epk.observer_frame_axes_from_pos_3D(pos_x, pos_y, pos_z)

    # Use encapsulated function to compute the Ellipse2DParams
    a_disk = r50_disk
    b_disk = disk_axis_ratios.b_over_a * a_disk
    c_disk = disk_axis_ratios.c_over_a * a_disk

    a_bulge = r50_bulge
    b_bulge = bulge_axis_ratios.b_over_a * a_bulge
    c_bulge = bulge_axis_ratios.c_over_a * a_bulge

    disk_ellipse = epk.compute_ellipse2d_in_sim_frame(
        A,
        B,
        C,
        a_disk,
        b_disk,
        c_disk,
        obs_x,
        obs_y,
        envelope=envelope,
        ellipticity_type=ellipticity_type,
    )

    bulge_ellipse = epk.compute_ellipse2d_in_sim_frame(
        A,
        B,
        C,
        a_bulge,
        b_bulge,
        c_bulge,
        obs_x,
        obs_y,
        envelope=envelope,
        ellipticity_type=ellipticity_type,
    )

    # inject a random misalignment between the disk and bulge position angles
    psi_noise_rad = jnp.deg2rad(psi_noise_deg)
    delta_psi_rad = jran.normal(ran_key, shape=n) * psi_noise_rad
    new_bulge_psi = bulge_ellipse.psi + delta_psi_rad
    # psi is an axial angle (period pi): wrap back into [-π/2, π/2) like disk psi
    new_bulge_psi = jnp.mod(new_bulge_psi + jnp.pi / 2, jnp.pi) - jnp.pi / 2
    new_bulge_e_alpha, new_bulge_e_beta = epk._get_xy_coords_of_projected_semi_axes(
        new_bulge_psi
    )
    # rotate the quadratic-form coefficients too, so they describe the same ellipse
    new_bulge_A_coeff, new_bulge_B_coeff, new_bulge_C_coeff = (
        epk._quadratic_coeffs_from_axes(
            bulge_ellipse.alpha, bulge_ellipse.beta, new_bulge_psi
        )
    )
    bulge_ellipse = bulge_ellipse._replace(
        psi=new_bulge_psi,
        e_alpha=new_bulge_e_alpha,
        e_beta=new_bulge_e_beta,
        A=new_bulge_A_coeff,
        B=new_bulge_B_coeff,
        C=new_bulge_C_coeff,
    )

    # Inclination angles, as μ = cos(i): for the disk, the angle between its
    # normal (minor axis C) and the LoS; for the bulge, between its major axis
    # (A) and the LoS. The sign of the LoS does not matter, hence the abs.
    mu_inclination_disk = jnp.abs(jnp.sum(C * obs_z, axis=-1))
    mu_inclination_bulge = jnp.abs(jnp.sum(A * obs_z, axis=-1))

    disk_ellipse = Ellipse2DParams(
        **disk_ellipse._asdict(),
        mu_inclination=mu_inclination_disk,
        b_over_a=disk_axis_ratios.b_over_a,
        c_over_a=disk_axis_ratios.c_over_a,
    )
    bulge_ellipse = Ellipse2DParams(
        **bulge_ellipse._asdict(),
        mu_inclination=mu_inclination_bulge,
        b_over_a=bulge_axis_ratios.b_over_a,
        c_over_a=bulge_axis_ratios.c_over_a,
    )

    return disk_ellipse, bulge_ellipse
