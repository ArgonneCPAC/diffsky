"""Calculate 2d ellipse from projecting a 3d triaxial ellipsoid

There are many coordinate systems involved in this projection calculation, so let's clarify the definition first:
- simulation frame: the coordinate of the underlying N-body simulation, where x, y, z are defined by the simulation box axes. 
- ellipsoid body frame: the coordinate system defined by the ellipsoid's principal axes, where x is along the major axis (length a), 
  y is along the intermediate axis (length b), and z is along the minor axis (length c). The ellipsoid is defined by the equation 
  (x/a)^2 + (y/b)^2 + (z/c)^2 = 1. The ellipsoid body frame is related to the simulation frame by a rotation matrix R, which is defined
  by the ZXZ Euler angles of the ellipsoid's principal axes in the simulation frame. 
- observer frame: the coordinate system defined by the observer's line-of-sight (LoS) direction, where u and v are the axes in the 
  plane of the sky, and LoS is along the line of sight. Galaxy shapes are measured in this projected plane of sky. The most common 
  definition of the u-v axes is the West-North RA-Dec system. LoS is defined pointing from the observer to the galaxy. Therefore, 
  a right-handed coordinate system is (u, v, -LoS). 
  By default, the simulation frame-observer frame is converted this way: the +z direction is the north pole, and +x direction is RA=0. 

This module focuses on projecting the 3D ellipsoid defined in the simulation frame to the 2D observer sky plane, and calculating 
the resulting 2D ellipticity defined in the observer frame. 

Two projection methods are available via the `envelop` flag:
  envelop=True  (default) — correct 2D silhouette via Schur complement of S33
  envelop=False           — z=0 cross-section (sub-matrix method, faster but approximate)
Also see https://arxiv.org/abs/1203.6833 (Joachimi+13), and
https://ui.adsabs.harvard.edu/abs/2016ApJ...830..123C/abstract (Chen+16)

Four types of ellipticity definitions are available via the `ellipticity_type` flag,
see https://arxiv.org/abs/astro-ph/0107431 Section 2.2.1 for the definitions.
- 0 (Default): ellipticity = e = 1-q
- 1: ellipticity = g = (1-q)/(1+q) (reduced shear)
- 2: ellipticity = delta = (1-q^2)/(1+q^2) (distortion)
- 3: ellipticity = eta = -ln(q) (conformal shear)

Credits:
    - Claude Code: implementation of the JAX projection, debugging, refactoring
    - Jiachuan Xu: planning of the Euler-angle based silhouette projection, debugging, testing
    - Iris Reed: Independent implementation of the Joachimi+13 projection, debugging, code comparison
    - Carter Williams: Independent implementation of the Joachimi+13 projection, code comparison
    - Jonathan Blazek: Discussions on the projection intuition
"""

from collections import namedtuple
from functools import partial

import jax
from jax import jit as jjit
from jax import lax
from jax import numpy as jnp
from jax import random as jran

Ellipse2DParams = namedtuple(
    "Ellipse2DParams",
    ("alpha", "beta", "psi", "ellipticity", "e_alpha", "e_beta", "A", "B", "C"),
)


def mc_mu_phi(n, ran_key):
    """Monte Carlo realization of random projection angles mu, phi"""
    mu_key, phi_key = jran.split(ran_key, 2)
    mu_ran = jran.uniform(mu_key, minval=-1, maxval=1, shape=(n,))
    phi_ran = jran.uniform(phi_key, minval=0, maxval=2 * jnp.pi, shape=(n,))
    return mu_ran, phi_ran


def mc_mu_phi_omega(n, ran_key):
    """Monte Carlo realization of random projection angles mu, phi, omega"""
    mu_key, phi_key, omega_key = jran.split(ran_key, 3)
    mu_ran = jran.uniform(mu_key, minval=-1, maxval=1, shape=(n,))
    phi_ran = jran.uniform(phi_key, minval=0, maxval=2 * jnp.pi, shape=(n,))
    omega_ran = jran.uniform(omega_key, minval=0, maxval=2 * jnp.pi, shape=(n,))
    return mu_ran, phi_ran, omega_ran


def mc_ellipse2d(r50, b_over_a, c_over_a, ran_key, sample_omega=True):
    """Monte Carlo realization of 2d ellipse with random projection angles mu, phi, omega"""
    if sample_omega:
        mu_ran, phi_ran, omega_ran = mc_mu_phi_omega(r50.size, ran_key)
    else:
        mu_ran, phi_ran = mc_mu_phi(r50.size, ran_key)
        omega_ran = jnp.zeros_like(mu_ran)
    a = r50
    b = b_over_a * a
    c = c_over_a * a
    return compute_ellipse2d(a, b, c, mu_ran, phi_ran, omega_ran)


@partial(jjit, static_argnums=(1,))
def mc_orthonormal_vectors(ran_key, n):
    """Monte Carlo realization of 3D orthonormal vectors A, B, C

    The vectors are uniformly random on the unit sphere, and are orthonormal to each other.
    """
    ran_key, key_A, key_B = jran.split(ran_key, 3)
    A = random_unit_vectors_3d(key_A, n)
    B = random_perpendicular_directions(A, key_B)
    C = jnp.cross(A, B)

    return A, B, C


@partial(jjit, static_argnums=(8, 9))
def compute_ellipse2d_in_sim_frame(
    A_v, B_v, C_v, a, b, c, obs_x, obs_y, envelop=True, ellipticity_type=0
):
    """
    Calculate the observed 2D ellipse parameters of a 3D triaxial ellipsoid (in simulation frame).
    All the input arguments of this function are defined in the N-body simulation frame. 
    The 3D ellipsoid is defined by its axes lengths (a, b, c) and axes directions (A_v, B_v, C_v).
    The 2D plane where the ellipsoid is projected onto is defined by the observed x and y axes (obs_x, obs_y).
    This function will return the Ellipse2DParams of the projected 2D ellipse. 
    Parameters:
    -----------
    A_v, B_v, C_v : jax.numpy.ndarray, shape (N, 3)
        The 3D unit axes (major/inter/minor) of the ellipsoid in the simulation frame.
    a, b, c : jax.numpy.ndarray, shape (N,)
        The lengths of the major, intermediate, and minor axes of the ellipsoid.
    obs_x, obs_y : jax.numpy.ndarray, shape (N, 3)
        The observed unit x and unit y axes in the simulation frame.
    envelop : bool, optional
        Whether to apply the envelope correction to the 2D ellipse parameters.
        If envelop is True, the 2D ellipse is the full projected shadow or silhouette of the 3D ellipsoid.
            Technically, the 2D ellipse quadratic form matrix is the Schur complement of the 3D version.
        If envelop is False, the 2D ellipse is the z=0 cross-section of the 3D ellipsoid (if projected along z).
            Technically, the 2D ellipse quadratic form matrix is the sub-matrix of the 3D version.
    ellipticity_type: int, optional
        Definition of the ellipticity returned in the Ellipse2DParams. See
            https://arxiv.org/abs/astro-ph/0107431
        Define the axis ratio q = beta/alpha of the projected 2D ellipse, then
        - 0 (Default): ellipticity = e = 1-q
        - 1: ellipticity = g = (1-q)/(1+q) (reduced shear)
        - 2: ellipticity = delta = (1-q^2)/(1+q^2) (distortion)
        - 3: ellipticity = eta = -ln(q) (conformal shear)

    Returns:
    --------
    Ellipse2DParams : namedtuple of arrays of shape (N,)
        The 2D ellipse parameters in the observed frame.
    """
    # Transform the West-North-LoS coordinate system into the ellipsoid body frame
    u = _unitize(_transform_axes_to_frame(obs_x, A_v, B_v, C_v))
    v = _unitize(_transform_axes_to_frame(obs_y, A_v, B_v, C_v))

    # Build the rotation (columns u, v, LoS in the body frame) directly: Euler
    # angles are singular along principal axes, giving nan or wrong gradients there.
    R = jnp.stack([u, v, jnp.cross(u, v)], axis=-1)

    # Get the coefficients of the projected ellipse quadratic form in the u-v plane
    A_coeff, B_coeff, C_coeff = _project_shape_matrix(a, b, c, R, envelop)
    # Get the semi-major, semi-minor axes, and ellipticity of the projected ellipse
    alpha, beta = _calculate_ellipse2d_axes(A_coeff, B_coeff, C_coeff)
    q = beta / alpha
    if ellipticity_type == 0:
        ellipticity = 1.0 - q
    elif ellipticity_type == 1:
        ellipticity = (1.0 - q) / (1.0 + q)
    elif ellipticity_type == 2:
        ellipticity = (1.0 - q**2) / (1.0 + q**2)
    elif ellipticity_type == 3:
        ellipticity = -jnp.log(q)
    else:
        raise ValueError(
            f"Invalid ellipticity_type: {ellipticity_type}. Must be 0, 1, 2, or 3."
        )
    # Get the angle psi between the semi-major axis and u-axis
    psi = _calculate_ellipse2d_psi(A_coeff, B_coeff, C_coeff)
    e_alpha, e_beta = _get_xy_coords_of_projected_semi_axes(psi)

    # return the 2D ellipse parameters in the observed frame
    return Ellipse2DParams(
        alpha,
        beta,
        psi,
        ellipticity,
        e_alpha,
        e_beta,
        A_coeff,
        B_coeff,
        C_coeff,
    )


@partial(jjit, static_argnums=(6, 7))
def compute_ellipse2d(a, b, c, mu, phi, omega, envelop=True, ellipticity_type=0):
    """
    Compute 2d ellipse parameters defined line-of-sight projection of 3d ellipsoid

    Parameters
    ----------
    a, b, c : arrays, shape (n, )
        Length of the major, intermediate, and minor axes, respectively
            x-axis is the major axis (length a)
            y-axis is the intermediate axis (length b)
            z-axis is the minor axis (length c)

    mu, phi, omega : arrays, shape (n, )
        Angles defining the line-of-sight projection
        mu = cos(θ) pertains to the angle between the z-axis and line-of-sight direction
        phi is the azimuthal angle around the z-axis, in radians
        omega is the angle between the u-axis and the pivot axis (axis perpendicular to
        both the z-axis and the line-of-sight direction), in radians

    envelop : bool, static
        True  — correct 2D projection envelope via Schur complement of S33:
                  S_env = S_2d - (1/S33) s_col s_col^T
                where s_col = S_rotated[:2, 2].
                Derived by requiring the discriminant of the quadratic in z
                (S33 z² + 2(S13 x + S23 y) z + (quad in x,y - 1) = 0) to vanish.
        False — z=0 cross-section: S_2d = S_rotated[:2, :2] (approximate).

    ellipticity_type: int, optional
        Definition of the ellipticity returned in the Ellipse2DParams. See
            https://arxiv.org/abs/astro-ph/0107431
        Define the axis ratio q = beta/alpha of the projected 2D ellipse, then
        - 0 (Default): ellipticity = e = 1-q
        - 1: ellipticity = g = (1-q)/(1+q) (reduced shear)
        - 2: ellipticity = delta = (1-q^2)/(1+q^2) (distortion)
        - 3: ellipticity = eta = -ln(q) (conformal shear)

    Returns
    -------
    Ellipse2DParams : namedtuple of arrays of shape (n, )
        fields: (alpha, beta, psi, e1, e2, ellipticity, A, B, C)
            alpha : semi-major axis (β<α)
            beta : semi-minor axis (β<α)
            psi : angle in radians between semi-major axis α and u-axis
            e_alpha, e_beta : xy-coordinates of semi-major and semi-minor axes
            ellipticity : depends on ellipticity_type, 1 - beta/alpha by default
            A, B, C : Coefficients of ellipse equation Au² + Buv + Cv² = 1

    Notes
    -----
    a >= b >= c are defined by Eq 4 (Chen+16):
        (x/a)^2 + (y/b)^2 + (z/c)^2 = 1

        x-axis is the major axis (length a)
        y-axis is the intermediate axis (length b)
        z-axis is the minor axis (length c)

    θ is the angle between the z-axis and line-of-sight direction
    φ is the azimuthal angle around the z-axis, in radians
    ω is the angle between the u-axis in the 2D projected plane, and the pivot
        axis (axis perpendicular to both the z-axis and the LoS direction), in radians

    β and α are defined by Eq 11 (Chen+16):
        (U/α)^2 + (V/β)^2 = 1

    A, B, and C are defined by Eq 8 (Chen+16):
        Au^2 + Buv + Cv^2 = 1

    For projection angles {θ, Φ}, with μ ≡ cosθ, Eq 9 (Chen+16) defines the relationship:
        {A, B, C, θ, Φ} ==> {α, β}

    First compute eigenvalues {λ_1, λ_2} from the trace and discriminant of Eq 12 (Chen+16)
        λ_1 = 1 / β^2
        λ_2 = 1 / α^2

    Since λ_1 >= λ_2, then β<=α, so that β is semi-minor and α is semi-major

    e_alpha : uv coordinates of α
    e_beta : uv coordinates of β

    psi is the angle between the semi-major axis α and the u-axis in the 2D projected plane
        -π/2 < psi < π/2
        psi = 0 ==> semi-major axis α is aligned with u-axis,
            i.e., e_alpha = (1, 0), e_2=0
        psi = π/2 ==> semi-major axis α is aligned with v-axis,
            i.e., e_alpha = (0, 1), e_2=0
        psi = π/4 ==> semi-major axis α is aligned with (+u)-(+v) diagonal,
            i.e., e_alpha = (sqrt(2), sqrt(2)), e_1=0
        psi = -π/4 ==> semi-major axis α is aligned with (+u)-(-v) diagonal,
            i.e., e_alpha = (sqrt(2), -sqrt(2)), e_1=0
        psi > 0 ==> Counter-clockwise rotation of u-axis needed to align with α
        psi < 0 ==> Clockwise rotation of u-axis needed to align with α
    """
    A, B, C = _compute_2d_ellipse_params(a, b, c, mu, phi, omega, envelop=envelop)
    # get semi-major and semi-minor axes
    alpha, beta = _calculate_ellipse2d_axes(A, B, C)
    # get ellipticity
    q = beta / alpha
    if ellipticity_type == 0:
        ellipticity = 1.0 - q
    elif ellipticity_type == 1:
        ellipticity = (1.0 - q) / (1.0 + q)
    elif ellipticity_type == 2:
        ellipticity = (1.0 - q**2) / (1.0 + q**2)
    elif ellipticity_type == 3:
        ellipticity = -jnp.log(q)
    else:
        raise ValueError(
            f"Invalid ellipticity_type: {ellipticity_type}. Must be 0, 1, 2, or 3."
        )
    # get angle psi between semi-major axis and u-axis
    psi = _calculate_ellipse2d_psi(A, B, C)
    # get the coordinates of the semi-major and semi-minor unit-axes in the uv-plane
    e_alpha, e_beta = _get_xy_coords_of_projected_semi_axes(psi)
    ellipse2d = Ellipse2DParams(alpha, beta, psi, ellipticity, e_alpha, e_beta, A, B, C)
    return ellipse2d


@partial(jjit, static_argnums=(6,))
def _compute_2d_ellipse_params(a, b, c, mu, phi, omega, envelop=True):
    """Calculate the coefficients A, B, C through 3D-to-2D projection of a triaxial ellipsoid
    The projection works in the ellipsoid's principal axes frame, where the ellipsoid is defined by:
        (x/a)^2 + (y/b)^2 + (z/c)^2 = 1.
    The LoS is defined by the polar angle theta (mu = cos(theta)) and azimuthal angle phi (CCW from x).
    The third angle omega is the spin around the LoS after aligning it with z. Therefore, the combination
    of (mu, phi, omega) forms an Euler angle triplet in the ZXZ convention that rotates the x-y-z into
    the u-v-LoS. The Euler rotations are applied as follows:
    1. Rotate around the z-axis by phi + pi/2
    2. Rotate around the new x-axis by theta = arccos(mu)
    3. Rotate around the new z-axis (LoS) by omega.
    """
    # -- Rotation matrix that maps x-y-z to u-v-LoS (Euler ZXZ convention) ---
    theta = jnp.arccos(mu)  # polar angle from z-axis to LoS
    # passive rotation: R @ [x,y,z] = [u,v,LoS]
    R = _get_eulerxzx_matrix_from_angles(
        phi + jnp.pi / 2.0, theta, omega
    )  # (..., 3, 3)

    return _project_shape_matrix(a, b, c, R, envelop)


@partial(jjit, static_argnums=(4,))
def _project_shape_matrix(a, b, c, R, envelop=True):
    """Coefficients A, B, C of the projected ellipse Au² + Buv + Cv² = 1, given the
    rotation R whose columns are the u, v and LoS axes expressed in the ellipsoid
    body frame (x along a, y along b, z along c)."""
    # ── Shape matrix diagonal ───────────────────────────────────────────────
    d = jnp.stack([1.0 / a**2, 1.0 / b**2, 1.0 / c**2], axis=-1)  # (..., 3)

    # -- Quadratic form in the u-v-LoS frame: S_rotated = R^T @ S @ R --------
    S_rotated = jnp.swapaxes(R, -1, -2) @ (d[..., :, None] * R)

    # ── 2D projection ────────────────────────────────────────────────────────
    if envelop:
        # Schur complement of S33: envelope of the full 3D projection
        # Derived from discriminant = 0 of the quadratic in z
        s_col = S_rotated[..., :2, 2]  # [S13, S23]
        S33 = S_rotated[..., 2, 2]
        S_2d = (
            S_rotated[..., :2, :2]
            - (s_col[..., :, None] * s_col[..., None, :]) / S33[..., None, None]
        )
    else:
        # z=0 cross-section (sub-matrix method)
        S_2d = S_rotated[..., :2, :2]

    # close-form eigen decomposition for 2x2 matrix
    A = S_2d[..., 0, 0]
    B = S_2d[..., 0, 1] + S_2d[..., 1, 0]
    C = S_2d[..., 1, 1]

    return A, B, C


@jjit
def _get_eulerxzx_matrix_from_angles(a, b, c):
    """Intrinsic ZXZ rotation: rotate by a about z, then by b about the
    new x, then by c about the newest z. First-applied rotation is
    leftmost: R = Rz(a) @ Rx(b) @ Rz(c). All angles are in radians.
    a, b, c may be scalars or arrays of shape (n,); the returned rotation
    matrices have shape (3, 3) or (n, 3, 3), respectively.
    """
    ca, sa = jnp.cos(a), jnp.sin(a)
    cb, sb = jnp.cos(b), jnp.sin(b)
    cc, sc = jnp.cos(c), jnp.sin(c)
    zero, one = jnp.zeros_like(ca), jnp.ones_like(ca)
    Rz_a = jnp.stack(
        [
            jnp.stack([ca, -sa, zero], axis=-1),
            jnp.stack([sa, ca, zero], axis=-1),
            jnp.stack([zero, zero, one], axis=-1),
        ],
        axis=-2,
    )
    Rx_b = jnp.stack(
        [
            jnp.stack([one, zero, zero], axis=-1),
            jnp.stack([zero, cb, -sb], axis=-1),
            jnp.stack([zero, sb, cb], axis=-1),
        ],
        axis=-2,
    )
    Rz_c = jnp.stack(
        [
            jnp.stack([cc, -sc, zero], axis=-1),
            jnp.stack([sc, cc, zero], axis=-1),
            jnp.stack([zero, zero, one], axis=-1),
        ],
        axis=-2,
    )
    return Rz_a @ Rx_b @ Rz_c


@jjit
def _get_eulerzxz_angle_from_basis(x_prime, y_prime):
    """
    Recover ZXZ intrinsic Euler angles (alpha, beta, gamma) from the rotated
    x'-y'-z' basis axes. (z' is calculated as x' cross y')

    Parameters
    ----------
    x_prime, y_prime : array_like, shape (..., 3)
        Vectors of the new x' and y' axes. The function will normalize them to unit
        vectors.

    Returns
    -------
    alpha, beta, gamma : ndarray
        Euler angles in radians.
    """
    x_ = jnp.asarray(x_prime, dtype=float)
    y_ = jnp.asarray(y_prime, dtype=float)

    # Normalize inputs to unit vectors
    x_ = x_ / jnp.linalg.norm(x_, axis=-1, keepdims=True)
    y_ = y_ / jnp.linalg.norm(y_, axis=-1, keepdims=True)
    z_ = jnp.cross(x_, y_)  # Ensure z' is orthogonal to x' and y'

    # arctan2 keeps beta accurate near 0 and pi, where arccos(z'_z) turns 1-ulp
    # rounding into beta ~ 1e-8 and misses the lock test. Lock threshold
    # ~sqrt(eps) balances lock-approximation and general-formula errors.
    sin2_beta = z_[..., 0] ** 2 + z_[..., 1] ** 2
    is_aligned = sin2_beta == 0
    sin_beta = jnp.where(
        is_aligned, 0.0, jnp.sqrt(jnp.where(is_aligned, 1.0, sin2_beta))
    )
    beta = jnp.arctan2(sin_beta, z_[..., 2])

    no_lock = sin_beta > 1e-8

    # General case: invert the analytic expressions above.
    # Gimbal lock fallback: alpha absorbs the free angle, gamma = 0.
    alpha = jnp.where(
        no_lock,
        jnp.arctan2(z_[..., 0], -z_[..., 1]),
        jnp.arctan2(x_[..., 1], x_[..., 0]),
    )
    gamma = jnp.where(no_lock, jnp.arctan2(x_[..., 2], y_[..., 2]), 0.0)

    # Wrap to required ranges: alpha, gamma in [0, 2pi]; beta already in [0, pi]
    alpha = alpha % (2.0 * jnp.pi)
    gamma = gamma % (2.0 * jnp.pi)

    return alpha, beta, gamma


@jjit
def _calculate_ellipse2d_axes(A, B, C):
    trace = A + C
    trace = jnp.maximum(trace, 0.0)

    # sqrt(trace**2 - 4*det) == hypot(A - C, B), without the cancellation that loses
    # precision (and gives nan gradients) for nearly round ellipses
    A_minus_C = A - C
    # Exactly round: hypot's gradient is 0/0 = nan in some jax versions, so feed it a
    # safe input there (double where)
    is_round = (A_minus_C == 0) & (B == 0)
    sqrt_discriminant = jnp.where(
        is_round,
        0.0,
        jnp.hypot(jnp.where(is_round, 1.0, A_minus_C), jnp.where(is_round, 1.0, B)),
    )

    # Eigenvalues {λ_1, λ_2} (λ = 1/semi-axis²)
    lambda1 = 0.5 * (trace + sqrt_discriminant)  # Larger eigenvalue
    lambda2 = 0.5 * (trace - sqrt_discriminant)  # Smaller eigenvalue

    msk_neg = lambda2 <= 0  # edge case where trace=sqrt_discriminant (β=α)
    # set edge case to circle with unit length
    lambda1 = jnp.where(msk_neg, 1.0, lambda1)
    lambda2 = jnp.where(msk_neg, 1.0, lambda2)

    # Calculate semi-axes β and α
    alpha = jnp.sqrt(1.0 / lambda2)  # Semi-major axis (from smaller eigenvalue)
    beta = jnp.sqrt(1.0 / lambda1)  # Semi-minor axis (from larger eigenvalue)

    return alpha, beta


@jjit
def _calculate_ellipse2d_psi(A, B, C):
    """Get angle psi between semi-major axis and u-axis [-π/2, π/2)"""
    psi = 0.5 * jnp.arctan2(B, A - C) + jnp.pi / 2.0
    psi = jnp.mod(psi + jnp.pi / 2, jnp.pi) - jnp.pi / 2
    return psi


@jjit
def _get_xy_coords_of_projected_semi_axes(psi):
    x_alpha = jnp.cos(psi)
    y_alpha = jnp.sin(psi)

    x_beta = jnp.cos(psi + jnp.pi / 2)
    y_beta = jnp.sin(psi + jnp.pi / 2)

    e_alpha = jnp.array((x_alpha, y_alpha)).T
    e_beta = jnp.array((x_beta, y_beta)).T

    return e_alpha, e_beta


@jjit
def _transform_axes_to_frame(A, x_prime, y_prime, z_prime):
    """
    Re-express vector A in the frame (x', y', z').
    All inputs shape (N, 3). Returns A', shape (N, 3).
    """

    def _dot(V, frame_ax):
        return jnp.sum(V * frame_ax, axis=-1)

    def _to_frame(V):
        return jnp.stack(
            [_dot(V, x_prime), _dot(V, y_prime), _dot(V, z_prime)], axis=-1
        )

    return _to_frame(A)


@partial(jjit, static_argnums=(1,))
def random_unit_vectors_3d(key, N):
    """
    Generate random 3D unit vectors.

    Parameters
    ----------
    N : int
        number of vectors
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    Returns
    -------
    result : numpy.array
        Numpy array of shape (N, 3) containing random unit vectors
    """
    x = jran.normal(key, shape=(N, 3))
    return _unitize(x)


@jjit
def random_perpendicular_directions(v, key):
    """
    Given an input list of 3D vectors, v, return a list of 3D vectors
    such that each returned vector has unit-length and is
    orthogonal to the corresponding vector in v.

    Parameters
    ----------
    v : ndarray
        Numpy array of shape (N, 3) storing a collection of 3d vectors

    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    Returns
    -------
    result : ndarray
        Numpy array of shape (N, 3)
    """
    v = _unitize(jnp.atleast_2d(v))
    N = v.shape[0]

    # build a deterministic orthonormal basis (v, b1, b2) instead of projecting
    # a random 3d draw out of v: that projection suffers catastrophic
    # cancellation whenever the draw lands close to +-v, which is the source
    # of the ~1e-5 orthogonality error this replaces. alt is always at least
    # ~26 degrees from v, so cross(v, alt) never cancels.
    xhat = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0], dtype=v.dtype), v.shape)
    yhat = jnp.broadcast_to(jnp.array([0.0, 1.0, 0.0], dtype=v.dtype), v.shape)
    alt = jnp.where(jnp.abs(v[:, 0:1]) > 0.9, yhat, xhat)
    b1 = _unitize(jnp.cross(v, alt))
    b2 = jnp.cross(v, b1)

    # a single random azimuthal angle recovers a uniform direction around v
    phi = 2.0 * jnp.pi * jran.uniform(key, (N, 1))
    v_perp = jnp.cos(phi) * b1 + jnp.sin(phi) * b2

    # v_perp is already orthogonal to v to ~1 ULP, so this Gram-Schmidt
    # polish is a small, cancellation-safe correction, not a risky one
    v_perp = v_perp - jnp.sum(v_perp * v, axis=-1, keepdims=True) * v
    return _unitize(v_perp)


@partial(jjit, static_argnames=["ascending_ra_deg"])
def observer_frame_axes_from_ra_dec(ra_deg, dec_deg, ascending_ra_deg=0.0):
    """
    Calculate observer frame unit vectors (West, North, -LOS) in the simulation frame from RA and Dec,
    assuming the standard mapping: r̂ = (cos δ cos (α-ascending_ra_deg), cos δ sin (α-ascending_ra_deg), sin δ), where
    δ is declination and α is right ascension.

    Parameters
    ----------
    ra_deg, dec_deg : array_like, shape (N,)  [degrees]
        ra_deg in [0, 360), dec_deg in [-90, 90]
    ascending_ra_deg : float, optional [degrees]
        Right ascension of the ascending node (default = 0, i.e. x-axis points toward RA=0, Dec=0).
    Returns
    -------
    x_prime : ndarray (N, 3)  West = direction of decreasing RA
    y_prime : ndarray (N, 3)  North = direction of increasing Dec
    z_prime : ndarray (N, 3)  -LOS = toward observer, z' = x' × y'
    """
    alpha = jnp.asarray((ra_deg - ascending_ra_deg) / 180 * jnp.pi)
    delta = jnp.asarray(dec_deg / 180 * jnp.pi)
    ca, sa = jnp.cos(alpha), jnp.sin(alpha)
    cd, sd = jnp.cos(delta), jnp.sin(delta)
    zeros = jnp.zeros_like(alpha)

    x_prime = jnp.stack([sa, -ca, zeros], axis=-1)  # West
    y_prime = jnp.stack([-sd * ca, -sd * sa, cd], axis=-1)  # North
    z_prime = jnp.stack([-cd * ca, -cd * sa, -sd], axis=-1)  # -LOS

    return x_prime, y_prime, z_prime


@jjit
def observer_frame_axes_from_pos_3D(pos_x, pos_y, pos_z):
    """
    Calculate observer frame unit vectors (West, North, -LOS) in the simulation frame from 3D position,
    assuming the standard mapping: r̂ = (x, y, z)/|r|, where
    r is the 3D position vector.

    Parameters
    ----------
    pos_x, pos_y, pos_z : array_like, shape (N,)
        3D position coordinates of the observer in the simulation frame.

    Returns
    -------
    x_prime : ndarray (N, 3)  West = direction of decreasing RA
    y_prime : ndarray (N, 3)  North = direction of increasing Dec
    z_prime : ndarray (N, 3)  -LOS = toward observer, z' = x' × y'
    """
    NCP = jnp.array([0, 0, 1])
    # LoS points to the observer
    obs_z = -1 * _unitize(jnp.stack([pos_x, pos_y, pos_z], axis=-1))

    # obs_x = NCP x obs_z vanishes exactly at the celestial poles (obs_z || NCP), where
    # west/east is undefined anyway; fall back to a fixed default there. The vector fed
    # to jnp.linalg.norm is swapped in *before* the norm is taken (not the norm's output
    # afterward), so norm() is never evaluated at the zero vector -- its gradient (v/|v|)
    # would be a 0/0 NaN there, and jnp.where can't rescue a NaN already computed on the
    # discarded branch. This keeps the whole thing jit-safe with well-defined gradients.
    obs_x_raw = jnp.cross(NCP, obs_z)
    # NCP x obs_z vanishes only exactly at a pole; there, use the West of RA = 0,
    # the RA that get_ra_dec assigns at the poles
    at_pole = jnp.all(obs_x_raw == 0, axis=-1, keepdims=True)
    obs_x_default = jnp.array([0.0, -1.0, 0.0])
    obs_x = _unitize(jnp.where(at_pole, obs_x_default, obs_x_raw))
    obs_y = jnp.cross(obs_z, obs_x)

    return obs_x, obs_y, obs_z


@jjit
def assert_orthonormality(x_prime, y_prime, z_prime, atol=1e-6):
    """
    Warn if the provided axes are not orthonormal.

    A debugging helper: it is not called in the computation paths, where it would
    nearly double the cost of building observer frames. It works inside jitted
    code by printing via a `lax.cond`-gated `jax.debug.print` instead of raising.

    Parameters
    ----------
    x_prime, y_prime, z_prime : array_like, shape (N, 3)
        The axes to check for orthonormality.
    atol : float
        Absolute tolerance for the checks.
    """
    ok = (
        jnp.allclose(jnp.sum(x_prime * y_prime, axis=-1), 0.0, atol=atol)
        & jnp.allclose(jnp.sum(x_prime * z_prime, axis=-1), 0.0, atol=atol)
        & jnp.allclose(jnp.sum(y_prime * z_prime, axis=-1), 0.0, atol=atol)
        & jnp.allclose(jnp.linalg.norm(x_prime, axis=-1), 1.0, atol=atol)
        & jnp.allclose(jnp.linalg.norm(y_prime, axis=-1), 1.0, atol=atol)
        & jnp.allclose(jnp.linalg.norm(z_prime, axis=-1), 1.0, atol=atol)
        & jnp.allclose(
            jnp.linalg.norm(jnp.cross(x_prime, y_prime) - z_prime, axis=-1),
            0.0,
            atol=atol,
        )
    )
    lax.cond(
        ok,
        lambda _: None,
        lambda _: jax.debug.print(
            "assert_orthonormality: axes failed an orthonormality check (atol={atol})",
            atol=atol,
        ),
        operand=None,
    )


@jjit
def _unitize(v: jnp.ndarray) -> jnp.ndarray:
    """
    Normalize a tensor to have unit length. The zero vector is returned as zero.
    """
    # exact norm (an additive epsilon shortens short vectors); zero vectors are
    # swapped out before the norm so the gradient there is 0, not nan
    is_zero = jnp.all(v == 0, axis=-1, keepdims=True)
    v_safe = jnp.where(is_zero, 1.0, v)
    norm = jnp.linalg.norm(v_safe, axis=-1, keepdims=True)
    return jnp.where(is_zero, 0.0, v_safe / norm)
