"""Calculate 2d ellipse from projecting a 3d triaxial ellipsoid

Coordinate systems
------------------
- simulation frame: the coordinate system of the underlying N-body simulation, where
  x, y, z are the simulation box axes. The observer sits at the origin, +z points to
  the north celestial pole, and +x points to RA = 0, Dec = 0, i.e.
  (x, y, z) = chi * (cos δ cos α, cos δ sin α, sin δ),
  with α the right ascension, δ the declination and chi the comoving distance.
- ellipsoid body frame: the frame of the ellipsoid's principal axes, where x is along
  the major axis (length a), y along the intermediate axis (length b) and z along the
  minor axis (length c), so that the ellipsoid is (x/a)^2 + (y/b)^2 + (z/c)^2 = 1.
  In the simulation frame, these axes are the unit vectors (A_v, B_v, C_v).
- observer frame: u and v span the plane of the sky, and the line of sight (LoS)
  points from the observer to the galaxy. Here u = West (direction of decreasing RA)
  and v = North (direction of increasing Dec), so the right-handed frame is
  (u, v, -LoS), and u × v = -LoS points from the galaxy toward the observer. On a
  sky image displayed with North up and East left, u points right and v points up.

There are two ways to specify the projection:
- compute_ellipse2d_in_sim_frame takes the ellipsoid axes (A_v, B_v, C_v) and the
  observer axes (u, v) as vectors in the simulation frame, and builds the rotation
  between body and observer frames directly from them. Use it whenever the galaxy
  orientation matters, e.g. with intrinsic alignment. The observer axes can be built
  with observer_frame_axes_from_ra_dec or observer_frame_axes_from_pos_3D.
- compute_ellipse2d takes the ZXZ Euler angles (mu, phi, omega) of the observer
  axes in the body frame. This is convenient for drawing random orientations, but
  Euler angles are singular when the LoS is along a principal axis (gimbal lock).

Position angle and ellipticity conventions
------------------------------------------
- psi in [-π/2, π/2) is the angle of the projected semi-major axis, measured from u
  toward v. For sky frames this is from West toward North, i.e. counter-clockwise on
  a North-up, East-left image. The conventional position angle measured from North
  through East is PA = psi + π/2 (mod π).
- No shear-like components are returned. Building e1 = e cos(2 psi) and
  e2 = e sin(2 psi) gives components in the (West, North) basis; in an
  (East, North) basis e2 changes sign. Check which convention the downstream lensing
  code expects before combining shapes with shear.

Two projection methods are available via the `envelope` flag:
  envelope=True  (default) — correct 2D silhouette via Schur complement of S33
  envelope=False           — central cross-section perpendicular to the LoS
                             (sub-matrix method, faster but approximate)
Also see https://arxiv.org/abs/1203.6833 (Joachimi+13), and
https://ui.adsabs.harvard.edu/abs/2016ApJ...830..123C/abstract (Chen+16)

Four types of ellipticity definitions are available via the `ellipticity_type` flag,
see https://arxiv.org/abs/astro-ph/0107431 Section 2.2.1 for the definitions.
With q = beta/alpha the axis ratio of the projected ellipse:
- 0 (Default): ellipticity = e = 1-q
- 1: ellipticity = g = (1-q)/(1+q) (reduced shear)
- 2: ellipticity = delta = (1-q^2)/(1+q^2) (distortion)
- 3: ellipticity = eta = -ln(q) (conformal shear)

Credits:
    - Claude Code: implementation of the JAX projection, debugging, refactoring
    - Jiachuan Xu: planning of the Euler-angle based silhouette projection,
      debugging, testing
    - Iris Reed: Independent implementation of the Joachimi+13 projection,
      debugging, code comparison
    - Carter Williams: Independent implementation of the Joachimi+13 projection,
      code comparison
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
    ),
)
Ellipse2DParams.__doc__ = """Parameters of a projected 2D ellipse

Fields are arrays of shape (n, ), except e_alpha and e_beta of shape (n, 2):

alpha, beta : semi-major and semi-minor axes (beta <= alpha), in the length
    units of the 3D axes a, b, c
psi : angle of the semi-major axis from the u-axis toward the v-axis, in radians,
    in [-π/2, π/2)
ellipticity : ellipticity of the type set by ellipticity_type (1 - beta/alpha by
    default)
e_alpha, e_beta : (u, v) components of the unit semi-major and semi-minor axes
A, B, C : coefficients of the ellipse A u² + B uv + C v² = 1, in inverse squared
    length units (computed internally as A_coeff, B_coeff, C_coeff)
"""


def mc_mu_phi(n, ran_key):
    """Monte Carlo realization of random projection angles mu, phi

    Parameters
    ----------
    n : int
        Number of draws

    ran_key : jax.random.PRNGKey
        Random key

    Returns
    -------
    mu_ran : array, shape (n, )
        mu = cos(θ), uniform in [-1, 1]

    phi_ran : array, shape (n, )
        Azimuthal angle, uniform in [0, 2π), in radians
    """
    mu_key, phi_key = jran.split(ran_key, 2)
    mu_ran = jran.uniform(mu_key, minval=-1, maxval=1, shape=(n,))
    phi_ran = jran.uniform(phi_key, minval=0, maxval=2 * jnp.pi, shape=(n,))
    return mu_ran, phi_ran


def mc_mu_phi_omega(n, ran_key):
    """Monte Carlo realization of random projection angles mu, phi, omega

    Parameters
    ----------
    n : int
        Number of draws

    ran_key : jax.random.PRNGKey
        Random key

    Returns
    -------
    mu_ran : array, shape (n, )
        mu = cos(θ), uniform in [-1, 1]

    phi_ran : array, shape (n, )
        Azimuthal angle, uniform in [0, 2π), in radians

    omega_ran : array, shape (n, )
        Spin angle about the LoS, uniform in [0, 2π), in radians
    """
    mu_key, phi_key, omega_key = jran.split(ran_key, 3)
    mu_ran = jran.uniform(mu_key, minval=-1, maxval=1, shape=(n,))
    phi_ran = jran.uniform(phi_key, minval=0, maxval=2 * jnp.pi, shape=(n,))
    omega_ran = jran.uniform(omega_key, minval=0, maxval=2 * jnp.pi, shape=(n,))
    return mu_ran, phi_ran, omega_ran


def mc_ellipse2d(r50, b_over_a, c_over_a, ran_key, sample_omega=True):
    """Monte Carlo realization of 2d ellipses seen from random directions

    Formerly named mc_ellipsoid_params.

    Parameters
    ----------
    r50 : array, shape (n, )
        3D semi-major axis a of the ellipsoid, in any length unit

    b_over_a, c_over_a : arrays, shape (n, )
        3D axis ratios b/a and c/a

    ran_key : jax.random.PRNGKey
        Random key

    sample_omega : bool, optional
        If True (default), the spin omega about the LoS is uniformly random, so psi
        is random. If False, omega = 0.

    Returns
    -------
    ellipse2d : Ellipse2DParams
        See compute_ellipse2d. alpha and beta are in the units of r50.
    """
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
    """Monte Carlo realization of uniformly random right-handed orthonormal frames

    Parameters
    ----------
    ran_key : jax.random.PRNGKey
        Random key

    n : int, static
        Number of frames

    Returns
    -------
    A, B, C : arrays, shape (n, 3)
        Unit vectors with A ⊥ B and C = A × B. The frame is a uniformly random
        rotation: A is uniform on the unit sphere, and B is uniform on the circle
        perpendicular to A.
    """
    ran_key, key_A, key_B = jran.split(ran_key, 3)
    A = random_unit_vectors_3d(key_A, n)
    B = random_perpendicular_directions(key_B, A)
    C = jnp.cross(A, B)

    return A, B, C


@partial(jjit, static_argnums=(8, 9))
def compute_ellipse2d_in_sim_frame(
    A_v, B_v, C_v, a, b, c, obs_x, obs_y, envelope=True, ellipticity_type=0
):
    """Project a 3D ellipsoid onto the sky, with all inputs given as simulation-frame
    vectors

    The ellipsoid is set by its axis lengths (a, b, c) and its axis directions
    (A_v, B_v, C_v); the sky plane by the observer axes u = obs_x and v = obs_y. All
    vectors are expressed in the N-body simulation frame. The returned ellipse is
    expressed in the observer (u, v) frame. See the module docstring for the frames
    and the psi convention.

    Parameters
    ----------
    A_v, B_v, C_v : arrays, shape (n, 3)
        Unit vectors of the ellipsoid's major, intermediate and minor axes in the
        simulation frame. They must be orthonormal: obs_x and obs_y are expressed in
        this basis by dot products.

    a, b, c : arrays, shape (n, )
        Lengths of the major, intermediate and minor axes, in any length unit.
        a >= b >= c is expected but not required.

    obs_x, obs_y : arrays, shape (n, 3)
        Orthonormal unit vectors u and v spanning the sky plane, in the simulation
        frame. For sky coordinates use u = West and v = North, from
        observer_frame_axes_from_ra_dec or observer_frame_axes_from_pos_3D.

    envelope : bool, static, optional
        If True (default), the 2D ellipse is the silhouette of the 3D ellipsoid:
        its quadratic form is the Schur complement of the 3D one. If False, it is
        the central cross-section perpendicular to the LoS: its quadratic form is
        the upper-left 2x2 sub-matrix of the 3D one (approximate).

    ellipticity_type : int, static, optional
        Definition of the ellipticity returned in Ellipse2DParams. See
        https://arxiv.org/abs/astro-ph/0107431. With q = beta/alpha:
        - 0 (Default): ellipticity = e = 1-q
        - 1: ellipticity = g = (1-q)/(1+q) (reduced shear)
        - 2: ellipticity = delta = (1-q^2)/(1+q^2) (distortion)
        - 3: ellipticity = eta = -ln(q) (conformal shear)

    Returns
    -------
    ellipse2d : Ellipse2DParams, arrays of shape (n, )
        Projected ellipse in the observer frame. alpha and beta are in the units of
        a, b, c; psi is measured from obs_x toward obs_y, in [-π/2, π/2); e_alpha
        and e_beta are in (obs_x, obs_y) components. See Ellipse2DParams.
    """
    # Express the observer axes u, v in the ellipsoid body frame
    u = _unitize(_transform_axes_to_frame(obs_x, A_v, B_v, C_v))
    v = _unitize(_transform_axes_to_frame(obs_y, A_v, B_v, C_v))

    # Build the rotation directly, with columns u, v and u × v (= -LoS for sky
    # frames; the sign of the third axis does not change the projection). Euler
    # angles are singular along principal axes, giving nan or wrong gradients there.
    R = jnp.stack([u, v, jnp.cross(u, v)], axis=-1)

    # Get the coefficients of the projected ellipse quadratic form in the u-v plane
    A_coeff, B_coeff, C_coeff = _project_shape_matrix(a, b, c, R, envelope)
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
def compute_ellipse2d(a, b, c, mu, phi, omega, envelope=True, ellipticity_type=0):
    """Compute 2d ellipse parameters from the line-of-sight projection of a 3d
    ellipsoid, with the viewing direction given by Euler angles in the body frame

    Parameters
    ----------
    a, b, c : arrays, shape (n, )
        Length of the major, intermediate, and minor axes, respectively, in any
        length unit
            x-axis is the major axis (length a)
            y-axis is the intermediate axis (length b)
            z-axis is the minor axis (length c)

    mu, phi, omega : arrays, shape (n, )
        Angles defining the line-of-sight projection
        mu = cos(θ) pertains to the angle between the z-axis and line-of-sight direction
        phi is the azimuthal angle around the z-axis, in radians
        omega is the angle between the u-axis and the pivot axis (axis perpendicular to
        both the z-axis and the line-of-sight direction), in radians

    envelope : bool, static
        True  — correct 2D projection envelope via Schur complement of S33:
                  S_env = S_2d - (1/S33) s_col s_col^T
                where s_col = S_rotated[:2, 2].
                Derived by requiring the discriminant of the quadratic in z
                (S33 z² + 2(S13 x + S23 y) z + (quad in x,y - 1) = 0) to vanish.
        False — z=0 cross-section: S_2d = S_rotated[:2, :2] (approximate).

    ellipticity_type : int, static, optional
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
        fields: (alpha, beta, psi, ellipticity, e_alpha, e_beta, A, B, C)
            alpha : semi-major axis (β<=α), in the units of a, b, c
            beta : semi-minor axis (β<=α), in the units of a, b, c
            psi : angle in radians between semi-major axis α and u-axis
            ellipticity : depends on ellipticity_type, 1 - beta/alpha by default
            e_alpha, e_beta : uv-coordinates of the unit semi-major and semi-minor
                axes, shape (n, 2)
            A, B, C : Coefficients of ellipse equation A u² + B uv + C v² = 1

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

    Here the u-v axes are defined only relative to the body frame, through omega.
    To project onto sky axes (West, North), use compute_ellipse2d_in_sim_frame.

    β and α are defined by Eq 11 (Chen+16):
        (U/α)^2 + (V/β)^2 = 1

    The A, B, C fields (A_coeff, B_coeff, C_coeff in the code) are the A, B, and C
    of Eq 8 (Chen+16):
        Au^2 + Buv + Cv^2 = 1

    For projection angles {θ, Φ}, with μ ≡ cosθ, Eq 9 (Chen+16) defines the
    relationship:
        {A, B, C, θ, Φ} ==> {α, β}

    First compute eigenvalues {λ_1, λ_2} from the trace and discriminant of Eq 12
    (Chen+16)
        λ_1 = 1 / β^2
        λ_2 = 1 / α^2

    Since λ_1 >= λ_2, then β<=α, so that β is semi-minor and α is semi-major

    e_alpha : uv coordinates of α
    e_beta : uv coordinates of β

    psi is the angle between the semi-major axis α and the u-axis in the 2D
    projected plane
        -π/2 <= psi < π/2
        psi = 0 ==> semi-major axis α is aligned with u-axis,
            i.e., e_alpha = (1, 0)
        psi = -π/2 ==> semi-major axis α is aligned with v-axis,
            i.e., e_alpha = (0, -1), equivalent to (0, 1) for an axis
        psi = π/4 ==> semi-major axis α is aligned with (+u)-(+v) diagonal,
            i.e., e_alpha = (1/sqrt(2), 1/sqrt(2))
        psi = -π/4 ==> semi-major axis α is aligned with (+u)-(-v) diagonal,
            i.e., e_alpha = (1/sqrt(2), -1/sqrt(2))
        psi > 0 ==> Counter-clockwise rotation of u-axis needed to align with α
        psi < 0 ==> Clockwise rotation of u-axis needed to align with α
    """
    A_coeff, B_coeff, C_coeff = _compute_2d_ellipse_params(
        a, b, c, mu, phi, omega, envelope=envelope
    )
    # get semi-major and semi-minor axes
    alpha, beta = _calculate_ellipse2d_axes(A_coeff, B_coeff, C_coeff)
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
    psi = _calculate_ellipse2d_psi(A_coeff, B_coeff, C_coeff)
    # get the coordinates of the semi-major and semi-minor unit-axes in the uv-plane
    e_alpha, e_beta = _get_xy_coords_of_projected_semi_axes(psi)
    ellipse2d = Ellipse2DParams(
        alpha, beta, psi, ellipticity, e_alpha, e_beta, A_coeff, B_coeff, C_coeff
    )
    return ellipse2d


@partial(jjit, static_argnums=(6,))
def _compute_2d_ellipse_params(a, b, c, mu, phi, omega, envelope=True):
    """Calculate the coefficients A, B, C through 3D-to-2D projection of a triaxial
    ellipsoid, with the viewing direction given by Euler angles

    The projection works in the ellipsoid's principal axes frame, where the
    ellipsoid is defined by (x/a)^2 + (y/b)^2 + (z/c)^2 = 1. The LoS is defined by
    the polar angle theta (mu = cos(theta)) and azimuthal angle phi (CCW from x).
    The third angle omega is the spin around the LoS after aligning it with z.
    Therefore, (mu, phi, omega) forms an Euler angle triplet in the ZXZ convention
    that rotates x-y-z into u-v-w, where w = u × v is along the LoS (its sign does
    not affect the projection). The Euler rotations are applied as follows:
    1. Rotate around the z-axis by phi + pi/2
    2. Rotate around the new x-axis by theta = arccos(mu)
    3. Rotate around the new z-axis (LoS) by omega.

    Parameters
    ----------
    a, b, c : arrays, shape (n, )
        Lengths of the major, intermediate and minor axes, in any length unit

    mu, phi, omega : arrays, shape (n, )
        mu = cos(theta), and phi, omega in radians, as above

    envelope : bool, static, optional
        Silhouette (True, default) or central cross-section (False)

    Returns
    -------
    A_coeff, B_coeff, C_coeff : arrays, shape (n, )
        Coefficients of A_coeff u² + B_coeff uv + C_coeff v² = 1, in inverse
        squared units of a, b, c
    """
    # -- Rotation matrix that maps x-y-z to u-v-w (Euler ZXZ convention) ---
    theta = jnp.arccos(mu)  # polar angle from z-axis to LoS
    # columns of R are the u, v, w basis vectors expressed in the body frame
    R = _get_eulerxzx_matrix_from_angles(
        phi + jnp.pi / 2.0, theta, omega
    )  # (..., 3, 3)

    return _project_shape_matrix(a, b, c, R, envelope)


@partial(jjit, static_argnums=(4,))
def _project_shape_matrix(a, b, c, R, envelope=True):
    """Coefficients of the projected ellipse A_coeff u² + B_coeff uv + C_coeff v² = 1

    Parameters
    ----------
    a, b, c : arrays, shape (n, )
        Lengths of the major, intermediate and minor axes, in any length unit

    R : array, shape (n, 3, 3)
        Rotation whose columns are the u, v and w = u × v axes expressed in the
        ellipsoid body frame (x along a, y along b, z along c). The projection is
        along w; for sky frames w = -LoS, and the sign of w does not matter.

    envelope : bool, static, optional
        If True (default), return the silhouette (Schur complement of S33). If
        False, return the central cross-section (sub-matrix).

    Returns
    -------
    A_coeff, B_coeff, C_coeff : arrays, shape (n, )
        Quadratic-form coefficients, in inverse squared units of a, b, c
    """
    # ── Shape matrix diagonal ───────────────────────────────────────────────
    d = jnp.stack([1.0 / a**2, 1.0 / b**2, 1.0 / c**2], axis=-1)  # (..., 3)

    # -- Quadratic form in the u-v-w frame: S_rotated = R^T @ S @ R --------
    S_rotated = jnp.swapaxes(R, -1, -2) @ (d[..., :, None] * R)

    # ── 2D projection ────────────────────────────────────────────────────────
    if envelope:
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
    A_coeff = S_2d[..., 0, 0]
    B_coeff = S_2d[..., 0, 1] + S_2d[..., 1, 0]
    C_coeff = S_2d[..., 1, 1]

    return A_coeff, B_coeff, C_coeff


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

    # General case: for R = Rz(alpha) Rx(beta) Rz(gamma) (see
    # _get_eulerxzx_matrix_from_angles), z' = (sin a sin b, -cos a sin b, cos b) and
    # (x'_z, y'_z) = sin b (sin g, cos g), which are inverted below.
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
def _calculate_ellipse2d_axes(A_coeff, B_coeff, C_coeff):
    """Semi-axes of the ellipse A_coeff u² + B_coeff uv + C_coeff v² = 1

    Parameters
    ----------
    A_coeff, B_coeff, C_coeff : arrays, shape (n, )
        Quadratic-form coefficients, in inverse squared length units

    Returns
    -------
    alpha, beta : arrays, shape (n, )
        Semi-major and semi-minor axes (beta <= alpha), in length units. A
        degenerate (not positive-definite) quadratic form returns alpha = beta = 1.
    """
    trace = A_coeff + C_coeff
    trace = jnp.maximum(trace, 0.0)

    # sqrt(trace**2 - 4*det) == hypot(A - C, B), without the cancellation that loses
    # precision (and gives nan gradients) for nearly round ellipses
    A_minus_C = A_coeff - C_coeff
    # Exactly round: hypot's gradient is 0/0 = nan in some jax versions, so feed it a
    # safe input there (double where)
    is_round = (A_minus_C == 0) & (B_coeff == 0)
    sqrt_discriminant = jnp.where(
        is_round,
        0.0,
        jnp.hypot(
            jnp.where(is_round, 1.0, A_minus_C), jnp.where(is_round, 1.0, B_coeff)
        ),
    )

    # Eigenvalues {λ_1, λ_2} (λ = 1/semi-axis²)
    lambda1 = 0.5 * (trace + sqrt_discriminant)  # Larger eigenvalue
    lambda2 = 0.5 * (trace - sqrt_discriminant)  # Smaller eigenvalue

    # lambda2 <= 0: degenerate (unbounded) quadratic form, which a projected
    # ellipsoid should never produce; fall back to a unit circle to stay finite
    msk_neg = lambda2 <= 0
    lambda1 = jnp.where(msk_neg, 1.0, lambda1)
    lambda2 = jnp.where(msk_neg, 1.0, lambda2)

    # Calculate semi-axes β and α
    alpha = jnp.sqrt(1.0 / lambda2)  # Semi-major axis (from smaller eigenvalue)
    beta = jnp.sqrt(1.0 / lambda1)  # Semi-minor axis (from larger eigenvalue)

    return alpha, beta


@jjit
def _calculate_ellipse2d_psi(A_coeff, B_coeff, C_coeff):
    """Angle psi of the semi-major axis of A_coeff u² + B_coeff uv + C_coeff v² = 1

    Parameters
    ----------
    A_coeff, B_coeff, C_coeff : arrays, shape (n, )
        Quadratic-form coefficients, in inverse squared length units

    Returns
    -------
    psi : array, shape (n, )
        Angle from the u-axis toward the v-axis, in radians, in [-π/2, π/2)
    """
    psi = 0.5 * jnp.arctan2(B_coeff, A_coeff - C_coeff) + jnp.pi / 2.0
    psi = jnp.mod(psi + jnp.pi / 2, jnp.pi) - jnp.pi / 2
    return psi


@jjit
def _quadratic_coeffs_from_axes(alpha, beta, psi):
    """Quadratic-form coefficients of an ellipse given its semi-axes and angle

    Inverse of _calculate_ellipse2d_axes and _calculate_ellipse2d_psi: the ellipse
    has quadratic form (1/alpha²) e_alpha e_alphaᵀ + (1/beta²) e_beta e_betaᵀ.

    Parameters
    ----------
    alpha, beta : arrays, shape (n, )
        Semi-major and semi-minor axes, in any length unit

    psi : array, shape (n, )
        Angle of the semi-major axis from the u-axis toward the v-axis, in radians

    Returns
    -------
    A_coeff, B_coeff, C_coeff : arrays, shape (n, )
        Coefficients of A_coeff u² + B_coeff uv + C_coeff v² = 1, in inverse
        squared units of alpha and beta
    """
    inv_a2 = 1.0 / alpha**2
    inv_b2 = 1.0 / beta**2
    cos_psi, sin_psi = jnp.cos(psi), jnp.sin(psi)
    A_coeff = cos_psi**2 * inv_a2 + sin_psi**2 * inv_b2
    B_coeff = 2.0 * sin_psi * cos_psi * (inv_a2 - inv_b2)
    C_coeff = sin_psi**2 * inv_a2 + cos_psi**2 * inv_b2
    return A_coeff, B_coeff, C_coeff


@jjit
def _get_xy_coords_of_projected_semi_axes(psi):
    """Unit vectors along the semi-major and semi-minor axes of a 2D ellipse

    Parameters
    ----------
    psi : array, shape (n, )
        Angle of the semi-major axis from the u-axis toward the v-axis, in radians

    Returns
    -------
    e_alpha : array, shape (n, 2)
        (u, v) components of the semi-major axis, (cos psi, sin psi)

    e_beta : array, shape (n, 2)
        (u, v) components of the semi-minor axis, e_alpha rotated by +π/2
    """
    x_alpha = jnp.cos(psi)
    y_alpha = jnp.sin(psi)

    x_beta = jnp.cos(psi + jnp.pi / 2)
    y_beta = jnp.sin(psi + jnp.pi / 2)

    e_alpha = jnp.array((x_alpha, y_alpha)).T
    e_beta = jnp.array((x_beta, y_beta)).T

    return e_alpha, e_beta


@jjit
def _transform_axes_to_frame(vec, x_prime, y_prime, z_prime):
    """Components of vectors in the frame (x', y', z')

    Parameters
    ----------
    vec : array, shape (n, 3)
        Vectors to re-express

    x_prime, y_prime, z_prime : arrays, shape (n, 3)
        Orthonormal axes of the new frame, in the same frame as vec

    Returns
    -------
    vec_prime : array, shape (n, 3)
        (vec·x', vec·y', vec·z')
    """

    def _dot(V, frame_ax):
        return jnp.sum(V * frame_ax, axis=-1)

    def _to_frame(V):
        return jnp.stack(
            [_dot(V, x_prime), _dot(V, y_prime), _dot(V, z_prime)], axis=-1
        )

    return _to_frame(vec)


@partial(jjit, static_argnums=(1,))
def random_unit_vectors_3d(key, N):
    """Generate random 3D unit vectors, uniform on the unit sphere

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    N : int, static
        Number of vectors

    Returns
    -------
    result : jax.numpy.ndarray, shape (N, 3)
        Random unit vectors
    """
    x = jran.normal(key, shape=(N, 3))
    return _unitize(x)


@jjit
def random_perpendicular_directions(key, v):
    """Random unit vectors perpendicular to the input vectors

    Each returned vector is orthogonal to the corresponding vector in v, with an
    azimuthal angle about v that is uniform in [0, 2π).

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    v : array, shape (N, 3) or (3, )
        3D vectors; they need not be unit length. A zero vector gives a zero result.

    Returns
    -------
    result : jax.numpy.ndarray, shape (N, 3)
        Unit vectors perpendicular to v
    """
    v = _unitize(jnp.atleast_2d(v))
    N = v.shape[0]

    # build a deterministic orthonormal basis (v, b1, b2) instead of projecting
    # a random 3d draw out of v: that projection suffers catastrophic
    # cancellation whenever the draw lands close to +-v. alt is always at least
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
    """Observer frame unit vectors (West, North, -LoS) in the simulation frame, from
    RA and Dec

    Assumes the observer is at the origin, with the galaxy direction
    r̂ = (cos δ cos(α - α0), cos δ sin(α - α0), sin δ), where α is the right
    ascension, δ the declination and α0 = ascending_ra_deg. With the default α0 = 0,
    +x points to RA = 0, Dec = 0 and +z to the north celestial pole.

    Parameters
    ----------
    ra_deg, dec_deg : array_like, shape (N,)
        Right ascension and declination, in degrees. dec_deg in [-90, 90].

    ascending_ra_deg : float, static, optional
        Right ascension, in degrees, that the simulation +x axis points to. Default
        is 0.

    Returns
    -------
    x_prime : jax.numpy.ndarray, shape (N, 3)
        West, the direction of decreasing RA

    y_prime : jax.numpy.ndarray, shape (N, 3)
        North, the direction of increasing Dec

    z_prime : jax.numpy.ndarray, shape (N, 3)
        -LoS, from the galaxy toward the observer; z' = x' × y'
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
    """Observer frame unit vectors (West, North, -LoS) in the simulation frame, from
    the galaxy position

    Assumes the observer is at the origin of the simulation frame, +z points to the
    north celestial pole and +x to RA = 0, Dec = 0, as in
    observer_frame_axes_from_ra_dec with ascending_ra_deg = 0. At the celestial
    poles, where West is undefined, the West of RA = 0 is used.

    Parameters
    ----------
    pos_x, pos_y, pos_z : array_like, shape (N,)
        Position of each galaxy relative to the observer, in the simulation frame,
        in any length unit (e.g. comoving Mpc)

    Returns
    -------
    x_prime : jax.numpy.ndarray, shape (N, 3)
        West, the direction of decreasing RA

    y_prime : jax.numpy.ndarray, shape (N, 3)
        North, the direction of increasing Dec

    z_prime : jax.numpy.ndarray, shape (N, 3)
        -LoS, from the galaxy toward the observer; z' = x' × y'
    """
    NCP = jnp.array([0, 0, 1])
    # obs_z = -LoS points from the galaxy to the observer
    obs_z = -1 * _unitize(jnp.stack([pos_x, pos_y, pos_z], axis=-1))

    # obs_x = NCP x obs_z vanishes exactly at the celestial poles (obs_z || NCP),
    # where west/east is undefined anyway; fall back to a fixed default there. The
    # vector fed to _unitize is swapped in *before* the norm is taken (not the
    # norm's output afterward), so norm() is never evaluated at the zero vector --
    # its gradient (v/|v|) would be a 0/0 NaN there, and jnp.where can't rescue a
    # NaN already computed on the discarded branch. This keeps the whole thing
    # jit-safe with well-defined gradients.
    obs_x_raw = jnp.cross(NCP, obs_z)
    # NCP x obs_z vanishes only exactly at a pole; there, use the West of RA = 0,
    # the RA that data_loaders/hacc_utils/lightcone_utils.py:get_ra_dec assigns at
    # the poles
    at_pole = jnp.all(obs_x_raw == 0, axis=-1, keepdims=True)
    obs_x_default = jnp.array([0.0, -1.0, 0.0])
    obs_x = _unitize(jnp.where(at_pole, obs_x_default, obs_x_raw))
    obs_y = jnp.cross(obs_z, obs_x)

    return obs_x, obs_y, obs_z


@jjit
def assert_orthonormality(x_prime, y_prime, z_prime, atol=1e-6):
    """Warn if the provided axes are not a right-handed orthonormal frame

    A debugging helper: it is not called in the computation paths, where it would
    nearly double the cost of building observer frames. It works inside jitted
    code by printing via a `lax.cond`-gated `jax.debug.print` instead of raising.

    Parameters
    ----------
    x_prime, y_prime, z_prime : array_like, shape (N, 3)
        The axes to check for orthonormality and z' = x' × y'.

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
    """Normalize vectors along the last axis to unit length

    Parameters
    ----------
    v : array, shape (..., 3)
        Vectors to normalize

    Returns
    -------
    v_unit : array, shape (..., 3)
        Unit vectors; a zero vector is returned as zero, with zero gradient
    """
    # exact norm (an additive epsilon shortens short vectors); zero vectors are
    # swapped out before the norm so the gradient there is 0, not nan
    is_zero = jnp.all(v == 0, axis=-1, keepdims=True)
    v_safe = jnp.where(is_zero, 1.0, v)
    norm = jnp.linalg.norm(v_safe, axis=-1, keepdims=True)
    return jnp.where(is_zero, 0.0, v_safe / norm)
