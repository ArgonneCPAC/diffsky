"""Alignment functions for ad hoc intrinsic alignment (IA) injection.

This module collects the functions needed for a central + radial alignment strategy
for IA injection, following halotools. Original functions developed by Nick van
Alfen, altered by Jiachuan Xu to be compatible with the Diffsky mock catalog.

Alignment strength
------------------
The galaxy's aligned axis is drawn from a Dimroth-Watson distribution about a
reference direction (the host halo major axis for centrals, the halo-to-galaxy
radial direction for satellites). Its alignment strength mu in [-1, 1] sets the
concentration kappa = tan(-π mu / 2):
- mu = 1: parallel to the reference direction (kappa -> -inf)
- mu = 0: uniformly random orientation (kappa = 0)
- mu = -1: perpendicular to the reference direction (kappa -> +inf)
In practice mu is clipped to [-1 + 1e-6, 1 - 1e-6] and kappa to [-1e6, 1e6]. The
distribution is axial: an axis and its opposite are equally likely. This mu is
unrelated to mu = cos(θ) in ellipse_proj_kernels and to mu_inclination.

All positions and box sizes are in comoving Mpc. Galaxy axes are returned as unit
vectors in the simulation frame.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import jit as jjit
from jax import lax
from jax import random as jran

from diffsky.ellipsoidal_shapes import ellipse_proj_kernels as eproj


def align_to_halo(
    key, halo_axisA_x, halo_axisA_y, halo_axisA_z, alignment_strength, prim_gal_axis="A"
):
    """Align a galaxy axis to the host halo major axis

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    halo_axisA_x, halo_axisA_y, halo_axisA_z : array_like, shape (N,)
        The x, y, and z components of the halo's major axis (A-axis), in the
        simulation frame. They need not be unit length. Zero or non-finite axes
        get a random orientation.

    alignment_strength : float or array_like, shape (N,)
        Alignment strength mu in [-1, 1] (1 = parallel, 0 = random,
        -1 = perpendicular), see the module docstring. A float is applied to all
        galaxies.

    prim_gal_axis : str, optional
        The galaxy axis to align: 'A' (major, default), 'B' (intermediate) or 'C'
        (minor). See align_to_axis.

    Returns
    -------
    major_v, inter_v, minor_v : jax.numpy.ndarray, shape (N, 3) each
        Unit vectors of the galaxy's major, intermediate and minor axes in the
        simulation frame, forming a right-handed frame.
    """
    alignment_strength = _broadcast_alignment_strength(
        alignment_strength, len(halo_axisA_x)
    )

    # set prim_gal_axis orientation
    major_input_vectors = jnp.stack((halo_axisA_x, halo_axisA_y, halo_axisA_z), axis=-1)

    return align_to_axis(key, major_input_vectors, alignment_strength, prim_gal_axis)


def align_radially(
    key, halo_x, halo_y, halo_z, x, y, z, alignment_strength, Lbox, prim_gal_axis="A"
):
    """Align a galaxy axis to the radial direction from the host halo center

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    halo_x, halo_y, halo_z : array_like, shape (N,)
        The x, y, and z coordinates of the host halo center, in comoving Mpc.

    x, y, z : array_like, shape (N,)
        The x, y, and z coordinates of the galaxies, in comoving Mpc. A galaxy
        exactly at its halo center has no radial direction and gets a random
        orientation.

    alignment_strength : float or array_like, shape (N,)
        Alignment strength mu in [-1, 1] (1 = parallel, 0 = random,
        -1 = perpendicular), see the module docstring. A float is applied to all
        galaxies.

    Lbox : array_like, shape (3,)
        The size of the simulation box along each axis, in comoving Mpc, for
        periodic boundary conditions. Use inf (e.g. for lightcones) to disable the
        periodic wrapping.

    prim_gal_axis : str, optional
        The galaxy axis to align: 'A' (major, default), 'B' (intermediate) or 'C'
        (minor). See align_to_axis.

    Returns
    -------
    major_v, inter_v, minor_v : jax.numpy.ndarray, shape (N, 3) each
        Unit vectors of the galaxy's major, intermediate and minor axes in the
        simulation frame, forming a right-handed frame.
    """
    alignment_strength = _broadcast_alignment_strength(alignment_strength, len(halo_x))

    # set prim_gal_axis orientation. Galaxies at the host center have a zero
    # radial vector; align_to_axis gives those rows an isotropic orientation with
    # a fixed-shape, per-row selection, so the random draws never depend on how
    # many such galaxies there are (keeps this jit-compatible, and every other
    # galaxy's realization independent of them)
    major_input_vectors, _ = get_radial_vector(halo_x, halo_y, halo_z, x, y, z, Lbox)

    return align_to_axis(key, major_input_vectors, alignment_strength, prim_gal_axis)


def _broadcast_alignment_strength(alignment_strength, n):
    """Broadcast a scalar or per-galaxy alignment strength to shape (n,).

    Accepts Python/numpy scalars and numpy/jax arrays; only the shape is checked,
    so this also works on traced values inside jitted functions.

    Parameters
    ----------
    alignment_strength : float or array_like, shape (n,)
        Alignment strength mu, dimensionless

    n : int
        Number of galaxies

    Returns
    -------
    alignment_strength : jax.numpy.ndarray, shape (n,)

    Raises
    ------
    ValueError
        If alignment_strength is an array whose shape is not (n,).
    """
    alignment_strength = jnp.asarray(alignment_strength)
    if alignment_strength.ndim == 0:
        return jnp.full((n,), alignment_strength)
    if alignment_strength.shape != (n,):
        raise ValueError(
            f"alignment_strength must be a scalar or have shape ({n},), "
            f"got shape {alignment_strength.shape}"
        )
    return alignment_strength


@partial(jjit, static_argnums=(3,))
def align_to_axis(key, major_input_vectors, alignment_strength, prim_gal_axis="A"):
    """Align a galaxy axis to given reference directions

    The galaxy axis selected by prim_gal_axis is drawn from a Dimroth-Watson
    distribution about the reference direction; the other two axes are uniformly
    random about it.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    major_input_vectors : array_like, shape (N, 3)
        The reference directions to which the galaxy axis is aligned, in the
        simulation frame. They need not be unit length. Zero or non-finite rows get
        a random orientation (mu = 0), and a message reports how many.

    alignment_strength : float or array_like, shape (N,)
        Alignment strength mu in [-1, 1] (1 = parallel, 0 = random,
        -1 = perpendicular), see the module docstring. A float is applied to all
        galaxies.

    prim_gal_axis : str, static, optional
        The galaxy axis to align: 'A' (major, default), 'B' (intermediate) or 'C'
        (minor, e.g. a disk normal).

    Returns
    -------
    major_v, inter_v, minor_v : jax.numpy.ndarray, shape (N, 3)
        Unit vectors of the galaxy's major, intermediate and minor axes in the
        simulation frame, forming a right-handed frame
        (minor_v = major_v × inter_v).

    Raises
    ------
    ValueError
        If prim_gal_axis is not 'A', 'B' or 'C'.
    """
    # prim_gal_axis is a static argument, so it is a plain Python str at trace
    # time and can be validated with an ordinary raise (once per compilation)
    if prim_gal_axis not in ("A", "B", "C"):
        raise ValueError(
            f"Invalid prim_gal_axis: {prim_gal_axis!r}. Must be 'A', 'B', or 'C'."
        )
    alignment_strength = _broadcast_alignment_strength(
        alignment_strength, major_input_vectors.shape[0]
    )

    # Degenerate input vectors (zero, nan or inf, e.g. an unmeasured halo shape)
    # get a random orientation: mu = 0 about a placeholder axis. Flagging them from
    # the input keeps every other row's random draws unchanged.
    ref_norm = jnp.linalg.norm(major_input_vectors, axis=-1)
    is_bad = ~(jnp.isfinite(ref_norm) & (ref_norm > 0))
    ref = jnp.where(is_bad[:, None], jnp.array([1.0, 0.0, 0.0]), major_input_vectors)
    alignment_strength = jnp.where(is_bad, 0.0, alignment_strength)
    n_bad = jnp.sum(is_bad)
    lax.cond(
        n_bad > 0,
        lambda _: jax.debug.print(
            "{n} input alignment axis(axes) are degenerate (zero or not finite); "
            "those galaxies are given random orientations.",
            n=n_bad,
        ),
        lambda _: None,
        operand=None,
    )

    # B is spun about A by a fixed random angle within the smooth Watson frame,
    # so the whole triad varies smoothly with mu (needed for gradient-based fits)
    key_frame, key_spin = jran.split(key)
    A_v, B0, W = _sample_watson_frame(key_frame, ref, alignment_strength)
    spin = 2.0 * jnp.pi * jran.uniform(key_spin, (A_v.shape[0], 1))
    B_v = jnp.cos(spin) * B0 + jnp.sin(spin) * W
    C_v = jnp.cross(A_v, B_v)

    # depending on the prim_gal_axis, assign correlated axes
    if prim_gal_axis == "A":
        major_v = A_v
        inter_v = B_v
        minor_v = C_v
    elif prim_gal_axis == "B":
        major_v = C_v
        inter_v = A_v
        minor_v = B_v
    else:  # prim_gal_axis == 'C', validated above
        major_v = B_v
        inter_v = C_v
        minor_v = A_v

    return major_v, inter_v, minor_v


@jjit
def get_radial_vector(halo_x, halo_y, halo_z, x, y, z, Lbox):
    """Calculate the radial vector from the host halo center to each galaxy

    Parameters
    ----------
    halo_x, halo_y, halo_z : array_like, shape (N,)
        Host halo positions, in comoving Mpc

    x, y, z : array_like, shape (N,)
        Galaxy positions, in comoving Mpc

    Lbox : array_like, shape (3,)
        Simulation box size along each dimension, in comoving Mpc. If all entries
        are finite, separations are wrapped with the minimum-image convention; use
        inf to disable the wrapping.

    Returns
    -------
    r_vec : jax.numpy.ndarray, shape (N, 3)
        Radial vectors from the host halo to the galaxy, in comoving Mpc

    r : jax.numpy.ndarray, shape (N,)
        Radial distance, in comoving Mpc
    """
    # define halo-center - satellite vector
    # accounting for PBCs
    r_vec = jnp.stack((x - halo_x, y - halo_y, z - halo_z), axis=-1)
    r_vec = modular_vector(r_vec, Lbox)
    r = jnp.sqrt(jnp.sum(r_vec * r_vec, axis=-1))

    return r_vec, r


@jjit
def modular_vector(v, Lbox):
    """Apply periodic boundary conditions to separation vectors

    Each component is wrapped into [-Lbox/2, Lbox/2) (minimum-image convention).

    Parameters
    ----------
    v : array_like, shape (N, 3)
        Separation vectors, in the same units as Lbox

    Lbox : array_like, shape (3,)
        Simulation box size along each dimension. If any entry is not finite (e.g.
        inf), v is returned unchanged.

    Returns
    -------
    v_mod : jax.numpy.ndarray, shape (N, 3)
        Separation vectors after applying periodic boundary conditions
    """
    # whether to wrap is data-dependent (on Lbox), so select with jnp.where
    # rather than a Python-level if, which would require Lbox to be static
    is_periodic = jnp.all(jnp.isfinite(Lbox))
    v_wrapped = jnp.mod(v + 0.5 * Lbox, Lbox) - 0.5 * Lbox
    return jnp.where(is_periodic, v_wrapped, v)


# ===========================================================================
# Dimroth-Watson Distribution Sampling (edited based on diffHOD-IA)
# Convention: sample the polar angle theta and azimuthal angle phi from D-W
# P(theta, phi) = B(kappa)/(2pi) * exp(-kappa*cos^2(theta))sin(theta),
# where the norm factor (Nick's eqn 17 has typo)
# B(kappa) = 1 / (\int_{-1}^{1} exp(-kappa*t^2) * dt)
# The alignment strength is usually defined as
# mu = -2/pi * tan^-1(kappa), which is in [-1, 1].
# mu = 0 means random orientation
# mu = -1 means perfect anti-alignment (orthogonal to ref axis)
# mu = 1 means perfect alignment (parallel to ref axis)
# See https://arxiv.org/abs/2311.07374 and https://arxiv.org/abs/2602.04977
# ===========================================================================


# ---------------------------------------------------------------------------
# Dawson's integral, copied from jax.scipy.special.dawsn (jax 0.12.1,
# jax/_src/scipy/special.py), for jax < 0.10.2, which does not provide dawsn.
#
# Copyright 2018 The JAX Authors.
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use
# this code except in compliance with the License. You may obtain a copy of the
# License at https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
#
# Modifications: jax-internal helpers replaced by public APIs (promote_args_inexact
# by jnp.result_type, _lax_const by Python scalars, lax.select by jnp.where), and
# NumPy-style docstrings added. The numerics are unchanged.
# ---------------------------------------------------------------------------

# Rational approximation coefficients for dawsn (Cody, Paciorek, Thacher 1970).
# Region 1: [0, 3.25)  —  y = ax * P(ax^2) / Q(ax^2)
_DAWSN_AN = np.array(
    [
        1.13681498971755972054e-11,
        8.49262267667473811108e-10,
        1.94434204175553054283e-8,
        9.53151741254484363489e-7,
        3.07828309874913200438e-6,
        3.52513368520288738649e-4,
        -8.50149846724410912031e-4,
        4.22618223005546594270e-2,
        -9.17480371773452345351e-2,
        9.99999999999999994612e-1,
    ]
)
_DAWSN_AD = np.array(
    [
        2.40372073066762605484e-11,
        1.48864681368493396752e-9,
        5.21265281010541664570e-8,
        1.27258478273186970203e-6,
        2.32490249820789513991e-5,
        3.25524741826057911661e-4,
        3.48805814657162590916e-3,
        2.79448531198828973716e-2,
        1.58874241960120565368e-1,
        5.74918629489320327824e-1,
        1.00000000000000000539e0,
    ]
)
# Region 2: [3.25, 6.25)  —  y = 0.5/ax * (1 + (1/ax^2)*P(1/ax^2)/Q(1/ax^2))
_DAWSN_BN = np.array(
    [
        5.08955156417900903354e-1,
        -2.44754418142697847934e-1,
        9.41512335303534411857e-2,
        -2.18711255142039025206e-2,
        3.66207612329569181322e-3,
        -4.23209114460388756528e-4,
        3.59641304793896631888e-5,
        -2.14640351719968974225e-6,
        9.10010780076391431042e-8,
        -2.40274520828250956942e-9,
        3.59233385440928410398e-11,
    ]
)
_DAWSN_BD = np.array(
    [
        1.00000000000000000000e0,
        -6.31839869873368190192e-1,
        2.36706788228248691528e-1,
        -5.31806367003223277662e-2,
        8.48041718586295374409e-3,
        -9.47996768486665330168e-4,
        7.81025592944552338085e-5,
        -4.55875153252442634831e-6,
        1.89100358111421846170e-7,
        -4.91324691331920606875e-9,
        7.18466403235734541950e-11,
    ]
)
# Region 3: [6.25, inf)  —  y = 0.5/ax * (1 + (1/ax^2)*P(1/ax^2)/Q(1/ax^2))
_DAWSN_CN = np.array(
    [
        -5.90592860534773254987e-1,
        6.29235242724368800674e-1,
        -1.72858975380388136411e-1,
        1.64837047825189632310e-2,
        -4.86827613020462700845e-4,
    ]
)
_DAWSN_CD = np.array(
    [
        1.00000000000000000000e0,
        -2.69820057197544900361e0,
        1.73270799045947845857e0,
        -3.93708582281939493482e-1,
        3.44278924041233391079e-2,
        -9.73655226040941223894e-4,
    ]
)


def _dawsn_copy(x):
    """Dawson's integral, F(x) = exp(-x^2) ∫_0^x exp(t^2) dt

    Copy of jax.scipy.special.dawsn, used when jax does not provide it.

    Parameters
    ----------
    x : array_like
        Real-valued input, dimensionless. Integers are promoted to floats.

    Returns
    -------
    F : jnp.ndarray
        Dawson's integral, same shape as x, with a floating dtype

    Raises
    ------
    ValueError
        If x is complex-valued.
    """
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        raise ValueError("dawsn does not support complex-valued inputs.")
    x = x.astype(jnp.result_type(x, 1.0))
    return _dawsn_copy_jvp(x)


@jax.custom_jvp
def _dawsn_copy_jvp(x):
    """Dawson's integral of a floating-point array, with an analytic derivative

    Parameters
    ----------
    x : jnp.ndarray
        Real floating-point input, dimensionless. float16 and bfloat16 are
        computed in float32.

    Returns
    -------
    F : jnp.ndarray
        Dawson's integral, same shape and dtype as x
    """
    if x.dtype in [np.float32, np.float64]:
        return _dawsn_copy_impl(x)
    else:  # float16, bfloat16 — upcast to float32
        return _dawsn_copy_impl(x.astype(np.float32)).astype(x.dtype)


# dF/dx = 1 - 2 x F(x)
_dawsn_copy_jvp.defjvps(lambda g, ans, x: g * (1.0 - 2.0 * x * ans))


def _dawsn_copy_impl(x):
    """Rational approximations of Dawson's integral (Cody, Paciorek, Thacher 1970)

    Parameters
    ----------
    x : jnp.ndarray
        float32 or float64 input, dimensionless

    Returns
    -------
    F : jnp.ndarray
        Dawson's integral, same shape and dtype as x
    """
    # All approximations work on |x|; odd symmetry restores the sign.
    sign = jnp.sign(x)
    # sign(0) == 0, but dawsn(0) == 0 so the product is correct.
    ax = jnp.abs(x)

    AN = np.array(_DAWSN_AN, dtype=x.dtype)
    AD = np.array(_DAWSN_AD, dtype=x.dtype)
    BN = np.array(_DAWSN_BN, dtype=x.dtype)
    BD = np.array(_DAWSN_BD, dtype=x.dtype)
    CN = np.array(_DAWSN_CN, dtype=x.dtype)
    CD = np.array(_DAWSN_CD, dtype=x.dtype)

    ax2 = jnp.square(ax)
    t = 1.0 / ax2

    # Compute each region using safe dummy inputs to avoid NaN in unused branches.
    # (Without safe inputs, polyval at extreme ax values overflows to inf, and
    # inf/inf = NaN which a select does not suppress on all backends.)
    # Region 1
    in_r1 = ax < 3.25
    safe_ax_r1 = jnp.where(in_r1, ax, jnp.ones_like(ax))
    safe_ax2_r1 = jnp.square(safe_ax_r1)
    val_r1 = safe_ax_r1 * jnp.polyval(AN, safe_ax2_r1) / jnp.polyval(AD, safe_ax2_r1)

    # Region 2
    in_r2 = (ax >= 3.25) & (ax < 6.25)
    safe_t_r2 = jnp.where(in_r2, t, jnp.ones_like(t))
    safe_ax_r2 = jnp.where(in_r2, ax, jnp.ones_like(ax))
    val_r2 = (0.5 / safe_ax_r2) * (
        1.0 + safe_t_r2 * jnp.polyval(BN, safe_t_r2) / jnp.polyval(BD, safe_t_r2)
    )

    # Region 3
    in_r3 = ax >= 6.25
    safe_t_r3 = jnp.where(in_r3, t, jnp.ones_like(t))
    safe_ax_r3 = jnp.where(in_r3, ax, jnp.ones_like(ax))
    val_r3 = (0.5 / safe_ax_r3) * (
        1.0 + safe_t_r3 * jnp.polyval(CN, safe_t_r3) / jnp.polyval(CD, safe_t_r3)
    )

    result = jnp.where(in_r1, val_r1, jnp.where(ax < 6.25, val_r2, val_r3))
    return sign * result


try:
    from jax.scipy.special import dawsn  # noqa: E402  (jax >= 0.10.2)
except ImportError:
    dawsn = _dawsn_copy


@jjit
def _erfi_real(x: jnp.ndarray) -> jnp.ndarray:
    """Real-valued imaginary error function

    erfi(x) = (2/sqrt(pi)) exp(x^2) F(x), where F is Dawson's integral (jax's
    dawsn, or its copy _dawsn_copy for jax < 0.10.2; a short rational
    approximation). In float64 it is accurate to ~1e-14 relative wherever
    exp(x^2) is finite (|x| < ~26.6); beyond that it overflows.

    Parameters
    ----------
    x : jnp.ndarray
        Input array, dimensionless.

    Returns
    -------
    y : jnp.ndarray
        The computed erfi values for the input array, same dtype as x.
    """
    y = (2.0 / math.sqrt(math.pi)) * jnp.exp(x * x) * dawsn(x)
    return y.astype(x.dtype)


@partial(jjit, static_argnums=(2,))
def _sample_t_watson(key, kappa, n_newton=10):
    """Sample t = cos(theta) from the Dimroth-Watson distribution

    Closed-form inverse CDFs are used for kappa >= 0, and Newton's method solves
    the inverse CDF of the kappa < 0 (parallel-alignment) branch.

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation, to generate CDF samples.

    kappa : jnp.ndarray, shape (N,)
        Concentration parameter for the Dimroth-Watson distribution.

    n_newton : int, static, optional
        Number of Newton iterations for solving the inverse CDF. Default is 10:
        every draw is converged to machine precision for mu <= 0.9 (kappa >= -6.3),
        and the sampled distribution stays correct up to mu = 0.99, though a small
        fraction of individual draws there is not fully converged. Use ~20 for
        per-draw convergence at any mu.

    Returns
    -------
    t : jnp.ndarray, shape (N,)
        Sampled values of t = cos(theta) from the Dimroth-Watson distribution,
        clipped to [-1 + 2e-7, 1 - 2e-7]
    """

    def one(k_i, u_i):
        """
        Sample t = cos(theta) for a single kappa and uniform random number u.
        Depending on the sign of kappa, different branches of the inverse CDF are used.
        1. For kappa > 0 (anti-alignment), use
            CDF(x) = 0.5*[1 + erf(sqrt(kappa)*x)/erf(sqrt(kappa)) ]
        2. For |kappa| < KAPPA_SMALL (nearly random), use the first-order expansion
            of the inverse of CDF(x) = 0.5*(1 + x) + kappa*(x - x^3)/6, i.e.
            t = t0 - kappa*t0*(1 - t0^2)/3 with t0 = 2u - 1
        3. For kappa < 0 (alignment), use Newton's method to solve
            CDF(x) = 0.5*[1 + erfi(sqrt(-kappa)*x)/erfi(sqrt(-kappa)) ]
        """
        # Below KAPPA_SMALL the expansion is used: it gives the correct nonzero
        # dt/dkappa at kappa = 0, and 1e-7 balances its error against the closed
        # forms' derivative error (~eps/|kappa|)
        KAPPA_SMALL = 1e-7

        def pos_branch(_):
            """Closed-form inverse CDF for kappa > 0 (anti-alignment)"""
            # km >= 3e-4 here, so no epsilon; the safe argument only keeps the
            # discarded (kappa <= 0) evaluation finite
            km = jnp.sqrt(jnp.where(k_i > 0, k_i, 1.0))
            den = jax.scipy.special.erf(km)
            arg = jnp.clip((2.0 * u_i - 1.0) * den, -1.0 + 1e-7, 1.0 - 1e-7)
            return jax.scipy.special.erfinv(arg) / km

        def zer_branch(_):
            """First-order expansion of the inverse CDF for |kappa| small"""
            t0 = 2.0 * u_i - 1.0
            return t0 - k_i * t0 * (1.0 - t0 * t0) / 3.0

        def neg_branch(_):
            """Newton solution of the inverse CDF for kappa < 0 (alignment)"""
            sp = jnp.sqrt(jnp.where(k_i < 0, -k_i, 1.0))
            sp2 = sp * sp
            tp0 = 2.0 * u_i - 1.0
            den = _erfi_real(sp) + 1e-30

            # erfi(sp) and erfi(sp*t) individually overflow in _erfi_real's
            # exp(x^2) factor once sp gets large (near-total alignment,
            # mu -> 1), even though their ratio (and the pdf, which shares
            # the same exp(sp^2) factor) stays perfectly well-behaved. Once
            # BOTH sp and sp*t are large, use erfi's own asymptotic form
            # erfi(x) ~ exp(x^2)*S(x)/(sqrt(pi)*x) to cancel exp(sp^2)
            # analytically, leaving only exp(sp^2*(t^2-1)) <= 1 for |t|<=1
            # -- this never overflows, however large sp is. 80 is a
            # conservative cutoff (float32 exp overflows past x^2~88.7),
            # chosen so it doesn't engage until past where the direct path
            # is already known to work (validated up to mu=0.99, sp^2~64).
            OVERFLOW_THRESH = 80.0

            def body(_, tp_curr):
                """One Newton step for the root of CDF(t) - u"""
                spt = sp * tp_curr
                spt2 = spt * spt
                both_large = (sp2 > OVERFLOW_THRESH) & (spt2 > OVERFLOW_THRESH)

                # direct path: correct whenever neither term overflows, and
                # also correct (giving ~0) when only the denominator (sp
                # alone large) overflows -- the ratio of a finite numerator
                # over an overflowed-to-inf denominator is genuinely ~0.
                ratio_direct = _erfi_real(spt) / den
                pdf_direct = (
                    (sp / math.sqrt(math.pi))
                    * jnp.exp(-1 * k_i * tp_curr * tp_curr)
                    / den
                )

                # stable path: only valid/needed when both sp and sp*t are
                # large, so guard the reciprocals against the masked-out
                # (small) case to avoid a spurious large value there (still
                # harmless since jnp.where discards it, but keeps this branch
                # itself finite).
                safe_t = jnp.where(both_large, tp_curr, 1.0)
                safe_spt2 = jnp.where(both_large, spt2, 1.0)
                inv2_sp = 1.0 / sp2
                inv2_spt = 1.0 / safe_spt2
                S_sp = 1.0 + 0.5 * inv2_sp + 0.75 * inv2_sp**2 + 1.875 * inv2_sp**3
                S_spt = 1.0 + 0.5 * inv2_spt + 0.75 * inv2_spt**2 + 1.875 * inv2_spt**3
                E = jnp.exp(sp2 * (tp_curr * tp_curr - 1.0))
                ratio_stable = E * (S_spt / S_sp) / safe_t
                pdf_stable = sp2 * E / S_sp

                ratio = jnp.where(both_large, ratio_stable, ratio_direct)
                pdf = jnp.where(both_large, pdf_stable, pdf_direct)

                F = 0.5 * (ratio + 1.0)
                # 2e-7 (not 1e-6): near mu=1, the true CDF root can sit
                # closer to +-1 than 1e-6 (the distribution's own width
                # there is ~1/(2*sp^2), which drops below 1e-6 once sp^2
                # exceeds ~5e5 -- reachable at mu=1 exactly, sp^2~6.4e5).
                # A too-loose clip silently saturates Newton at the
                # boundary instead of the true root. 2e-7 stays a couple
                # of float32 ULPs above 1.0 (~1.19e-7 there).
                tp_next = jnp.clip(
                    tp_curr - (F - u_i) / (pdf + 1e-30), -1.0 + 2e-7, 1.0 - 2e-7
                )
                return tp_next

            return lax.fori_loop(0, n_newton, body, tp0)

        return lax.cond(
            k_i < -KAPPA_SMALL,
            neg_branch,
            lambda _: lax.cond(k_i > KAPPA_SMALL, pos_branch, zer_branch, operand=None),
            operand=None,
        )

    N = kappa.shape[0]
    u_uni = jnp.clip(jran.uniform(key, (N,), minval=0.0, maxval=1.0), 1e-7, 1 - 1e-7)
    t = jax.vmap(one)(kappa, u_uni)
    return jnp.clip(t, -1.0 + 2e-7, 1.0 - 2e-7)


@partial(jjit, static_argnums=(3,))  # n_newton is the 4th argument (index 3)
def sample_watson_orientations(key, ref_dirs, mu, n_newton=10):
    """Dimroth–Watson axial samples about reference directions

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key for JAX random number generation.

    ref_dirs : jnp.ndarray, shape (N, 3)
        Reference directions about which the samples are drawn. They need not be
        unit length.

    mu : jnp.ndarray of shape (N,), or float
        Alignment strength in [-1, 1] (1 = parallel, 0 = random,
        -1 = perpendicular), see the module docstring.

    n_newton : int, static, optional
        Number of Newton iterations for solving the inverse CDF. Default is 10:
        every draw is converged to machine precision for mu <= 0.9 (kappa >= -6.3),
        and the sampled distribution stays correct up to mu = 0.99, though a small
        fraction of individual draws there is not fully converged. Use ~20 for
        per-draw convergence at any mu.

    Returns
    -------
    n : jnp.ndarray, shape (N, 3)
        Sampled unit vectors from the Dimroth–Watson distribution about ref_dirs.
        The sign of each vector is arbitrary (the distribution is axial).
    """
    return _sample_watson_frame(key, ref_dirs, mu, n_newton)[0]


@partial(jjit, static_argnums=(3,))
def _sample_watson_frame(key, ref_dirs, mu, n_newton=10):
    """Dimroth-Watson axis A about ref_dirs, completed into a right-handed frame

    With ref the unit reference direction, perp a random unit vector perpendicular
    to it, and theta the sampled polar angle:
        A  = cos(theta) ref + sin(theta) perp
        B0 = -sin(theta) ref + cos(theta) perp  (A rotated by +90° in that plane)
        W  = ref × perp                         (independent of mu)
    so that (A, B0, W) is right-handed. For fixed key and ref_dirs, all three vary
    smoothly with mu. (A perpendicular chosen from A alone cannot be smooth over
    the whole sphere.)

    Parameters
    ----------
    key : jax.random.PRNGKey
        Random key

    ref_dirs : jnp.ndarray, shape (N, 3)
        Reference directions; they need not be unit length

    mu : jnp.ndarray of shape (N,) or (1,), or float
        Alignment strength in [-1, 1], clipped to [-1 + 1e-6, 1 - 1e-6]

    n_newton : int, static, optional
        Number of Newton iterations, see _sample_t_watson

    Returns
    -------
    axis_a, axis_b0, axis_w : jnp.ndarray, shape (N, 3)
        Unit vectors A, B0 and W
    """
    u_axis = eproj._unitize(ref_dirs)
    N = u_axis.shape[0]

    # turn mu into kappa
    mu_arr = jnp.asarray(mu, dtype=u_axis.dtype)
    if mu_arr.ndim == 0:
        mu = jnp.full((N,), mu_arr, dtype=u_axis.dtype)
    else:
        mu = mu_arr.reshape(-1)
        if mu.shape[0] == 1:
            mu = jnp.repeat(mu, N, axis=0)
    mu = jnp.clip(mu, -1.0 + 1e-6, 1.0 - 1e-6)
    kappa = jnp.tan(-0.5 * math.pi * mu)
    kappa = jnp.clip(kappa, -1e6, 1e6)

    # sample theta, and an azimuthally-random direction perpendicular to u_axis
    key_u, key_phi = jran.split(key)
    t = _sample_t_watson(key_u, kappa, n_newton=n_newton)
    sinth = jnp.sqrt(jnp.clip(1.0 - t * t, 0.0)).reshape(N, 1)
    costh = t.reshape(N, 1)
    perp = eproj.random_perpendicular_directions(key_phi, u_axis)

    # rotate the fixed frame (u_axis, perp, u_axis x perp) by theta about its third axis
    axis_a = eproj._unitize(costh * u_axis + sinth * perp)
    axis_b0 = -sinth * u_axis + costh * perp
    axis_w = jnp.cross(u_axis, perp)
    return axis_a, axis_b0, axis_w
