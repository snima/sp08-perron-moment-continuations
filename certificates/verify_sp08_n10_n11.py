"""Certify Fallat–Xing for n = 10, 11 and every a in [-1, 1).

Run with Python 3.10+ and NumPy. The proof uses Holden's signed-threshold
reduction and Zhan's spread bound at a = -1. For the former, take an
orthonormal pair of extreme eigenvectors x, y of an optimal matrix and write
xx.T - yy.T = uv.T + vu.T. Perturb u, v in R**n so v_i is nonzero and the
absolute ratios |u_i/v_i| are distinct and nonzero. Sorting indices by
decreasing ratio gives the signed-threshold sign pattern. Choose a box
vertex maximizing the perturbed linear functional for each perturbation.
Some vertex recurs along a subsequence. In the limit it maximizes the
original functional, so its spread is also optimal.

For each candidate pencil, its spread is convex in a. The rational upper
bounds at the endpoints of each interior cell give an affine upper bound
throughout the cell. The comparison against a rank-two block's squared
spread then amounts to minimizing a quadratic with rational coefficients.
At -1 and 1, the supporting tangents of the block's spread give the lower
bounds used for comparison with the two outer secants.

NumPy eigvalsh only proposes rational root enclosures. Every enclosure
and interval comparison is checked with exact arithmetic.
"""

from fractions import Fraction
from math import ceil

import numpy as np


GRIDS = {
    10: (
        "-9/10", "-7/9", "-11/20", "-1/7", "1/8", "2/5", "7/10",
        "4/5", "9/10",
    ),
    11: (
        "-19/20", "-17/20", "-7/10", "-5/9", "-1/4", "0", "1/7",
        "2/5", "7/10", "17/20", "19/20", "49/50",
    ),
}

def deficit_batches(n):
    """Enumerate H = (J - S)/2 in Holden's candidate family."""
    smaller = np.minimum.outer(np.arange(n), np.arange(n))
    shifts = np.arange(n, dtype=np.int64)
    mask = (1 << (n - 1)) - 1
    for start in range(0, 1 << (2 * n - 1), 2048):
        ids = np.arange(start, start + 2048)
        epsilon_bits = ((ids >> (n - 1))[:, None] >> shifts) & 1
        signature_bits = np.column_stack(
            (np.zeros(ids.size, dtype=np.int64), ((ids & mask)[:, None] >> shifts[:-1]) & 1)
        )
        yield epsilon_bits[:, smaller] ^ signature_bits[:, :, None] ^ signature_bits[:, None, :]


def pencil_coefficients(deficits):
    """Return coefficients of det(zI-H) and 1.T adj(zI-H) 1."""
    count, n, _ = deficits.shape
    # All products and partial sums have magnitude at most this bound:
    # |c_k| <= binom(n,k)*n**k, |tr(H**j)| <= n**(j+1),
    # and |1.T H**j 1| <= n**(j+1). There are at most n terms.
    if n * 2**n * n**(n + 1) >= 2**63:
        raise ArithmeticError("int64 bounds do not hold")
    characteristic = np.zeros((count, n + 1), dtype=np.int64)
    adjugate_sum = np.zeros((count, n), dtype=np.int64)
    traces = np.zeros((count, n + 1), dtype=np.int64)
    moments = np.full((count, n), n, dtype=np.int64)
    characteristic[:, 0] = 1
    adjugate_sum[:, 0] = n
    power = deficits.copy()
    for k in range(1, n + 1):
        traces[:, k] = np.trace(power, axis1=1, axis2=2)
        total = np.sum(characteristic[:, :k] * traces[:, k:0:-1], axis=1)
        if np.any(total % k):
            raise ArithmeticError("nonintegral Newton coefficient")
        characteristic[:, k] = -(total // k)
        if k < n:
            moments[:, k] = power.sum(axis=(1, 2))
            adjugate_sum[:, k] = np.sum(
                characteristic[:, : k + 1] * moments[:, k::-1], axis=1
            )
            power = power @ deficits
    return np.column_stack((characteristic, adjugate_sum))


def competitors(n):
    """Keep one representative per pair of polynomial coefficient vectors."""
    matrices = []
    polynomials = []
    seen = excluded = 0
    for deficits in deficit_batches(n):
        seen += len(deficits)
        # A zero-one symmetric PSD matrix is a direct sum of all-ones
        # blocks and zero rows, up to permutation. The integer identity
        # below tests precisely that form. The analytic clique comparison
        # bounds every such H independently of the root enclosures.
        covered = np.all(
            deficits @ deficits == deficits.sum(axis=2)[:, :, None] * deficits,
            axis=(1, 2),
        )
        excluded += int(covered.sum())
        keep = deficits[~covered]
        matrices.append(keep.astype(np.int8))
        polynomials.append(pencil_coefficients(keep))
    if seen != 1 << (2 * n - 1):
        raise ArithmeticError("incorrect enumeration count")
    distinct, indices = np.unique(np.concatenate(polynomials), axis=0, return_index=True)
    return np.concatenate(matrices)[indices], distinct.tolist(), seen, excluded


def shifted_nonnegative(coefficients, numerator, denominator):
    """Check all coefficients of D**n * p((z + u)/D) exactly."""
    scaled = [1]
    for k, coefficient in enumerate(coefficients[1:], 1):
        scaled.append(coefficient * denominator**k)
    # Horner evaluation with z + u, storing coefficients in ascending order.
    shifted = [1]
    for constant in scaled[1:]:
        shifted = [numerator * shifted[0] + constant] + [
            shifted[j - 1] + numerator * shifted[j] for j in range(1, len(shifted))
        ] + [1]
    return all(coefficient >= 0 for coefficient in shifted)


def spread_upper_bound(a, ndim, deficits, pencils):
    """Bound every remaining competitor at one rational parameter."""
    b = a.denominator
    t = b - a.numerator
    power_of_minus_t = [(-t)**k for k in range(ndim + 1)]
    hints = np.linalg.eigvalsh(b - t * deficits)
    denominator = 10**6
    largest = 0
    for pencil, roots in zip(pencils, hints, strict=True):
        # det(zI+tH-bJ) = det(zI+tH) - b * 1.T adj(zI+tH) 1.
        coefficients = [1] + [
            power_of_minus_t[k] * pencil[k]
            - b * power_of_minus_t[k - 1] * pencil[ndim + k]
            for k in range(1, ndim + 1)
        ]
        opposite = [(-1)**k * c for k, c in enumerate(coefficients)]
        upper = ceil(float(roots[-1]) * denominator) + 3
        lower = ceil(float(-roots[0]) * denominator) + 3
        if not shifted_nonnegative(coefficients, upper, denominator):
            raise ArithmeticError(f"upper root enclosure failed at n={ndim}, a={a}")
        if not shifted_nonnegative(opposite, lower, denominator):
            raise ArithmeticError(f"lower root enclosure failed at n={ndim}, a={a}")
        largest = max(largest, upper + lower)
    return Fraction(largest, b * denominator)


def spread_squared(n, k, a):
    return (n - k - k * a)**2 + 4 * k * (n - k)


def optimal_block(n, a):
    return max(range(1, n), key=lambda k: spread_squared(n, k, a))


def chord_slack(n, left, right, upper_left, upper_right):
    """Minimum of F_k(a) - U(a)**2 where U is the secant upper bound."""
    k = optimal_block(n, (left + right) / 2)
    slope = (upper_right - upper_left) / (right - left)
    intercept = upper_left - slope * left
    quadratic = k**2 - slope**2
    linear = -2 * k * (n - k) - 2 * slope * intercept
    constant = (n - k)**2 + 4 * k * (n - k) - intercept**2
    points = [left, right]
    if quadratic > 0:
        vertex = -linear / (2 * quadratic)
        if left < vertex < right:
            points.append(vertex)
    return min((quadratic * a + linear) * a + constant for a in points)


def certify_dimension(n):
    deficits, pencils, seen, excluded = competitors(n)
    print(f"n={n}: {seen} patterns, {excluded} covered analytically, "
          f"{len(pencils)} distinct remaining pencils", flush=True)
    grid = tuple(map(Fraction, GRIDS[n]))
    bounds = []
    for a in grid:
        bounds.append(spread_upper_bound(a, n, deficits, pencils))
        print(f"  a={str(a):>6}: U={bounds[-1]} ({float(bounds[-1]):.9f})", flush=True)

    # Near -1, each competitor starts at or below the Zhan bound.
    # Compare its secant to the supporting tangent of the optimal B at -1.
    k_left = n // 2
    value_squared = spread_squared(n, k_left, -1)
    tangent_numerator = value_squared - k_left * n * (grid[0] + 1)
    if tangent_numerator <= 0 or bounds[0]**2 * value_squared >= tangent_numerator**2:
        raise ArithmeticError("left endpoint interval failed")

    slacks = [chord_slack(n, l, r, u, v)
              for l, r, u, v in zip(grid[:-1], grid[1:], bounds[:-1], bounds[1:], strict=True)]
    if min(slacks) <= 0:
        raise ArithmeticError(f"interior interval failed: {slacks}")

    # Near 1, all spreads equal n at 1. Compare to the tangent of B at 1.
    k_right = optimal_block(n, grid[-1])
    slope_magnitude = Fraction(k_right * (n - 2 * k_right), n)
    if bounds[-1] >= n + (1 - grid[-1]) * slope_magnitude:
        raise ArithmeticError("right endpoint interval failed")

    print(f"  Left tangent slack squared: {tangent_numerator**2/value_squared - bounds[0]**2}")
    print(f"  Right tangent slack: {n + (1-grid[-1])*slope_magnitude - bounds[-1]}")
    for l, r, value in zip(grid[:-1], grid[1:], slacks, strict=True):
        print(f"  [{l}, {r}]: minimum squared slack > 0 ({float(value):.10g})")
    print(f"  PASS: all a in [-1,1), minimum interior squared slack "
          f"{float(min(slacks)):.9g}", flush=True)


if __name__ == "__main__":
    for dimension in GRIDS:
        certify_dimension(dimension)
