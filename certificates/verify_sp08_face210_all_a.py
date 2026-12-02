#!/usr/bin/env python3
"""Exact continuous spectral-spread certificate for the SP-08 face (2,1,0).

Run with Python 3 and SymPy + NumPy. NumPy is used as an object tensor for
Python integers and Fractions. All sign checks use exact arithmetic.

For -1 <= a < 1 and x,y,z >= 0, x+y+z = 1, let
P = [[a,a,1], [a,1,1], [1,1,a]] and M = diag(sqrt(x,y,z)) P diag(sqrt(x,y,z)).
Then the maximum spectral spread of M is 2/sqrt(3+a).

Write b=1-a and c=4-b. The characteristic polynomial is L^3-T L^2+E L+F.
Set K=T^2-3E and let D be its discriminant. If the two consecutive eigenvalue
gaps are p,q >= 0, then K=p^2+pq+q^2, D=p^2 q^2 (p+q)^2, and the squared
spread (p+q)^2 is the largest root of W(W-K)^2=D. In particular, the squared
spread is at least K and the left side is strictly increasing for W >= K.

With u=x+z, use xz <= u^2/4 and yz-a*xy <= y*u to get
K <= 1+b*u-b*(5+a)*u^2/4 <= 1+b/(5+a) < 4/c.
It therefore suffices to certify G=[4(4-cK)^2-c^3 D]/b^2 >= 0.

Use h=c*(z-a*x)-1. The script verifies the exact decomposition
c^6 G = c^4 h^2 A + c^3 x^2 (2-b) B.
It proves A > 0 on the entire mass/parameter domain. On each terminal
Bernstein box it proves either B >= 0 or G >= 0 directly. The unit cube
coordinates correspond to b=2*v, x=x, z=(1-x)*r, including all boundary
masses. No spectral eigenvalue computations or stationarity tests are used.

Equality in the bound is attained at x=0, z=1/c, y=1-z, where the remaining
2-by-2 block has squared spread 1+2*b*z-b*c*z^2 = 4/c. This proof concerns
the benchmark over real masses. It does not compare with its integer-grid
analogue.
"""

from fractions import Fraction
from math import comb, lcm

import numpy as np
import sympy as sp


def bernstein_tensor(polynomial, variables):
    """Convert from power coefficients and clear all positive denominators."""
    poly = sp.Poly(polynomial, *variables, domain=sp.QQ)
    degrees = poly.degree_list()
    coeffs = np.full(tuple(degree + 1 for degree in degrees), 0, dtype=object)
    for powers, coeff in poly.terms():
        coeffs[powers] = Fraction(coeff)
    for axis, degree in enumerate(degrees):
        powers = np.moveaxis(coeffs, axis, 0)
        bernstein = [
            sum(
                Fraction(comb(i, j), comb(degree, j)) * powers[j]
                for j in range(i + 1)
            )
            for i in range(degree + 1)
        ]
        coeffs = np.moveaxis(np.asarray(bernstein, dtype=object), 0, axis)
    denominator = lcm(*(Fraction(coeff).denominator for coeff in coeffs.flat))
    return np.vectorize(lambda coeff: int(denominator * coeff), otypes=[object])(coeffs)


def split_midpoint(coeffs, axis):
    """Exact de Casteljau split, keeping both children scaled by 2**degree."""
    layer = np.moveaxis(coeffs, axis, 0)
    degree = layer.shape[0] - 1
    left = np.empty_like(layer)
    right = np.empty_like(layer)
    left[0] = layer[0] * 2**degree
    right[degree] = layer[-1] * 2**degree
    for level in range(1, degree + 1):
        layer = layer[:-1] + layer[1:]
        scale = 2 ** (degree - level)
        left[level] = scale * layer[0]
        right[degree - level] = scale * layer[-1]
    return np.moveaxis(left, 0, axis), np.moveaxis(right, 0, axis)


def certify_cover(guard, direct):
    """Cover the cube by boxes certified by either the guard B or G itself."""
    pending = [(guard, direct, 0)]
    by_guard = by_direct = max_depth = 0
    while pending:
        guard, direct, depth = pending.pop()
        max_depth = max(max_depth, depth)
        if min(guard.flat) >= 0:
            by_guard += 1
        elif min(direct.flat) >= 0:
            by_direct += 1
        else:
            if depth >= 6:
                raise ArithmeticError("Unresolved Bernstein box")
            axis = depth % 3
            guard_children = split_midpoint(guard, axis)
            direct_children = split_midpoint(direct, axis)
            pending.extend(
                (child_guard, child_direct, depth + 1)
                for child_guard, child_direct in zip(guard_children, direct_children)
            )
    return by_guard, by_direct, max_depth


def main():
    b, x, z, h, L, v, r = sp.symbols("b x z h L v r")
    a, y, c = 1 - b, 1 - x - z, 4 - b
    trace = a * (x + z) + y
    second = b * (a * x * y - (1 + a) * x * z - y * z)
    constant = b**2 * (1 + a) * x * y * z
    characteristic = L**3 - trace * L**2 + second * L + constant
    pattern = sp.Matrix([[a, a, 1], [a, 1, 1], [1, 1, a]])
    weighted = pattern * sp.diag(x, y, z)
    if sp.expand((L * sp.eye(3) - weighted).det() - characteristic) != 0:
        raise ArithmeticError("Incorrect characteristic polynomial")

    gap_invariant = trace**2 - 3 * second
    discriminant = sp.discriminant(characteristic, L)
    gap_test = sp.Poly(
        sp.cancel((4 * (4 - c * gap_invariant)**2 - c**3 * discriminant) / b**2),
        b, x, z,
    ).as_expr()
    shifted = sp.Poly(
        sp.cancel(c**6 * gap_test.subs(z, a * x + (1 + h) / c)),
        h,
    )
    quotient, remainder = shifted.div(sp.Poly(h**2, h, domain=shifted.domain))
    A = sp.Poly(sp.cancel(quotient.as_expr() / c**4), b, x, h).as_expr()
    B = sp.Poly(
        sp.cancel(remainder.as_expr() / (c**3 * x**2 * (2 - b))),
        b, x, h,
    ).as_expr()
    if sp.expand(shifted.as_expr() - c**4 * h**2 * A - c**3 * x**2 * (2 - b) * B):
        raise ArithmeticError("Incorrect polynomial decomposition")

    z_unit = (1 - x) * r
    h_unit = c * (z_unit - a * x) - 1
    variables = v, x, r
    base = bernstein_tensor(A.subs(h, h_unit).subs(b, 2 * v), variables)
    if min(base.flat) <= 0:
        raise ArithmeticError("The global factor A is not strictly positive")
    guard = bernstein_tensor(B.subs(h, h_unit).subs(b, 2 * v), variables)
    direct = bernstein_tensor(gap_test.subs(z, z_unit).subs(b, 2 * v), variables)
    by_guard, by_direct, max_depth = certify_cover(guard, direct)
    print(f"A > 0 on the cube, tensor shape {base.shape}")
    print(f"PASS: (2,1,0), closed mass simplex, all -1 <= a < 1")
    print(f"{by_guard + by_direct} boxes: {by_guard} by B, {by_direct} by G; depth {max_depth}")


if __name__ == "__main__":
    main()
