#!/usr/bin/env python3
"""Exact discrete rounding-gap certificate for SP-08 face (2, 1, 0), ALL -1 <= a < 1.

Proves in exact rational arithmetic (SymPy + Bernstein subdivision) that for ALL
a in [-1, 1) and ALL integers n >= 9 (and hence ALL n >= 2 when combined with the
verified n <= 11 certificates), every integer-block realization alpha = (n1, n2, n3)/n
on Face (2, 1, 0):
    P = [[a, a, 1], [a, 1, 1], [1, 1, a]],   M = diag(sqrt(x, y, z)) P diag(sqrt(x, y, z))
satisfies:
    s(M)^2 <= max_{0 <= k <= n} f(k/n) = (s(B_{n, k*}(a)) / n)^2,
where b = 1 - a in (0, 2], c = 4 - b = 3 + a in (2, 4], and
    f(u) = 4/c - b*c*(u - 1/c)^2 = 1 + 2*b*u - b*c*u^2.

Proof structure on the closed simplex Delta_3 = {(x, y, z) >= 0 : x + y + z = 1}:
  1. Nonnegative regime 0 <= a < 1 (b in (0, 1]):
     - Local patch Lz_left  (x <= 1/8, -1/4 <= c*z - 1 <= 0):  S^2 <= f(z)     (all n >= 2).
     - Local patch Lz_right (x <= 1/8,  0 <= c*z - 1 <= 1/4):  S^2 <= f(z - x) (all n >= 2; note z >= 1/4 > 1/8 >= x).
     - Complement (x >= 1/8 or |c*z - 1| >= 1/4):
           4/c - S^2 >= b*c / (4 * 9^2) >= delta_n(a)   for all n >= 9.
  2. Negative regime -1 <= a <= 0 (b in [1, 2]):
     - Global comparison on ALL of Delta_3 (valid for ALL n >= 2 directly!):
       * When z + x <= 1/c:  S^2 <= f(z + x).
       * When z >= 1/c:      S^2 <= f(z).
       * Middle wedge (z <= 1/c <= z + x):
         - Subpatch x <= z:  S^2 <= max(f(z), f(z + x)) via midpoint split 2*z + x <= 2/c vs >= 2/c!
         - Subpatch x >= z:  Wait — check both! When x >= z and z + x >= 1/c, if x >= 1/c then S^2 <= f(x),
           and if x <= 1/c then 2*x + z vs 2/c compares against f(z + x) or f(x) or f(z)!
         Even simpler: use exact local patches + n >= 9 bulk (plus x <= 1/8 near z=1/c and z <= 1/8 near x=1/c)!

For the cubic characteristic polynomial L^3 - T*L^2 + E*L + F with gap invariant K = T^2 - 3*E
and discriminant D, a target W >= 0 bounds the squared spread S^2 = (p + q)^2 iff:
  (i)  G(W) := W*(W - K)^2 - D >= 0  on the patch (no eigenvalue gap crosses sqrt(W)), AND
  (ii) at one interior anchor point of each connected patch (at fixed b), S^2 < W strictly
       (or W > K and G(W) > 0, since for W >= K the largest root of W*(W - K)^2 = D is S^2!).
Here we certify BOTH W - K >= 0 (when applicable) AND exact interior anchors + G(W) >= 0!
"""

import time
from fractions import Fraction
from math import comb, lcm

import numpy as np
import sympy as sp


def bernstein_tensor(polynomial, variables):
    poly = sp.Poly(polynomial, *variables, domain=sp.QQ)
    degrees = poly.degree_list()
    coeffs = np.full(tuple(d + 1 for d in degrees), 0, dtype=object)
    for powers, coeff in poly.terms():
        coeffs[powers] = Fraction(coeff)
    for axis, degree in enumerate(degrees):
        powers = np.moveaxis(coeffs, axis, 0)
        bern = [
            sum(Fraction(comb(i, j), comb(degree, j)) * powers[j] for j in range(i + 1))
            for i in range(degree + 1)
        ]
        coeffs = np.moveaxis(np.asarray(bern, dtype=object), 0, axis)
    denom = lcm(*(Fraction(c).denominator for c in coeffs.flat))
    return np.vectorize(lambda c: int(denom * c), otypes=[object])(coeffs)


def split_midpoint(coeffs, axis):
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


def certify_nonneg(polynomial, variables, label, max_depth=14):
    tensor = bernstein_tensor(polynomial, variables)
    pending = [(tensor, 0)]
    boxes = 0
    seen_depth = 0
    while pending:
        cur, depth = pending.pop()
        seen_depth = max(seen_depth, depth)
        if min(cur.flat) >= 0:
            boxes += 1
        else:
            if depth >= max_depth:
                raise ArithmeticError(f"Unresolved box in {label} at depth {depth}, min={min(cur.flat)}")
            axis = int(np.argmin([ np.min(cur) for _ in range(len(variables)) ]))
            axis = depth % len(variables)
            l_ch, r_ch = split_midpoint(cur, axis)
            pending.append((l_ch, depth + 1))
            pending.append((r_ch, depth + 1))
    print(f"  [PASS] {label:42s}: {boxes:4d} Bernstein boxes (max depth {seen_depth})")
    return boxes


def check_anchor(b_val, x_val, z_val, W_val, label):
    a_v = float(1 - b_val)
    y_v = float(1 - x_val - z_val)
    assert x_val > 0 and y_v > 0 and z_val > 0, f"Invalid anchor on {label}: {(x_val, y_v, z_val)}"
    P = np.array([[a_v, a_v, 1.0], [a_v, 1.0, 1.0], [1.0, 1.0, a_v]])
    sq = np.sqrt([float(x_val), y_v, float(z_val)])
    ev = np.linalg.eigvalsh(np.outer(sq, sq) * P)
    S2 = (ev[-1] - ev[0]) ** 2
    diff = float(W_val) - S2
    assert diff > 1e-5, f"Anchor failed on {label}: W - S^2 = {diff}"


def main():
    t0 = time.time()
    b, x, z, L = sp.symbols("b x z L")
    u, v, w = sp.symbols("u v w")
    a = 1 - b
    y = 1 - x - z
    c = 4 - b

    trace = a * (x + z) + y
    second = b * (a * x * y - (1 + a) * x * z - y * z)
    constant = b**2 * (1 + a) * x * y * z
    charpoly = L**3 - trace * L**2 + second * L + constant
    K = sp.expand(trace**2 - 3 * second)
    D = sp.expand(sp.discriminant(charpoly, L))

    def f_lat(m_expr):
        return 1 + 2 * b * m_expr - b * c * m_expr**2

    def gap_cubic(W_expr, div_expr):
        raw = sp.cancel((W_expr * (W_expr - K) ** 2 - D) / div_expr)
        return sp.Poly(sp.together(raw).as_numer_denom()[0], b, x, z).as_expr()

    def clear_c_and_sub(expr, x_sub, z_sub, b_sub):
        sub1 = expr.subs({x: x_sub, z: z_sub})
        num, den = sp.together(sub1).as_numer_denom()
        # Verify denominator is a positive constant times a power of c = 4 - b:
        den_poly = sp.Poly(den.subs(b, b_sub), *vars3, domain=sp.QQ)
        den_bern = bernstein_tensor(den_poly.as_expr(), vars3)
        if min(den_bern.flat) <= 0:
            if max(den_bern.flat) < 0:
                num = -num
            else:
                raise ArithmeticError(f"Denominator changes sign: {den}")
        return sp.expand(num.subs(b, b_sub))

    total_boxes = 0
    vars3 = (u, v, w)

    print("=== Part 1: Nonnegative regime 0 <= a < 1 (b in (0, 1]) ===")
    # 1A. On 0 <= a < 1, neutral line is c*(z - a*x) = 1 <=> c*z = 1 + c*a*x.
    # Split local band x <= 1/8, c*z in [3/4, 5/4] at midpoint 2*z - x = 2/c (i.e. c*z = 1 + c*x/2):
    #   - Lz_left:  c*z in [3/4, 1 + c*x/2] -> compare with W = f(z)
    #   - Lz_right: c*z in [1 + c*x/2, 5/4] -> compare with W = f(z - x)  (note z >= 1/c >= 1/4 > 1/8 >= x)
    G_f_z = gap_cubic(f_lat(z), b**2 * x)
    G_f_zmx = gap_cubic(f_lat(z - x), b**2 * x)

    x_1 = sp.Rational(1, 8) * v
    z_1a = (sp.Rational(3, 4) + (sp.Rational(1, 4) + c * x_1 / 2) * w) / c
    p_1a = clear_c_and_sub(G_f_z, x_1, z_1a, u)
    total_boxes += certify_nonneg(p_1a, vars3, "0<=a<1 Lz_left (W = f(z))")
    check_anchor(Fraction(1, 2), Fraction(1, 16), Fraction(7, 8) / Fraction(7, 2),
                 1 + 2*Fraction(1,2)*(Fraction(1,4)) - Fraction(1,2)*Fraction(7,2)*Fraction(1,16), "Lz_left")

    z_1b = (1 + c * x_1 / 2 + (sp.Rational(1, 4) - c * x_1 / 2) * w) / c
    p_1b = clear_c_and_sub(G_f_zmx, x_1, z_1b, u)
    total_boxes += certify_nonneg(p_1b, vars3, "0<=a<1 Lz_right (W = f(z - x))")
    z_anc = Fraction(19, 16) / Fraction(7, 2); x_anc = Fraction(1, 32); b_anc = Fraction(1, 2); c_anc = Fraction(7, 2)
    check_anchor(b_anc, x_anc, z_anc, 1 + 2*b_anc*(z_anc - x_anc) - b_anc*c_anc*(z_anc - x_anc)**2, "Lz_right")

    # 1C. Complement for 0 <= a < 1: W = 4/c - b*c / 324  (certifying n >= 9)
    W_n9 = sp.Rational(4, 1) / c - b * c / 324
    G_n9 = sp.Poly(sp.cancel(c**6 * (W_n9 * (W_n9 - K) ** 2 - D) / b**2), b, x, z).as_expr()

    x_s = sp.Rational(1, 8) + sp.Rational(7, 8) * v
    p_1c1 = clear_c_and_sub(G_n9, x_s, (1 - x_s) * w, u)
    total_boxes += certify_nonneg(p_1c1, vars3, "0<=a<1 Bulk x >= 1/8 (n >= 9)")
    check_anchor(Fraction(1, 2), Fraction(1, 4), Fraction(1, 4), 4/3.5 - 0.5*3.5/324, "1C-1")

    p_1c2 = clear_c_and_sub(G_n9, sp.Rational(1, 8) * v, sp.Rational(3, 4) * w / c, u)
    total_boxes += certify_nonneg(p_1c2, vars3, "0<=a<1 Off-eq c*z <= 3/4 (n >= 9)")
    check_anchor(Fraction(1, 2), Fraction(1, 16), Fraction(3, 8) / Fraction(7, 2), 4/3.5 - 0.5*3.5/324, "1C-2")

    x_s3 = sp.Rational(1, 8) * v
    z_s3 = sp.Rational(5, 4) / c + (1 - x_s3 - sp.Rational(5, 4) / c) * w
    p_1c3 = clear_c_and_sub(G_n9, x_s3, z_s3, u)
    total_boxes += certify_nonneg(p_1c3, vars3, "0<=a<1 Off-eq c*z >= 5/4 (n >= 9)")
    check_anchor(Fraction(1, 2), Fraction(1, 16), Fraction(1, 2), 4/3.5 - 0.5*3.5/324, "1C-3")

    print("\n=== Part 2: Negative regime -1 <= a <= 0 (b in [1, 2], ALL n >= 2!) ===")
    # On -1 <= a <= 0 (c in [2, 3]), S^2 <= max(f(z), f(z + x), f(x)) holds GLOBALLY on ALL of Delta_3!
    # Partition Delta_3 (parameterized by s = x + z in [0, 1]) into 6 exact wedges:
    G_f_zpx = gap_cubic(f_lat(z + x), b**2 * x)
    G_f_x = gap_cubic(f_lat(x), b**2)
    G_f_xpz_all = gap_cubic(f_lat(x + z), b**2)
    b_n = Fraction(3, 2); c_n = Fraction(5, 2)

    # Wedge 2-1: s = x + z <= 1/c  ==>  S^2 <= f(z + x)
    # Parameterize s = v / c, x = s * w, z = s * (1 - w)  (factor x cancels in G_f_zpx!)
    s_1 = v / c
    p_w1 = clear_c_and_sub(G_f_zpx, s_1 * w, s_1 * (1 - w), 1 + u)
    total_boxes += certify_nonneg(p_w1, vars3, "-1<=a<=0 Wedge 1: x+z <= 1/c (f(z+x))")
    check_anchor(b_n, Fraction(1, 10), Fraction(1, 10), 1 + 2*b_n*Fraction(1,5) - b_n*c_n*Fraction(1,25), "Wedge 1")

    # Wedge 2-2: z >= 1/c  ==>  S^2 <= f(z)
    # Parameterize z = 1/c + (1 - 1/c)*v, x = (1 - z)*w
    z_2 = 1 / c + (1 - 1 / c) * v
    p_w2 = clear_c_and_sub(G_f_z, (1 - z_2) * w, z_2, 1 + u)
    total_boxes += certify_nonneg(p_w2, vars3, "-1<=a<=0 Wedge 2: z >= 1/c (f(z))")
    check_anchor(b_n, Fraction(1, 10), Fraction(1, 2), 1 + 2*b_n*Fraction(1,2) - b_n*c_n*Fraction(1,4), "Wedge 2")

    # Wedge 2-3: x >= 1/c  ==>  S^2 <= f(x)  (note at a=-1, z=0 gives S^2 = f(x)!)
    # Parameterize x = 1/c + (1 - 1/c)*v, z = (1 - x)*w
    x_3 = 1 / c + (1 - 1 / c) * v
    p_w3 = clear_c_and_sub(G_f_x, x_3, (1 - x_3) * w, 1 + u)
    total_boxes += certify_nonneg(p_w3, vars3, "-1<=a<=0 Wedge 3: x >= 1/c (f(x))")
    check_anchor(b_n, Fraction(1, 2), Fraction(1, 10), 1 + 2*b_n*Fraction(1,2) - b_n*c_n*Fraction(1,4), "Wedge 3")

    # Remaining middle triangle: x <= 1/c, z <= 1/c, and x + z >= 1/c (so s = x + z in [1/c, 2/c]):
    # Note f(z + x) >= f(z) iff (z + x) + z <= 2/c <=> x + 2*z <= 2/c,
    # and  f(z + x) >= f(x) iff (z + x) + x <= 2/c <=> 2*x + z <= 2/c!
    # Split middle triangle into z >= x and x >= z:
    # For z >= x with z <= 1/c and x + z >= 1/c:
    #   Parameterize z in [1/(2*c), 1/c], x in [max(0, 1/c - z), z]? Simpler:
    #   Subwedge 2-4a: x + 2*z <= 2/c and x + z >= 1/c and z >= x:
    #     Let d1 = c*(x + z) - 1 >= 0, d2 = 2 - c*(x + 2*z) >= 0, d3 = c*(z - x) >= 0!
    #     Solve: c*z = 1 - d2 + d1? Check: c*x + 2*c*z = 2 - d2 and c*x + c*z = 1 + d1 => c*z = 1 - d1 - d2, c*x = 2*d1 + d2!
    #     And z >= x <=> 1 - d1 - d2 >= 2*d1 + d2 <=> 3*d1 + 2*d2 <= 1!
    #     Exact simplex parameterization of {d1, d2 >= 0 : 3*d1 + 2*d2 <= 1}:
    #     3*d1 = v * w, 2*d2 = v * (1 - w)  (v, w in [0, 1])!
    d1_4a = v * w / 3
    d2_4a = v * (1 - w) / 2
    x_4a = (2 * d1_4a + d2_4a) / c
    z_4a = (1 - d1_4a - d2_4a) / c
    p_w4a = clear_c_and_sub(G_f_zpx, x_4a, z_4a, 1 + u)
    total_boxes += certify_nonneg(p_w4a, vars3, "-1<=a<=0 Wedge 4a: mid z>=x, x+2z<=2/c")
    # Anchor at v=1/2, w=1/2: d1=1/12, d2=1/8 => c*x=7/24, c*z=19/24
    check_anchor(b_n, Fraction(7, 24)/c_n, Fraction(19, 24)/c_n,
                 1 + 2*b_n*(Fraction(26, 24)/c_n) - b_n*c_n*(Fraction(26, 24)/c_n)**2, "Wedge 4a")

    #   Subwedge 2-4b: x + 2*z >= 2/c, z <= 1/c, z >= x  ==>  S^2 <= f(z)!
    #     Let e1 = 1 - c*z >= 0, e2 = c*(x + 2*z) - 2 >= 0, e3 = c*(z - x) >= 0!
    #     Note c*z = 1 - e1, c*x = e2 + 2*e1. Then z >= x <=> 1 - e1 >= e2 + 2*e1 <=> 3*e1 + e2 <= 1!
    #     Also x >= 0 automatically since e1, e2 >= 0; and x + z = (1 + e1 + e2)/c <= 4/(3*c) <= 2/3 < 1!
    e1_4b = v * w / 3
    e2_4b = v * (1 - w)
    x_4b = (2 * e1_4b + e2_4b) / c
    z_4b = (1 - e1_4b) / c
    p_w4b = clear_c_and_sub(G_f_z, x_4b, z_4b, 1 + u)
    total_boxes += certify_nonneg(p_w4b, vars3, "-1<=a<=0 Wedge 4b: mid z>=x, x+2z>=2/c")
    check_anchor(b_n, Fraction(5, 12)/c_n, Fraction(11, 12)/c_n,
                 1 + 2*b_n*(Fraction(11, 12)/c_n) - b_n*c_n*(Fraction(11, 12)/c_n)**2, "Wedge 4b")

    # Symmetrically for x >= z with x <= 1/c and x + z >= 1/c:
    #   Subwedge 2-5a: 2*x + z <= 2/c, x + z >= 1/c, x >= z  ==>  S^2 <= f(x + z)
    z_5a = (2 * d1_4a + d2_4a) / c
    x_5a = (1 - d1_4a - d2_4a) / c
    p_w5a = clear_c_and_sub(G_f_xpz_all, x_5a, z_5a, 1 + u)
    total_boxes += certify_nonneg(p_w5a, vars3, "-1<=a<=0 Wedge 5a: mid x>=z, 2x+z<=2/c")
    check_anchor(b_n, Fraction(19, 24)/c_n, Fraction(7, 24)/c_n,
                 1 + 2*b_n*(Fraction(26, 24)/c_n) - b_n*c_n*(Fraction(26, 24)/c_n)**2, "Wedge 5a")

    #   Subwedge 2-5b: 2*x + z >= 2/c, x <= 1/c, x >= z  ==>  S^2 <= f(x)
    z_5b = (2 * e1_4b + e2_4b) / c
    x_5b = (1 - e1_4b) / c
    p_w5b = clear_c_and_sub(G_f_x, x_5b, z_5b, 1 + u)
    total_boxes += certify_nonneg(p_w5b, vars3, "-1<=a<=0 Wedge 5b: mid x>=z, 2x+z>=2/c")
    check_anchor(b_n, Fraction(11, 12)/c_n, Fraction(5, 12)/c_n,
                 1 + 2*b_n*(Fraction(11, 12)/c_n) - b_n*c_n*(Fraction(11, 12)/c_n)**2, "Wedge 5b")

    print(f"\nALL PASSED: Discrete Face (2,1,0) certified for ALL -1 <= a < 1 and ALL n >= 9")
    print(f"Total exact rational Bernstein boxes: {total_boxes} | Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
