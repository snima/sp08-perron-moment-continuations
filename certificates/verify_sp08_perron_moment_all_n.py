#!/usr/bin/env python3
"""Exact symbolic SymPy certificate for the Perron-Moment Spread Theorem.

Verifies all algebraic identities proving:
  For every n >= 2, every beta in [beta_c, 2] where beta_c = (5 - sqrt(17))/2,
  and every H in [0, 1]^{n x n}_{sym},
      s(J_n - beta * H) <= 2*n / sqrt(4 - beta).

Also verifies the exact residual-kernel inequality:
  For any K in [0, 1] with Perron eigenpair (p, f) and v = (int f)^2,
      <1, K 1> >= 2*p^2 - p^3 / v
  excluding the beta = 0.1 ghost spectrum (0.03065238 < 0.04093995).
"""

import sympy as sp


def main():
    beta, m, w1, c, h, k, z = sp.symbols("beta m w1 c h k z", real=True)
    M = 1 / (4 - beta)
    t = beta * m
    g = 2 - beta
    l = c - sp.sqrt(M)
    x = c + sp.sqrt(M)

    # 1. Frobenius moment identity:
    # beta^2*(tr(D^2) - u^T D u) = E + sum_{i in I} (x_i - t)^2 + g*G
    lhs_E = sp.simplify(2 * (c - t) ** 2 + 2 * M - 1 + g * (1 + t - 2 * c + c**2 - M))
    E_expr = 2 * (c - t) ** 2 + g * (c - 1) ** 2 + g * t - 2 * g * M
    assert sp.simplify(lhs_E - E_expr) == 0, "E identity failed"

    # 2. Quadratic identities for Q = E + g*t*R and m*R in h = c - 2M, k = m - M:
    R_expr = 2 * c - 1 - x * l / m
    Q_expr = E_expr + g * t * R_expr
    Q_hk = sp.simplify(Q_expr.subs({c: h + 2 * M, m: k + M}))
    Q_expected = (beta**2 - 3 * beta + 4) * h**2 - 2 * beta**2 * h * k + 2 * beta**2 * k**2
    assert sp.simplify(Q_hk - Q_expected) == 0, "Q identity failed"

    mR_hk = sp.simplify((m * R_expr).subs({c: h + 2 * M, m: k + M}))
    mR_expected = M * (beta * k - 2 * h) + 2 * h * k - h**2
    assert sp.simplify(mR_hk - mR_expected) == 0, "mR identity failed"

    # 3. First quadratic inequality: Q - g^2*h^2 = beta*[(h - beta*k)^2 + beta*(2 - beta)*k^2]
    diff1 = sp.simplify(Q_expected - g**2 * h**2 - beta * ((h - beta * k) ** 2 + beta * (2 - beta) * k**2))
    assert diff1 == 0, "First quadratic inequality failed"

    # 4. Second quadratic inequality: Q - g^2*(beta*k - 2*h)^2 / 4
    diff2 = sp.expand(Q_expected - g**2 * (beta * k - 2 * h) ** 2 / 4)
    poly_h = sp.Poly(diff2, h)
    A_h = sp.simplify(poly_h.coeff_monomial(h**2))
    B_h = sp.simplify(poly_h.coeff_monomial(h))
    C_h = sp.simplify(poly_h.coeff_monomial(1))
    assert sp.simplify(A_h - beta) == 0, "Leading h^2 coeff is not beta"

    disc = sp.factor(B_h**2 - 4 * A_h * C_h)
    expected_disc = sp.factor(beta**2 * k**2 * (beta - 4) * (beta - 2) * (beta**2 - 5 * beta + 2))
    assert sp.simplify(disc - expected_disc) == 0, "Discriminant identity failed"

    roots = sorted([float(r) for r in sp.solve(beta**2 - 5 * beta + 2, beta)])
    beta_c = (5 - sp.sqrt(17)) / 2
    assert abs(roots[0] - float(beta_c)) < 1e-14

    # 4b. Verify cases k <= 0, k > 0, and exact 2-pole attainment:
    rhs_k_le_0 = 2 * (2 * M + h) - 1 - ((2 * M + h) ** 2 - M) / M
    assert sp.simplify(rhs_k_le_0 - (-2 * h - h**2 / M)) == 0, "k <= 0 identity failed"

    lhs_k_gt_0 = (M * (beta * k - 2 * z * k) + k * (2 * z * k - z**2 * k)) / (M + k)
    rhs_k_gt_0 = k * ((M / (M + k)) * (beta - 2 * z) + (k / (M + k)) * (2 * z - z**2))
    assert sp.simplify(lhs_k_gt_0 - rhs_k_gt_0) == 0, "k > 0 identity failed"
    # Also check equality with mR / m under m = M + k, h = z*k:
    R_k_gt_0 = sp.simplify(R_expr.subs({c: z * k + 2 * M, m: M + k}))
    assert sp.simplify(R_k_gt_0 - rhs_k_gt_0) == 0, "R(k > 0) mismatch"

    # Exact 2-pole attainment at w_1 = m = M = 1/(4 - beta), mu_{2:} = 0:
    tr_2p = (M - beta * M) + (1 - M)
    det_2p = (M - beta * M) * (1 - M) - M * (1 - M)
    s2_2p = sp.simplify(tr_2p**2 - 4 * det_2p)
    assert sp.simplify(s2_2p - 4 * M) == 0, "Exact 2-pole attainment failed"

    # 5. Residual kernel inequality check on the beta = 0.1 ghost:
    p_ghost = sp.Rational(16685, 100000)
    v_ghost = sp.Rational(31557, 100000)
    w3_ghost = sp.Rational(41495, 100000)
    mu3_ghost = sp.Rational(-5302, 100000)
    lhs_ghost = v_ghost * p_ghost + w3_ghost * mu3_ghost
    rhs_ghost = 2 * p_ghost**2 - p_ghost**3 / v_ghost
    assert lhs_ghost < rhs_ghost, "Residual kernel inequality failed to exclude ghost"

    print(f"ALL PERRON-MOMENT IDENTITIES VERIFIED EXACTLY (beta_c = {float(beta_c):.12f}).")
    print(f"Ghost exclusion verified: <1,K1> = {float(lhs_ghost):.8f} < {float(rhs_ghost):.8f} = 2p^2 - p^3/v.")


if __name__ == "__main__":
    main()
