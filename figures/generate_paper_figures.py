import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 180,
})


def compute_T3_and_D(a, th_grid):
    c = 3.0 + a
    sc = np.sqrt(c)
    u = sc + np.sqrt(2.0 + a)
    th2 = np.pi / 4.0 - np.arctan(u)
    th1 = th2 + np.pi / 2.0

    # B0(a) = diag(1 + (1+a)/sc, 1 - (1+a)/sc)
    d = (1.0 + a) / sc
    B0 = np.diag([1.0 + d, 1.0 - d])
    B0_inv = np.diag([1.0 / (1.0 + d), 1.0 / (1.0 - d)])
    R = np.diag([1.0, -1.0])

    # Weights w_A = (2+a)/(3+a) at th2, w_B = 1/(3+a) at th1
    # In b_0-weighted measure: sigma_k proportional to sqrt(w_k) * ...
    # Actually solve directly from the 2-block eigenvectors!
    # At optimal 2-block (wA at th2, wB at th1), eigenvalues are lp, lm:
    lp = (1.0 + a) / c + 1.0 / sc
    lm = (1.0 + a) / c - 1.0 / sc
    # p_A = r_A * v(th2), p_B = r_B * v(th1) with sum w_k p_k p_k^T = I_2?
    # Let's normalize sigma_* so int b_0 dsigma_* = 1 and phi_a(sigma_*) = 2/sc:
    v1 = np.array([np.cos(th1), np.sin(th1)])
    v2 = np.array([np.cos(th2), np.sin(th2)])
    # Third contact direction: B0^{-1} R (a*sqrt(2+a)*v2 + v1)
    d3 = B0_inv @ (R @ (a * np.sqrt(2.0 + a) * v2 + v1))
    th3 = np.arctan2(d3[1], d3[0])

    # Measure weights in r-weighted form:
    # For 2-block (wA at th2, wB at th1): r_A * v2 and r_B * v1
    # Check ratio: m_A = wA / b0(th2)? Wait: r_k = 1 / b0(th_k), and w_k * r_k^2 = 1 => m_k = sqrt(w_k) * b0(th_k)!
    #Wait: sigma_k = sqrt(w_k) / b0(th_k) * b0(th_k) = sqrt(w_k)!
    #Wait: let us verify D_a(th1)=D_a(th2)=D_a(th3)=0!
    b0 = lambda th: np.sqrt((1.0 + d) * np.cos(th)**2 + (1.0 - d) * np.sin(th)**2)
    # Solve linear system for (s1, s2) so that P(th1) = (2/sc)*b0(th1) and P(th2) = (2/sc)*b0(th2):
    # Note: phi_a(cos(t)) = max(cos(t), a*cos(t))
    phi = lambda x: np.where(x >= 0, x, a * x)
    # Wait: in (2,1,0) at th1, th2: cos(2*th1) < 0, cos(2*th2) > 0, cos(th1+th2) > 0!
    M = np.array([
        [phi(np.cos(2.0 * th1)), phi(np.cos(th1 + th2))],
        [phi(np.cos(th1 + th2)), phi(np.cos(2.0 * th2))],
    ])
    rhs = (2.0 / sc) * np.array([b0(th1), b0(th2)])
    s1, s2 = np.linalg.solve(M, rhs)

    P = s1 * phi(np.cos(th_grid + th1)) + s2 * phi(np.cos(th_grid + th2))
    D = (2.0 / sc) * b0(th_grid) - P
    return th1, th2, th3, D


# --- Figure 1: 3-Contact Barrier D_a(theta) ---
fig, ax = plt.subplots(figsize=(8.2, 4.4))
th = np.linspace(-np.pi / 2.0, np.pi / 2.0, 1200)

colors = {-0.5: "#2b6cb0", 0.0: "#c53030", 0.5: "#2f855a"}
labels = {-0.5: r"$a = -0.5$", 0.0: r"$a = 0.0$ (reference)", 0.5: r"$a = +0.5$"}
for a_val in [-0.5, 0.0, 0.5]:
    th1, th2, th3, D = compute_T3_and_D(a_val, th)
    lw = 2.4 if a_val == 0.0 else 1.5
    ls = "-" if a_val == 0.0 else "--"
    ax.plot(th, D, color=colors[a_val], lw=lw, ls=ls, label=labels[a_val])
    if a_val == 0.0:
        for k, (tk, name) in enumerate([(th1, r"$\theta_1$"), (th2, r"$\theta_2$"), (th3, r"$\theta_3$")]):
            ax.scatter([tk], [0.0], color="#c53030", s=55, zorder=5)
            ax.axvspan(tk - 1/13, tk + 1/13, color="#feb2b2", alpha=0.38,
                       label=r"3-ball $U_{r,3}^+(0)$ ($r=1/13$)" if k == 0 else None)
            ax.annotate(name, (tk, 0.0), xytext=(tk, -0.075),
                        ha="center", fontsize=10.5, color="#9b2c2c", fontweight="bold")
        # Mark mirror kinks -th1, -th2!
        for k, (tk, name) in enumerate([(-th1, r"$-\theta_1$ (kink)"), (-th2, r"$-\theta_2$ (kink)")]):
            idx = np.argmin(np.abs(th - tk))
            ax.scatter([tk], [D[idx]], color="#744210", marker="v", s=50, zorder=5)
            offset_y = 0.055 if k == 0 else 0.045
            ax.annotate(name, (tk, D[idx]), xytext=(tk, D[idx] + offset_y),
                        ha="center", fontsize=9.2, color="#744210",
                        arrowprops=dict(arrowstyle="->", color="#744210", lw=0.8))

ax.axhline(0.0, color="black", lw=0.8, alpha=0.5)
ax.set_xlim(-np.pi / 2.0, np.pi / 2.0)
ax.set_ylim(-0.12, 0.65)
ax.set_xticks([-np.pi/2, -np.pi/4, 0, np.pi/4, np.pi/2])
ax.set_xticklabels([r"$-\pi/2$", r"$-\pi/4$", r"$0$", r"$\pi/4$", r"$\pi/2$"])
ax.set_xlabel(r"Angle $\theta \in [-\pi/2, \pi/2]$")
ax.set_ylabel(r"Dual Barrier $D_a(\theta)$")
ax.set_title(r"Three-Contact Elliptic Barrier $D_a(\theta) \geq 0$ and Mirror Kinks ($\theta_1 - \theta_2 = \pi/2$)")
ax.legend(loc="upper right", frameon=True, fontsize=9.2)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("SP08_for_Codex/figures/fig1_3contact_barrier.png")
plt.close(fig)


# --- Figure 2: Parameter-Free (eta, ell) Phase Diagram ---
fig, ax = plt.subplots(figsize=(8.0, 4.6))
eta = np.linspace(0.0, 0.45, 500)
psi = np.where(
    eta <= 1.0 / 8.0,
    1.0,
    np.where(eta <= 2.0**(-1.5), 3.0 * np.cbrt(eta) - 4.0 * eta, np.sqrt(2.0) - 2.0 * eta),
)

ax.plot(eta, psi, color="#1a365d", lw=2.6, label=r"Upper envelope $\Psi(\eta)$ (all $a \in [-1, 1)$)")
ax.fill_between(eta, -0.2, psi, color="#ebf8ff", alpha=0.55)

# Highlight the three regimes
ax.axvline(1.0 / 8.0, color="#718096", ls=":", lw=1.1)
ax.axvline(2.0**(-1.5), color="#718096", ls=":", lw=1.1)
ax.text(0.06, 1.03, r"$\ell \leq 1$" + "\n(Cauchy–Schwarz)", ha="center", fontsize=8.8, color="#2d3748")
ax.text(0.235, 0.99, r"$(\ell + 4\eta)^3 \leq 27\eta$" + "\n(Non-trivial cubic core)", ha="center", fontsize=9.2, color="#1a365d", fontweight="bold")
ax.text(0.40, 0.72, r"$\ell + 2\eta \leq \sqrt{2}$" + "\n(Mirsky / Zhan)", ha="center", fontsize=8.8, color="#2d3748")

# Tangent lines for a = 0.5, 0.0, -1.0
for a_val, col, lbl in [(0.5, "#2f855a", r"$a=+0.5$"), (0.0, "#c53030", r"$a=0$ (Breen et al.)"), (-1.0, "#805ad5", r"$a=-1$ (Mirsky)")]:
    c = 3.0 + a_val
    eta_tan = c**(-1.5)
    ell_tan = 3.0 * c**(-0.5) - 4.0 * eta_tan
    slope = -(1.0 - a_val)
    ax.plot(eta, ell_tan + slope * (eta - eta_tan), color=col, ls="--", lw=1.3, alpha=0.85, label=f"Tangent {lbl}")
    ax.scatter([eta_tan], [ell_tan], color=col, s=55, zorder=6)

# Scatter random orthonormal pairs (n=12)
rng = np.random.default_rng(42)
pts_eta, pts_ell = [], []
for _ in range(350):
    Q, _ = np.linalg.qr(rng.normal(0, 1, (12, 2)))
    x, y = Q[:, 0], Q[:, 1]
    M = np.outer(x, x) - np.outer(y, y)
    pts_ell.append((np.sum(x)**2 - np.sum(y)**2) / 12.0)
    pts_eta.append(np.sum(np.maximum(0.0, -M)) / 12.0)
ax.scatter(pts_eta, pts_ell, s=12, color="#4a5568", alpha=0.35, label=r"Random $x \perp y$ ($n=12$)")

ax.set_xlim(0.0, 0.45)
ax.set_ylim(-0.05, 1.15)
ax.set_xlabel(r"Negative-entry mass $\eta(x, y) = \frac{1}{n}\sum_{i,j} (x_ix_j - y_iy_j)_-$")
ax.set_ylabel(r"Linear projection $\ell(x, y) = \frac{1}{n}((\mathbf{1}^T x)^2 - (\mathbf{1}^T y)^2)$")
ax.set_title(r"Eliminating $a$: Universal Phase Diagram in $(\eta, \ell)$")
ax.legend(loc="lower left", frameon=True, fontsize=8.7, ncol=2)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("SP08_for_Codex/figures/fig2_legendre_cubic_curve.png")
plt.close(fig)


# --- Figure 3: 3D Perron-Stieltjes Landscape (beta = 1, a = 0) ---
fig = plt.figure(figsize=(8.4, 5.4))
ax = fig.add_subplot(111, projection="3d")

w1_grid = np.linspace(0.05, 0.95, 55)
m1_grid = np.linspace(0.0, 0.95, 55)
W1, M1 = np.meshgrid(w1_grid, m1_grid)
S = np.full_like(W1, np.nan)

beta = 1.0
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        w1, m1 = W1[i, j], M1[i, j]
        if m1 <= w1 + 1e-9:
            # 2-pole matrix with mu2 = 0 (optimal on beta in [0.44, 2])
            tr = 1.0 - beta * m1
            det = (w1 - beta * m1) * (1.0 - w1) - w1 * (1.0 - w1)
            S[i, j] = np.sqrt(max(0.0, tr * tr - 4.0 * det))

surf = ax.plot_surface(W1, M1, S, cmap="viridis", alpha=0.86, edgecolor="none", antialiased=True)
# Ridge curve mu1 = w1
w_ridge = np.linspace(0.05, 0.95, 100)
s_ridge = np.sqrt((1.0 - beta * w_ridge)**2 + 4.0 * beta * w_ridge * (1.0 - w_ridge))
ax.plot(w_ridge, w_ridge, s_ridge, color="#e53e3e", lw=2.5, label=r"Boundary $\widehat{\mu}_1 = w_1$ (2-block $B_{n,k}$)")
ax.scatter([1.0 / 3.0], [1.0 / 3.0], [2.0 / np.sqrt(3.0)], color="#e53e3e", s=80, depthshade=False,
           label=r"Peak $(1/3, 1/3, 2/\sqrt{3})$")

ax.set_xlabel(r"Perron weight $w_1$")
ax.set_ylabel(r"Normalized Perron eig. $\widehat{\mu}_1$")
ax.set_zlabel(r"Spread $s(A)/n$")
ax.set_title(r"3D Perron–Stieltjes Landscape at $a = 0$ ($\beta = 1$, $\widehat{\mu}_{2:} = 0$)")
ax.view_init(elev=25, azim=-52)
ax.legend(loc="upper left", fontsize=8.8)
fig.colorbar(surf, shrink=0.55, aspect=12, pad=0.08, label=r"$s/n$")
fig.tight_layout()
fig.savefig("SP08_for_Codex/figures/fig3_perron_stieltjes_3d.png")
plt.close(fig)

print("Generated all 3 figures successfully.")


# --- Figure 4: 3D Elliptic Gauge & 3-Ball Collapse Visualization (a = 0) ---
fig = plt.figure(figsize=(8.6, 5.6))
ax = fig.add_subplot(111, projection="3d")

th_full = np.linspace(-np.pi / 2.0, np.pi / 2.0, 900)
th1, th2, th3, D0 = compute_T3_and_D(0.0, th_full)
d0 = 1.0 / np.sqrt(3.0)
b0_vals = np.sqrt((1.0 + d0) * np.cos(th_full)**2 + (1.0 - d0) * np.sin(th_full)**2)
ex = np.cos(th_full) / b0_vals
ey = np.sin(th_full) / b0_vals

# Plot base ellipse at z = 0
ax.plot(ex, ey, np.zeros_like(ex), color="#cbd5e0", lw=1.4, ls="--", label=r"Elliptic gauge $b_0(\theta) = 1$")

# Plot 3D barrier curve (ex, ey, D0)
ax.plot(ex, ey, D0, color="#2b6cb0", lw=2.3, label=r"Barrier height $D_0(\theta)$")

# Drop vertical curtains every few points for 3D depth perception
for idx in range(0, len(th_full), 18):
    ax.plot([ex[idx], ex[idx]], [ey[idx], ey[idx]], [0.0, D0[idx]], color="#90cdf4", alpha=0.35, lw=0.8)

# Highlight the 3 collapse balls U_{r,3}^+(0) on the 3D curve
for k, (tk, name) in enumerate([(th1, r"$\theta_1$ (clique)"), (th2, r"$\theta_2$ (indep.)"), (th3, r"$\theta_3$ (3rd contact)")]):
    mask = np.abs(th_full - tk) <= 1.0 / 13.0
    ax.plot(ex[mask], ey[mask], D0[mask], color="#e53e3e", lw=4.5,
            label=r"Collapse balls $U_{r,3}^+(0)$ ($r=1/13$)" if k == 0 else None)
    b_k = np.sqrt((1.0 + d0) * np.cos(tk)**2 + (1.0 - d0) * np.sin(tk)**2)
    xk, yk = np.cos(tk) / b_k, np.sin(tk) / b_k
    ax.scatter([xk], [yk], [0.0], color="#c53030", s=85, depthshade=False, zorder=6)
    ax.text(xk * 1.16, yk * 1.16, -0.025, name, fontsize=9.2, color="#9b2c2c", fontweight="bold", ha="center")

# Scatter a simulated n=18 vertex cloud trapped inside U_{r,3}^+(0)
rng = np.random.default_rng(7)
cloud_th = np.concatenate([
    rng.normal(th1, 0.025, 11),
    rng.normal(th2, 0.025, 6),
    rng.normal(th3, 0.02, 1),
])
cloud_b = np.sqrt((1.0 + d0) * np.cos(cloud_th)**2 + (1.0 - d0) * np.sin(cloud_th)**2)
cx = np.cos(cloud_th) / cloud_b
cy = np.sin(cloud_th) / cloud_b
_, _, _, D_cloud = compute_T3_and_D(0.0, cloud_th)
ax.scatter(cx, cy, D_cloud + 0.005, color="#2f855a", s=28, alpha=0.85, depthshade=False,
           label=r"Near-optimal vertices trapped in $U_{r,3}^+$")

ax.set_xlabel(r"$x / b_0(\theta)$")
ax.set_ylabel(r"$y / b_0(\theta)$")
ax.set_zlabel(r"Barrier $D_0(\theta)$")
ax.set_title(r"3D Geometric Picture at $a = 0$: Elliptic Gauge, Three Contacts, and Vertex Trapping")
ax.set_zlim(-0.04, 0.35)
ax.view_init(elev=28, azim=-38)
ax.legend(loc="upper left", fontsize=8.4)
fig.tight_layout()
fig.savefig("SP08_for_Codex/figures/fig4_3d_elliptic_collapse.png")
plt.close(fig)
print("Generated fig4_3d_elliptic_collapse.png successfully.")
