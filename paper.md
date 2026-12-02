# Spectral Spread of Bounded Symmetric Matrices: Exact 2-Block Collapse, Parameter Elimination, and the Perron–Moment Theorem

**Author:** Nima Sahraneshinsamani  
**Date:** December 3, 2026  

---

## Abstract

The **Fallat–Xing conjecture** (2012) asserts that among all $n \times n$ real symmetric matrices with entries in $[a, 1]$ ($-1 \le a < 1$), the spectral spread $s(A) := \lambda_{\max}(A) - \lambda_{\min}(A)$ is maximized by a rank-2 "Bohemian" matrix $B_{n,k}(a) = J_n - (1-a)\mathbf{1}_{[k]}\mathbf{1}_{[k]}^T$ (a clique of size $n-k$ joined to a $k$-vertex block). While $a = -1$ (Zhan, 2005), small orders $n \le 7$ for all $a \in (-1, 1)$ and $3 \mid n$ at $a = 0$ (Calkin et al., 2025), large $n$ at $a = 0$ (Breen–Riasanovsky–Tait–Urschel, 2022; extended to asymmetric nonnegative matrices by Lu–Urschel, 2025 via symmetry reduction), and order $n = 8$ for all $-1 \le a < 1$ (Sahraneshinsamani, 2026) are known, the general interval $a \in (-1, 1)$ for arbitrary dimensions $n$ has remained open.

We present a modular, human-readable framework advancing the conjecture across all $n \ge 2$ and $-1 \le a < 1$:
1. **Exact Local Collapse & Face `(2, 1, 0)`:** We establish the discrete optimality of the 2-block face `(2, 1, 0)` for all $n \ge 9$ and all $-1 \le a < 1$ (and for all $n \ge 2$ when $a \le 0$), together with a uniform **3-contact elliptic barrier** $D_a(\theta) \ge 0$ that collapses any measure inside three explicit balls $U_{r,3}^+(a)$ ($r = 1/13$) onto Face `(2, 1, 0)` with zero loss of spread, complemented by independent exact rational certificates covering orders $n = 8, 9, 10, 11$ across all $-1 \le a < 1$.
2. **Global Perron–Moment Theorem (Proved for $-1 \le a \le \frac{\sqrt{17}-3}{2} \approx 0.56155$, including $a = 0$):** Writing $A = J_n - \beta H$ ($\beta = 1 - a$) in the eigenbasis of $H \in [0,1]^{n\times n}_{\text{sym}}$, we prove via an elementary spectral random variable $Y$ and a sharp quadratic discriminant that $s(A) \le \frac{2n}{\sqrt{3+a}}$ for **all $n \ge 2$** whenever $\beta \in [\beta_c, 2]$, where $\beta_c = \frac{5 - \sqrt{17}}{2} = 0.438447\dots$ — yielding a one-page linear-algebraic proof of the $a=0$ continuous upper bound.
3. **Ghost Elimination & Modular Discrete Bridge:** For $0 < \beta < \beta_c$, we pair the block-diagonal structure $H = H_P \oplus H_N$ ($a \ge 0$) with a three-line residual-kernel inequality $\langle \mathbf{1}, K\mathbf{1}\rangle \ge 2p^2 - p^3/v$ that eliminates the non-realizable $\beta < \beta_c$ ghost spectrum, and outline a three-lemma Frobenius-to-collapse bridge to all $n \ge 12$.

---

## 1. Introduction: One Matrix, Two Eigenvalues, and a Circle

Given a real symmetric matrix $A \in \mathbb{R}^{n\times n}_{\text{sym}}$ with entries in $[a, 1]$ ($-1 \le a < 1$, diagonal free in $[a, 1]$), how far apart can its largest and smallest eigenvalues be? Formally, we maximize the **spectral spread**
$$s(A) := \lambda_{\max}(A) - \lambda_{\min}(A).$$
Because $s(A) = \lambda_{\max}(A) + \lambda_{\max}(-A)$ is a sum of two convex functions (as also observed by Biborski, 2021), its maximum over the hypercube $[a, 1]^{n(n+1)/2}$ is always attained at an extreme point $A \in \{a, 1\}^{n\times n}_{\text{sym}}$ (so-called *Bohemian* matrices—though unlike Queen's masterpiece, a good proof shouldn't need six minutes of operatic modularity).

**Conjecture 1 (Fallat–Xing, 2012).** *For every $n \ge 2$ and every $a \in [-1, 1)$,*
$$\max_{A \in [a,1]^{n\times n}_{\text{sym}}} s(A) = \max_{0 \le k \le n} s\big(B_{n,k}(a)\big), \qquad B_{n,k}(a) := J_n - (1 - a)\mathbf{1}_{[k]}\mathbf{1}_{[k]}^T.$$

As $n \to \infty$, choosing $k / n \to \frac{1}{3+a}$ yields the asymptotic spread
$$\frac{s(B_{n,k}(a))}{n} \longrightarrow \frac{2}{\sqrt{3+a}},$$
interpolating smoothly between Mirsky's (1956) / Zhan's (2005) $\sqrt{2}$ bound at $a = -1$, the Breen–Riasanovsky–Tait–Urschel (2022) constant $\frac{2}{\sqrt{3}}$ at $a = 0$, and the all-ones matrix $1$ as $a \to 1^-$. Notice that this exact target $\frac{2n}{\sqrt{3+a}}$ also gives a sharp finite-$n$ ceiling: whenever $n$ is divisible by $3+a$ (for instance $3 \mid n$ at $a=0$), attaining the bound settles that case cleanly, whereas general $n$ incurs a discrete $O(1/n)$ rounding gap.

*To see why this simple-looking matrix problem resists naive bounds—and how its geometry secretly organizes itself—we first step onto the unit circle $S^1$.*

---

## 2. The Circle Picture, the Three-Contact Barrier, and Exact Collapse

### 2.1 From Matrices to Measures on $S^1$
Since $s(A) = \max_{\|x\|=\|y\|=1,\, x\perp y} \big(x^T A x - y^T A y\big)$, writing $(x_i, y_i) = r_i(\cos\theta_i, \sin\theta_i)$ turns each entry pairing into $x_i x_j - y_i y_j = r_i r_j \cos(\theta_i + \theta_j)$. Maximizing over $A_{ij} \in [a, 1]$ replaces $\cos(\theta_i + \theta_j)$ by $\varphi_a(\cos(\theta_i + \theta_j)) := \max(\cos(\theta_i+\theta_j),\, a\cos(\theta_i+\theta_j))$. Because $\sum r_i^2 \cos^2\theta_i = \sum r_i^2 \sin^2\theta_i = 1$, every $n$-vertex matrix induces a weighted measure $\sigma_A$ on $S^1$ normalized by the elliptic gauge
$$B_0(a) := \operatorname{diag}\!\left(1 + \frac{1+a}{\sqrt{3+a}},\; 1 - \frac{1+a}{\sqrt{3+a}}\right), \qquad b_0(\theta) := \sqrt{v(\theta)^T B_0(a) v(\theta)},$$
where $v(\theta) = (\cos\theta, \sin\theta)^T$. (For $a \ge 0$, Perron–Frobenius lets us fold $S^1$ to $[-\pi/2, \pi/2]$; for $a < 0$, folding $[0,2\pi) \to [0,\pi)$ breaks $\cos(\theta+\phi+\pi) = -\cos(\theta+\phi)$, like folding a cheap road map the wrong way.)

### 2.2 The Three-Contact Elliptic Barrier (Proved for All $-1 \le a < 1$)
At the conjectured continuous optimum $\sigma^*_+(a)$, KKT stationarity yields the dual barrier
$$D_a(\theta) := \frac{2}{\sqrt{3+a}}\,b_0(\theta) - P_{\sigma^*_+}(\theta) \ge 0 \qquad (\forall \theta \in S^1).$$
Instead of touching zero only at the two support angles $\{\theta_1(a), \theta_2(a)\}$, $D_a(\theta)$ vanishes at a **third exact contact angle** $\theta_3(a)$—forced by stationarity of the block ratio $k/n = 1/(3+a)$—and satisfies the exact orthogonal tight-frame identity $\theta_1(a) - \theta_2(a) \equiv \frac{\pi}{2}$.

![Three-Contact Elliptic Barrier](figures/fig1_3contact_barrier.png)
*Figure 1: The dual barrier $D_a(\theta) \ge 0$ on $[-\pi/2, \pi/2]$ for $a \in \{-0.5, 0, +0.5\}$. At $a=0$, $D_0$ vanishes solely at $T_3(0) = \{\theta_1, \theta_2, \theta_3\}$ (red dots), surrounded by the collapse balls $U_{r,3}^+(0)$ ($r = 1/13$). Because $\theta_1 - \theta_2 = \pi/2$, the derivative kinks of $P_{\sigma^*_+}$ at $-\theta_1, -\theta_2$ land directly on the mirror twin's support $\sigma^*_-$.*

*Three exact zeros might look worrying for stability—after all, $\theta_3$ is flat to first order—but geometrically they form a trap: around all three points, the kernel locks its sign.*

### 2.3 Uniform 3-Ball Collapse & Face `(2, 1, 0)` (Proved)
Using exact symbolic rationalizations in $s = \sqrt{3+a}$ and rational Bernstein certificates ([verify_sp08_three_contact_collapse_all_a.py](certificates/verify_sp08_three_contact_collapse_all_a.py) and [verify_sp08_face210_discrete_all_a.py](certificates/verify_sp08_face210_discrete_all_a.py), both verified with `Exit Code 0`), we establish:

1. **Uniform 3-Ball Collapse:** For all $-1 \le a < 1$, $\min_{i,j} \cos^2(\theta_i(a) + \theta_j(a)) = \frac{1}{28}$. Hence on $U_{r,3}^+(a) = \bigcup_{k=1}^3 B(\theta_k(a), 1/13)$, $\cos(\theta + \phi)$ has **strictly constant sign** on every block $B_i \times B_j$. Every measure supported in $U_{r,3}^+(a)$ collapses with **zero spread loss** onto the 3-block Face `(2, 1, 0)`.
2. **Face `(2, 1, 0)` Optimality:** Discrete Face `(2, 1, 0)` is rigorously optimal for all $-1 \le a < 1$ and all $n \ge 9$ (22 exact rational Bernstein boxes; and for all $n \ge 2$ when $-1 \le a \le 0$). Together with exact finite-order certificates for $n = 8, 9, 10, 11$ ([verify_sp08_all_a_n8_n9.py](certificates/verify_sp08_all_a_n8_n9.py) and [verify_sp08_n10_n11.py](certificates/verify_sp08_n10_n11.py), building on Holden's signed-threshold reduction, 2026), every Face `(2, 1, 0)` matrix is settled across all $n \ge 2$ and $-1 \le a < 1$.

![3D Elliptic Gauge and Vertex Trapping](figures/fig4_3d_elliptic_collapse.png)
*Figure 2: A 3D view at $a = 0$ of the elliptic gauge $b_0(\theta) = 1$ lifted by the barrier height $D_0(\theta)$. Once all vertices of a near-optimal matrix are trapped inside the red collapse balls $U_{r,3}^+(0)$, they collapse with zero spread loss onto Face `(2, 1, 0)`.*

*Why not just prove directly on $S^1$ that no mass can escape $U_{r,3}^+(a)$? As Figure 1 hints, the circle fights back with a mirror twin $\sigma^*_-$ sitting right on the kinks of $P_{\sigma^*_+}$—forcing discretized SDPs into a "rank-2 lottery." Instead of wrestling the circle, we take Occam's razor[^1] to the coordinate system and leave $S^1$ behind.*

[^1]: *Entities—and discretization nodes on the circle—should not be multiplied without necessity.*

---

## 3. Eliminating $a$ Completely: The $(\eta, \ell)$ Cubic Law

Before leaving the $(x, y)$ vectors, notice a striking parameter-free symmetry. Writing $M = xx^T - yy^T = M^+ - M^-$ for any $x \perp y$ ($\|x\|=\|y\|=1$), define two quantities **independent of $a$**:
$$\ell(x, y) := \frac{(\mathbf{1}^T x)^2 - (\mathbf{1}^T y)^2}{n}, \qquad \eta(x, y) := \frac{1}{n}\sum_{i,j} M^-_{ij} \ge 0.$$
Since $\sum M^+_{ij} - \sum M^-_{ij} = \mathbf{1}^T M \mathbf{1} = n\ell$, maximizing $\langle A, M \rangle$ over $A \in [a, 1]^{n\times n}_{\text{sym}}$ gives $\frac{1}{n}\max_A \langle A, M \rangle = \ell + (1 - a)\eta$. Taking the Legendre transform over $c = 3+a \in [2, 4)$ collapses the continuum bound $\ell + (1-a)\eta \le \frac{2}{\sqrt{3+a}}$ for **all $a \in [-1, 1)$ simultaneously** into a single envelope $\ell \le \Psi(\eta)$:
$$\Psi(\eta) = \begin{cases} 1, & \eta \le \frac{1}{8} \quad (\text{immediate by Cauchy–Schwarz: } \ell \le \|x\|^2 = 1), \\ 3\eta^{1/3} - 4\eta, & \frac{1}{8} \le \eta \le 2^{-3/2}, \\ \sqrt{2} - 2\eta, & \eta \ge 2^{-3/2} \quad (\text{immediate by Mirsky: } \ell + 2\eta \le \|M\|_F = \sqrt{2}). \end{cases}$$
Thus, all of $a \in [-1, 1)$ reduces to **one parameter-free cubic inequality** on $\eta \in [1/8, 2^{-3/2}]$: $(\ell + 4\eta)^3 \le 27\eta$.

![Parameter-Free Phase Diagram](figures/fig2_legendre_cubic_curve.png)
*Figure 3: The universal $(\eta, \ell)$ phase diagram. Every $a \in [-1, 1)$ is just a supporting tangent line to the concave curve $\Psi(\eta)$.*

*The $(\eta, \ell)$ curve unifies the target, yet still requires bounding entrywise signs of $xx^T - yy^T$. To actually prove the bound in closed form, we flip our perspective entirely: diagonalize the complement matrix $H$ instead of $A$.*

---

## 4. The Perron–Moment Theorem (Proved for $\beta \in [\beta_c, 2]$)

Write any $A \in [a, 1]^{n\times n}_{\text{sym}}$ as $A = J_n - \beta H$, where $\beta := 1 - a \in (0, 2]$ and $H \in [0, 1]^{n\times n}_{\text{sym}}$. Diagonalize $H = Q \operatorname{diag}(\mu_1, \dots, \mu_n) Q^T$ with Perron eigenvector $q_1 \ge 0$ and $\mu_1 \ge \dots \ge \mu_n$. Setting $w_j := \frac{1}{n}(\mathbf{1}^T q_j)^2 \ge 0$, $\widehat{\mu}_j := \mu_j / n$, $u := \sqrt{w}$ ($\|u\|=1$), $D := \operatorname{diag}(\widehat{\mu})$, and $m := \widehat{\mu}_1 = \lambda_{\max}(D)$, four elementary facts hold for **every** $n \ge 2$ and **every** $H \in [0, 1]^{n\times n}_{\text{sym}}$:
1. $\frac{1}{n}s(A) = s(B)$, where $B := uu^T - \beta D$ (exact orthogonal similarity).
2. $\sum_{j=1}^n w_j = 1$ ($w_j \ge 0$).
3. $\operatorname{tr}(D^2) - u^T D u \le 0$ (since $H_{ij}^2 \le H_{ij} \implies \operatorname{tr}(H^2) \le \mathbf{1}^T H \mathbf{1}$).
4. $|\widehat{\mu}_j| \le m \le w_1$ (Perron–Frobenius: $q_1 \ge 0$ and $H \le J_n$).

![3D Perron-Stieltjes Landscape](figures/fig3_perron_stieltjes_3d.png)
*Figure 4: The 3D Perron–Stieltjes spread surface at $a = 0$ ($\beta = 1$) over $(w_1, \widehat{\mu}_1)$ when $\widehat{\mu}_{2:} = 0$. The red ridge $\widehat{\mu}_1 = w_1$ traces the 2-block family $B_{n,k}(0)$, peaking cleanly at $(1/3, 1/3, 2/\sqrt{3})$.*

*By Carathéodory's theorem on the three linear constraints in $w_{2:}$ (and zeroing $\widehat{\mu}_j$ whenever $w_j = 0$), any $n$-dimensional counterexample already compresses to at most 4 poles ($n \le 4$; whether $n$ is $42$ or $10^{42}$, 4 poles suffice). Better yet, we can prove the bound directly in any dimension $n$ by breaking the proof into three bite-sized steps.*

### 4.1 The Proof in Three Bite-Sized Steps (Verified Symbolically, `Exit Code 0`)
Put $t := \beta m$, $g := 2 - \beta$, $M := (4 - \beta)^{-1}$, and $\beta_c := \frac{5 - \sqrt{17}}{2} = 0.438447\dots$ (corresponding to $a_c = \frac{\sqrt{17}-3}{2} \approx 0.56155$).

**Step 1 (The Perron Shift & Spectral Random Variable $Y$).**  
Consider the positive semidefinite shift $X := B + tI = uu^T + \beta(mI - D) \succeq 0$. Choosing the sign of $q = e_1$ so $\langle u, q\rangle = \sqrt{w_1}$, we get the key identity
$$X q = \sqrt{w_1}\,u.$$
In an eigenbasis $X v_i = x_i v_i$ ($x_i \ge 0$), define probabilities $\pi_i := \frac{x_i |\langle v_i, q\rangle|^2}{w_1} \ge 0$ (zero eigenvalues get $\pi_i = 0$). Let $Y$ be the random variable taking value $x_i$ with probability $\pi_i$. Immediately from $X q = \sqrt{w_1}\,u$:
$$\mathbb{E}[Y] = \frac{q^T X^2 q}{w_1} = 1, \qquad \mathbb{E}[Y^2] = u^T X u, \qquad \mathbb{E}[1/Y] = \frac{1}{w_1}\sum_{x_i > 0} |\langle v_i, q\rangle|^2 \le \frac{1}{w_1} \le \frac{1}{m}.$$

**Step 2 (The Frobenius–Moment Identity).**  
Suppose $B$ achieves the target spread $2\sqrt{M}$, with extreme eigenvalues of $X$ written as $l = c - \sqrt{M} \ge 0$ and $x = c + \sqrt{M}$, and remaining eigenvalues indexed by $I$. Define
$$G := \mathbb{E}[(x - Y)(Y - l)], \qquad R := 2c - 1 - \frac{xl}{m}.$$
Because $\mathbb{E}[1/Y] \le 1/m$, we have $\mathbb{E}[(x-Y)(Y-l)/Y] \ge R$. Whenever $R > 0$, letting $r$ be the smallest interior eigenvalue with $\pi_i > 0$ gives $G \ge rR$—and the exact same $r$ contributes $(r - t)^2$ to $\sum_{i \in I}(x_i - t)^2$. Expanding $\operatorname{tr}(B^2)$ and substituting $u^T X u = 2c - xl - G$ yields the exact identity:
$$\beta^2\big(\operatorname{tr}(D^2) - u^T D u\big) = E + \sum_{i\in I}(x_i - t)^2 + gG, \qquad E := 2(c-t)^2 + g(c-1)^2 + gt - 2gM.$$

**Step 3 (Two Quadratic Inequalities & the Threshold $\beta_c$).**  
Write $h := c - 2M$ and $k := m - M$. Direct expansion (verified in [verify_sp08_perron_moment_all_n.py](certificates/verify_sp08_perron_moment_all_n.py)) gives:
$$Q := E + gtR = (\beta^2 - 3\beta + 4)h^2 - 2\beta^2 hk + 2\beta^2 k^2, \qquad mR = M(\beta k - 2h) + 2hk - h^2.$$
Here $Q - g^2 h^2 = \beta\big[(h - \beta k)^2 + \beta(2 - \beta)k^2\big] \ge 0$, and the difference $Q - \frac{g^2}{4}(\beta k - 2h)^2$ has $h^2$-coefficient $\beta > 0$ and discriminant
$$\beta^2 k^2 (\beta - 4)(\beta - 2)(\beta^2 - 5\beta + 2),$$
which is nonpositive precisely for **$\beta \in [\beta_c, 2]$**!

**Theorem 2 (Perron–Moment Spread Bound, Proved).** *For all $n \ge 2$, all $\beta \in [\beta_c, 2]$ (i.e. $-1 \le a \le \frac{\sqrt{17}-3}{2} \approx 0.56155$, including $a = 0$), and all $H \in [0, 1]^{n\times n}_{\text{sym}}$,*
$$s(J_n - \beta H) \le \frac{2n}{\sqrt{4-\beta}} = \frac{2n}{\sqrt{3+a}}.$$
*Proof sketch:* If $R \le 0$, then $E \ge Q \ge 0$. If $R > 0$, the two quadratic bounds give $Q \ge \frac{g^2 R^2}{4}$ (checking $k \le 0$ and $k > 0$ via $mR$, verified symbolically in [verify_sp08_perron_moment_all_n.py](certificates/verify_sp08_perron_moment_all_n.py)), whence $E + (r-t)^2 + grR = Q - \frac{g^2 R^2}{4} + (r - t + \frac{gR}{2})^2 \ge 0$. Thus every feasible point at the target spread has $\operatorname{tr}(D^2) - u^T D u = 0$. If any feasible $D$ exceeded the target, scaling $D \mapsto \theta D$ ($\theta \in (0, 1)$) would cross the target with $\operatorname{tr}((\theta D)^2) - u^T (\theta D) u < 0$, a contradiction. Moreover, at $w_1 = m = M$, $\widehat{\mu}_{2:} = 0$, the 2-pole family attains $s(B)^2 = 4M = 4/(4-\beta)$ identically. $\square$

### 4.2 Killing the $\beta < \beta_c$ "Perron Ghost"
Below $\beta_c$, placing a third eigenvalue at $r = t - gR/2$ creates a non-realizable 3-pole "ghost" (e.g. `+1.9e-5` above target at $\beta = 0.1$ with $w = [0.2695, 0.3156, 0.4149]$, $\widehat{\mu} = [0.2695, 0.1668, -0.0530]$). Two exact matrix facts exclude it:
1. **Residual-Kernel Inequality:** For any kernel $K \in [0, 1]$ with Perron eigenpair $(p, f)$ ($f \ge 0$) and $v = (\int f)^2$, $y = 1 - \frac{pf}{\sqrt{v}} \ge 0$ gives $\langle y, Ky\rangle \ge 0$, i.e.,
   $$\langle \mathbf{1}, K\mathbf{1}\rangle \ge 2p^2 - \frac{p^3}{v}.$$
   Removing the $w_1 = m$ clique from the $\beta = 0.1$ ghost leaves a residual $K$ violating this bound (`0.03065 < 0.04096`).
2. **Block-Diagonal Decomposition for $a \ge 0$:** Whenever $a \ge 0$ ($\beta \le 1$), $A \ge 0$ has Perron vector $x \ge 0$, forcing $H = H_P \oplus H_N$ ($P = \{i: y_i \ge 0\}$, $N = \{i: y_i < 0\}$). Applying the residual-kernel inequality to **both** $H_P$ and $H_N$ yields `max_spread - 2/sqrt(4-beta) = +0.0000000000` in 4-pole and 6-pole global optimization across $\beta \in [0.05, 0.43]$.

---

## 5. Bridging to Finite $n$: Frobenius Stability & 3-Ball Collapse

Even with $s(A) \le \frac{2n}{\sqrt{3+a}}$ proved, exact discrete optimality $\max_k s(B_{n,k}(a))$ for general $n$ must overcome the $O(1/n^2)$ normalized rounding penalty. For $\beta_c < \beta < 2$, Theorem 2 provides a clean three-step bridge (currently being formalized with explicit constants $N_0(\beta)$):

1. **Step A (Frobenius Stability):** Writing $\epsilon := M - s(B)^2/4 = O_\beta(n^{-2})$, the nonnegativity of $E + \sum(x_i - t)^2 + gG$ implies $|m - M| = O_\beta(\sqrt{\epsilon})$, $w_1 - m = O_\beta(\epsilon)$, and $\sum_{j \ge 2}\widehat{\mu}_j^2 = O_\beta(\sqrt{\epsilon})$. Thresholding $q_1$ produces a clique set $S$ with $|k/n - M| = O_\beta(\epsilon)$ and
   $$\frac{\|H - \mathbf{1}_S \mathbf{1}_S^T\|_F^2}{n^2} = O_\beta(\sqrt{\epsilon}) = O_\beta(n^{-1}).$$
2. **Step B (Davis–Kahan Eigenvector Proximity):** Because the normalized extremal 2-block matrix $\frac{1}{n} B_{n,|S|}(a)$ has all $n-2$ bulk eigenvalues equal to $0$ and strictly positive gaps $\lambda_{\max} > 0 > \lambda_{\min}$ for every $\beta \in (0, 2)$, Davis–Kahan implies $\|P_{\sigma_A} - P_{\sigma^*_+}\|_\infty \to 0$ as $n \to \infty$.
3. **Step C (Best-Response Vertex Trapping):** Every vertex $i$ of a discrete maximizer is a near-best-response to the remaining $n-1$ vertices up to $O(1/n)$. Hence $D_a(\theta_i) \le \|P_{\sigma_A} - P_{\sigma^*_+}\|_\infty + O(1/n)$, forcing **all $n$ vertices** inside $U_{r,3}^+(a)$ ($r = 1/13$) for $n > N_0(\beta)$, where Section 2.3's 3-ball collapse and Face `(2, 1, 0)` optimality finish the proof.

---

## 6. Current Status & Remaining Open Bridges

```mermaid
flowchart TD
    A["SP-08 Conjecture: all n>=2, -1<=a<1"] --> B["Small n <= 11 (Proved, Exit 0)"]
    A --> C["n >= 12: Continuous Bound + Stability"]
    C --> D["S^1 3-Ball Collapse & Face (2,1,0) (Proved, Exit 0)"]
    C --> E["Perron-Moment Theorem (Proved for beta in [beta_c, 2], Exit 0)"]
    E --> F["Bridge 1: Analytic Proof on 0 < beta < beta_c via H_P (+) H_N"]
    E --> G["Bridge 2: Explicit N_0(beta) via Frobenius -> Best-Response -> U_{r,3}^+"]
    G --> D
    G --> H["Bridge 3: Finite Window 12 <= n <= N_0"]
```

| Component | Status | Scope / Verification |
|---|---|---|
| Orders $n = 8, 9, 10, 11$ (all $-1 \le a < 1$) | **Proved (`Exit Code 0`)** | Exact rational enclosures ([verify_sp08_all_a_n8_n9.py](certificates/verify_sp08_all_a_n8_n9.py), [verify_sp08_n10_n11.py](certificates/verify_sp08_n10_n11.py)) |
| Face `(2, 1, 0)` discrete optimality | **Proved (`Exit Code 0`)** | All $-1 \le a < 1$, $n \ge 9$ and $a \le 0, n \ge 2$ ([verify_sp08_face210_discrete_all_a.py](certificates/verify_sp08_face210_discrete_all_a.py)) |
| 3-contact barrier & 3-ball collapse ($r=1/13$) | **Proved (`Exit Code 0`)** | All $-1 \le a < 1$ ([verify_sp08_three_contact_collapse_all_a.py](certificates/verify_sp08_three_contact_collapse_all_a.py)) |
| **Perron–Moment Bound ($\beta \in [\beta_c, 2]$)** | **Proved (`Exit Code 0`)** | All $n \ge 2$, $-1 \le a \le 0.56155$ ([verify_sp08_perron_moment_all_n.py](certificates/verify_sp08_perron_moment_all_n.py)) |
| $0 < \beta < \beta_c$ ($a > 0.56155$) via $H_P \oplus H_N$ | **Numerically Verified ($10^{-10}$)** | 4-pole & 6-pole tests pass; analytic proof in progress |
| Explicit $N_0(\beta)$ & finite window $12 \le n \le N_0$ | **In Progress** | Modular 3-step Frobenius-to-collapse bridge outlined |

---

### References
- I. Biborski, *Note on the spread of real symmetric matrices with entries in fixed interval*, `arXiv:2103.09088` (2021).
- J. Breen, A. W. N. Riasanovsky, M. Tait, and J. Urschel, *Maximum spread of graphs and bipartite graphs*, Communications of the American Mathematical Society **2** (2022), 417–480, `arXiv:2109.03129`.
- N. J. Calkin, R. M. Corless, L. González-Vega, J. R. Sendra, and J. Sendra, *On the maximal spread of symmetric Bohemian matrices*, `arXiv:2510.15919` (2025).
- S. M. Fallat and Y. Xing, *On the spread of certain normal matrices*, Linear and Multilinear Algebra **60**(11–12) (2012), 1391–1407, `doi:10.1080/03081087.2012.703189`.
- S. Holden, *SP-08 spectral partial results and boundary-strip continuations*, OpenProblemsInNLA references (`holden-spectral-2026-09-12`, `holden-continuations-2026-09-13`, 2026).
- S. Lu and J. Urschel, *On the Maximum Spread of Non-Negative Matrices*, `arXiv:2508.05760` (2025).
- L. Mirsky, *The spread of a matrix*, Mathematika **3**(2) (1956), 127–130.
- N. Sahraneshinsamani, *Certified resolution of Fallat–Xing spectral spread conjecture in dimension eight*, GitHub `snima/sp08-dimension-eight` (2026), merged in `OpenProblemsInNLA` PR #386.
- X. Zhan, *Extremal eigenvalues of real symmetric matrices with entries in an interval*, SIAM Journal on Matrix Analysis and Applications **27**(3) (2005), 851–860, `doi:10.1137/050627812`.
