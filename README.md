# SP-08: Exact 2-Block Collapse, Parameter Elimination, and the Perron–Moment Theorem

**Author:** Nima Sahraneshinsamani  
Companion research repository for Open Problem **SP-08** (Fallat–Xing Spectral Spread Conjecture) in [OpenProblemsInNLA](https://github.com/ajt60gaibb/OpenProblemsInNLA).

## Main Results & Exact Certificates

| Certificate Script | Scope Proved (`Exit Code 0`) |
|---|---|
| `certificates/verify_sp08_perron_moment_all_n.py` | Symbolic SymPy proof of **Perron–Moment Bound** $s(J_n - \beta H) \le \frac{2n}{\sqrt{3+a}}$ for all $n \ge 2$ and $-1 \le a \le \frac{\sqrt{17}-3}{2} \approx 0.56155$ (including $a=0$), plus residual-kernel inequality $\langle \mathbf{1}, K\mathbf{1}\rangle \ge 2p^2 - p^3/v$ |
| `certificates/verify_sp08_explicit_n0_bridge.py` | SymPy + outward-rounded `mpmath.iv` interval-arithmetic **Explicit $N_0(a)$ Bridge** across the continuous interval $a \in [-0.90, 0.55] \subset (-1, \frac{\sqrt{17}-3}{2})$ (zero grid sampling; e.g. $N_0(-1/2) = 5{,}876{,}479{,}639$, $N_0(0) = 15{,}813{,}067{,}035$, $N_0(1/2) = 188{,}699{,}520{,}227$, plus uniform thresholds on 9 contiguous subintervals covering $[-0.90, 0.55]$) |
| `certificates/verify_sp08_three_contact_collapse_all_a.py` | Uniform **3-contact elliptic barrier** and exact **3-ball collapse** ($r = 1/13$) to Face `(2, 1, 0)` for all $-1 \le a < 1$, plus variance deficit $1 - (\int b_0\,d\sigma_A)^2 > 1/(9n)$ |
| `certificates/verify_sp08_face210_discrete_all_a.py` | Discrete optimality of **Face `(2, 1, 0)`** across all $-1 \le a < 1$ and $n \ge 9$ ($n \ge 2$ for $-1 \le a \le 0$) via 22 exact rational Bernstein boxes |
| `certificates/verify_sp08_all_a_n8_n9.py` | Complete exact rational certificates for orders **$n = 8, 9$** and all $-1 \le a < 1$ |
| `certificates/verify_sp08_n10_n11.py` | Complete exact rational certificates for orders **$n = 10, 11$** and all $-1 \le a < 1$ |

## Reproduce All Certificates

Requires Python 3.10+, `numpy`, `sympy`, and `mpmath`:

```bash
python3 run_all_certificates.py
```

## Manuscript & Visualizations

- **PDF Manuscript:** [`paper.pdf`](paper.pdf) ([`paper.tex`](paper.tex))
- **Readable Markdown Edition:** [`paper.md`](paper.md)
- **Figures (`figures/generate_paper_figures.py`):** 2D 3-contact barrier, $(\eta, \ell)$ cubic phase diagram, 3D Perron–Stieltjes landscape, and 3D elliptic collapse visualization.
