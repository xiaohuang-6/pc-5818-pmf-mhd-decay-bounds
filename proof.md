# Decay Timescale of Non-Helical Primordial MHD Turbulence: Certified Bounds, Empirical Scaling, and 16-Shard `256^3` DNS Audit (`PC-005818`)

## Status and Scope

This document presents a **partial result** toward **PC-5818** (`PC-005818`), *Decay timescale of non-helical primordial magnetohydrodynamic turbulence at early-Universe Lundquist numbers*. The open problem asks for the asymptotic scaling of $\tau_E / \tau_A = |d\ln E_B/dt|^{-1} / (\ell_B / v_A)$ and the resulting energy and integral-scale laws as functions of $S = v_A \ell_B / \eta_m$ and $P_m = \nu / \eta_m$ in the high-$S$, high-$P_m$ regime, together with the limiting order and radiation-era expansion and transport assumptions.

In this Revision 1 draft, the five statements from the initial submission are reframed to reflect their exact relation to the published literature:

1. **Three verified propositions and one verified lemma** (Propositions 1–3 and Lemma 1, formerly Theorems 1, 2, 4, and 5), checked symbolically via `sympy` and with 80-digit outward-rounded `python-flint` `arb` intervals (`lo <= x <= hi`), explicitly crediting published derivations in Hosking & Schekochihin (2021, `arXiv:2012.01393`, Eqs. 21, 34, 35, and Sec. IV.1), Hosking & Schekochihin (2023, `arXiv:2203.03573`, Eqs. 14–15), Park, Monticello & White (1984, PMW84), Loureiro, Schekochihin & Uzdensky (2013, LSU13), Uzdensky, Loureiro & Schekochihin (2010, ULS10), and Banerjee & Jedamzik (2004, BJ04).
2. **An empirical `(S, P_m)` regression and hypothesis-test table** (Section 4, formerly Theorem 3) on 16 single-seed `256^3` runs, reporting exact 80-dps `arb` `F`- and `t`-test `p`-values, the `P_m` vs `1 + P_m` comparison, the `ln(S) ln(1 + P_m)` interaction term, and the `|sigma_M_true(60)| < 0.10` (`n = 8`) low-residual-helicity subset.
3. **A complete, lossless, forensic audit** of all 16 completed `256^3` 3D pseudospectral incompressible resistive-viscous MHD direct numerical simulations produced by the bundled `solve.cpp` (`953,660` B raw, `316,329` B deterministic `gzip -9 -n`, `121` snapshots and `129`-bin spectra per run, `P_m in {1, 4, 16, 64}`, `2.5e-5 <= eta_m <= 1.6e-3`, `Re_late in [14.2, 810.1]`).
4. **Matching `2π`-unit comparison with Brandenburg, Neronov & Vazza (2024, `arXiv:2401.08569`, BNV24) and discussion of Kumar & Brandenburg (2026, `arXiv:2605.18946`)**, noting that our single-seed `256^3` runs probe a lower-`S`, lower-`Re`, higher-`P_m` pre-plasmoid regime than BNV24's 3D `1024^3`–`2048^3` Table 1 runs, and that `PC-5818` itself remains **open** for the ultra-high-$S$, ultra-high-$P_m$ plasmoid-dominated cosmological regime.

---

## 1. Governing Equations and Conventions (`solve.cpp`)

On the periodic cube $\mathbb{T}^3 = [0, 2\pi)^3$ ($L_{\mathrm{box}} = 2\pi$), `solve.cpp` evolves unit-density incompressible resistive-viscous MHD in rotational form:

$$\partial_t \mathbf{u} = \mathcal{P}(\mathbf{u} \times \boldsymbol{\omega} + \mathbf{J} \times \mathbf{B}) + \nu \nabla^2 \mathbf{u}, \qquad \partial_t \mathbf{B} = \nabla \times (\mathbf{u} \times \mathbf{B}) + \eta_m \nabla^2 \mathbf{B},$$

with $\nabla \cdot \mathbf{u} = \nabla \cdot \mathbf{B} = 0$, $\boldsymbol{\omega} = \nabla \times \mathbf{u}$, $\mathbf{J} = \nabla \times \mathbf{B}$, spherical $2/3$-rule dealiasing ($k_{\mathrm{dealias}} = N/3 = 256/3 \approx 85.33$), and integrating-factor RK2 (Heun) time stepping ($\mathrm{CFL} = 0.35$, default $\Delta t_{\max} = 0.05$ in `solve.cpp:185`; exact CLI `--dtmax` is not stored in shard JSONs).

The initial condition sets $\mathbf{u}(0) = 0$ and a solenoidal, Hermitian-symmetric, statistically non-helical Gaussian field with Batchelor-like spectrum $E_B(k) \propto k^4 \exp(-2(k/k_p)^2)$ at $k_p = 12$, normalized to $E_B(0) = 0.5$ ($v_A(0) = \sqrt{2 E_B(0)} = 1$). The FFT convention is $\mathbf{B}(\mathbf{x}) = \sum_{\mathbf{k}} \hat{\mathbf{B}}_{\mathbf{k}} e^{i\mathbf{k}\cdot\mathbf{x}}$, so Parseval's identity reads $E_B = \frac{1}{2}\sum_{\mathbf{k}} |\hat{\mathbf{B}}_{\mathbf{k}}|^2$ and $E_u = \frac{1}{2}\sum_{\mathbf{k}} |\hat{\mathbf{u}}_{\mathbf{k}}|^2$.

Diagnostics use:

- Ohmic and viscous dissipations: $\epsilon_B = \eta_m \sum_{\mathbf{k}} k^2 |\hat{\mathbf{B}}_{\mathbf{k}}|^2 = \eta_m \langle |\mathbf{J}|^2 \rangle$, $\epsilon_u = \nu \sum_{\mathbf{k}} k^2 |\hat{\mathbf{u}}_{\mathbf{k}}|^2 = \nu \langle |\boldsymbol{\omega}|^2 \rangle$.
- Integral scale (**wavelength convention**, matching Hosking & Schekochihin 2021, `arXiv:2012.01393`, Eq. 20): $\ell_B = 2\pi \langle k^{-1} \rangle$, where $\langle k^{-1} \rangle = \frac{1}{E_B} \sum_{\mathbf{k} \ne 0} k^{-1} e_B(\mathbf{k})$ and $e_B(\mathbf{k}) = \frac{1}{2}|\hat{\mathbf{B}}_{\mathbf{k}}|^2$.
  Two distinct alternative conventions must **not** be conflated:
  1. **The $\xi_M = \langle k^{-1}\rangle$ convention** used by Brandenburg, Neronov & Vazza (2024, `arXiv:2401.08569`, Sec. 2), Zhou, Sharma & Brandenburg (2022, `arXiv:2206.07513`), and Brandenburg, Kahniashvili & Tevzadze (2015, `arXiv:1404.2238`), which differs from `solve.cpp` by the exact factor $2\pi \in [6.28318530, 6.28318531]$:
     $$\ell_B = 2\pi\,\xi_M, \qquad S = 2\pi\,\mathrm{Lu}, \qquad \mathrm{Re} = 2\pi\,\mathrm{Re}_{2\pi}, \qquad C_M = 2\pi\,\frac{\tau_E}{\tau_A}.$$
  2. **The $(3\pi/4)\langle k^{-1}\rangle$ convention** $\ell_B^{(3\pi/4)} = \frac{3\pi}{4}\langle k^{-1}\rangle$, which differs from `solve.cpp` by the exact factor $8/3 \in [2.66666666, 2.66666667]$:
     $$\ell_B = \frac{8}{3}\,\ell_B^{(3\pi/4)}, \qquad S = \frac{8}{3}\,S^{(3\pi/4)}, \qquad \tau_A = \frac{8}{3}\,\tau_A^{(3\pi/4)}, \qquad \frac{\tau_E}{\tau_A} = \frac{3}{8}\,\frac{\tau_E}{\tau_A^{(3\pi/4)}}.$$
- Coulomb-gauge vector potential $\hat{\mathbf{A}}_{\mathbf{k}} = i\mathbf{k}\times\hat{\mathbf{B}}_{\mathbf{k}}/k^2$ (satisfying $i\mathbf{k}\times\hat{\mathbf{A}}_{\mathbf{k}} = \hat{\mathbf{B}}_{\mathbf{k}}$) and magnetic helicity $H_M = \sum_{\mathbf{k}\ne 0} \mathrm{Re}(\hat{\mathbf{A}}_{\mathbf{k}}\cdot\hat{\mathbf{B}}_{\mathbf{k}}^*)$.
- Hosking low-$k$ estimator $I_H(k_c) = V \langle |\hat{h}_{\mathbf{k}}|^2 \rangle_{0 < k \le k_c}$, where $h(\mathbf{x}) = \mathbf{A}(\mathbf{x})\cdot\mathbf{B}(\mathbf{x})$ and $V = (2\pi)^3$ (matching $\lim_{k\to 0} \frac{1}{V}\langle |\int h e^{-i\mathbf{k}\cdot\mathbf{x}} d^3x|^2 \rangle$).

---

## 2. Proposition 1 — Verified Energy–Helicity–Realizability Bounds and Ohmic Decay Ceiling *(formerly Theorem 1)*

**Prior work.** These bounds assemble standard Fourier Cauchy–Schwarz / realizability and Poincaré–Jensen inequalities for incompressible MHD (compare the helicity-decay Cauchy–Schwarz inequality in Hosking & Schekochihin 2021, `arXiv:2012.01393`, Sec. II.A, and the $2\pi\langle k^{-1}\rangle$ integral-scale definition in Eq. 20), recorded here in `solve.cpp`'s exact normalization for certified pointwise verification of all 16 shards.

**Statement.** For any smooth (or Galerkin-truncated) solenoidal solution $(\mathbf{u}, \mathbf{B})$ of incompressible resistive-viscous MHD on $\mathbb{T}^3$ with $E_B > 0$ and $\ell_B = 2\pi \langle k^{-1}\rangle$:

1. **(Exact realizability & `solve.cpp` `2π` factor.)**
   $$|H_M| \le 2 \langle k^{-1} \rangle E_B = \frac{\ell_B}{\pi} E_B, \qquad \sigma_M^{\mathrm{true}} := \frac{\pi H_M}{\ell_B E_B} \in [-1, 1].$$
   In `solve.cpp` (line 644), `sigma_M` is computed as $H_M / (2 \ell_B E_B)$, which **under-reports** $|\sigma_M^{\mathrm{true}}|$ by the exact factor $2\pi \in [6.28318530, 6.28318531]$: $\sigma_M^{\mathrm{true}} = 2\pi\,\sigma_M^{\mathrm{code}}$.

2. **(Universal nonlinear Ohmic Poincaré–Jensen ceiling.)** Define $\tau_E^{\mathrm{Ohm}} := E_B / \epsilon_B$ and $S := v_A \ell_B / \eta_m$ ($v_A = \sqrt{2 E_B}$). Independently of $P_m$, velocity field, helicity, or reconnection topology:
   $$\epsilon_B \ge \frac{8\pi^2 \eta_m}{\ell_B^2} E_B, \qquad \frac{\tau_E^{\mathrm{Ohm}}}{\tau_A} \le \frac{S}{8\pi^2}, \qquad \frac{1}{8\pi^2} \in [0.01266514, 0.01266515].$$
   Equality holds if and only if $\hat{\mathbf{B}}_{\mathbf{k}}$ is supported on a single spherical shell $|\mathbf{k}| = k_0$. In the $(3\pi/4)\langle k^{-1}\rangle$ convention, the ceiling becomes $\tau_E^{\mathrm{Ohm}} / \tau_A^{(3\pi/4)} \le \frac{8}{9\pi^2} S^{(3\pi/4)}$; in the $\xi_M = \langle k^{-1}\rangle$ convention (BNV24), $C_M^{\mathrm{Ohm}} \le \frac{1}{2}\mathrm{Lu}$.

3. **(Helicity-decay-rate ceiling.)** Whenever $H_M \ne 0$:
   $$\frac{|d\ln|H_M|/dt|}{|d\ln E_B/dt|^{\mathrm{Ohm}}} = \frac{2\eta_m |\langle \mathbf{J}\cdot\mathbf{B}\rangle| / |H_M|}{\epsilon_B / E_B} \le \frac{1}{|\sigma_M^{\mathrm{true}}|}\sqrt{\frac{8\pi^2 (\tau_E^{\mathrm{Ohm}}/\tau_A)}{S}}.$$
   Equality holds for a single-shell maximal-helicity Beltrami mode ($|\sigma_M^{\mathrm{true}}| = 1$, $\tau_E^{\mathrm{Ohm}}/\tau_A = S/(8\pi^2)$).

4. **(Exact current-sheet wavenumber identity.)** With $k_J := J_{\mathrm{rms}} / B_{\mathrm{rms}} = \sqrt{\epsilon_B / (2\eta_m E_B)}$:
   $$k_J \ell_B = \sqrt{\frac{S}{2(\tau_E^{\mathrm{Ohm}}/\tau_A)}}.$$

**Proof.**
(1) For each $\mathbf{k}\ne 0$, $|\mathrm{Re}(\hat{\mathbf{A}}_{\mathbf{k}}\cdot\hat{\mathbf{B}}_{\mathbf{k}}^*)| \le |\hat{\mathbf{A}}_{\mathbf{k}}|\,|\hat{\mathbf{B}}_{\mathbf{k}}| = k^{-1}|\hat{\mathbf{B}}_{\mathbf{k}}|^2 = 2 k^{-1} e_B(\mathbf{k})$. Summing over $\mathbf{k}\ne 0$ gives $|H_M| \le 2\sum k^{-1} e_B(\mathbf{k}) = 2\langle k^{-1}\rangle E_B = (\ell_B/\pi) E_B$. Dividing by $2\ell_B E_B$ instead yields $\sigma_M^{\mathrm{code}} = \sigma_M^{\mathrm{true}} / (2\pi)$.

(2) Define probability weights $p_{\mathbf{k}} = e_B(\mathbf{k}) / E_B$ ($\sum p_{\mathbf{k}} = 1$) and positive random variable $X = k^{-1}$. Since $f(x) = x^{-2}$ is strictly convex on $(0, \infty)$, Jensen's inequality gives
$$\frac{\epsilon_B}{2\eta_m E_B} = \mathbb{E}[k^2] = \mathbb{E}[X^{-2}] \ge (\mathbb{E}[X])^{-2} = \langle k^{-1}\rangle^{-2} = \frac{4\pi^2}{\ell_B^2}.$$
Hence $\epsilon_B \ge 8\pi^2 \eta_m E_B / \ell_B^2$, so $\tau_E^{\mathrm{Ohm}}/\tau_A = (E_B/\epsilon_B)(v_A/\ell_B) \le v_A \ell_B / (8\pi^2 \eta_m) = S/(8\pi^2)$. Strict convexity of $x^{-2}$ forces equality iff $k$ is almost surely constant. Under $\ell_B^{(3\pi/4)} = \frac{3}{8}\ell_B$, $S^{(3\pi/4)} = \frac{3}{8}S$ and $\tau_E^{\mathrm{Ohm}}/\tau_A^{(3\pi/4)} = \frac{8}{3}\tau_E^{\mathrm{Ohm}}/\tau_A \le \frac{8}{9\pi^2} S^{(3\pi/4)}$.

(3) From $\frac{dH_M}{dt} = -2\eta_m \langle \mathbf{J}\cdot\mathbf{B}\rangle$ and Cauchy–Schwarz,
$$\left|\frac{dH_M}{dt}\right| \le 2\eta_m \|\mathbf{J}\|_2 \|\mathbf{B}\|_2 = 2\sqrt{2\eta_m \epsilon_B E_B}.$$
Dividing by $|H_M| = |\sigma_M^{\mathrm{true}}| (\ell_B / \pi) E_B$ and by $\epsilon_B/E_B = 1/\tau_E^{\mathrm{Ohm}}$ gives
$$\frac{|d\ln|H_M|/dt|}{\epsilon_B/E_B} \le \frac{2\pi}{|\sigma_M^{\mathrm{true}}|\ell_B}\sqrt{2\eta_m \tau_E^{\mathrm{Ohm}}} = \frac{1}{|\sigma_M^{\mathrm{true}}|}\sqrt{\frac{8\pi^2(\tau_E^{\mathrm{Ohm}}/\tau_A)}{S}}.$$

(4) Substituting $\epsilon_B = 2\eta_m k_J^2 E_B$ into $\tau_E^{\mathrm{Ohm}}/\tau_A = (E_B/\epsilon_B)(v_A/\ell_B) = S / (2 k_J^2 \ell_B^2)$ and solving for $k_J \ell_B$ yields the identity. $\square$

**Verification.** Checked symbolically (`sympy`), on a 3-mode discrete distribution and extremal Beltrami mode (`arb` 80 dps), and pointwise across all $16 \times 121 = 1{,}936$ shard snapshots:
- `max_sig_2pi_err = 1.47e-10` (pure `setprecision(10)` rounding),
- `max ohm_ceil_ratio = 0.5392 <= 1.0`,
- `hel_ceil_pass = 16/16` on the `[30, 60]` window (`|H_M(60)| / |H_M(30)| in [0.370, 1.055]`, and the ceiling bounds the unsigned rate $|d\ln|H_M|/dt|$ without assuming monotonicity),
- `k_J l_B` identity residual `< 1e-6` across all 16 final states.

---

## 3. Proposition 2 — Verified Invariant-Constrained Decay Algebra and Radiation-Era Conformal Invariance *(formerly Theorem 2)*

**Prior work.** The selective-decay power-law predictions for helical and non-helical reconnection-controlled MHD turbulence are due to **Hosking & Schekochihin (2021, *Phys. Rev. X* **11**, 041005, `arXiv:2012.01393`)**: specifically, Eq. (21) ($B^4 L^5 \sim \mathrm{const}$), Eqs. (34)–(35) ($E_M \propto t^{-20/17}$ for Sweet–Parker and $E_M \propto t^{-10/9}$ for fast reconnection), the general invariant-decay framework in Sec. IV.2, and the hyper-resistive helical formula in Sec. II.B. Radiation-era FLRW conformal invariance of incompressible MHD is due to **Banerjee & Jedamzik (2004, *Phys. Rev. D* **70**, 123003, `arXiv:astro-ph/0410032`, BJ04)**, with leading-log ultrarelativistic transport scaling from Baym & Heiselberg (1997) and Arnold, Moore & Yaffe (2000). Here we package the unified $(a, b, \alpha) \mapsto (p_\ell, p_E, p_S)$ algebra for symbolic verification, highlighting the $b = 2a$ phase boundary for $S(t)$ evolution.

**Statement.** Consider self-similar freely decaying 3D MHD turbulence ($E_B(t) \propto t^{-p_E}$, $\ell_B(t) \propto t^{p_\ell}$, $S(t) = \sqrt{2 E_B}\ell_B/\eta_m \propto t^{p_S}$) at constant $\eta_m$ and $P_m$ obeying:
1. conservation of an integral invariant $I \propto E_B^a \ell_B^b$ ($a, b > 0$), so $b p_\ell = a p_E$, and
2. asymptotic timescale scaling $\tau_E / \tau_A = C S^\alpha P_m^\beta$ ($\alpha \ge 0$), so $t \propto \tau_A S^\alpha \propto \ell_B^{1+\alpha} E_B^{(\alpha-1)/2}$.

Define $\Delta := 2a(1+\alpha) + b(1-\alpha) > 0$. Then:

$$p_\ell = \frac{2a}{\Delta}, \qquad p_E = \frac{2b}{\Delta}, \qquad p_S = \frac{2a - b}{\Delta}, \qquad \frac{p_E}{p_\ell} = \frac{b}{a}.$$

**Proof.** Substituting $E_B \propto \ell_B^{-b/a}$ into $t \propto \ell_B^{1+\alpha} E_B^{(\alpha-1)/2}$ gives $t \propto \ell_B^{1+\alpha - \frac{b}{2a}(\alpha-1)} = \ell_B^{\Delta/(2a)}$. Inverting gives $p_\ell = 2a/\Delta$, $p_E = (b/a)p_\ell = 2b/\Delta$, and $p_S = p_\ell - p_E/2 = (2a-b)/\Delta$. $\square$

**Consequences (all 12 entries verified symbolically in `verify.py`):**

| Invariant | $(a, b)$ | $\alpha$ | $p_\ell$ | $p_E$ | $p_S$ | Behavior of $S(t)$ | Literature source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Helicity ($H_M$) | $(1, 1)$ | $0$ | $2/3$ | $2/3$ | $+1/3$ | grows | standard / HS21 Sec. II.B |
| Helicity ($H_M$) | $(1, 1)$ | $1/2$ | $4/7$ | $4/7$ | $+2/7$ | grows | HS21 Sec. II.B |
| Helicity ($H_M$) | $(1, 1)$ | $1$ | $1/2$ | $1/2$ | $+1/4$ | grows | HS21 Sec. II.B |
| Anastrophy ($A_{\mathrm{rms}}^2$) | $(1, 2)$ | $0, 1/2, 1$ | $1/2$ | $1$ | $0$ | marginal (constant) | 2D selective decay / HS21 |
| Hosking ($I_H$) | $(2, 5)$ | $0$ | $4/9$ | $10/9$ | $-1/9$ | decays | HS21 Eq. (21), (35) |
| Hosking ($I_H$) | $(2, 5)$ | $1/4$ | $16/35$ | $8/7$ | $-4/35$ | decays | BNV24 $S^{1/4}$ ansatz |
| Hosking ($I_H$) | $(2, 5)$ | $1/2$ | $8/17$ | $20/17$ | $-2/17$ | decays | HS21 Eq. (21), (34) |
| Hosking ($I_H$) | $(2, 5)$ | $1$ | $1/2$ | $5/4$ | $-1/8$ | decays | resistive limit |
| Saffman ($I_S$) | $(1, 3)$ | $0$ | $2/5$ | $6/5$ | $-1/5$ | decays | HS21 Sec. IV.3 |
| Loitsyansky ($I_L$) | $(1, 5)$ | $0$ | $2/7$ | $10/7$ | $-3/7$ | decays | classical / HS21 Sec. I |

Certified `arb` values for Hosking + Sweet–Parker ($\alpha = 1/2$, HS21 Eq. 34): $p_E = 20/17 \in [1.17647058, 1.17647059]$, $p_\ell = 8/17 \in [0.47058823, 0.47058824]$.

**Phase boundary at $b = 2a$.** Every non-helical invariant with $b > 2a$ (Hosking, Saffman, Loitsyansky) forces $p_S < 0$ in a non-expanding box; anastrophy ($b = 2a$) is the unique critical case where $S(t)$ is invariant for all $\alpha$, while helicity ($b < 2a$) forces $p_S > 0$. Across all 16 shards of `PC-5818`, $p_S \in [-0.464, -0.136] < 0$ strictly, and $p_E/p_\ell$ drops from $4.612$ (task 0, $S=49.2$) toward $2.695$–$2.914$ at the highest-$S$ runs (tasks 11, 13–15), approaching Hosking's $2.5$ from above (with finite-$S$ decay of $I_H$ and box confinement complicating direct exponent identification).

**Radiation-era conformal invariance and transport assumptions (BJ04).** In a flat FLRW universe with conformal time $d\tau = dt/a$, comoving magnetic field $\tilde{\mathbf{B}} = a^2\mathbf{B}$, velocity $\tilde{\mathbf{u}} = \mathbf{u}$, and relativistic equation of state $\rho + p \propto a^{-4}$ (fixed $g_*$), the incompressible MHD equations map exactly onto the static-box system with comoving diffusivities $\tilde{\eta}_m(\tau) = a^{-1}\eta_{\mathrm{phys}}$ and $\tilde{\nu}(\tau) = a^{-1}\nu_{\mathrm{phys}}$ (Banerjee & Jedamzik 2004). For ultrarelativistic gauge plasmas ($T \gg m_e$), leading-log transport gives $\eta_{\mathrm{phys}} \propto T^{-1}$ and $\nu_{\mathrm{phys}} \propto T^{-1}$ up to logarithmic corrections and $g_*$ steps (Baym & Heiselberg 1997; Arnold, Moore & Yaffe 2000), so with $a \propto \tau \propto T^{-1}$,
$$\frac{d\tilde{\eta}_m}{d\tau} = 0, \qquad \frac{d\tilde{\nu}}{d\tau} = 0$$
(verified symbolically in `verify.py`). Thus $P_m = \tilde{\nu}/\tilde{\eta}_m \gg 1$ is approximately constant between species-decoupling thresholds in the ultrarelativistic radiation era. By contrast, conformal invariance **breaks** during: (i) $e^+e^-$ annihilation and QCD/EW entropy injections ($g_*$ jumps), (ii) photon/neutrino free-streaming drag epochs where momentum damping is algebraic ($-\alpha_D \mathbf{u}$) rather than Laplacian ($\nu \nabla^2 \mathbf{u}$), and (iii) the non-relativistic Spitzer regime ($\eta_{\mathrm{phys}} \propto T^{-3/2}\ln\Lambda$). Note also that relativistic compressibility, finite Alfvén speed ($v_A \lesssim c/\sqrt{3}$), and chiral/pair-plasma effects are absent from `solve.cpp`.

---

## 4. Empirical `(S, P_m)` Scaling Regressions on 16 Single-Seed `256^3` Runs *(formerly Theorem 3)*

Using exact 80-dps `python-flint` `arb_mat` normal equations and exact regularized-incomplete-beta `F`- and `t`-distribution CDFs (`arb.beta_lower`, cross-checked against closed-form $F_{2, d_2}$ survival to $< 10^{-70}$ and Cauchy $t_1$ to $< 10^{-75}$), we fit $\ln(\tau_E/\tau_A) = \ln C + \alpha \ln S + \beta \ln(1 + P_m)$ (plus the unshifted $P_m$ comparison and pure Ohmic counterpart $\tau_E^{\mathrm{Ohm}}/\tau_A = (E_B/\epsilon_B)/\tau_A$) across the full 16-shard single-seed dataset, resolution-filtered subsets (defined in Proposition 3 via $k_{\mathrm{SP},60} = (2\pi/\ell_B) S^{1/2}(1+P_m)^{-1/4} \le k_{\mathrm{dealias}} = 256/3$ and $f_{\mathrm{tail}} = \sum_{k=70}^{85} k^2 E_B(k) / \sum_{k=1}^{85} k^2 E_B(k) \le 0.01$), and the low-residual-helicity subset $|\sigma_M^{\mathrm{true}}(60)| < 0.10$ ($n = 8$, since $8/16$ shards exceed $|\sigma_M^{\mathrm{true}}(60)| > 0.10$):

| Subset (observable, $P_m$ regressor) | $n$ | $C$ | $\alpha$ | $\beta$ | $R^2$ | $F(\frac{1}{2},\frac{1}{4})$ | $p(\frac{1}{2},\frac{1}{4})$ | $F(\frac{1}{2},\frac{1}{2})$ ($p$) | $F(\frac{1}{4},0)$ ($p$) |
| --- | ---: | --- | --- | --- | --- | ---: | ---: | --- | --- |
| All 16 ($\tau_E/\tau_A$, $1+P_m$) | 16 | `[0.0545, 0.0546]` | `0.4597 ± 0.0349` | `0.1783 ± 0.0351` | `0.97910` | `9.16` | `0.0033` | `103.46` (`1.04e-08`) | `108.9` (`7.57e-09`) |
| All 16 ($\tau_E/\tau_A$, $P_m$) | 16 | `[0.0604, 0.0605]` | `0.4599 ± 0.0361` | `0.1494 ± 0.0307` | `0.97795` | `18.02` | `0.00018` | `156.85` (`7.92e-10`) | `102.9` (`1.07e-08`) |
| $k_{\mathrm{SP},60}\le k_{\mathrm{dealias}}$ ($\tau_E/\tau_A$, $1+P_m$) | 12 | `[0.0349, 0.0350]` | `0.5422 ± 0.0283` | `0.1622 ± 0.0238` | `0.99149` | `7.63` | `0.0116` | `156.80` (`1.01e-07`) | `220.1` (`2.28e-08`) |
| $f_{\mathrm{tail}}\le 0.01$ ($\tau_E/\tau_A$, $1+P_m$) | 11 | `[0.0316, 0.0317]` | `0.5620 ± 0.0254` | `0.1580 ± 0.0201` | `0.99410` | `10.76` | `0.0054` | `209.97` (`1.22e-07`) | `293.3` (`3.28e-08`) |
| All 16 ($\tau_E^{\mathrm{Ohm}}/\tau_A$, $1+P_m$) | 16 | `[0.0378, 0.0379]` | `0.5572 ± 0.0224` | `0.2061 ± 0.0225` | `0.99392` | `3.28` | `0.0703` | `132.71` (`2.24e-09`) | `466.5` (`7.89e-13`) |
| $k_{\mathrm{SP},60}\le k_{\mathrm{dealias}}$ ($\tau_E^{\mathrm{Ohm}}/\tau_A$, $1+P_m$) | 12 | `[0.0293, 0.0294]` | `0.6040 ± 0.0249` | `0.1989 ± 0.0210` | `0.99492` | `8.85` | `0.0075` | `129.47` (`2.33e-07`) | `422.3` (`1.27e-09`) |
| $|\sigma_M^{\mathrm{true}}(60)|<0.10$ ($\tau_E/\tau_A$, $1+P_m$) | 8 | `[0.0493, 0.0494]` | `0.4697 ± 0.0434` | `0.1956 ± 0.0492` | `0.98560` | `2.46` | `0.1801` | `40.03` (`8.38e-04`) | `61.4` (`3.03e-04`) |
| $|\sigma_M^{\mathrm{true}}(60)|<0.10$ ($\tau_E^{\mathrm{Ohm}}/\tau_A$, $1+P_m$) | 8 | `[0.0324, 0.0325]` | `0.5777 ± 0.0301` | `0.2123 ± 0.0342` | `0.99510` | `3.66` | `0.1048` | `43.75` (`6.79e-04`) | `222.1` (`1.31e-05`) |

*(All `lo <= x <= hi` outward-rounded `arb` brackets are reported verbatim in `check_output.txt`. Error bars reflect single-seed cross-point residual scatter, not ensemble variance.)*

**Interaction test: $\ln(\tau) = \ln C + \alpha \ln S + \beta \ln(1 + P_m) + \gamma \ln S\,\ln(1 + P_m)$.**

| Subset (observable) | $n$ | $\gamma$ | $\mathrm{SE}(\gamma)$ | $t$ | two-sided $p$ | $R^2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All 16 ($\tau_E/\tau_A$) | 16 | `-0.0475` | `0.0173` | `-2.751` | `0.0176` | `0.98718` |
| $k_{\mathrm{SP},60}\le k_{\mathrm{dealias}}$ ($\tau_E/\tau_A$) | 12 | `-0.0145` | `0.0233` | `-0.622` | `0.5514` | `0.99188` |
| All 16 ($\tau_E^{\mathrm{Ohm}}/\tau_A$) | 16 | `-0.0369` | `0.0093` | `-3.958` | `0.0019` | `0.99736` |
| $k_{\mathrm{SP},60}\le k_{\mathrm{dealias}}$ ($\tau_E^{\mathrm{Ohm}}/\tau_A$) | 12 | `-0.0386` | `0.0159` | `-2.422` | `0.0417` | `0.99707` |

**Key empirical findings and statistical caveats:**

1. **Exact `(1/2, 1/4)` Sweet–Parker hypothesis tests.** Exact $F_{2, n-3}(0.5, 0.25)$ **rejects** pure $(\alpha, \beta) = (1/2, 1/4)$ at the 5% level for all-16 $\tau_E/\tau_A$ ($p = 0.0033$), $k_{\mathrm{SP}}$-resolved $n = 12$ $\tau_E/\tau_A$ ($p = 0.0116$), $f_{\mathrm{tail}} \le 0.01$ $n = 11$ $\tau_E/\tau_A$ ($p = 0.0054$), and $k_{\mathrm{SP}}$-resolved $n = 12$ Ohmic ($p = 0.0075$), while failing to reject on all-16 Ohmic ($p = 0.0703$) and the lower-power $|\sigma_M^{\mathrm{true}}(60)| < 0.10$ ($n = 8$) subset ($p = 0.1801$ for $\tau_E/\tau_A$, $p = 0.1048$ for Ohmic). Using unshifted $P_m$ rather than $1 + P_m$ is far worse ($F = 18.02$, $p = 0.00018$). Thus the dataset favors an *approximate* visco-resistive scaling with positive $P_m$ dependence ($\beta \approx 0.16$–$0.21$), **not** exact asymptotic equality with $(1/2, 1/4)$.
2. **Significant negative $\ln S\,\ln(1+P_m)$ interaction.** Across all 16 runs, the slope $\alpha$ decreases systematically with $P_m$: $\gamma = -0.0475 \pm 0.0173$ ($p = 0.0176$) for $\tau_E/\tau_A$ and $\gamma = -0.0369 \pm 0.0093$ ($p = 0.0019$) for $\tau_E^{\mathrm{Ohm}}/\tau_A$. Filtering to $k_{\mathrm{SP},60} \le k_{\mathrm{dealias}}$ ($n = 12$) removes the interaction in $\tau_E/\tau_A$ ($p = 0.5514$), consistent with task 15's high-$k$ dealiasing loss driving part of the drop, **but** a negative interaction persists in the resolved Ohmic fit ($\gamma = -0.0386 \pm 0.0159$, $p = 0.0417$), reflecting finite-$S$ / low-$\mathrm{Re}$ pre-asymptotic corrections and/or a non-separable $(S, P_m)$ dependence.
3. **Collapse of the Ohmic prefactor and rejection of $P_m$-independent $S^{1/4}$ *within this parameter range*.** Across all 15 runs with $S_{\mathrm{late}} \ge 140$, the compensated Ohmic ratio $c_{\mathrm{SP}}^{\mathrm{Ohm}} := (\tau_E^{\mathrm{Ohm}}/\tau_A) / [S^{1/2}(1+P_m)^{1/4}]$ spans `[0.0450, 0.0559]`. Within this finite-$S$, low-$\mathrm{Re}$, high-$P_m$ grid, $(0, 0)$, $(1, 0)$, $(1/2, 1/2)$, and $P_m$-independent $(1/4, 0)$ ($F = 61.4$–$466.5$, all $p \le 3.03 \times 10^{-4}$) are decisively excluded by the data.
4. **Comparison with Brandenburg, Neronov & Vazza (2024, `arXiv:2401.08569`, BNV24) in matching `2π` units.** Because BNV24 (Sec. 2, consistent with `arXiv:2206.07513` and `arXiv:1404.2238`) defines $\xi_M = \langle k^{-1}\rangle$ and $\tau = C_M \xi_M / v_A$ — a factor of **`2π`** (not $8/3$) relative to `solve.cpp`'s $\ell_B = 2\pi\langle k^{-1}\rangle$ — direct comparison requires converting $S_{2\pi} = 2\pi\,\mathrm{Lu}$ and $C_M = 2\pi(\tau_E/\tau_A)$:
   - **Different `(S, Re, P_m)` regimes:** BNV24's Table 1 3D runs (`M0`–`M5`, $1024^3$–$2048^3$) span $\mathrm{Lu} \in [386, 5830]$, i.e., $S_{2\pi} \in [2425.3, 36631.0]$ (`[2425, 36631]`), $P_m \in \{1, 2, 5, 10\}$, and $\mathrm{Re}_{2\pi} = \mathrm{Lu}/P_m \in [386.0, 1177.0]$. By contrast, our `PC-5818` `256^3` matrix spans $S_{\mathrm{late}} \in [49.2, 7861.9]$ ($\mathrm{Lu}_{2\pi} \in [7.8, 1251.3]$), $P_m \in \{1, 4, 16, 64\}$, and $\mathrm{Re}_{\mathrm{late}} \in [14.2, 810.1]$ ($\mathrm{Re}_{2\pi} \in [2.3, 128.9]$, dropping as low as $\mathrm{Re}_{\mathrm{late}} = 14.2, 23.6, 32.4$ on tasks 12, 8, 13).
   - **Smooth cross-study connection:** Converting our highest-$\mathrm{Re}$ $P_m = 1$ run (task 3, $S_{\mathrm{late}} = 810.1$, $\tau_E/\tau_A = 1.514$) gives $\mathrm{Lu}_{2\pi} = 128.9$ (`[128.93, 128.94]`) and $C_M = 9.51$ (`[9.510, 9.511]`). Connecting task 3 directly to BNV24's lowest-$\mathrm{Lu}$ $P_m = 1$ run (`M5`: $\mathrm{Lu} = 386$, $C_M = 14.5$) yields a log-log slope of **`0.3846`** (`[0.3846, 0.3847]`, i.e., `~0.384`–`0.385`), while BNV24's own $P_m = 2$ pair (`M4`: $\mathrm{Lu} = 823, C_M = 20.1$ to `M2`: $\mathrm{Lu} = 2354, C_M = 26.2$) flattens to **`0.2522`** (`[0.2521, 0.2522]`). Thus our dataset excludes a $P_m$-independent $S^{1/4}$ scaling **in the lower-$S$, lower-$\mathrm{Re}$, higher-$P_m$ pre-plasmoid regime probed here**, rather than contradicting BNV24's higher-$S$, higher-$\mathrm{Re}$, lower-$P_m$ $S^{1/4}$ scaling.
5. **Other relevant recent literature.** Zhang & Brandenburg (2026, *ApJ* **997**, 308, `arXiv:2509.21141`) study forced **helical** inverse cascades (reporting $C_H$–$\mathrm{Lu}$ exponents of $1$ and $2/3$), a distinct physical problem from decaying non-helical turbulence. For the $P_m$ dependence across the Sweet–Parker to plasmoid transition, see Kumar & Brandenburg (2026, *J. Plasma Phys.* **92**, E158, `arXiv:2605.18946`), discussed in Section 5.

---

## 5. Proposition 3 — Visco-Resistive Sheet Scaling, Limiting-Order Non-Commutativity, and Grid-Resolution Floor *(formerly Theorem 4)*

**Prior work.** The visco-resistive Sweet–Parker scalings are due to **Park, Monticello & White (1984, PMW84)**; the plasmoid onset growth rate is due to **Loureiro, Schekochihin & Uzdensky (2013, LSU13)**; the marginal secondary-sheet plateau follows **Uzdensky, Loureiro & Schekochihin (2010, ULS10)**, Comisso, Grasso & Waelbroeck (2015, CGW15), and **Hosking & Schekochihin (2023, *Nat. Commun.* **14**, 7523, `arXiv:2203.03573`, Eqs. 14–15)**. Here we verify their equivalence symbolically and derive the exact $P_m$-independent `2/3`-dealiased grid floor at plasmoid onset together with the $k_{\mathrm{SP},60}$ dissipation-tail ordering on our 16 shards.

**Derivation (verified symbolically in `verify.py`).** From PMW84, mass conservation ($u_i L = u_o \delta$), Ohm's law ($u_i = \eta_m / \delta$), and along-sheet momentum balance ($v_A^2 / L = u_o^2 / L + \nu u_o / \delta^2$, with $\nu = P_m \eta_m$) yield $u_o = \eta_m L / \delta^2$ and $v_A^2 / L = \eta_m^2 (1 + P_m) L / \delta^4$, hence:

$$\frac{\delta_{\mathrm{SP}}}{L} = S^{-1/2}(1 + P_m)^{1/4}, \qquad \frac{u_o}{v_A} = (1 + P_m)^{-1/2}, \qquad \frac{u_i}{v_A} = S^{-1/2}(1 + P_m)^{-1/4}, \qquad \frac{\tau_E^{\mathrm{SP}}}{\tau_A} = S^{1/2}(1 + P_m)^{1/4}.$$

Combining with LSU13's linear plasmoid growth rate $\gamma_{\max} (L/v_A) \sim S^{1/4}(1 + P_m)^{-5/8}$ and outflow advection time $\tau_{\mathrm{out}} = L/u_o = (L/v_A)(1 + P_m)^{1/2}$ gives $\gamma_{\max}\tau_{\mathrm{out}} \sim S^{1/4}(1 + P_m)^{-1/8}$. Setting $\gamma_{\max}\tau_{\mathrm{out}} \sim S_{c,0}^{1/4}$ ($S_{c,0} \approx 10^4$) gives:

$$S_c(P_m) \sim S_{c,0}(1 + P_m)^{1/2}, \qquad \frac{\tau_E^{\mathrm{pl}}}{\tau_A} \sim S_{c,0}^{1/2}(1 + P_m)^{1/2} \quad (S \gg S_c(P_m)).$$

This is algebraically identical to **Hosking & Schekochihin (2023, Eqs. 14–15)**: writing the outflow-based Lundquist number $S_{\mathrm{HS}} := v_A \lambda_B / [\eta_m (1 + P_m)^{1/2}] = S (1 + P_m)^{-1/2}$, their Eq. (14) gives $\tau_{\mathrm{rec}} = (1 + P_m)^{1/2} \min\{S_{\mathrm{HS}}^{1/2}, S_{c,0}^{1/2}\} \lambda_B / v_A$, matching $\min\{S^{1/2}(1+P_m)^{1/4}, S_{c,0}^{1/2}(1+P_m)^{1/2}\}\tau_A$.

**Plasmoid-regime $P_m$ dependence — Kumar & Brandenburg (2026).** Direct 2D MHD simulations of two coalescing magnetic islands by **Kumar & Brandenburg (2026, *J. Plasma Phys.* **92**, E158, `doi:10.1017/S0022377826102566`, `arXiv:2605.18946`)** directly test this transition:
- Below plasmoid onset (laminar Sweet–Parker sheets, $S = 40{,}000$), fitting $V_{\mathrm{rec}} S^{1/2} = V_0(1 + P_m/P_{m,0})^\alpha$ yields $V_0 = 1.97$, $P_{m,0} = 8.0$, and $\alpha = -0.23$, confirming PMW84's $\alpha = -0.25$ (consistent in sign with our pre-plasmoid $\beta \approx 0.16$–$0.21$).
- In the fully plasmoid-mediated regime, fitting $V_{\mathrm{rec}} = V_0(1 + P_m)^\alpha$ gives **$\alpha = -0.107$** with 68% confidence interval **`[-0.241, 0.018]`** ($\Delta\chi^2 < 1$), fully consistent with $P_m$-independent reconnection ($\alpha = 0$), whereas the Taylor-problem marginal-secondary-sheet scaling $\alpha = -1/2$ (CGW15 / HS23 Eq. 14) is disfavored at $\Delta\chi^2 = 5.68$.
This highlights a central open question of `PC-5818`: whether 3D decaying non-helical turbulence at $S \gg S_c(P_m)$ exhibits the steep $(1+P_m)^{1/2}$ plateau of HS23/CGW15, an intermediate $(1+P_m)^{1/4}$ scaling, or the weak near-$P_m^0$ scaling seen in Kumar & Brandenburg's (2026) coalescing-island plasmoid regime.

**Limiting-order non-commutativity (explicitly requested by `PC-5818`).**
- **Order A ($\lim_{P_m \to \infty}$ at fixed $S$):** $S_c(P_m) \to \infty$ overtakes $S$, suppressing plasmoids and driving the flow into laminar visco-resistive Sweet–Parker ($\tau_E/\tau_A \sim S^{1/2} P_m^{1/4} \to \infty$) and eventually Stokes flow ($\mathrm{Re} = S/P_m \to 0$).
- **Order B ($\lim_{S \to \infty}$ at fixed $P_m \gg 1$):** Once $S \gg S_c(P_m)$, plasmoids activate and saturate at an $S$-independent plateau whose $P_m$ exponent remains contested ($\sim (1+P_m)^{1/2}$ in HS23/CGW15 vs $\alpha = -0.107$, 68% CI `[-0.241, 0.018]` in Kumar & Brandenburg 2026, while whether 3D turbulent current sheets stay locally sub-critical, Anandavijayan & Bhat 2026; Hew et al. 2026, also remains open).
- **Cosmological diagonal limit:** In the radiation era, $S \gg P_m^{1/2} \gg 1$ and $\mathrm{Re} = S/P_m \gg 1$ are both required to enter the plasmoid-mediated turbulent regime.

**Empirical resolution check and minimum grid-size floor.** Defining $k_{\mathrm{SP}} := (2\pi / \ell_B) S^{1/2}(1+P_m)^{-1/4}$:
1. Across all 16 `PC-5818` shards, $k_{\mathrm{SP},60}$ achieves **exact monotonic rank correlation** with the actual high-$k$ Ohmic dissipation tail fraction $f_{\mathrm{tail}} = \sum_{k=70}^{85} k^2 E_B(k) / \sum_{k=1}^{85} k^2 E_B(k)$:
   $$\rho_s(k_{\mathrm{SP},60}, f_{\mathrm{tail}}) = 1.000000 \quad (\text{all 16 and } f_{\mathrm{tail}} > 10^{-6}, n=12),$$
   strictly outperforming naive Kolmogorov $k_\eta = (\epsilon_B/\eta_m^3)^{1/4}$ ($\rho_s = 0.920588$ all 16; $\rho_s = 0.839161$ for $n=12$).
2. For a $2/3$-dealiased box with $\ell_B = L_{\mathrm{box}}/4$ ($k_{\mathrm{eff}} = 4$), resolving $k_{\mathrm{SP}} \le N/3$ requires $N \ge 12 S^{1/2}(1+P_m)^{-1/4}$. At plasmoid onset $S = S_c(P_m) = 10^4 (1+P_m)^{1/2}$, the factors $(1+P_m)^{\pm 1/4}$ cancel identically, giving the **$P_m$-independent floor**:
   $$N_{\min}^{(1\times)} = 1{,}200 \quad (1\text{ mode per }\delta_{\mathrm{SP}}), \qquad N_{\min}^{(4\times)} = 4{,}800 \quad (4\text{ modes per }\delta_{\mathrm{SP}}),$$
   with $S_c(1) \in [14142.13, 14142.14]$ and $S_c(64) \in [80622.57, 80622.58]$. At early-Universe parameters $(S, P_m) = (10^{12}, 10^6)$, even $1\times$ Sweet–Parker resolution requires $N_{\min}^{(1\times)} \in [379473.2, 379473.3]$. Thus `N = 256` (`k_dealias = 85.33`) cannot resolve the plasmoid onset for any $P_m \ge 1$.

---

## 6. Lemma 1 — Residual-Helicity Amplification Crossover Time *(formerly Theorem 5)*

**Prior work.** Growth of fractional magnetic helicity during non-helical decay and eventual crossover to helical dominance was derived by **Banerjee & Jedamzik (2004, BJ04)** and quantified under Hosking decay by **Hosking & Schekochihin (2021, `arXiv:2012.01393`, Sec. IV.1)** ($\sigma B^2 L = \sigma_0 B_0^2 L_0$, $\sigma \sim \sigma_0 (B/B_0)^{-6/5} \sim \sigma_0 (L/L_0)^{3/2}$, transitioning at $B \sim B_0 \sigma_0^{5/6}$, $L \sim L_0 \sigma_0^{-2/3}$). Here we convert that crossover into explicit elapsed-time factors $t_{\mathrm{hel}}/t_0$ for $\alpha \in \{0, 1/2, 1\}$ with certified `arb` enclosures.

**Statement.** Under self-similar non-helical decay ($E_B \propto t^{-p_E}$, $\ell_B \propto t^{p_\ell}$, $p_E > p_\ell$) with approximately conserved nonzero residual helicity $H_M(t) \approx H_M(t_0) \ne 0$, the exact fractional helicity from Proposition 1 grows as
$$|\sigma_M^{\mathrm{true}}(t)| = \frac{\pi |H_M(t_0)|}{\ell_B(t) E_B(t)} \approx |\sigma_M^{\mathrm{true}}(t_0)| \left(\frac{t}{t_0}\right)^{p_E - p_\ell},$$
reaching $|\sigma_M^{\mathrm{true}}| = 1$ (and helical dominance before then) at
$$\frac{t_{\mathrm{hel}}}{t_0} = |\sigma_M^{\mathrm{true}}(t_0)|^{-1/(p_E - p_\ell)}.$$

Certified `arb` crossover factors at $|\sigma_M^{\mathrm{true}}(t_0)| = 10^{-2}$ for Hosking decay ($a=2, b=5$):
- Fast reconnection ($\alpha = 0$, $p_E - p_\ell = 2/3$): $t_{\mathrm{hel}}/t_0 \in [999.999, 1000.001]$ (exact $10^3$).
- Sweet–Parker ($\alpha = 1/2$, $p_E - p_\ell = 12/17$): $t_{\mathrm{hel}}/t_0 \in [681.292, 681.293]$.
- Purely resistive ($\alpha = 1$, $p_E - p_\ell = 3/4$): $t_{\mathrm{hel}}/t_0 \in [464.158, 464.159]$.

In our `PC-5818` shards, because `solve.cpp` under-reported $\sigma_M$ by $2\pi$, the true fractional helicity at $t = 60$ reaches $|\sigma_M^{\mathrm{true}}| = 0.2019$ (task 8) and $0.1936$ (task 14), with $8/16$ shards exceeding $|\sigma_M^{\mathrm{true}}(60)| > 0.10$, far larger than the naive $0.0321$ and $0.0308$ code values — a critical finite-volume contaminant that motivates the $|\sigma_M^{\mathrm{true}}(60)| < 0.10$ ($n = 8$) sensitivity check in Section 4.

---

## 7. Complete Forensic Audit of `solve.cpp` and All 16 Shards

All 16 shards (`data/results_0.json.gz`–`data/results_15.json.gz`, `953,660` B raw / `316,329` B deterministic `gzip -9 -n`) ran to $t_{\mathrm{final}} = 60.0$ with `hit_wall_limit = false`, distinct seeds `581800`–`581815`, `121` snapshots, and `129`-bin shell spectra (`k > 85` identically `0`). Maximum internal consistency residuals across all 16 shards: Parseval `|sum(E_B,0) - E_B(0)| <= 2.85e-11`, `|sum(E_B,60) - E_B(60)| <= 5.82e-13`, `|sum(E_u,60) - E_u(60)| <= 4.27e-14`, finite-difference `tau_E/tau_A <= 4.27e-07`, `|Re - S/P_m| < 1e-4`, `exponent_p_E <= 6.37e-10`, `exponent_p_l <= 2.04e-10`, `exponent_p_IH <= 5.35e-10`.

| Task | Seed | $P_m$ | $\eta_m$ | $\nu$ | $S_{\mathrm{late}}$ | $\mathrm{Re}_{\mathrm{late}}$ | $\tau_E/\tau_A$ | $\tau_E^{\mathrm{Ohm}}/\tau_A$ | $f_{\mathrm{ohm}}$ | $p_E$ | $p_\ell$ | $p_S$ | $p_{I_H}$ | $k_{\eta,60}$ | $k_{\mathrm{SP},60}$ | $f_{\mathrm{tail}}$ | $\sigma_{M,60}^{\mathrm{true}}$ | $\ell_B/L$ | $\mathrm{bal}_{\mathrm{all}}$ | $\mathrm{bal}_{30\text{–}60}^{\mathrm{pl}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 581800 | 1 | 1.6e-03 | 1.60e-03 | 49.2 | 49.2 | 0.298 ± 0.015 | 0.316 | 0.676 | 1.639 | 0.355 | -0.464 | -2.259 | 6.4 | 11.6 | 0.0000 | +0.0345 | 0.469 | +0.0385 | -0.00000 |
| 1 | 581801 | 1 | 8.0e-04 | 8.00e-04 | 148.1 | 148.1 | 0.646 ± 0.015 | 0.738 | 0.687 | 1.398 | 0.368 | -0.331 | -1.254 | 13.4 | 22.8 | 0.0000 | +0.0309 | 0.426 | +0.0070 | -0.00000 |
| 2 | 581802 | 1 | 4.0e-04 | 4.00e-04 | 361.0 | 361.0 | 1.028 ± 0.004 | 1.196 | 0.683 | 1.281 | 0.392 | -0.249 | -1.176 | 25.6 | 39.1 | 0.0000 | -0.0071 | 0.393 | -0.0068 | +0.00000 |
| 3 | 581803 | 1 | 2.0e-04 | 2.00e-04 | 810.1 | 810.1 | 1.514 ± 0.049 | 1.892 | 0.679 | 1.247 | 0.377 | -0.246 | -1.218 | 47.6 | 66.6 | 0.0044 | -0.1279 | 0.344 | -0.0067 | -0.00001 |
| 4 | 581804 | 4 | 8.0e-04 | 3.20e-03 | 155.1 | 38.8 | 0.648 ± 0.001 | 0.838 | 0.665 | 1.363 | 0.419 | -0.263 | -1.518 | 12.9 | 17.8 | 0.0000 | +0.1459 | 0.448 | +0.1044 | -0.00000 |
| 5 | 581805 | 4 | 4.0e-04 | 1.60e-03 | 365.5 | 91.4 | 1.129 ± 0.036 | 1.550 | 0.652 | 1.304 | 0.371 | -0.281 | -1.249 | 25.5 | 32.9 | 0.0000 | -0.1664 | 0.372 | +0.0460 | -0.00001 |
| 6 | 581806 | 4 | 2.0e-04 | 8.00e-04 | 854.3 | 213.6 | 1.678 ± 0.031 | 2.373 | 0.629 | 1.165 | 0.353 | -0.229 | -0.960 | 46.5 | 54.5 | 0.0010 | +0.0530 | 0.345 | +0.0122 | -0.00002 |
| 7 | 581807 | 4 | 1.0e-04 | 4.00e-04 | 1789.2 | 447.3 | 2.169 ± 0.033 | 3.284 | 0.586 | 1.128 | 0.383 | -0.181 | -0.861 | 82.2 | 85.6 | 0.0258 | +0.0356 | 0.322 | +0.0018 | -0.00003 |
| 8 | 581808 | 16 | 4.0e-04 | 6.40e-03 | 378.3 | 23.6 | 1.454 ± 0.027 | 1.991 | 0.701 | 1.320 | 0.355 | -0.305 | -1.335 | 27.6 | 27.7 | 0.0000 | -0.2019 | 0.330 | +0.1813 | -0.00005 |
| 9 | 581809 | 16 | 2.0e-04 | 3.20e-03 | 847.0 | 52.9 | 2.182 ± 0.031 | 3.168 | 0.667 | 1.227 | 0.392 | -0.222 | -0.855 | 50.1 | 46.2 | 0.0002 | +0.1534 | 0.300 | +0.1093 | -0.00013 |
| 10 | 581810 | 16 | 1.0e-04 | 1.60e-03 | 1825.9 | 114.1 | 2.871 ± 0.039 | 4.452 | 0.622 | 1.118 | 0.348 | -0.211 | -0.698 | 88.1 | 72.7 | 0.0129 | +0.0632 | 0.280 | +0.0486 | -0.00022 |
| 11 | 581811 | 16 | 5.0e-05 | 8.00e-04 | 3951.4 | 247.0 | 3.772 ± 0.068 | 6.679 | 0.534 | 0.926 | 0.327 | -0.136 | -0.569 | 147.3 | 109.4 | 0.0809 | -0.0665 | 0.277 | +0.0157 | -0.00021 |
| 12 | 581812 | 64 | 2.0e-04 | 1.28e-02 | 910.8 | 14.2 | 2.969 ± 0.102 | 4.220 | 0.699 | 1.252 | 0.367 | -0.259 | -1.084 | 56.5 | 39.0 | 0.0000 | -0.0280 | 0.261 | +0.2560 | -0.00075 |
| 13 | 581813 | 64 | 1.0e-04 | 6.40e-03 | 2071.6 | 32.4 | 4.313 ± 0.014 | 6.412 | 0.666 | 1.079 | 0.400 | -0.139 | -0.577 | 99.3 | 62.2 | 0.0041 | +0.1581 | 0.252 | +0.1883 | -0.00124 |
| 14 | 581814 | 64 | 5.0e-05 | 3.20e-03 | 4100.5 | 64.1 | 5.387 ± 0.071 | 8.824 | 0.602 | 0.953 | 0.339 | -0.138 | -0.517 | 165.3 | 94.4 | 0.0481 | +0.1936 | 0.234 | +0.1099 | -0.00129 |
| 15 | 581815 | 64 | 2.5e-05 | 1.60e-03 | 7861.9 | 122.8 | 5.422 ± 0.112 | 11.766 | 0.452 | 0.893 | 0.307 | -0.140 | -0.405 | 254.6 | 131.0 | 0.1470 | +0.1012 | 0.233 | +0.0493 | -0.00098 |

**Seven concrete audit findings / caveats documented honestly:**
1. **`sigma_M` `2π` under-reporting bug** (`solve.cpp` line 644): true $|\sigma_M|$ is up to `0.2019` (task 8) and `0.1936` (task 14), not `0.0321` / `0.0308`, and `8/16` shards exceed $|\sigma_M^{\mathrm{true}}(60)| > 0.10$.
2. **Low late-time kinetic Reynolds numbers:** $\mathrm{Re}_{\mathrm{late}} = S_{\mathrm{late}}/P_m$ ranges over `[14.2, 810.1]` ($\mathrm{Re}_{2\pi} \in [2.3, 128.9]$), dropping to `14.2`, `23.6`, and `32.4` on tasks 12, 8, and 13 — far below the high-$\mathrm{Re}$ regime of BNV24 Table 1 ($\mathrm{Re}_{2\pi} \in [386, 1177]$).
3. **Integral-scale convention factors (`2π` vs `8/3`):** `solve.cpp` uses $\ell_B = 2\pi\langle k^{-1}\rangle$, which is `2π` times BNV24/ZSB22/BKT15's $\xi_M = \langle k^{-1}\rangle$ (so task 15 `S_late = 7,861.9` corresponds to `Lu_2pi = 1,251.3`, and task 3 `S_late = 810.1` corresponds to `Lu_2pi = 128.9, C_M = 9.51`), and `8/3` times the distinct $(3\pi/4)\langle k^{-1}\rangle$ convention (`S_3pi4 = 2,948.2` on task 15).
4. **Full-interval `[0, 60]` energy balance deficit up to `25.6%`** (task 12): traced entirely to coarse `dt_diag = 0.5` trapezoidal sampling across the initial viscous spike on `[0, 0.5]` (`+28.47%` on task 12, where $\nu k_p^2 = 1.84$ gives decay time $0.54$). On `[30, 60]`, total energy conservation holds to `|bal_30_60| <= 0.00136` (trapezoid) and `<= 0.00129` (piecewise power-law), with the small negative residual scaling with $\nu$ from the `O(dt^2)` integrating-factor Heun operator on stiff viscous modes.
5. **Early and late resolution limits:** Every run (`16/16`) exceeds `k_dealias = 85.33` in naive $k_\eta$ during the early transient (`k_eta_max` in `[91.6, 956.9]`). At `t = 60`, `5/16` runs exceed `k_dealias` in `k_eta` (tasks 10, 11, 13–15) and `4/16` exceed `k_dealias` in `k_SP` (tasks 7, 11, 14, 15, with `f_tail = 0.0258, 0.0809, 0.0481, 0.1470`). Peak intermittency `J_max / J_rms` peaks at `15.02` (task 13, resolved) and softens on under-resolved tasks 7, 11, 14 (`10.72, 12.86, 11.43`).
6. **Finite-box confinement and Hosking estimator breakdown:** At `t = 60`, `l_B / L_box in [0.233, 0.469]` (`k_peak = 2`–`4`), so `k <= 2.2` no longer satisfies $k\ell_B \ll 1$: `I_H(k<=1)/I_H(k<=3.5)` jumps to `[1.585, 9.805]`, and `I_H(k<=2.2)` decays steeply with `p_IH in [-2.259, -0.405]` (steepening further from `k<=1` to `k<=3.5` on nearly every run). Thus `PC-5818` shards cannot test asymptotic $I_H$ conservation in the sense of Zhou, Sharma & Brandenburg (2022) or Hew et al. (2026).
7. **Single realization per grid point & incompressible non-relativistic model:** Only one random seed was run per $(P_m, \eta_m)$ point, so regression standard errors reflect scatter across parameter points rather than ensemble variance.

---

## 8. What Remains Open

`PC-5818` remains **open**. Settling the asymptotic decay law in the early-Universe regime ($S \sim 10^{12}$–$10^{16}$, $P_m \gg 1$) requires: (i) simulations well above $S_c(P_m) \sim 10^4 (1+P_m)^{1/2}$ resolving $\delta_{\mathrm{SP}}$ ($N \gtrsim 1200$–$4800^3$ at onset, far larger asymptotically), (ii) reconciling the strong $(1+P_m)^{1/2}$ marginal-sheet prediction (CGW15; HS23 Eq. 14) against the weak plasmoid $P_m$ scaling of Kumar & Brandenburg (2026, $\alpha = -0.107$, 68% CI `[-0.241, 0.018]`) and the higher-$\mathrm{Re}$ $S^{1/4}$ scaling of BNV24 in 3D turbulent decay, (iii) resolving the tension between Hosking-integral conservation (Hew et al. 2026) and anastrophy constraints (Anandavijayan & Bhat 2026) with large scale separation $L_{\mathrm{box}}/\ell_B \gg 10$ and negligible true $|\sigma_M^{\mathrm{true}}| \ll 10^{-3}$, and (iv) incorporating radiation-era relativistic plasma transport, drag epochs, and $g_*$ transitions.

---

## 9. Verified References

1. K. Jedamzik, L. Pogosian, and T. Abel, *Hints of primordial magnetic fields at recombination and implications for the Hubble tension*, *Nat. Astron.* **10**, 317–324 (2026), [`doi:10.1038/s41550-025-02737-x`](https://doi.org/10.1038/s41550-025-02737-x), [`arXiv:2503.09599`](https://arxiv.org/abs/2503.09599).
2. C. Anandavijayan and P. Bhat, *Spectral Evolution and Current Sheet Analysis as Probes of Reconnection-Mediated Decay in Magnetically Dominated Turbulence*, [`arXiv:2601.17955`](https://arxiv.org/abs/2601.17955) (2026).
3. J. K. J. Hew, D. N. Hosking, C. Federrath, J. R. Beattie, and N. Kriel, *Conservation of magnetic-helicity fluctuations due to spatial decorrelation of fluxes in decaying MHD turbulence*, *J. Plasma Phys.* **92**, E38 (2026), [`doi:10.1017/S0022377826101275`](https://doi.org/10.1017/S0022377826101275), [`arXiv:2511.09543`](https://arxiv.org/abs/2511.09543).
4. J. Zhang and A. Brandenburg, *Resistive Scaling in the Magnetic Helicity-Driven Inverse Cascade*, *Astrophys. J.* **997**, 308 (2026), [`doi:10.3847/1538-4357/ae31e6`](https://doi.org/10.3847/1538-4357/ae31e6), [`arXiv:2509.21141`](https://arxiv.org/abs/2509.21141).
5. A. Brandenburg, A. Neronov, and F. Vazza, *Resistively controlled primordial magnetic turbulence decay*, *Astron. Astrophys.* **687**, A186 (2024), [`doi:10.1051/0004-6361/202449267`](https://doi.org/10.1051/0004-6361/202449267), [`arXiv:2401.08569`](https://arxiv.org/abs/2401.08569).
6. D. N. Hosking and A. A. Schekochihin, *Reconnection-Controlled Decay of Magnetohydrodynamic Turbulence and the Role of Invariants*, *Phys. Rev. X* **11**, 041005 (2021), [`doi:10.1103/PhysRevX.11.041005`](https://doi.org/10.1103/PhysRevX.11.041005), [`arXiv:2012.01393`](https://arxiv.org/abs/2012.01393).
7. D. N. Hosking and A. A. Schekochihin, *Cosmic-void observations reconciled with primordial magnetogenesis*, *Nat. Commun.* **14**, 7523 (2023), [`doi:10.1038/s41467-023-43258-3`](https://doi.org/10.1038/s41467-023-43258-3), [`arXiv:2203.03573`](https://arxiv.org/abs/2203.03573).
8. H. Zhou, R. Sharma, and A. Brandenburg, *Scaling of the Hosking integral in decaying magnetically-dominated turbulence*, *J. Plasma Phys.* **88**(6), 905880602 (2022), [`doi:10.1017/S002237782200109X`](https://doi.org/10.1017/S002237782200109X), [`arXiv:2206.07513`](https://arxiv.org/abs/2206.07513).
9. P. Bhat, M. Zhou, and N. F. Loureiro, *Inverse energy transfer in decaying, three-dimensional, non-helical magnetic turbulence due to magnetic reconnection*, *Mon. Not. R. Astron. Soc.* **501**, 3074–3087 (2021), [`doi:10.1093/mnras/staa3849`](https://doi.org/10.1093/mnras/staa3849).
10. A. Brandenburg, T. Kahniashvili, and A. G. Tevzadze, *Nonhelical Inverse Transfer of a Decaying Turbulent Magnetic Field*, *Phys. Rev. Lett.* **114**, 075001 (2015), [`doi:10.1103/PhysRevLett.114.075001`](https://doi.org/10.1103/PhysRevLett.114.075001), [`arXiv:1404.2238`](https://arxiv.org/abs/1404.2238).
11. W. Park, D. A. Monticello, and R. B. White, *Reconnection rates of magnetic fields including the effects of viscosity*, *Phys. Fluids* **27**, 137–149 (1984), [`doi:10.1063/1.864502`](https://doi.org/10.1063/1.864502).
12. N. F. Loureiro, A. A. Schekochihin, and D. A. Uzdensky, *Plasmoid and Kelvin-Helmholtz instabilities in Sweet-Parker current sheets*, *Phys. Rev. E* **87**, 013102 (2013), [`doi:10.1103/PhysRevE.87.013102`](https://doi.org/10.1103/PhysRevE.87.013102).
13. D. A. Uzdensky, N. F. Loureiro, and A. A. Schekochihin, *Fast Magnetic Reconnection in the Plasmoid-Dominated Regime*, *Phys. Rev. Lett.* **105**, 235002 (2010), [`doi:10.1103/PhysRevLett.105.235002`](https://doi.org/10.1103/PhysRevLett.105.235002).
14. R. Banerjee and K. Jedamzik, *Evolution of cosmic magnetic fields: From the very early Universe, to recombination, to the present*, *Phys. Rev. D* **70**, 123003 (2004), [`doi:10.1103/PhysRevD.70.123003`](https://doi.org/10.1103/PhysRevD.70.123003), [`arXiv:astro-ph/0410032`](https://arxiv.org/abs/astro-ph/0410032).
15. G. Baym and H. Heiselberg, *Electrical conductivity in the early universe*, *Phys. Rev. D* **56**, 5254–5259 (1997), [`doi:10.1103/PhysRevD.56.5254`](https://doi.org/10.1103/PhysRevD.56.5254), [`arXiv:astro-ph/9704214`](https://arxiv.org/abs/astro-ph/9704214).
16. P. Arnold, G. D. Moore, and L. G. Yaffe, *Transport coefficients in high temperature gauge theories: (I) Leading-log results*, *J. High Energy Phys.* **2000**(11), 001 (2000), [`doi:10.1088/1126-6708/2000/11/001`](https://doi.org/10.1088/1126-6708/2000/11/001), [`arXiv:hep-ph/0010177`](https://arxiv.org/abs/hep-ph/0010177).
17. V. Kumar and A. Brandenburg, *Magnetic Prandtl number dependence of plasmoid-mediated reconnection*, *J. Plasma Phys.* **92**, E158 (2026), [`doi:10.1017/S0022377826102566`](https://doi.org/10.1017/S0022377826102566), [`arXiv:2605.18946`](https://arxiv.org/abs/2605.18946).
