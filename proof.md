# Decay Timescale of Non-Helical Primordial MHD Turbulence: Certified Bounds, Scaling Analysis, and 16-Shard `256^3` DNS Audit (`PC-005818`)

## Status and Scope

This document presents a **partial result** toward **PC-5818** (`PC-005818`), *Decay timescale of non-helical primordial magnetohydrodynamic turbulence at early-Universe Lundquist numbers*. The open problem asks for the asymptotic scaling of $\tau_E / \tau_A = |d\ln E_B/dt|^{-1} / (\ell_B / v_A)$ and the resulting energy and integral-scale laws as functions of $S = v_A \ell_B / \eta_m$ and $P_m = \nu / \eta_m$ in the high-$S$, high-$P_m$ regime, together with the limiting order and radiation-era expansion and transport assumptions.

We establish:

1. **Five self-contained rigorous theorems** (Theorems 1–5), checked symbolically via `sympy` and with 80-digit outward-rounded `python-flint` `arb` intervals (`lo <= x <= hi`).
2. **A complete, lossless, forensic audit** of all 16 completed `256^3` 3D pseudospectral incompressible resistive-viscous MHD direct numerical simulations produced by the bundled `solve.cpp` (`953,660` B raw, `316,329` B deterministic `gzip -9 -n`, `121` snapshots and `129`-bin spectra per run, `P_m in {1, 4, 16, 64}`, `2.5e-5 <= eta_m <= 1.6e-3`).
3. **Explicit diagnosis of resolution, convention, helicity, and finite-volume limitations** showing why the dataset strongly supports visco-resistive Sweet–Parker scaling ($\tau_E / \tau_A \propto S^\alpha (1 + P_m)^\beta$ with $\alpha \in [0.5422, 0.5423] \pm 0.0283$, $\beta \in [0.1621, 0.1622] \pm 0.0238$ on the 12 resolved runs; $\alpha \in [0.5571, 0.5572] \pm 0.0224$, $\beta \in [0.2061, 0.2062] \pm 0.0226$ on the pure Ohmic timescale across all 16 runs) while ruling out $S^{1/4}$ $P_m$-independent scaling in this parameter range, **and** why `PC-5818` itself remains **open** for the ultra-high-$S$, ultra-high-$P_m$ plasmoid-dominated cosmological regime.

---

## 1. Governing Equations and Conventions (`solve.cpp`)

On the periodic cube $\mathbb{T}^3 = [0, 2\pi)^3$ ($L_{\mathrm{box}} = 2\pi$), `solve.cpp` evolves unit-density incompressible resistive-viscous MHD in rotational form:

$$\partial_t \mathbf{u} = \mathcal{P}(\mathbf{u} \times \boldsymbol{\omega} + \mathbf{J} \times \mathbf{B}) + \nu \nabla^2 \mathbf{u}, \qquad \partial_t \mathbf{B} = \nabla \times (\mathbf{u} \times \mathbf{B}) + \eta_m \nabla^2 \mathbf{B},$$

with $\nabla \cdot \mathbf{u} = \nabla \cdot \mathbf{B} = 0$, $\boldsymbol{\omega} = \nabla \times \mathbf{u}$, $\mathbf{J} = \nabla \times \mathbf{B}$, spherical $2/3$-rule dealiasing ($k_{\mathrm{dealias}} = N/3 = 256/3 \approx 85.33$), and integrating-factor RK2 (Heun) time stepping ($\mathrm{CFL} = 0.35$, default $\Delta t_{\max} = 0.05$ in `solve.cpp:185`; exact CLI `--dtmax` is not stored in shard JSONs).

The initial condition sets $\mathbf{u}(0) = 0$ and a solenoidal, Hermitian-symmetric, statistically non-helical Gaussian field with Batchelor-like spectrum $E_B(k) \propto k^4 \exp(-2(k/k_p)^2)$ at $k_p = 12$, normalized to $E_B(0) = 0.5$ ($v_A(0) = \sqrt{2 E_B(0)} = 1$). The FFT convention is $\mathbf{B}(\mathbf{x}) = \sum_{\mathbf{k}} \hat{\mathbf{B}}_{\mathbf{k}} e^{i\mathbf{k}\cdot\mathbf{x}}$, so Parseval's identity reads $E_B = \frac{1}{2}\sum_{\mathbf{k}} |\hat{\mathbf{B}}_{\mathbf{k}}|^2$ and $E_u = \frac{1}{2}\sum_{\mathbf{k}} |\hat{\mathbf{u}}_{\mathbf{k}}|^2$.

Diagnostics use:

- Ohmic and viscous dissipations: $\epsilon_B = \eta_m \sum_{\mathbf{k}} k^2 |\hat{\mathbf{B}}_{\mathbf{k}}|^2 = \eta_m \langle |\mathbf{J}|^2 \rangle$, $\epsilon_u = \nu \sum_{\mathbf{k}} k^2 |\hat{\mathbf{u}}_{\mathbf{k}}|^2 = \nu \langle |\boldsymbol{\omega}|^2 \rangle$.
- Integral scale (**wavelength convention**): $\ell_B = 2\pi \langle k^{-1} \rangle$, where $\langle k^{-1} \rangle = \frac{1}{E_B} \sum_{\mathbf{k} \ne 0} k^{-1} e_B(\mathbf{k})$ and $e_B(\mathbf{k}) = \frac{1}{2}|\hat{\mathbf{B}}_{\mathbf{k}}|^2$.
  Relative to the widely used Brandenburg convention $\ell_B^{(\mathrm{Br})} = \frac{3\pi}{4}\langle k^{-1}\rangle$,
  $$\ell_B = \frac{8}{3}\,\ell_B^{(\mathrm{Br})}, \qquad S = \frac{8}{3}\,S^{(\mathrm{Br})}, \qquad \tau_A = \frac{8}{3}\,\tau_A^{(\mathrm{Br})}, \qquad \frac{\tau_E}{\tau_A} = \frac{3}{8}\,\frac{\tau_E}{\tau_A^{(\mathrm{Br})}}.$$
  The exact conversion factor $8/3 \in [2.66666666, 2.66666667]$ is certified in `verify.py`.
- Coulomb-gauge vector potential $\hat{\mathbf{A}}_{\mathbf{k}} = i\mathbf{k}\times\hat{\mathbf{B}}_{\mathbf{k}}/k^2$ (satisfying $i\mathbf{k}\times\hat{\mathbf{A}}_{\mathbf{k}} = \hat{\mathbf{B}}_{\mathbf{k}}$) and magnetic helicity $H_M = \sum_{\mathbf{k}\ne 0} \mathrm{Re}(\hat{\mathbf{A}}_{\mathbf{k}}\cdot\hat{\mathbf{B}}_{\mathbf{k}}^*)$.
- Hosking low-$k$ estimator $I_H(k_c) = V \langle |\hat{h}_{\mathbf{k}}|^2 \rangle_{0 < k \le k_c}$, where $h(\mathbf{x}) = \mathbf{A}(\mathbf{x})\cdot\mathbf{B}(\mathbf{x})$ and $V = (2\pi)^3$ (matching $\lim_{k\to 0} \frac{1}{V}\langle |\int h e^{-i\mathbf{k}\cdot\mathbf{x}} d^3x|^2 \rangle$).

---

## 2. Theorem 1 — Exact Energy–Helicity–Realizability Identities and Ohmic Decay Ceiling

**Statement.** For any smooth (or Galerkin-truncated) solenoidal solution $(\mathbf{u}, \mathbf{B})$ of incompressible resistive-viscous MHD on $\mathbb{T}^3$ with $E_B > 0$ and $\ell_B = 2\pi \langle k^{-1}\rangle$:

1. **(Exact realizability & `solve.cpp` `2π` factor.)**
   $$|H_M| \le 2 \langle k^{-1} \rangle E_B = \frac{\ell_B}{\pi} E_B, \qquad \sigma_M^{\mathrm{true}} := \frac{\pi H_M}{\ell_B E_B} \in [-1, 1].$$
   In `solve.cpp` (line 644), `sigma_M` is computed as $H_M / (2 \ell_B E_B)$, which **under-reports** $|\sigma_M^{\mathrm{true}}|$ by the exact factor $2\pi \in [6.28318530, 6.28318531]$: $\sigma_M^{\mathrm{true}} = 2\pi\,\sigma_M^{\mathrm{code}}$.

2. **(Universal nonlinear Ohmic Poincaré–Jensen ceiling.)** Define $\tau_E^{\mathrm{Ohm}} := E_B / \epsilon_B$ and $S := v_A \ell_B / \eta_m$ ($v_A = \sqrt{2 E_B}$). Independently of $P_m$, velocity field, helicity, or reconnection topology:
   $$\epsilon_B \ge \frac{8\pi^2 \eta_m}{\ell_B^2} E_B, \qquad \frac{\tau_E^{\mathrm{Ohm}}}{\tau_A} \le \frac{S}{8\pi^2}, \qquad \frac{1}{8\pi^2} \in [0.01266514, 0.01266515].$$
   Equality holds if and only if $\hat{\mathbf{B}}_{\mathbf{k}}$ is supported on a single spherical shell $|\mathbf{k}| = k_0$. In the $\ell_B^{(\mathrm{Br})} = \frac{3\pi}{4}\langle k^{-1}\rangle$ convention, the ceiling becomes $\tau_E^{\mathrm{Ohm}} / \tau_A^{(\mathrm{Br})} \le \frac{8}{9\pi^2} S^{(\mathrm{Br})}$.

3. **(Helicity-decay-rate ceiling.)** Whenever $H_M \ne 0$:
   $$\frac{|d\ln|H_M|/dt|}{|d\ln E_B/dt|^{\mathrm{Ohm}}} = \frac{2\eta_m |\langle \mathbf{J}\cdot\mathbf{B}\rangle| / |H_M|}{\epsilon_B / E_B} \le \frac{1}{|\sigma_M^{\mathrm{true}}|}\sqrt{\frac{8\pi^2 (\tau_E^{\mathrm{Ohm}}/\tau_A)}{S}}.$$
   Equality holds for a single-shell maximal-helicity Beltrami mode ($|\sigma_M^{\mathrm{true}}| = 1$, $\tau_E^{\mathrm{Ohm}}/\tau_A = S/(8\pi^2)$).

4. **(Exact current-sheet wavenumber identity.)** With $k_J := J_{\mathrm{rms}} / B_{\mathrm{rms}} = \sqrt{\epsilon_B / (2\eta_m E_B)}$:
   $$k_J \ell_B = \sqrt{\frac{S}{2(\tau_E^{\mathrm{Ohm}}/\tau_A)}}.$$

**Proof.**
(1) For each $\mathbf{k}\ne 0$, $|\mathrm{Re}(\hat{\mathbf{A}}_{\mathbf{k}}\cdot\hat{\mathbf{B}}_{\mathbf{k}}^*)| \le |\hat{\mathbf{A}}_{\mathbf{k}}|\,|\hat{\mathbf{B}}_{\mathbf{k}}| = k^{-1}|\hat{\mathbf{B}}_{\mathbf{k}}|^2 = 2 k^{-1} e_B(\mathbf{k})$. Summing over $\mathbf{k}\ne 0$ gives $|H_M| \le 2\sum k^{-1} e_B(\mathbf{k}) = 2\langle k^{-1}\rangle E_B = (\ell_B/\pi) E_B$. Dividing by $2\ell_B E_B$ instead yields $\sigma_M^{\mathrm{code}} = \sigma_M^{\mathrm{true}} / (2\pi)$.

(2) Define probability weights $p_{\mathbf{k}} = e_B(\mathbf{k}) / E_B$ ($\sum p_{\mathbf{k}} = 1$) and positive random variable $X = k^{-1}$. Since $f(x) = x^{-2}$ is strictly convex on $(0, \infty)$, Jensen's inequality gives
$$\frac{\epsilon_B}{2\eta_m E_B} = \mathbb{E}[k^2] = \mathbb{E}[X^{-2}] \ge (\mathbb{E}[X])^{-2} = \langle k^{-1}\rangle^{-2} = \frac{4\pi^2}{\ell_B^2}.$$
Hence $\epsilon_B \ge 8\pi^2 \eta_m E_B / \ell_B^2$, so $\tau_E^{\mathrm{Ohm}}/\tau_A = (E_B/\epsilon_B)(v_A/\ell_B) \le v_A \ell_B / (8\pi^2 \eta_m) = S/(8\pi^2)$. Strict convexity of $x^{-2}$ forces equality iff $k$ is almost surely constant. Under $\ell_B^{(\mathrm{Br})} = \frac{3}{8}\ell_B$, $S^{(\mathrm{Br})} = \frac{3}{8}S$ and $\tau_E^{\mathrm{Ohm}}/\tau_A^{(\mathrm{Br})} = \frac{8}{3}\tau_E^{\mathrm{Ohm}}/\tau_A \le \frac{8}{3}\cdot\frac{8}{3}\cdot\frac{1}{8\pi^2} S^{(\mathrm{Br})} = \frac{8}{9\pi^2} S^{(\mathrm{Br})}$.

(3) From $\frac{dH_M}{dt} = -2\eta_m \langle \mathbf{J}\cdot\mathbf{B}\rangle$ and Cauchy–Schwarz,
$$\left|\frac{dH_M}{dt}\right| \le 2\eta_m \|\mathbf{J}\|_2 \|\mathbf{B}\|_2 = 2\sqrt{2\eta_m \epsilon_B E_B}.$$
Dividing by $|H_M| = |\sigma_M^{\mathrm{true}}| (\ell_B / \pi) E_B$ and by $\epsilon_B/E_B = 1/\tau_E^{\mathrm{Ohm}}$ gives
$$\frac{|d\ln|H_M|/dt|}{\epsilon_B/E_B} \le \frac{2\pi}{|\sigma_M^{\mathrm{true}}|\ell_B}\sqrt{2\eta_m \tau_E^{\mathrm{Ohm}}} = \frac{1}{|\sigma_M^{\mathrm{true}}|}\sqrt{\frac{8\pi^2(\tau_E^{\mathrm{Ohm}}/\tau_A)}{S}}.$$

(4) Substituting $\epsilon_B = 2\eta_m k_J^2 E_B$ into $\tau_E^{\mathrm{Ohm}}/\tau_A = (E_B/\epsilon_B)(v_A/\ell_B) = S / (2 k_J^2 \ell_B^2)$ and solving for $k_J \ell_B$ yields the identity. $\square$

**Verification.** Checked symbolically (`sympy`), on a 3-mode discrete distribution and extremal Beltrami mode (`arb` 80 dps), and pointwise across all $16 \times 121 = 1{,}936$ shard snapshots:
- `max_sig_2pi_err = 1.47e-10` (pure `setprecision(10)` rounding),
- `max ohm_ceil_ratio = 0.5392 <= 1.0`,
- `hel_ceil_pass = 16/16` on the `[30, 60]` window (note: `|H_M(60)| / |H_M(30)| in [0.370, 1.055]`, and the ceiling bounds the unsigned rate $|d\ln|H_M|/dt|$ without assuming monotonicity),
- `k_J l_B` identity residual `< 1e-6` across all 16 final states.

---

## 3. Theorem 2 — Universal Invariant-Constrained Decay Algebra, Finite-$S$ Termination, and Conformal Invariance

**Statement.** Consider self-similar freely decaying 3D MHD turbulence ($E_B(t) \propto t^{-p_E}$, $\ell_B(t) \propto t^{p_\ell}$, $S(t) = \sqrt{2 E_B}\ell_B/\eta_m \propto t^{p_S}$) at constant $\eta_m$ and $P_m$ obeying:
1. conservation of an integral invariant $I \propto E_B^a \ell_B^b$ ($a, b > 0$), so $b p_\ell = a p_E$, and
2. asymptotic timescale scaling $\tau_E / \tau_A = C S^\alpha P_m^\beta$ ($\alpha \ge 0$), so $t \propto \tau_A S^\alpha \propto \ell_B^{1+\alpha} E_B^{(\alpha-1)/2}$.

Define $\Delta := 2a(1+\alpha) + b(1-\alpha) > 0$. Then:

$$p_\ell = \frac{2a}{\Delta}, \qquad p_E = \frac{2b}{\Delta}, \qquad p_S = \frac{2a - b}{\Delta}, \qquad \frac{p_E}{p_\ell} = \frac{b}{a}.$$

**Proof.** Substituting $E_B \propto \ell_B^{-b/a}$ into $t \propto \ell_B^{1+\alpha} E_B^{(\alpha-1)/2}$ gives $t \propto \ell_B^{1+\alpha - \frac{b}{2a}(\alpha-1)} = \ell_B^{\Delta/(2a)}$. Inverting gives $p_\ell = 2a/\Delta$, $p_E = (b/a)p_\ell = 2b/\Delta$, and $p_S = p_\ell - p_E/2 = (2a-b)/\Delta$. $\square$

**Consequences (all 12 entries verified symbolically in `verify.py`):**

| Invariant | $(a, b)$ | $\alpha$ | $p_\ell$ | $p_E$ | $p_S$ | Behavior of $S(t)$ |
| --- | --- | --- | --- | --- | --- | --- |
| Helicity ($H_M$) | $(1, 1)$ | $0$ | $2/3$ | $2/3$ | $+1/3$ | grows |
| Helicity ($H_M$) | $(1, 1)$ | $1/2$ | $4/7$ | $4/7$ | $+2/7$ | grows |
| Helicity ($H_M$) | $(1, 1)$ | $1$ | $1/2$ | $1/2$ | $+1/4$ | grows |
| Anastrophy ($A_{\mathrm{rms}}^2$) | $(1, 2)$ | $0, 1/2, 1$ | $1/2$ | $1$ | $0$ | marginal (constant) |
| Hosking ($I_H$) | $(2, 5)$ | $0$ | $4/9$ | $10/9$ | $-1/9$ | decays |
| Hosking ($I_H$) | $(2, 5)$ | $1/4$ | $16/35$ | $8/7$ | $-4/35$ | decays |
| Hosking ($I_H$) | $(2, 5)$ | $1/2$ | $8/17$ | $20/17$ | $-2/17$ | decays |
| Hosking ($I_H$) | $(2, 5)$ | $1$ | $1/2$ | $5/4$ | $-1/8$ | decays |
| Saffman ($I_S$) | $(1, 3)$ | $0$ | $2/5$ | $6/5$ | $-1/5$ | decays |
| Loitsyansky ($I_L$) | $(1, 5)$ | $0$ | $2/7$ | $10/7$ | $-3/7$ | decays |

Certified `arb` values for Hosking + Sweet–Parker ($\alpha = 1/2$, Hosking & Schekochihin 2021): $p_E = 20/17 \in [1.17647058, 1.17647059]$, $p_\ell = 8/17 \in [0.47058823, 0.47058824]$.

**Phase boundary at $b = 2a$.** Every non-helical invariant with $b > 2a$ (Hosking, Saffman, Loitsyansky) forces $p_S < 0$ in a non-expanding box; anastrophy ($b = 2a$) is the unique critical case where $S(t)$ is invariant for all $\alpha$, while helicity ($b < 2a$) forces $p_S > 0$. Across all 16 shards of `PC-5818`, $p_S \in [-0.464, -0.136] < 0$ strictly, and $p_E/p_\ell$ drops from $4.612$ (task 0, $S=49.2$) toward $2.695$–$2.914$ at the highest-$S$ runs (tasks 11, 13–15), approaching Hosking's $2.5$ from above (with finite-$S$ decay of $I_H$ and box confinement complicating direct exponent identification).

**Radiation-era conformal invariance and transport assumptions.** In a flat FLRW universe with conformal time $d\tau = dt/a$, comoving magnetic field $\tilde{\mathbf{B}} = a^2\mathbf{B}$, velocity $\tilde{\mathbf{u}} = \mathbf{u}$, and relativistic equation of state $\rho + p \propto a^{-4}$ (fixed $g_*$), the incompressible MHD equations map exactly onto the static-box system with comoving diffusivities $\tilde{\eta}_m(\tau) = a^{-1}\eta_{\mathrm{phys}}$ and $\tilde{\nu}(\tau) = a^{-1}\nu_{\mathrm{phys}}$ (Banerjee & Jedamzik 2004). For ultrarelativistic gauge plasmas ($T \gg m_e$), leading-log transport gives $\eta_{\mathrm{phys}} \propto T^{-1}$ and $\nu_{\mathrm{phys}} \propto T^{-1}$ up to logarithmic corrections and $g_*$ steps (Baym & Heiselberg 1997; Arnold, Moore & Yaffe 2000), so with $a \propto \tau \propto T^{-1}$,
$$\frac{d\tilde{\eta}_m}{d\tau} = 0, \qquad \frac{d\tilde{\nu}}{d\tau} = 0$$
(verified symbolically in `verify.py`). Thus $P_m = \tilde{\nu}/\tilde{\eta}_m \gg 1$ is approximately constant between species-decoupling thresholds in the ultrarelativistic radiation era. By contrast, conformal invariance **breaks** during: (i) $e^+e^-$ annihilation and QCD/EW entropy injections ($g_*$ jumps), (ii) photon/neutrino free-streaming drag epochs where momentum damping is algebraic ($-\alpha_D \mathbf{u}$) rather than Laplacian ($\nu \nabla^2 \mathbf{u}$), and (iii) the non-relativistic Spitzer regime ($\eta_{\mathrm{phys}} \propto T^{-3/2}\ln\Lambda$). Note also that relativistic compressibility, finite Alfvén speed ($v_A \lesssim c/\sqrt{3}$), and chiral/pair-plasma effects are absent from `solve.cpp`.

---

## 4. Theorem 3 — Certified 80-dps Scaling Regressions and Hypothesis Tests on All 16 Shards

Using exact 80-dps `python-flint` `arb_mat` normal equations, we fit $\ln(\tau_E/\tau_A) = \ln C + \alpha \ln S + \beta \ln(1 + P_m)$ (and the pure Ohmic counterpart $\tau_E^{\mathrm{Ohm}}/\tau_A = (E_B/\epsilon_B)/\tau_A$) across both the full 16-shard dataset and resolution-filtered subsets (defined in Theorem 4 via $k_{\mathrm{SP},60} = (2\pi/\ell_B) S^{1/2}(1+P_m)^{-1/4} \le k_{\mathrm{dealias}} = 256/3$, high-$k$ Ohmic dissipation tail $f_{\mathrm{tail}} = \sum_{k=70}^{85} k^2 E_B(k) / \sum_{k=1}^{85} k^2 E_B(k) \le 0.01$, and naive $k_\eta \le k_{\mathrm{dealias}}$):

| Subset (observable) | $n$ | $C$ | $\alpha$ | $\beta$ | $R^2$ | $F(\frac{1}{2},\frac{1}{4})$ | $F(\frac{1}{2},\frac{1}{2})$ | $F(\frac{1}{4},0)$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All 16 ($\tau_E/\tau_A$) | 16 | `[0.0545, 0.0546]` | `0.4597 ± 0.0349` | `0.1783 ± 0.0351` | `0.97910` | `9.16` | `103.46` | `108.9` |
| $k_{\mathrm{SP},60}\le k_{\mathrm{dealias}}$ ($\tau_E/\tau_A$) | 12 | `[0.0349, 0.0350]` | `0.5422 ± 0.0283` | `0.1622 ± 0.0238` | `0.99149` | `7.63` | `156.80` | `220.1` |
| $f_{\mathrm{tail}}\le 0.01$ ($\tau_E/\tau_A$) | 11 | `[0.0316, 0.0317]` | `0.5620 ± 0.0254` | `0.1580 ± 0.0201` | `0.99410` | `10.76` | `209.97` | `293.3` |
| All 16 ($\tau_E^{\mathrm{Ohm}}/\tau_A$) | 16 | `[0.0378, 0.0379]` | `0.5572 ± 0.0224` | `0.2061 ± 0.0225` | `0.99392` | `3.28` | `132.71` | `466.5` |
| $k_{\mathrm{SP},60}\le k_{\mathrm{dealias}}$ ($\tau_E^{\mathrm{Ohm}}/\tau_A$) | 12 | `[0.0293, 0.0294]` | `0.6040 ± 0.0249` | `0.1989 ± 0.0210` | `0.99492` | `8.85` | `129.47` | `422.3` |

*(Table shows nearest-rounded values matching the certified outward-rounded `arb` brackets reported verbatim in `check_output.txt`; exact 2-to-5-decimal `lo <= x <= hi` enclosures are computed by `verify.py`.)*

**Key physical findings and honest tensions:**

1. **Decisive rejection of $S^0$, $S^1$, $S^{1/4}$, and $P_m^{1/2}$ in this finite-$S$ regime.** On the 12 `k_SP`-resolved runs, $F(0,0) > 500$, $F(1,0) > 100$, $F(1/4, 0) \in [220.0, 220.1]$, and $F(1/2, 1/2) \in [156.80, 156.81]$ are all overwhelmingly rejected, while $\beta \in [0.1621, 0.1622] > 0$ directly detects viscous slowing of magnetic reconnection with increasing $P_m$.
2. **Remarkable collapse of the Ohmic timescale.** Across all 15 runs with $S_{\mathrm{late}} \ge 140$ (spanning $S \in [148, 7862]$ and $P_m \in [1, 64]$), the compensated ratio $c_{\mathrm{SP}}^{\mathrm{Ohm}} := (\tau_E^{\mathrm{Ohm}}/\tau_A) / [S^{1/2}(1+P_m)^{1/4}]$ lies strictly within `[0.0450, 0.0559]`. At fixed $S \approx 850$ (tasks 3, 6, 9, 12), $c_{\mathrm{SP}}^{\mathrm{Ohm}} = 0.0559, 0.0543, 0.0536, 0.0492$, while `tauR / S^{1/4}` varies by a factor of `6.0×` across the full matrix (`0.112` to `0.673`).
3. **Why $\beta \approx 0.16$–$0.21$ lies slightly below $0.25$ and why fixed-$P_m$ slopes flatten.** On fixed-$P_m$ slices, $\alpha_{\tau_E} = 0.5790, 0.4933, 0.4020, 0.2889$ ($P_m = 1, 4, 16, 64$), whereas $\alpha_{\mathrm{Ohm}} = 0.6334, 0.5544, 0.5089, 0.4758$. The strong drop of $\alpha_{\tau_E}$ at $P_m = 64$ reflects **both** real magnetic-to-kinetic viscous energy transfer and severe high-$k$ under-resolution on task 15 ($k_{\mathrm{SP},60} = 131.0 > 85.33$, $f_{\mathrm{tail}} = 0.1470$, $f_{\mathrm{ohm}}$ dropping to $0.452$). Meanwhile, the residual tension with exact $(1/2, 1/4)$ ($F = 3.28$–$10.76$) is consistent with finite-$S$ pre-asymptotic corrections, finite-box confinement ($\ell_B / L_{\mathrm{box}} \in [0.233, 0.469]$), and residual helicity up to $|\sigma_M^{\mathrm{true}}| = 0.2019$ (single realization per $(P_m, \eta_m)$ point; error bars reflect only cross-point residual scatter, not ensemble variance).

*(Note on `arXiv:2509.21141`: Zhang & Brandenburg (2026), *ApJ* **997**, 308, measure forced **helical** inverse cascades and report $C_H$–$Lu$ exponents of $1$ and $2/3$, whereas Brandenburg, Neronov & Vazza (2024), *A&A* **687**, A186, report $S^{1/4}$ scaling in decaying 3D simulations; our `PC-5818` dataset rules out $S^{1/4}$ $P_m$-independent scaling for the resolved finite-$S$, $P_m \in [1, 64]$ regime studied here.)*

---

## 5. Theorem 4 — Visco-Resistive Sheet Thickness, Limiting-Order Non-Commutativity, and Grid-Resolution Floor

**Derivation (verified symbolically in `verify.py`).** Following Park, Monticello & White (1984), mass conservation ($u_i L = u_o \delta$), Ohm's law ($u_i = \eta_m / \delta$), and along-sheet momentum balance ($v_A^2 / L = u_o^2 / L + \nu u_o / \delta^2$, with $\nu = P_m \eta_m$) yield $u_o = \eta_m L / \delta^2$ and $v_A^2 / L = \eta_m^2 (1 + P_m) L / \delta^4$, hence:

$$\frac{\delta_{\mathrm{SP}}}{L} = S^{-1/2}(1 + P_m)^{1/4}, \qquad \frac{u_o}{v_A} = (1 + P_m)^{-1/2}, \qquad \frac{u_i}{v_A} = S^{-1/2}(1 + P_m)^{-1/4}, \qquad \frac{\tau_E^{\mathrm{SP}}}{\tau_A} = S^{1/2}(1 + P_m)^{1/4}.$$

Combining with the visco-resistive plasmoid linear growth rate of Loureiro, Schekochihin & Uzdensky (2013), $\gamma_{\max} (L/v_A) \sim S^{1/4}(1 + P_m)^{-5/8}$, and outflow advection time $\tau_{\mathrm{out}} = L/u_o = (L/v_A)(1 + P_m)^{1/2}$ gives $\gamma_{\max}\tau_{\mathrm{out}} \sim S^{1/4}(1 + P_m)^{-1/8}$. Setting $\gamma_{\max}\tau_{\mathrm{out}} \sim S_{c,0}^{1/4}$ ($S_{c,0} \approx 10^4$) gives the critical onset Lundquist number and marginal sub-sheet reconnection timescale (Uzdensky, Loureiro & Schekochihin 2010; Loureiro, Schekochihin & Uzdensky 2013):

$$S_c(P_m) \sim S_{c,0}(1 + P_m)^{1/2}, \qquad \frac{\tau_E^{\mathrm{pl}}}{\tau_A} \sim S_{c,0}^{1/2}(1 + P_m)^{1/2} \quad (S \gg S_c(P_m)).$$

**Limiting-order non-commutativity (explicitly requested by `PC-5818`).**
- **Order A ($\lim_{P_m \to \infty}$ at fixed $S$):** $S_c(P_m) \to \infty$ overtakes $S$, suppressing plasmoids and driving the flow into laminar visco-resistive Sweet–Parker ($\tau_E/\tau_A \sim S^{1/2} P_m^{1/4} \to \infty$) and eventually Stokes flow ($\mathrm{Re} = S/P_m \to 0$).
- **Order B ($\lim_{S \to \infty}$ at fixed $P_m \gg 1$):** Once $S \gg S_c(P_m)$, plasmoids activate and (under the 2D marginal-chain ansatz) $\tau_E/\tau_A$ saturates at an $S$-independent, $P_m$-dependent plateau $\sim S_{c,0}^{1/2}(1+P_m)^{1/2}$ — though whether 3D turbulent current sheets preserve the 2D $P_m^{1/2}$ exponent, shift to $P_m^{1/4}$, or remain locally sub-critical ($S_{\mathrm{local}} < S_c(P_m)$, Anandavijayan & Bhat 2026; Hew et al. 2026) remains **open**.
- **Cosmological diagonal limit:** In the radiation era, $S \gg P_m^{1/2} \gg 1$ and $\mathrm{Re} = S/P_m \gg 1$ are both required to enter the plasmoid-mediated turbulent regime.

**Empirical resolution check and minimum grid-size floor.** Defining $k_{\mathrm{SP}} := (2\pi / \ell_B) S^{1/2}(1+P_m)^{-1/4}$:
1. Across all 16 `PC-5818` shards, $k_{\mathrm{SP},60}$ achieves **exact monotonic rank correlation** with the actual high-$k$ Ohmic dissipation tail fraction $f_{\mathrm{tail}} = \sum_{k=70}^{85} k^2 E_B(k) / \sum_{k=1}^{85} k^2 E_B(k)$:
   $$\rho_s(k_{\mathrm{SP},60}, f_{\mathrm{tail}}) = 1.000000 \quad (\text{all 16 and } f_{\mathrm{tail}} > 10^{-6}, n=12),$$
   strictly outperforming naive Kolmogorov $k_\eta = (\epsilon_B/\eta_m^3)^{1/4}$ ($\rho_s = 0.920588$ all 16; $\rho_s = 0.839161$ for $n=12$).
2. For a $2/3$-dealiased box with $\ell_B = L_{\mathrm{box}}/4$ ($k_{\mathrm{eff}} = 4$), resolving $k_{\mathrm{SP}} \le N/3$ requires $N \ge 12 S^{1/2}(1+P_m)^{-1/4}$. At plasmoid onset $S = S_c(P_m) = 10^4 (1+P_m)^{1/2}$, the factors $(1+P_m)^{\pm 1/4}$ cancel identically, giving the **$P_m$-independent floor**:
   $$N_{\min}^{(1\times)} = 1{,}200 \quad (1\text{ mode per }\delta_{\mathrm{SP}}), \qquad N_{\min}^{(4\times)} = 4{,}800 \quad (4\text{ modes per }\delta_{\mathrm{SP}}),$$
   with $S_c(1) \in [14142.13, 14142.14]$ and $S_c(64) \in [80622.57, 80622.58]$. At early-Universe parameters $(S, P_m) = (10^{12}, 10^6)$, even $1\times$ Sweet–Parker resolution requires $N_{\min}^{(1\times)} \in [379473.2, 379473.3]$. Thus `N = 256` (`k_dealias = 85.33`) cannot resolve the plasmoid onset for any $P_m \ge 1$!

---

## 6. Theorem 5 — Residual-Helicity Amplification and Crossover Time

**Statement.** Under self-similar non-helical decay ($E_B \propto t^{-p_E}$, $\ell_B \propto t^{p_\ell}$, $p_E > p_\ell$) with approximately conserved nonzero residual helicity $H_M(t) \approx H_M(t_0) \ne 0$, the exact fractional helicity from Theorem 1 grows as
$$|\sigma_M^{\mathrm{true}}(t)| = \frac{\pi |H_M(t_0)|}{\ell_B(t) E_B(t)} \approx |\sigma_M^{\mathrm{true}}(t_0)| \left(\frac{t}{t_0}\right)^{p_E - p_\ell},$$
reaching $|\sigma_M^{\mathrm{true}}| = 1$ (and helical dominance before then) at
$$\frac{t_{\mathrm{hel}}}{t_0} = |\sigma_M^{\mathrm{true}}(t_0)|^{-1/(p_E - p_\ell)}.$$

Certified `arb` crossover factors at $|\sigma_M^{\mathrm{true}}(t_0)| = 10^{-2}$ for Hosking decay ($a=2, b=5$):
- Fast reconnection ($\alpha = 0$, $p_E - p_\ell = 2/3$): $t_{\mathrm{hel}}/t_0 \in [999.999, 1000.001]$ (exact $10^3$).
- Sweet–Parker ($\alpha = 1/2$, $p_E - p_\ell = 12/17$): $t_{\mathrm{hel}}/t_0 \in [681.292, 681.293]$.
- Purely resistive ($\alpha = 1$, $p_E - p_\ell = 3/4$): $t_{\mathrm{hel}}/t_0 \in [464.158, 464.159]$.

In our `PC-5818` shards, because `solve.cpp` under-reported $\sigma_M$ by $2\pi$, the true fractional helicity at $t = 60$ reaches $|\sigma_M^{\mathrm{true}}| = 0.2019$ (task 8) and $0.1936$ (task 14), far larger than the naive $0.0321$ and $0.0308$ code values — a critical finite-volume contaminant that must be corrected when diagnosing non-helical decay.

---

## 7. Complete Forensic Audit of `solve.cpp` and All 16 Shards

All 16 shards (`data/results_0.json.gz`–`data/results_15.json.gz`, `953,660` B raw / `316,329` B deterministic `gzip -9 -n`) ran to $t_{\mathrm{final}} = 60.0$ with `hit_wall_limit = false`, distinct seeds `581800`–`581815`, `121` snapshots, and `129`-bin shell spectra (`k > 85` identically `0`). Maximum internal consistency residuals across all 16 shards: Parseval `|sum(E_B,0) - E_B(0)| <= 2.85e-11`, `|sum(E_B,60) - E_B(60)| <= 5.82e-13`, `|sum(E_u,60) - E_u(60)| <= 4.27e-14`, finite-difference `tau_E/tau_A <= 4.27e-07`, `exponent_p_E <= 6.37e-10`, `exponent_p_l <= 2.04e-10`, `exponent_p_IH <= 5.35e-10`.

| Task | Seed | $P_m$ | $\eta_m$ | $\nu$ | $S_{\mathrm{late}}$ | $\tau_E/\tau_A$ | $\tau_E^{\mathrm{Ohm}}/\tau_A$ | $f_{\mathrm{ohm}}$ | $p_E$ | $p_\ell$ | $p_S$ | $p_{I_H}$ | $k_{\eta,60}$ | $k_{\mathrm{SP},60}$ | $f_{\mathrm{tail}}$ | $\sigma_{M,60}^{\mathrm{true}}$ | $\ell_B/L$ | $\mathrm{bal}_{\mathrm{all}}$ | $\mathrm{bal}_{30\text{–}60}^{\mathrm{pl}}$ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 581800 | 1 | 1.6e-03 | 1.60e-03 | 49.2 | 0.298 ± 0.015 | 0.316 | 0.676 | 1.639 | 0.355 | -0.464 | -2.259 | 6.4 | 11.6 | 0.0000 | +0.0345 | 0.469 | +0.0385 | -0.00000 |
| 1 | 581801 | 1 | 8.0e-04 | 8.00e-04 | 148.1 | 0.646 ± 0.015 | 0.738 | 0.687 | 1.398 | 0.368 | -0.331 | -1.254 | 13.4 | 22.8 | 0.0000 | +0.0309 | 0.426 | +0.0070 | -0.00000 |
| 2 | 581802 | 1 | 4.0e-04 | 4.00e-04 | 361.0 | 1.028 ± 0.004 | 1.196 | 0.683 | 1.281 | 0.392 | -0.249 | -1.176 | 25.6 | 39.1 | 0.0000 | -0.0071 | 0.393 | -0.0068 | +0.00000 |
| 3 | 581803 | 1 | 2.0e-04 | 2.00e-04 | 810.1 | 1.514 ± 0.049 | 1.892 | 0.679 | 1.247 | 0.377 | -0.246 | -1.218 | 47.6 | 66.6 | 0.0044 | -0.1279 | 0.344 | -0.0067 | -0.00001 |
| 4 | 581804 | 4 | 8.0e-04 | 3.20e-03 | 155.1 | 0.648 ± 0.001 | 0.838 | 0.665 | 1.363 | 0.419 | -0.263 | -1.518 | 12.9 | 17.8 | 0.0000 | +0.1459 | 0.448 | +0.1044 | -0.00000 |
| 5 | 581805 | 4 | 4.0e-04 | 1.60e-03 | 365.5 | 1.129 ± 0.036 | 1.550 | 0.652 | 1.304 | 0.371 | -0.281 | -1.249 | 25.5 | 32.9 | 0.0000 | -0.1664 | 0.372 | +0.0460 | -0.00001 |
| 6 | 581806 | 4 | 2.0e-04 | 8.00e-04 | 854.3 | 1.678 ± 0.031 | 2.373 | 0.629 | 1.165 | 0.353 | -0.229 | -0.960 | 46.5 | 54.5 | 0.0010 | +0.0530 | 0.345 | +0.0122 | -0.00002 |
| 7 | 581807 | 4 | 1.0e-04 | 4.00e-04 | 1789.2 | 2.169 ± 0.033 | 3.284 | 0.586 | 1.128 | 0.383 | -0.181 | -0.861 | 82.2 | 85.6 | 0.0258 | +0.0356 | 0.322 | +0.0018 | -0.00003 |
| 8 | 581808 | 16 | 4.0e-04 | 6.40e-03 | 378.3 | 1.454 ± 0.027 | 1.991 | 0.701 | 1.320 | 0.355 | -0.305 | -1.335 | 27.6 | 27.7 | 0.0000 | -0.2019 | 0.330 | +0.1813 | -0.00005 |
| 9 | 581809 | 16 | 2.0e-04 | 3.20e-03 | 847.0 | 2.182 ± 0.031 | 3.168 | 0.667 | 1.227 | 0.392 | -0.222 | -0.855 | 50.1 | 46.2 | 0.0002 | +0.1534 | 0.300 | +0.1093 | -0.00013 |
| 10 | 581810 | 16 | 1.0e-04 | 1.60e-03 | 1825.9 | 2.871 ± 0.039 | 4.452 | 0.622 | 1.118 | 0.348 | -0.211 | -0.698 | 88.1 | 72.7 | 0.0129 | +0.0632 | 0.280 | +0.0486 | -0.00022 |
| 11 | 581811 | 16 | 5.0e-05 | 8.00e-04 | 3951.4 | 3.772 ± 0.068 | 6.679 | 0.534 | 0.926 | 0.327 | -0.136 | -0.569 | 147.3 | 109.4 | 0.0809 | -0.0665 | 0.277 | +0.0157 | -0.00021 |
| 12 | 581812 | 64 | 2.0e-04 | 1.28e-02 | 910.8 | 2.969 ± 0.102 | 4.220 | 0.699 | 1.252 | 0.367 | -0.259 | -1.084 | 56.5 | 39.0 | 0.0000 | -0.0280 | 0.261 | +0.2560 | -0.00075 |
| 13 | 581813 | 64 | 1.0e-04 | 6.40e-03 | 2071.6 | 4.313 ± 0.014 | 6.412 | 0.666 | 1.079 | 0.400 | -0.139 | -0.577 | 99.3 | 62.2 | 0.0041 | +0.1581 | 0.252 | +0.1883 | -0.00124 |
| 14 | 581814 | 64 | 5.0e-05 | 3.20e-03 | 4100.5 | 5.387 ± 0.071 | 8.824 | 0.602 | 0.953 | 0.339 | -0.138 | -0.517 | 165.3 | 94.4 | 0.0481 | +0.1936 | 0.234 | +0.1099 | -0.00129 |
| 15 | 581815 | 64 | 2.5e-05 | 1.60e-03 | 7861.9 | 5.422 ± 0.112 | 11.766 | 0.452 | 0.893 | 0.307 | -0.140 | -0.405 | 254.6 | 131.0 | 0.1470 | +0.1012 | 0.233 | +0.0493 | -0.00098 |

**Six concrete audit findings / caveats documented honestly:**
1. **`sigma_M` `2π` under-reporting bug** (`solve.cpp` line 644): true $|\sigma_M|$ is up to `0.2019` (task 8) and `0.1936` (task 14), not `0.0321` / `0.0308`.
2. **Integral-scale `8/3` convention factor:** `S_code = 7,861.9` on task 15 corresponds to `S_Br = 2,948.2` in the `(3π/4)<k^{-1}>` convention.
3. **Full-interval `[0, 60]` energy balance deficit up to `25.6%`** (task 12): traced entirely to coarse `dt_diag = 0.5` trapezoidal sampling across the initial viscous spike on `[0, 0.5]` (`+28.47%` on task 12, where $\nu k_p^2 = 1.84$ gives decay time $0.54$). On `[30, 60]`, total energy conservation holds to `|bal_30_60| <= 0.00136` (trapezoid) and `<= 0.00129` (piecewise power-law), with the small negative residual scaling with $\nu$ from the `O(dt^2)` integrating-factor Heun operator on stiff viscous modes.
4. **Early and late resolution limits:** Every run (`16/16`) exceeds `k_dealias = 85.33` in naive $k_\eta$ during the early transient (`k_eta_max` in `[91.6, 956.9]`). At `t = 60`, `5/16` runs exceed `k_dealias` in `k_eta` (tasks 10, 11, 13–15) and `4/16` exceed `k_dealias` in `k_SP` (tasks 7, 11, 14, 15, with `f_tail = 0.0258, 0.0809, 0.0481, 0.1470`). Peak intermittency `J_max / J_rms` peaks at `15.02` (task 13, resolved) and softens on under-resolved tasks 7, 11, 14 (`10.72, 12.86, 11.43`).
5. **Finite-box confinement and Hosking estimator breakdown:** At `t = 60`, `l_B / L_box in [0.233, 0.469]` (`k_peak = 2`–`4`), so `k <= 2.2` no longer satisfies $k\ell_B \ll 1$: `I_H(k<=1)/I_H(k<=3.5)` jumps to `[1.585, 9.805]`, and `I_H(k<=2.2)` decays steeply with `p_IH in [-2.259, -0.405]` (steepening further from `k<=1` to `k<=3.5` on nearly every run). Thus `PC-5818` shards cannot test asymptotic $I_H$ conservation in the sense of Zhou, Sharma & Brandenburg (2022) or Hew et al. (2026).
6. **Single realization per grid point & incompressible non-relativistic model:** Only one random seed was run per $(P_m, \eta_m)$ point, so regression standard errors reflect scatter across parameter points rather than ensemble variance.

---

## 8. What Remains Open

`PC-5818` remains **open**. Settling the asymptotic decay law in the early-Universe regime ($S \sim 10^{12}$–$10^{16}$, $P_m \gg 1$) requires: (i) simulations well above $S_c(P_m) \sim 10^4 (1+P_m)^{1/2}$ resolving $\delta_{\mathrm{SP}}$ ($N \gtrsim 1200$–$4800^3$ at onset, far larger asymptotically), (ii) separating true $P_m^{1/2}$ vs $P_m^{1/4}$ vs $P_m^0$ scaling in 3D turbulent plasmoid chains, (iii) resolving the tension between Hosking-integral conservation (Hew et al. 2026) and anastrophy constraints (Anandavijayan & Bhat 2026) with large scale separation $L_{\mathrm{box}}/\ell_B \gg 10$ and negligible true $|\sigma_M^{\mathrm{true}}| \ll 10^{-3}$, and (iv) incorporating radiation-era relativistic plasma transport, drag epochs, and $g_*$ transitions.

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
