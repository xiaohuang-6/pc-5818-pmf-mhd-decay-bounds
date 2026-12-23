# PC-005818: Decay Timescale of Non-Helical Primordial MHD Turbulence (Partial Result)

This self-contained package documents a **partial result** toward **PC-5818** (`PC-005818`, *Decay timescale of non-helical primordial magnetohydrodynamic turbulence at early-Universe Lundquist numbers*).

It combines:

1. **Three verified propositions and one verified lemma** (Propositions 1–3 and Lemma 1, formerly Theorems 1, 2, 4, and 5; verified symbolically with `sympy` and with 80-digit outward-rounded `python-flint` `arb` intervals) with explicit credit to HS21 (`arXiv:2012.01393`, Eqs. 21, 34, 35, and Sec. IV.1), HS23 (`arXiv:2203.03573`, Eqs. 14–15), PMW84, LSU13, ULS10, and BJ04, alongside discussion of Kumar & Brandenburg (2026, *J. Plasma Phys.* **92**, E158, `arXiv:2605.18946`).
2. **An empirical `(S, P_m)` regression table** (formerly Theorem 3) on 16 single-seed `256^3` runs with exact 80-dps `arb` `F`- and `t`-test `p`-values, `P_m` vs `1 + P_m` comparison, `ln(S) ln(1 + P_m)` interaction tests, the `|sigma_M_true(60)| < 0.10` (`n = 8`) subset, and a matching `2*pi`-unit comparison with BNV24 (`arXiv:2401.08569`, Table 1).
3. **All 16 completed 3D `256^3` pseudospectral incompressible resistive-viscous MHD DNS shards** (`data/results_0.json.gz`–`data/results_15.json.gz`, `953,660` B raw / `316,329` B deterministic `gzip -9 -n`, `mtime=0`, empty filename header) spanning `P_m in {1, 4, 16, 64}`, `2.5e-5 <= eta_m <= 1.6e-3`, and `Re_late in [14.2, 810.1]`, together with the verbatim C++17 OpenMP solver (`solve.cpp`, `37,189` B, SHA-256 `5efef791dca2d43dfaf4bf992ac223c7027cf362b0833c814abb448713152530`).
4. **A complete forensic audit of `solve.cpp` and all 16 shards**, identifying the exact `2*pi` under-reporting factor in `sigma_M` (`8/16` shards exceed `|sigma_M_true(60)| > 0.10`), the distinction between the `2*pi` (`xi_M = <k^-1>`) and `8/3` (`(3*pi/4)<k^-1>`) integral-scale conventions, the `[0, 0.5]` quadrature spike vs `<= 0.00136` late-window energy balance, the exact rank-1.0 resolution ordering by the visco-resistive Sweet–Parker wavenumber `k_SP` (vs `0.839` for naive Kolmogorov `k_eta` on the non-roundoff tail), finite-box confinement (`l_B / L_box in [0.233, 0.469]`), and Hosking-integral low-`k` decay and spectral non-flatness.

`PC-5818` remains **open**: these single-seed `256^3` runs lie in the finite-`S`, lower-`Re`, higher-`P_m` pre-plasmoid regime (`S_late <= 7,862`, `Lu_2pi <= 1,251`, `Re_late in [14.2, 810.1]`, `S_init <= 22,227 < S_c(64) ~ 80,623`) and do not determine the ultra-high-`S`, ultra-high-`P_m` early-Universe asymptotic limit.

## Contents

| Path | Description |
| --- | --- |
| `proof.md` | Verified Propositions 1–3 and Lemma 1, empirical regression and interaction tables with exact `p`-values, BNV24 `2*pi`-unit comparison, 16-shard forensic audit table (with `Re_late`), and verified references. |
| `solve.cpp` | Verbatim C++17 OpenMP 3D pseudospectral resistive-viscous MHD solver used to generate all 16 shards. |
| `data/results_0.json.gz`–`data/results_15.json.gz` | All 16 lossless deterministic `gzip -9 -n` (`mtime=0`) simulation shards (121 diagnostic snapshots and 129-bin initial/final shell spectra per shard). |
| `data/manifest.json` | Exact raw/compressed byte counts, SHA-256 digests, and parameter matrix for `solve.cpp` and all 16 shards. |
| `candidate.json` | Machine-readable summary of certified `arb` intervals, empirical regressions, exact `p`-values, BNV24 comparison, audit metrics, and open questions. |
| `log.md` | Concise chronological research, revision, and verification log. |
| `verify.py` | Standalone Python 3 verifier (`numpy`, `sympy`, 80-dps `python-flint`) including exact regularized-incomplete-beta `F`/`t` `p`-values, 12 fail-closed tamper tests, and hash-based privacy/hygiene scan. |
| `verify.sh` | POSIX wrapper invoking `PYTHONDONTWRITEBYTECODE=1 python3 verify.py`. |
| `check_output.txt` | Deterministic stdout produced by `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`. |

## Reproduction

Requires Python 3 with `numpy`, `sympy`, and `python-flint`:

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh
```

The verifier exits `0` and reproduces `check_output.txt` byte-for-byte.
