# PC-005818: Decay Timescale of Non-Helical Primordial MHD Turbulence (Partial Result)

This self-contained package documents a **partial result** toward **PC-5818** (`PC-005818`, *Decay timescale of non-helical primordial magnetohydrodynamic turbulence at early-Universe Lundquist numbers*).

It combines:

1. **Five self-contained rigorous theorems** (verified symbolically with `sympy` and numerically with 80-digit outward-rounded `python-flint` `arb` intervals) covering exact energy–helicity–realizability bounds, universal invariant-constrained decay-law algebra and radiation-era conformal invariance, certified `(S, P_m)` scaling regressions and hypothesis tests, visco-resistive Sweet–Parker / plasmoid onset theory and minimum grid-resolution laws, and residual-helicity amplification crossover times.
2. **All 16 completed 3D `256^3` pseudospectral incompressible resistive-viscous MHD DNS shards** (`data/results_0.json.gz`–`data/results_15.json.gz`, `953,660` B raw / `316,329` B deterministic `gzip -9 -n`, `mtime=0`, empty filename header) spanning `P_m in {1, 4, 16, 64}` and `2.5e-5 <= eta_m <= 1.6e-3`, together with the verbatim C++17 OpenMP solver (`solve.cpp`, `37,189` B, SHA-256 `5efef791dca2d43dfaf4bf992ac223c7027cf362b0833c814abb448713152530`).
3. **A complete forensic audit of `solve.cpp` and all 16 shards**, identifying the exact `2*pi` under-reporting factor in `sigma_M`, the `8/3` integral-scale convention factor relative to `(3*pi/4)<k^-1>`, the `[0, 0.5]` quadrature spike vs `<= 0.00136` late-window energy balance, the exact rank-1.0 resolution ordering by the visco-resistive Sweet–Parker wavenumber `k_SP` (vs `0.839` for naive Kolmogorov `k_eta` on the non-roundoff tail), finite-box confinement (`l_B / L_box in [0.233, 0.469]`), and Hosking-integral low-`k` decay and spectral non-flatness.

`PC-5818` remains **open**: these `256^3` runs lie in the finite-`S`, pre-plasmoid regime (`S_late <= 7,862`, `S_Br,late <= 2,948`; `S_init <= 22,227 < S_c(64) ~ 80,623`, strictly below `S_c(P_m) ~ 10^4 (1 + P_m)^{1/2}`) and do not determine the ultra-high-`S`, ultra-high-`P_m` early-Universe asymptotic limit.

## Contents

| Path | Description |
| --- | --- |
| `proof.md` | Full proofs of Theorems 1–5, 16-shard forensic audit tables, limiting-order and radiation-era analysis, honest caveats, and verified references. |
| `solve.cpp` | Verbatim C++17 OpenMP 3D pseudospectral resistive-viscous MHD solver used to generate all 16 shards. |
| `data/results_0.json.gz`–`data/results_15.json.gz` | All 16 lossless deterministic `gzip -9 -n` (`mtime=0`) simulation shards (121 diagnostic snapshots and 129-bin initial/final shell spectra per shard). |
| `data/manifest.json` | Exact raw/compressed byte counts, SHA-256 digests, and parameter matrix for `solve.cpp` and all 16 shards. |
| `candidate.json` | Machine-readable summary of certified `arb` intervals, theorem checks, audit metrics, and open questions. |
| `log.md` | Concise chronological research and verification log. |
| `verify.py` | Standalone Python 3 verifier (`numpy`, `sympy`, 80-dps `python-flint`) including 12 fail-closed tamper tests and hash-based privacy/hygiene scan. |
| `verify.sh` | POSIX wrapper invoking `PYTHONDONTWRITEBYTECODE=1 python3 verify.py`. |
| `check_output.txt` | Deterministic stdout produced by `PYTHONDONTWRITEBYTECODE=1 sh verify.sh`. |

## Reproduction

Requires Python 3 with `numpy`, `sympy`, and `python-flint`:

```sh
PYTHONDONTWRITEBYTECODE=1 sh verify.sh
```

The verifier exits `0` and reproduces `check_output.txt` byte-for-byte.
