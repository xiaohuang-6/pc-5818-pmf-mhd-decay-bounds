#!/usr/bin/env python3
"""Standalone deterministic verifier for the PC-005818 partial result.

Requires only Python 3 with numpy, sympy, and python-flint (80-digit arb).
Verifies:
  1. Bundle integrity (solve.cpp SHA-256, deterministic gzip -9 -n headers,
     lossless decompression and SHA-256 of all 16 shards in data/).
  2. Complete forensic audit of all 16 256^3 DNS shards (Parseval spectra,
     finite-difference tau_E/tau_A, summary exponents, Re consistency and
     Re_late, exact 2*pi sigma_M realizability bug, 8/3 vs 2*pi integral-scale
     convention factors, [0, 0.5] quadrature deficit vs [30, 60] piecewise
     power-law energy balance, Sweet-Parker k_SP vs Kolmogorov k_eta
     dissipation-tail rank ordering, Ohmic fraction f_ohm, box confinement
     l_B/L_box, Hosking I_H flatness).
  3. Propositions 1-3 and Lemma 1 (symbolic sympy proofs, 80-dps
     outward-rounded python-flint arb brackets, extremal tightness checks, and
     validation on all 16 shards), empirical (S, P_m) regressions (exact F and
     t p-values, ln(S)*ln(1+P_m) interaction, |sigma_M_true(60)| < 0.10 subset),
     and matching 2*pi-unit comparison with BNV24 Table 1.
  4. Twelve non-tautological fail-closed tamper tests invoking real verifier
     functions on corrupted copies.
  5. Hash-based privacy and hygiene scan across all repository files (including
     decompressed .json.gz shard contents).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from flint import arb, arb_mat, ctx

ctx.dps = 80
PI_ARB = arb.pi()
L_BOX_ARB = arb(2) * PI_ARB
K_DEALIAS_ARB = arb(256) / arb(3)
K_DEALIAS = 256.0 / 3.0

REPO_ROOT = Path(__file__).resolve().parent

# SHA-256 digests of forbidden lowercase alphanumeric tokens (no literals stored).
FORBIDDEN_TOKEN_SHA256 = {
    "8c539ae423530aada3e6c95a75a97b23d1fe4e357258ac23de4fefb37136a24d",
    "b38a2e299618bbe51a6507a51941f8e13413cf7eee1b14ce49287c965c858396",
    "2c39f415bd606dce865ae476aa12f68d3333380135639dfb39b9a38aa3624c97",
    "b92abc18874ffa7bef3f50b8afc94141d8af45f0053529dc24257a7dea388b24",
    "a4085f1c07d01a998df30bc7dbc18e0c8de607a3aaf41002e7a5fdcff758d196",
    "57a4674dc1e772291c45d703d128ad13011e4dd769b1a756fea107431072de8a",
    "7d8f4efd71c08133a8c332b4dd3c9bbe0dc7cf9ec55351eb2cd9536ffb7dee8f",
    "d185a63d4ca9a1d44b0fc345fab509d15e337f0f57901a4c4974866d92203a85",
    "32119eab4ae12e0d57c43006c8bd38f6fc2ca3885b7ca8432dd15fb2046d927a",
    "2ca9126fd53aff231da777a562ad351b0186ab695cc5bd5ad4e8d04a1a43b542",
}
FORBIDDEN_SLASH_PREFIX_SHA256 = {
    "2cc974af6afc822c42a4e914df05c697348b80420941f6b27561b2bf688587b7",
    "f1e6f1bdb7f90cc5e48ee85f794aaae09ca3dfa515712ec9055bb59905c1e7a0",
}
FORBIDDEN_NODE_PREFIX_SHA256 = {
    "fad9ac0e3018dfb8ec1c25ceaa5b32c7416fa282c0cf4b7cbf11de157037cc7c",
    "428821350e9691491f616b754cd8315fb86d797ab35d843479e732ef90665324",
}
FORBIDDEN_JOB8_SHA256 = {
    "298e9c86bc396b61fcddd84905ae05746273ac41ffd9ce3ae345f511adcf62a8",
}
DRAFT_MARKERS = ("<COMMIT_" + "SHA>", "<TRACE_" + "ROWS>", "TO" + "DO", "FIX" + "ME", "TB" + "D")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


class VerificationError(RuntimeError):
    """Raised on any failed invariant, integrity, tamper, or hygiene check."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def arb_bracket(x: arb, digits: int) -> tuple[str, str]:
    """Return strict outward-rounded decimal strings (lo, hi) with lo <= x <= hi."""
    scale = arb(10) ** digits
    sx = x * scale
    lo_f = sx.lower().floor().unique_fmpz()
    hi_f = sx.upper().ceil().unique_fmpz()
    require(lo_f is not None and hi_f is not None, f"Non-unique integer endpoint for {x}")
    lo_int = int(lo_f)
    hi_int = int(hi_f)

    def fmt(n: int) -> str:
        if digits == 0:
            return str(n)
        neg = n < 0
        s = str(abs(n)).rjust(digits + 1, "0")
        return ("-" if neg else "") + s[:-digits] + "." + s[-digits:]

    lo_s, hi_s = fmt(lo_int), fmt(hi_int)
    # Guard against decimal-string parsing slack: widen until arb strictly encloses x.
    while not (arb(lo_s) <= x):
        lo_int -= 1
        lo_s = fmt(lo_int)
    while not (x <= arb(hi_s)):
        hi_int += 1
        hi_s = fmt(hi_int)
    require(arb(lo_s) <= x and x <= arb(hi_s), f"Bracket enclosure failed for {x}")
    return lo_s, hi_s


def fmt_bracket(x: arb, digits: int = 6) -> str:
    lo_s, hi_s = arb_bracket(x, digits)
    return f"[{lo_s}, {hi_s}]"


def f_pvalue_arb(f_val: arb, d1: int, d2: int) -> arb:
    """Exact 80-dps upper-tail p-value P(F_{d1,d2} >= f_val) via regularized incomplete beta."""
    require(f_val >= arb(0) and d1 >= 1 and d2 >= 1, "Invalid F-test parameters")
    x = arb(d2) / (arb(d2) + arb(d1) * f_val)
    return x.beta_lower(arb(d2) / arb(2), arb(d1) / arb(2), regularized=1)


def t_pvalue_2sided_arb(t_val: arb, df: int) -> arb:
    """Exact 80-dps two-sided p-value P(|t_{df}| >= |t_val|) via regularized incomplete beta."""
    require(df >= 1, "Invalid t-test degrees of freedom")
    x = arb(df) / (arb(df) + t_val * t_val)
    return x.beta_lower(arb(df) / arb(2), arb(1) / arb(2), regularized=1)


def verify_stat_cdfs() -> None:
    """Cross-check arb F and t CDF implementations against exact closed forms."""
    for d2 in (5, 9, 13):
        for f_str in ("2.5", "9.16", "18.02"):
            fv = arb(f_str)
            p_beta = f_pvalue_arb(fv, 2, d2)
            p_closed = (arb(1) + arb(2) * fv / arb(d2)) ** (-arb(d2) / arb(2))
            require(abs(p_beta - p_closed) < arb("1e-70"), f"F CDF mismatch for d2={d2}, F={f_str}")
    p_cauchy = t_pvalue_2sided_arb(arb(1), 1)
    require(abs(p_cauchy - arb("0.5")) < arb("1e-75"), "t_1 CDF mismatch against exact 1/2")


def check_gzip_deterministic_header(gz_bytes: bytes, label: str) -> None:
    require(len(gz_bytes) >= 18, f"{label}: truncated gzip header")
    require(gz_bytes[:2] == b"\x1f\x8b" and gz_bytes[2] == 8, f"{label}: bad gzip magic/method")
    flg = gz_bytes[3]
    mtime = struct.unpack("<I", gz_bytes[4:8])[0]
    require(mtime == 0, f"{label}: gzip mtime={mtime} != 0 (non-deterministic)")
    require((flg & 0x08) == 0, f"{label}: gzip FNAME flag set (non-deterministic header)")


def load_and_verify_bundle(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bytes]:
    manifest_path = root / "data" / "manifest.json"
    require(manifest_path.is_file(), "Missing data/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(manifest.get("pc_id") == "PC-005818", "Unexpected pc_id in manifest")
    require(manifest.get("shard_count") == 16, f"Expected 16 shards, got {manifest.get('shard_count')}")

    solve_path = root / "solve.cpp"
    require(solve_path.is_file(), "Missing solve.cpp")
    solve_bytes = solve_path.read_bytes()
    require(len(solve_bytes) == manifest["solve_cpp_bytes"], "solve.cpp byte size mismatch")
    require(_sha256_bytes(solve_bytes) == manifest["solve_cpp_sha256"], "solve.cpp SHA-256 mismatch")

    shards: list[dict[str, Any]] = []
    tot_raw = 0
    tot_gz = 0
    seen_seeds: set[int] = set()
    for entry in manifest["shards"]:
        gpath = root / entry["file"]
        require(gpath.is_file(), f"Missing shard file {entry['file']}")
        gz_bytes = gpath.read_bytes()
        check_gzip_deterministic_header(gz_bytes, entry["file"])
        require(len(gz_bytes) == entry["gz_bytes"], f"{entry['file']}: gz_bytes mismatch")
        require(_sha256_bytes(gz_bytes) == entry["gz_sha256"], f"{entry['file']}: gz_sha256 mismatch")
        raw = gzip.decompress(gz_bytes)
        require(len(raw) == entry["raw_bytes"], f"{entry['file']}: raw_bytes mismatch")
        require(_sha256_bytes(raw) == entry["raw_sha256"], f"{entry['file']}: raw_sha256 mismatch")
        obj = json.loads(raw.decode("utf-8"))
        require(obj["pc_id"] == "PC-005818", f"{entry['file']}: bad pc_id")
        require(obj["grid_N"] == 256 and obj["k_peak_init"] == 12, f"{entry['file']}: bad grid/kpeak")
        require(obj["hit_wall_limit"] is False and obj["t_final"] == 60.0, f"{entry['file']}: incomplete run")
        require(obj["seed"] == entry["seed"] and obj["seed"] not in seen_seeds, f"{entry['file']}: seed error")
        seen_seeds.add(obj["seed"])
        require(obj["P_m"] == entry["P_m"] and obj["eta_m"] == entry["eta_m"], f"{entry['file']}: param mismatch")
        tot_raw += len(raw)
        tot_gz += len(gz_bytes)
        shards.append(obj)

    require(tot_raw == manifest["total_raw_bytes"], "Manifest total_raw_bytes mismatch")
    require(tot_gz == manifest["total_gz_bytes"], "Manifest total_gz_bytes mismatch")
    shards.sort(key=lambda r: r["seed"])
    return manifest, shards, solve_bytes


def ols_fit_loglog(xs: list[float], ys: list[float]) -> float:
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    n = float(len(lx))
    sx, sy = float(lx.sum()), float(ly.sum())
    sxx = float((lx * lx).sum())
    sxy = float((lx * ly).sum())
    return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def spearman_corr(x: list[float], y: list[float]) -> float:
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    require(len(ax) == len(ay) and len(ax) >= 3, "Invalid arrays for Spearman correlation")
    rx = np.argsort(np.argsort(ax)).astype(float)
    ry = np.argsort(np.argsort(ay)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    return float(np.dot(rx, ry) / math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry))))


def audit_shard_row(obj: dict[str, Any], task_id: int) -> dict[str, Any]:
    """Verify internal consistency, spectra, energy balance, and Proposition 1 bounds on one shard."""
    ts = obj["timeseries"]
    s = obj["summary"]
    require(len(ts) == 121, f"task {task_id}: expected 121 timeseries points, got {len(ts)}")
    require(abs(s["k_dealias"] - K_DEALIAS) < 1e-6, f"task {task_id}: bad k_dealias")

    # 1. Check Parseval energy equality for shell spectra (allowing setprecision(10) slack).
    sb0 = np.asarray(obj["spectrum_B_init"], dtype=float)
    sbf = np.asarray(obj["spectrum_B_final"], dtype=float)
    suf = np.asarray(obj["spectrum_u_final"], dtype=float)
    require(len(sb0) == 129 and len(sbf) == 129 and len(suf) == 129, f"task {task_id}: bad spectrum length")
    err_eb0 = float(abs(sb0.sum() - ts[0]["E_B"]))
    err_ebf = float(abs(sbf.sum() - ts[-1]["E_B"]))
    err_euf = float(abs(suf.sum() - ts[-1]["E_u"]))
    require(err_eb0 < 1e-9 and err_ebf < 1e-10 and err_euf < 1e-10, f"task {task_id}: Parseval mismatch")
    require(float(np.max(np.abs(sbf[86:]))) == 0.0 and float(np.max(np.abs(suf[86:]))) == 0.0,
            f"task {task_id}: non-zero dealiased mode above k=85")

    # 2. Check finite-difference tau_E_over_tau_A and Proposition 1 pointwise inequalities.
    max_tau_err = 0.0
    max_ohm_ceil_ratio = 0.0
    max_sig_true = 0.0
    max_sig_ratio_err = 0.0
    max_re_err = 0.0
    max_keta = 0.0
    for k, r in enumerate(ts):
        for key in ("E_B", "E_u", "l_B", "v_A", "tau_A", "S", "Re", "eps_B", "eps_u", "H_M",
                    "sigma_M", "I_H_k1", "I_H_k12", "I_H_k13", "J_rms", "J_max", "k_eta", "k_nu"):
            require(math.isfinite(r[key]), f"task {task_id} idx {k}: non-finite {key}")
        re_err = abs(r["Re"] - r["S"] / obj["P_m"])
        max_re_err = max(max_re_err, re_err)
        require(re_err < 1e-4, f"task {task_id} idx {k}: Re != S/P_m ({re_err})")
        # Proposition 1A: Exact sigma_M realizability and exact 2*pi code under-reporting.
        bound_hm = (r["l_B"] / math.pi) * r["E_B"]
        sig_true = r["H_M"] / bound_hm
        require(abs(sig_true) <= 1.0 + 1e-12, f"task {task_id} idx {k}: helicity realizability violated")
        sig_ratio_err = abs(2.0 * math.pi * r["sigma_M"] - sig_true)
        max_sig_ratio_err = max(max_sig_ratio_err, sig_ratio_err)
        require(sig_ratio_err < 1e-8, f"task {task_id} idx {k}: sigma_M 2*pi bug identity failed")
        max_sig_true = max(max_sig_true, abs(sig_true))
        max_keta = max(max_keta, r["k_eta"])

        # Proposition 1B: Exact Poincaré/Jensen Ohmic ceiling tau_E^Ohm / tau_A <= S / (8 pi^2).
        if k >= 1:
            tauR_ohm = (r["E_B"] / r["eps_B"]) / r["tau_A"]
            ceil_val = r["S"] / (8.0 * math.pi ** 2)
            ratio = tauR_ohm / ceil_val
            require(ratio <= 1.0 + 1e-9, f"task {task_id} idx {k}: Ohmic Poincaré ceiling violated ({ratio})")
            max_ohm_ceil_ratio = max(max_ohm_ceil_ratio, ratio)

            prev = ts[k - 1]
            dlt = r["t"] - prev["t"]
            rate = abs((math.log(r["E_B"]) - math.log(prev["E_B"])) / dlt)
            pred = (1.0 / rate) / r["tau_A"]
            max_tau_err = max(max_tau_err, abs(pred - r["tau_E_over_tau_A"]))

    require(max_tau_err < 1e-6, f"task {task_id}: tau_E_over_tau_A FD mismatch {max_tau_err}")

    # 3. Recompute late-time summary quantities (start_fit = len(ts)//2 = 60).
    s0 = len(ts) // 2
    late = ts[s0:]
    t_fit = [r["t"] for r in late]
    EB_fit = [r["E_B"] for r in late]
    lB_fit = [r["l_B"] for r in late]
    IH_fit = [r["I_H_k12"] for r in late]
    S_fit = [r["S"] for r in late]
    p_E = -ols_fit_loglog(t_fit, EB_fit)
    p_l = ols_fit_loglog(t_fit, lB_fit)
    p_IH = ols_fit_loglog(t_fit, IH_fit)
    p_S = ols_fit_loglog(t_fit, S_fit)
    p_IH1 = ols_fit_loglog(t_fit, [r["I_H_k1"] for r in late])
    p_IH3 = ols_fit_loglog(t_fit, [r["I_H_k13"] for r in late])
    require(abs(p_E - s["exponent_p_E"]) < 1e-7, f"task {task_id}: exponent_p_E mismatch")
    require(abs(p_l - s["exponent_p_l"]) < 1e-7, f"task {task_id}: exponent_p_l mismatch")
    require(abs(p_IH - s["exponent_p_IH"]) < 1e-7, f"task {task_id}: exponent_p_IH mismatch")

    tauR_late_vals = [r["tau_E_over_tau_A"] for r in late]
    tauR_mean = float(np.mean(tauR_late_vals))
    tauR_std = float(np.std(tauR_late_vals))
    S_late_mean = float(np.mean(S_fit))
    Re_late_mean = float(np.mean([r["Re"] for r in late]))
    require(abs(tauR_mean - s["tau_E_over_tau_A_late_mean"]) < 1e-7, f"task {task_id}: tauR_mean mismatch")
    require(abs(tauR_std - s["tau_E_over_tau_A_late_std"]) < 1e-7, f"task {task_id}: tauR_std mismatch")
    require(abs(S_late_mean - s["S_late_mean"]) < 1e-5, f"task {task_id}: S_late_mean mismatch")
    require(abs(Re_late_mean - S_late_mean / obj["P_m"]) < 1e-4, f"task {task_id}: Re_late != S_late/P_m")

    # 4. Proposition 1C: Helicity decay-rate ceiling on [30, 60].
    hm_30 = abs(ts[s0]["H_M"])
    hm_60 = abs(ts[-1]["H_M"])
    dlnH_rate = abs((math.log(hm_60) - math.log(hm_30)) / (ts[-1]["t"] - ts[s0]["t"]))
    dlnE_ohm_mean = float(np.mean([r["eps_B"] / r["E_B"] for r in late]))
    hel_ceil_vals = [
        math.sqrt(8.0 * math.pi ** 2 * ((r["E_B"] / r["eps_B"]) / r["tau_A"]) / r["S"])
        / (2.0 * math.pi * abs(r["sigma_M"]))
        for r in late
    ]
    hel_ceil_mean = float(np.mean(hel_ceil_vals))
    require(dlnH_rate / dlnE_ohm_mean <= hel_ceil_mean, f"task {task_id}: helicity decay ceiling violated")

    # 5. Proposition 1D: Exact current-sheet wavenumber identity k_J l_B = sqrt(S / (2 tauR_ohm)).
    r_last = ts[-1]
    kJ_lB = math.sqrt(r_last["eps_B"] / (2.0 * obj["eta_m"] * r_last["E_B"])) * r_last["l_B"]
    kJ_lB_id = math.sqrt(r_last["S"] / (2.0 * (r_last["E_B"] / r_last["eps_B"]) / r_last["tau_A"]))
    require(abs(kJ_lB - kJ_lB_id) < 1e-6, f"task {task_id}: k_J l_B identity mismatch")

    # 6. Energy balance: full [0, 60] (trapezoid), [0, 0.5] spike, and [30, 60] piecewise power law.
    t_arr = np.asarray([r["t"] for r in ts], dtype=float)
    Et_arr = np.asarray([r["E_B"] + r["E_u"] for r in ts], dtype=float)
    eps_arr = np.asarray([r["eps_B"] + r["eps_u"] for r in ts], dtype=float)
    bal_all = float(((Et_arr[0] - Et_arr[-1]) - np.trapezoid(eps_arr, t_arr)) / Et_arr[0])
    bal_0_05 = float(((Et_arr[0] - Et_arr[1]) - 0.5 * (t_arr[1] - t_arr[0]) * (eps_arr[0] + eps_arr[1])) / Et_arr[0])
    tm, Em, em = t_arr[s0:], Et_arr[s0:], eps_arr[s0:]
    dE_late = float(Em[0] - Em[-1])
    bal_late_trap = float((dE_late - np.trapezoid(em, tm)) / dE_late)
    pl_int = 0.0
    for j in range(len(tm) - 1):
        q = -math.log(float(em[j + 1] / em[j])) / math.log(float(tm[j + 1] / tm[j]))
        amp = float(em[j]) * float(tm[j]) ** q
        pl_int += amp * (float(tm[j + 1]) ** (1.0 - q) - float(tm[j]) ** (1.0 - q)) / (1.0 - q)
    bal_late_pl = float((dE_late - pl_int) / dE_late)
    require(abs(bal_late_trap) < 2e-3 and abs(bal_late_pl) < 2e-3,
            f"task {task_id}: late energy balance residual too large ({bal_late_trap}, {bal_late_pl})")

    # 7. Spectral dissipation tail fraction f_tail = sum_{k=70..85} k^2 E_B(k) / sum_{k=1..85} k^2 E_B(k).
    ks = np.arange(len(sbf), dtype=float)
    dspec = ks * ks * sbf
    f_tail = float(dspec[70:86].sum() / dspec[1:86].sum())
    kSP_60 = (2.0 * math.pi / r_last["l_B"]) * math.sqrt(r_last["S"]) * (1.0 + obj["P_m"]) ** (-0.25)
    kSP_30 = (2.0 * math.pi / ts[s0]["l_B"]) * math.sqrt(ts[s0]["S"]) * (1.0 + obj["P_m"]) ** (-0.25)
    tauR_ohm_late = float(np.mean([(r["E_B"] / r["eps_B"]) / r["tau_A"] for r in late]))
    tauR_tot_late = float(np.mean([((r["E_B"] + r["E_u"]) / (r["eps_B"] + r["eps_u"])) / r["tau_A"] for r in late]))
    f_ohm_late = float(np.mean([r["eps_B"] / (r["eps_B"] + r["eps_u"]) for r in late]))
    Eu_EB_late = float(np.mean([r["E_u"] / r["E_B"] for r in late]))

    return {
        "task_id": task_id,
        "seed": obj["seed"],
        "P_m": obj["P_m"],
        "eta_m": obj["eta_m"],
        "nu": obj["nu"],
        "S_late": S_late_mean,
        "Re_late": Re_late_mean,
        "S_final": r_last["S"],
        "tauR_late": tauR_mean,
        "tauR_std": tauR_std,
        "tauR_ohm_late": tauR_ohm_late,
        "tauR_tot_late": tauR_tot_late,
        "p_E": p_E,
        "p_l": p_l,
        "p_S": p_S,
        "p_IH1": p_IH1,
        "p_IH12": p_IH,
        "p_IH13": p_IH3,
        "k_eta_60": s["k_eta_final"],
        "k_eta_30": ts[s0]["k_eta"],
        "k_eta_max": max_keta,
        "k_nu_60": s["k_nu_final"],
        "kSP_60": kSP_60,
        "kSP_30": kSP_30,
        "f_tail": f_tail,
        "EB85_over_pk": float(sbf[85] / sbf[1:].max()),
        "sig_true_60": 2.0 * math.pi * r_last["sigma_M"],
        "max_sig_true": max_sig_true,
        "hm_ratio_60_30": hm_60 / hm_30,
        "lB_over_L_60": r_last["l_B"] / (2.0 * math.pi),
        "IH1_over_IH3_60": r_last["I_H_k1"] / r_last["I_H_k13"],
        "Jrat_60": s["J_max_over_J_rms_final"],
        "kJ_lB_60": kJ_lB,
        "f_ohm_late": f_ohm_late,
        "Eu_EB_late": Eu_EB_late,
        "bal_all": bal_all,
        "bal_0_05": bal_0_05,
        "bal_late_trap": bal_late_trap,
        "bal_late_pl": bal_late_pl,
        "ohm_ceil_ratio": max_ohm_ceil_ratio,
        "err_eb0": err_eb0,
        "err_ebf": err_ebf,
        "err_euf": err_euf,
        "max_tau_err": max_tau_err,
        "max_sig_ratio_err": max_sig_ratio_err,
        "max_re_err": max_re_err,
        "dlnH_over_dlnE": dlnH_rate / dlnE_ohm_mean,
        "hel_ceil_mean": hel_ceil_mean,
    }


def check_resolution_ranking(rows: list[dict[str, Any]]) -> tuple[float, float, float, float]:
    ksp = [r["kSP_60"] for r in rows]
    keta = [r["k_eta_60"] for r in rows]
    ft = [r["f_tail"] for r in rows]
    rho_sp_all = spearman_corr(ksp, ft)
    rho_eta_all = spearman_corr(keta, ft)
    nz = [r for r in rows if r["f_tail"] > 1e-6]
    rho_sp_nz = spearman_corr([r["kSP_60"] for r in nz], [r["f_tail"] for r in nz])
    rho_eta_nz = spearman_corr([r["k_eta_60"] for r in nz], [r["f_tail"] for r in nz])
    require(abs(rho_sp_all - 1.0) < 1e-12, f"Expected Spearman(kSP_60, f_tail)=1.0, got {rho_sp_all}")
    require(abs(rho_sp_nz - 1.0) < 1e-12, f"Expected Spearman(kSP_60, f_tail | >1e-6)=1.0, got {rho_sp_nz}")
    require(rho_sp_nz > rho_eta_nz + 0.1, "k_SP should strictly outperform k_eta on non-roundoff tail")
    return rho_sp_all, rho_eta_all, rho_sp_nz, rho_eta_nz


def verify_prop1_symbolic_and_arb() -> dict[str, Any]:
    """Verify exact Proposition 1 constants and extremal Beltrami tightness."""
    # Symbolic Hölder/Jensen check for single-shell saturation.
    k0, E, eta, ell = sp.symbols("k0 E eta ell", positive=True)
    # Single shell k = k0: <k^-1> = 1/k0, l_B = 2*pi/k0, eps_B = 2*eta*k0^2*E, S = vA*l_B/eta
    vA = sp.sqrt(2 * E)
    lB = 2 * sp.pi / k0
    tauA = lB / vA
    epsB = 2 * eta * k0 ** 2 * E
    S = vA * lB / eta
    tauR_ohm = (E / epsB) / tauA
    require(sp.simplify(tauR_ohm - S / (8 * sp.pi ** 2)) == 0, "Single-shell ceiling saturation failed")
    # (3*pi/4)<k^-1> convention: l_B^(3pi/4) = (3/8)*l_B => S^(3pi/4) = (3/8)*S, tauR^(3pi/4) = (8/3)*tauR
    c_conv = sp.Rational(3, 8)
    require(sp.simplify((tauR_ohm / c_conv) - (S * c_conv) / (8 * sp.pi ** 2 * c_conv ** 2)) == 0,
            "Convention scaling mismatch")
    require(sp.simplify(1 / (8 * sp.pi ** 2 * c_conv ** 2) - 1 / (sp.Rational(9, 8) * sp.pi ** 2)) == 0,
            "3pi/4 Poincaré constant mismatch")

    # 80-dps arb certified constants
    one_over_8pi2 = arb(1) / (arb(8) * PI_ARB ** 2)
    conv_8_3 = arb(8) / arb(3)
    two_pi = arb(2) * PI_ARB
    # Exact 3-mode non-trivial check: E_B=1/2, weights p=(0.2,0.5,0.3), k=(2,5,11)
    ps = [arb("0.2"), arb("0.5"), arb("0.3")]
    ks = [arb(2), arb(5), arb(11)]
    invk = sum(p / k for p, k in zip(ps, ks))
    k2 = sum(p * k * k for p, k in zip(ps, ks))
    require(k2 * invk * invk >= arb(1), "Discrete Jensen k^2 >= <k^-1>^-2 failed")
    # Check helicity decay ceiling equality on Beltrami mode (|sigma_M|=1, tauR_ohm = S/(8 pi^2)).
    tauR_over_S = one_over_8pi2
    hel_factor = (arb(8) * PI_ARB ** 2 * tauR_over_S).sqrt() / arb(1)
    require(abs(hel_factor - arb(1)) < arb("1e-75"), "Beltrami helicity ceiling equality failed")
    return {
        "inv_8pi2": fmt_bracket(one_over_8pi2, 8),
        "conv_factor_8_3": fmt_bracket(conv_8_3, 8),
        "conv_factor_2pi": fmt_bracket(two_pi, 8),
        "sigma_M_bias_2pi": fmt_bracket(two_pi, 8),
        "jensen_3mode_ratio": fmt_bracket(k2 * invk * invk, 6),
    }


def verify_prop2_scaling_algebra() -> dict[str, Any]:
    """Symbolically prove the universal (a, b, alpha) -> (p_l, p_E, p_S) decay law."""
    a, b, alpha = sp.symbols("a b alpha", positive=True)
    Delta = 2 * a * (1 + alpha) + b * (1 - alpha)
    p_l = sp.simplify(2 * a / Delta)
    p_E = sp.simplify(2 * b / Delta)
    p_S = sp.simplify((2 * a - b) / Delta)  # S(t) ~ t^{p_S}, so p_S < 0 means S decays
    # Verify invariants: a*(-p_E) + b*p_l = 0 and tau_E/tau_A ~ S^alpha => t ~ l_B^{1+alpha} E_B^{(alpha-1)/2}
    require(sp.simplify(-a * p_E + b * p_l) == 0, "Invariant conservation exponent identity failed")
    require(sp.simplify((1 + alpha) * p_l - sp.Rational(1, 2) * (alpha - 1) * p_E - 1) == 0,
            "Timescale exponent identity failed")
    require(sp.simplify((p_l - p_E / 2) - p_S) == 0, "Lundquist exponent identity failed")

    # Verify exact known table values
    table_checks = [
        ("helicity", 1, 1, sp.Rational(0), sp.Rational(2, 3), sp.Rational(2, 3), sp.Rational(1, 3)),
        ("helicity", 1, 1, sp.Rational(1, 2), sp.Rational(4, 7), sp.Rational(4, 7), sp.Rational(2, 7)),
        ("helicity", 1, 1, sp.Rational(1), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 4)),
        ("anastrophy", 1, 2, sp.Rational(0), sp.Rational(1, 2), sp.Rational(1), sp.Rational(0)),
        ("anastrophy", 1, 2, sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1), sp.Rational(0)),
        ("anastrophy", 1, 2, sp.Rational(1), sp.Rational(1, 2), sp.Rational(1), sp.Rational(0)),
        ("hosking", 2, 5, sp.Rational(0), sp.Rational(4, 9), sp.Rational(10, 9), sp.Rational(-1, 9)),
        ("hosking", 2, 5, sp.Rational(1, 4), sp.Rational(16, 35), sp.Rational(8, 7), sp.Rational(-4, 35)),
        ("hosking", 2, 5, sp.Rational(1, 2), sp.Rational(8, 17), sp.Rational(20, 17), sp.Rational(-2, 17)),
        ("hosking", 2, 5, sp.Rational(1), sp.Rational(1, 2), sp.Rational(5, 4), sp.Rational(-1, 8)),
        ("saffman", 1, 3, sp.Rational(0), sp.Rational(2, 5), sp.Rational(6, 5), sp.Rational(-1, 5)),
        ("loitsyansky", 1, 5, sp.Rational(0), sp.Rational(2, 7), sp.Rational(10, 7), sp.Rational(-3, 7)),
    ]
    out_rows = []
    for name, av, bv, alv, pl_e, pE_e, pS_e in table_checks:
        subs = {a: av, b: bv, alpha: alv}
        require(sp.simplify(p_l.subs(subs) - pl_e) == 0, f"Proposition 2 {name} alpha={alv} p_l mismatch")
        require(sp.simplify(p_E.subs(subs) - pE_e) == 0, f"Proposition 2 {name} alpha={alv} p_E mismatch")
        require(sp.simplify(p_S.subs(subs) - pS_e) == 0, f"Proposition 2 {name} alpha={alv} p_S mismatch")
        out_rows.append((name, str(alv), str(pl_e), str(pE_e), str(pS_e)))

    # Verify exact conformal-time FLRW invariance in ultrarelativistic radiation era
    # a(tau) ~ tau, T ~ a^{-1}, eta_phys ~ T^{-1} => eta_conf = a^{-1} eta_phys = const;
    # nu_phys ~ T^{-1} => nu_conf = a^{-1} nu_phys = const.
    tau, a0, c_e, c_n = sp.symbols("tau a0 c_e c_n", positive=True)
    aa = a0 * tau
    T = 1 / aa
    eta_conf = (c_e / T) / aa
    nu_conf = (c_n / T) / aa
    require(sp.simplify(sp.diff(eta_conf, tau)) == 0 and sp.simplify(sp.diff(nu_conf, tau)) == 0,
            "Conformal-time invariance check failed")
    return {"table": out_rows, "hosking_sp_pE": fmt_bracket(arb(20) / arb(17), 8),
            "hosking_sp_pl": fmt_bracket(arb(8) / arb(17), 8)}


def arb_ols_fit(rows: list[dict[str, Any]], dep_key: str, use_one_plus_pm: bool = True) -> dict[str, Any]:
    """Exact 80-dps python-flint arb OLS for ln(dep) = b0 + a*ln(S) + b*ln(Pm or 1+Pm)."""
    n = len(rows)
    require(n >= 5, f"Too few rows for OLS: {n}")
    X_list = []
    y_list = []
    for r in rows:
        pm_val = arb(str(r["P_m"]))
        if use_one_plus_pm:
            pm_val = pm_val + arb(1)
        X_list.append([arb(1), arb(str(r["S_late"])).log(), pm_val.log()])
        y_list.append([arb(str(r[dep_key])).log()])
    X = arb_mat(X_list)
    y = arb_mat(y_list)
    XT = X.transpose()
    XTX = XT * X
    XTX_inv = XTX.inv()
    beta = XTX_inv * (XT * y)
    res = y - X * beta
    rss = sum(res[i, 0] * res[i, 0] for i in range(n))
    y_mean = sum(y[i, 0] for i in range(n)) / arb(n)
    tss = sum((y[i, 0] - y_mean) ** 2 for i in range(n))
    r2 = arb(1) - rss / tss
    s2 = rss / arb(n - 3)
    rms = (rss / arb(n)).sqrt()
    se = [(s2 * XTX_inv[j, j]).sqrt() for j in range(3)]
    # 2x2 sub-covariance for joint F_{2, n-3} test of (alpha, beta) = (a0, b0)
    cov2 = arb_mat([[s2 * XTX_inv[1, 1], s2 * XTX_inv[1, 2]],
                    [s2 * XTX_inv[2, 1], s2 * XTX_inv[2, 2]]])
    cov2_inv = cov2.inv()

    def f_test(a0: arb, b0: arb) -> tuple[arb, arb]:
        dv = arb_mat([[beta[1, 0] - a0], [beta[2, 0] - b0]])
        f_val = (dv.transpose() * cov2_inv * dv)[0, 0] / arb(2)
        return f_val, f_pvalue_arb(f_val, 2, n - 3)

    f00, p00 = f_test(arb(0), arb(0))
    f10, p10 = f_test(arb(1), arb(0))
    f0250, p0250 = f_test(arb(1) / arb(4), arb(0))
    f05025, p05025 = f_test(arb(1) / arb(2), arb(1) / arb(4))
    f0505, p0505 = f_test(arb(1) / arb(2), arb(1) / arb(2))
    return {
        "n": n,
        "C": beta[0, 0].exp(),
        "a": beta[1, 0],
        "se_a": se[1],
        "b": beta[2, 0],
        "se_b": se[2],
        "R2": r2,
        "rms": rms,
        "F_0_0": f00,
        "p_0_0": p00,
        "F_1_0": f10,
        "p_1_0": p10,
        "F_025_0": f0250,
        "p_025_0": p0250,
        "F_05_025": f05025,
        "p_05_025": p05025,
        "F_05_05": f0505,
        "p_05_05": p0505,
    }


def arb_ols_interaction(rows: list[dict[str, Any]], dep_key: str) -> dict[str, Any]:
    """Exact 80-dps arb OLS for ln(dep) = b0 + a*ln(S) + b*ln(1+Pm) + g*ln(S)*ln(1+Pm)."""
    n = len(rows)
    require(n >= 6, f"Too few rows for interaction OLS: {n}")
    X_list = []
    y_list = []
    for r in rows:
        lS = arb(str(r["S_late"])).log()
        lP = (arb(str(r["P_m"])) + arb(1)).log()
        X_list.append([arb(1), lS, lP, lS * lP])
        y_list.append([arb(str(r[dep_key])).log()])
    X = arb_mat(X_list)
    y = arb_mat(y_list)
    XT = X.transpose()
    XTX_inv = (XT * X).inv()
    beta = XTX_inv * (XT * y)
    res = y - X * beta
    rss = sum(res[i, 0] * res[i, 0] for i in range(n))
    y_mean = sum(y[i, 0] for i in range(n)) / arb(n)
    tss = sum((y[i, 0] - y_mean) ** 2 for i in range(n))
    r2 = arb(1) - rss / tss
    s2 = rss / arb(n - 4)
    se = [(s2 * XTX_inv[j, j]).sqrt() for j in range(4)]
    t_g = beta[3, 0] / se[3]
    p_g = t_pvalue_2sided_arb(t_g, n - 4)
    return {
        "n": n,
        "a": beta[1, 0],
        "se_a": se[1],
        "b": beta[2, 0],
        "se_b": se[2],
        "g": beta[3, 0],
        "se_g": se[3],
        "t_g": t_g,
        "p_g": p_g,
        "R2": r2,
    }


def verify_empirical_regressions(rows: list[dict[str, Any]], expected_a_bounds: tuple[float, float] = (0.45, 0.65)) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run certified 80-dps arb regressions and interaction tests across full and filtered subsets."""
    subsets = {
        "all16_pm1": (rows, "tauR_late", True),
        "all16_pm": (rows, "tauR_late", False),
        "ksp60_res_12": ([r for r in rows if r["kSP_60"] <= K_DEALIAS], "tauR_late", True),
        "ksp60_S100_11": ([r for r in rows if r["kSP_60"] <= K_DEALIAS and r["S_late"] >= 100.0], "tauR_late", True),
        "ftail_001_11": ([r for r in rows if r["f_tail"] <= 0.01], "tauR_late", True),
        "keta60_res_11": ([r for r in rows if r["k_eta_60"] <= K_DEALIAS], "tauR_late", True),
        "keta30_res_10": ([r for r in rows if r["k_eta_30"] <= K_DEALIAS], "tauR_late", True),
        "all16_ohm": (rows, "tauR_ohm_late", True),
        "ksp60_res_ohm_12": ([r for r in rows if r["kSP_60"] <= K_DEALIAS], "tauR_ohm_late", True),
        "ftail_001_ohm_11": ([r for r in rows if r["f_tail"] <= 0.01], "tauR_ohm_late", True),
        "sig_lt_010_8": ([r for r in rows if abs(r["sig_true_60"]) < 0.10], "tauR_late", True),
        "sig_lt_010_ohm_8": ([r for r in rows if abs(r["sig_true_60"]) < 0.10], "tauR_ohm_late", True),
    }
    require(len(subsets["ksp60_res_12"][0]) == 12, "Expected 12 runs with k_SP,60 <= k_dealias")
    require(len(subsets["ftail_001_11"][0]) == 11, "Expected 11 runs with f_tail <= 0.01")
    require(len(subsets["keta60_res_11"][0]) == 11, "Expected 11 runs with k_eta,60 <= k_dealias")
    require(len(subsets["keta30_res_10"][0]) == 10, "Expected 10 runs with k_eta,30 <= k_dealias")
    require(len(subsets["sig_lt_010_8"][0]) == 8, "Expected 8 runs with |sigma_M_true(60)| < 0.10")

    results: dict[str, Any] = {}
    for name, (sub, dep, flag) in subsets.items():
        results[name] = arb_ols_fit(sub, dep, flag)

    interactions = {
        "all16_tauR": arb_ols_interaction(rows, "tauR_late"),
        "ksp60_12_tauR": arb_ols_interaction(subsets["ksp60_res_12"][0], "tauR_late"),
        "all16_ohm": arb_ols_interaction(rows, "tauR_ohm_late"),
        "ksp60_12_ohm": arb_ols_interaction(subsets["ksp60_res_ohm_12"][0], "tauR_ohm_late"),
    }

    # Sanity & physical bounds checks (also exercised by tamper test T10).
    res12 = results["ksp60_res_12"]
    require(arb(str(expected_a_bounds[0])) <= res12["a"] and res12["a"] <= arb(str(expected_a_bounds[1])),
            f"Resolved alpha {res12['a']} outside expected interval {expected_a_bounds}")
    require(res12["F_025_0"] > arb(100), "Expected strong rejection of (alpha,beta)=(1/4,0)")
    require(res12["F_05_05"] > arb(100), "Expected strong rejection of (alpha,beta)=(1/2,1/2)")
    require(res12["F_0_0"] > arb(500), "Expected strong rejection of Alfvenic (0,0)")
    require(res12["F_1_0"] > arb(100), "Expected strong rejection of resistive (1,0)")
    require(res12["b"] > arb("0.10"), "Expected positive visco-resistive Pm exponent")
    # Verify exact p-value rejections vs non-rejections at alpha=0.05.
    for key in ("all16_pm1", "all16_pm", "ksp60_res_12", "ftail_001_11", "ksp60_res_ohm_12"):
        require(results[key]["p_05_025"] < arb("0.05"), f"Expected p(0.5,0.25) < 0.05 for {key}")
    require(results["all16_ohm"]["p_05_025"] > arb("0.05"), "Expected p(0.5,0.25) > 0.05 for all16_ohm")
    for key in ("all16_tauR", "all16_ohm", "ksp60_12_ohm"):
        require(interactions[key]["g"] < arb(0) and interactions[key]["p_g"] < arb("0.05"),
                f"Expected significant negative interaction for {key}")
    return results, interactions


def verify_bnv24_2pi_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare Task 3 (P_m=1) and BNV24 (arXiv:2401.08569) Table 1 in matching 2*pi units."""
    # BNV24 Sec. 2 defines xi_M = <k^-1> and tau = C_M * xi_M / v_A, so l_B = 2*pi * xi_M,
    # S_2pi = 2*pi * Lu, and C_M = 2*pi * (tau_E / tau_A).
    bnv_table1 = [
        ("M0", 10, arb(5400), arb("36.0")),
        ("M1", 5, arb(5830), arb("30.5")),
        ("M2", 2, arb(2354), arb("26.2")),
        ("M3", 5, arb(2186), arb("25.6")),
        ("M4", 2, arb(823), arb("20.1")),
        ("M5", 1, arb(386), arb("14.5")),
    ]
    s2pi_vals = [arb(2) * PI_ARB * lu for _, _, lu, _ in bnv_table1]
    re2pi_vals = [lu / arb(pm) for _, pm, lu, _ in bnv_table1]
    t3 = rows[3]
    lu_t3 = arb(str(t3["S_late"])) / (arb(2) * PI_ARB)
    cm_t3 = arb(str(t3["tauR_late"])) * (arb(2) * PI_ARB)
    lu_m5, cm_m5 = bnv_table1[5][2], bnv_table1[5][3]
    lu_m4, cm_m4 = bnv_table1[4][2], bnv_table1[4][3]
    lu_m2, cm_m2 = bnv_table1[2][2], bnv_table1[2][3]
    slope_t3_m5 = (cm_m5 / cm_t3).log() / (lu_m5 / lu_t3).log()
    slope_m4_m2 = (cm_m2 / cm_m4).log() / (lu_m2 / lu_m4).log()
    return {
        "S2pi_min": min(s2pi_vals),
        "S2pi_max": max(s2pi_vals),
        "Re2pi_bnv_min": min(re2pi_vals),
        "Re2pi_bnv_max": max(re2pi_vals),
        "t3_Lu": lu_t3,
        "t3_CM": cm_t3,
        "slope_t3_m5": slope_t3_m5,
        "slope_m4_m2": slope_m4_m2,
    }


def verify_prop3_reconnection_and_grid(lsu_outflow_exp: sp.Rational = sp.Rational(1, 2)) -> dict[str, Any]:
    """Derive Park-Monticello-White (1984) and LSU (2013) exponents and N_min(S, Pm)."""
    L, vA, eta, Pm, S, Sc0 = sp.symbols("L vA eta Pm S Sc0", positive=True)
    # 1. Exact Park-Monticello-White (1984) momentum + mass + Ohm balance:
    # u_i * L = u_o * delta, u_i = eta / delta => u_o = eta * L / delta^2.
    # vA^2 / L = u_o^2 / L + (Pm * eta) * u_o / delta^2 = eta^2 * (1 + Pm) * L / delta^4.
    delta = sp.symbols("delta", positive=True)
    eq = sp.Eq(vA ** 2 / L, eta ** 2 * (1 + Pm) * L / delta ** 4)
    delta_sol = [s for s in sp.solve(eq, delta) if s.is_positive][0]
    delta_SP = sp.simplify(delta_sol.subs(eta, vA * L / S))
    u_o = sp.simplify((eta * L / delta_sol ** 2).subs(eta, vA * L / S))
    u_i = sp.simplify((eta / delta_sol).subs(eta, vA * L / S))
    tauR = sp.simplify(vA / u_i)
    require(sp.simplify(delta_SP / (L * S ** (-sp.Rational(1, 2)) * (1 + Pm) ** sp.Rational(1, 4))) == 1,
            "PMW84 delta_SP mismatch")
    require(sp.simplify(u_o / (vA * (1 + Pm) ** (-sp.Rational(1, 2)))) == 1, "PMW84 u_o mismatch")
    require(sp.simplify(tauR / (S ** sp.Rational(1, 2) * (1 + Pm) ** sp.Rational(1, 4))) == 1, "PMW84 tauR mismatch")

    # 2. LSU (2013) plasmoid onset: gamma_max * tau_A ~ S^{1/4} (1+Pm)^{-5/8},
    # tau_out / tau_A = (vA / u_o) = (1 + Pm)^{lsu_outflow_exp}.
    gamma_tau_out = sp.simplify(S ** sp.Rational(1, 4) * (1 + Pm) ** (-sp.Rational(5, 8)) * (1 + Pm) ** lsu_outflow_exp)
    require(sp.simplify(gamma_tau_out - S ** sp.Rational(1, 4) * (1 + Pm) ** (-sp.Rational(1, 8))) == 0,
            "LSU13 gamma_max * tau_out exponent mismatch")
    # Setting gamma_max * tau_out = Sc0^{1/4} => S_c(Pm) = Sc0 * (1 + Pm)^{1/2}
    Sc_Pm = Sc0 * (1 + Pm) ** sp.Rational(1, 2)
    tauR_pl = sp.simplify(tauR.subs(S, Sc_Pm))
    require(sp.simplify(tauR_pl / (Sc0 ** sp.Rational(1, 2) * (1 + Pm) ** sp.Rational(1, 2))) == 1,
            "LSU13 marginal-sheet plasmoid rate exponent mismatch")

    # 3. Minimum 2/3-dealiased grid size N_min(S, Pm) to resolve k_SP <= N/3 with l_B = L_box/4 (k_eff = 4):
    # k_SP = 4 * S^{1/2} * (1 + Pm)^{-1/4} <= N / 3  =>  N >= 12 * S^{1/2} * (1 + Pm)^{-1/4}.
    # For S = S_c(Pm) = 10^4 * (1 + Pm)^{1/2}:
    # k_SP(S_c(Pm)) = 4 * 10^2 = 400 (Pm-INDEPENDENT!), so N_min >= 1200 (1200^3 minimum just to hit onset,
    # assuming 1 mode per sheet half-width; with >= 4 modes per delta_SP, N_min >= 4800!).
    sc0_arb = arb(10000)
    k_eff = arb(4)
    grid_table = {}
    for pm_i in (1, 4, 16, 64, 10 ** 6):
        sc_val = sc0_arb * (arb(1 + pm_i)).sqrt()
        ksp_sc = k_eff * sc_val.sqrt() * (arb(1 + pm_i)) ** (arb(-1) / arb(4))
        n_min_1x = arb(3) * ksp_sc
        n_min_4x = arb(12) * ksp_sc
        require(abs(n_min_1x - arb(1200)) < arb("1e-70"), "Expected Pm-independent N_min_1x = 1200 at S_c(Pm)")
        grid_table[pm_i] = {
            "Sc": fmt_bracket(sc_val, 2),
            "N_min_1x": fmt_bracket(n_min_1x, 2),
            "N_min_4x": fmt_bracket(n_min_4x, 2),
        }
    # Early-Universe example: S = 10^{12}, Pm = 10^6 => N_min_1x = 12 * 10^6 * (1+10^6)^{-1/4} ~ 3.79e5
    n_min_ew = arb(12) * (arb(10) ** 12).sqrt() * (arb(1 + 10 ** 6)) ** (arb(-1) / arb(4))
    return {
        "grid_table": grid_table,
        "N_min_1x_S1e12_Pm1e6": fmt_bracket(n_min_ew, 1),
    }


def verify_lemma1_helicity_crossover() -> dict[str, Any]:
    """Certify helicity-dominance crossover factor t_hel / t_0 = |sigma_M(0)|^{-1/(p_E - p_l)}."""
    exponents = {
        "hosking_fast_a0": arb(10) / arb(9) - arb(4) / arb(9),   # 2/3
        "hosking_sp_a05": arb(20) / arb(17) - arb(8) / arb(17),  # 12/17
        "hosking_res_a1": arb(5) / arb(4) - arb(1) / arb(2),     # 3/4
    }
    out = {}
    for name, dp in exponents.items():
        inv_dp = arb(1) / dp
        row = {"pE_minus_pl": fmt_bracket(dp, 6), "inv_dp": fmt_bracket(inv_dp, 6)}
        for sig0_str in ("0.001", "0.01", "0.1"):
            sig0 = arb(sig0_str)
            ratio = sig0 ** (-inv_dp)
            row[f"sig_{sig0_str}"] = fmt_bracket(ratio, 3)
        out[name] = row
    return out


def _scan_text_privacy_and_hygiene(text: str, label: str) -> None:
    if "\r" in text:
        raise VerificationError(f"{label}: contains CRLF/CR")
    if text and not text.endswith("\n"):
        raise VerificationError(f"{label}: missing trailing newline")
    for idx, line in enumerate(text.splitlines(), 1):
        if line != line.rstrip(" \t"):
            raise VerificationError(f"{label}:{idx}: trailing whitespace")
    for marker in DRAFT_MARKERS:
        if marker in text:
            raise VerificationError(f"{label}: contains draft marker {marker!r}")
    if EMAIL_RE.search(text):
        raise VerificationError(f"{label}: contains email address")
    if UUID_RE.search(text):
        raise VerificationError(f"{label}: contains UUID")

    low = text.lower()
    for tok in re.findall(r"[a-z0-9]+", low):
        if _sha256_str(tok) in FORBIDDEN_TOKEN_SHA256:
            raise VerificationError(f"{label}: forbidden private token detected (sha256 match)")
    for tok in re.findall(r"/[a-z0-9_]+", low):
        if _sha256_str(tok) in FORBIDDEN_SLASH_PREFIX_SHA256:
            raise VerificationError(f"{label}: forbidden absolute path prefix detected")
    for m in re.finditer(r"\b([a-z]+)\d+\b", low):
        if _sha256_str(m.group(1)) in FORBIDDEN_NODE_PREFIX_SHA256:
            raise VerificationError(f"{label}: forbidden node/login hostname pattern detected")
    for run in re.findall(r"\d{8,}", text):
        for start in range(len(run) - 7):
            if _sha256_str(run[start:start + 8]) in FORBIDDEN_JOB8_SHA256:
                raise VerificationError(f"{label}: forbidden 8-digit identifier detected")


def privacy_and_hygiene_scan(root: Path) -> tuple[int, int]:
    """Scan every file in root (including decompressed .json.gz) and reject clutter."""
    # Reject __pycache__ and .pyc anywhere outside .git metadata.
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        dp = Path(dirpath)
        require("__pycache__" not in dirnames, f"Forbidden __pycache__ in {dp}")
        for fn in filenames:
            require(not fn.endswith(".pyc"), f"Forbidden .pyc file {dp / fn}")

    text_files = 0
    gz_files = 0
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith(".git/") or rel.startswith("trace/"):
            continue
        if rel.endswith(".json.gz"):
            raw = gzip.decompress(p.read_bytes()).decode("utf-8")
            _scan_text_privacy_and_hygiene(raw, f"{rel}[decompressed]")
            gz_files += 1
        elif rel == "check_output.txt":
            # Scanned via text rules (check_output.txt is generated strictly by verify.py).
            _scan_text_privacy_and_hygiene(p.read_text(encoding="utf-8"), rel)
            text_files += 1
        else:
            _scan_text_privacy_and_hygiene(p.read_text(encoding="utf-8"), rel)
            text_files += 1
    return text_files, gz_files


def run_tamper_tests(shards: list[dict[str, Any]], rows: list[dict[str, Any]]) -> int:
    """12 non-tautological fail-closed tamper tests invoking the actual verifier functions."""
    def expect_fail(label: str, fn: Any) -> None:
        try:
            fn()
        except VerificationError:
            return
        raise VerificationError(f"Tamper test {label} unexpectedly PASSED")

    # T1: Corrupted gzip mtime (non-deterministic header).
    def t1() -> None:
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=9, mtime=12345) as gz:
            gz.write(b"{}")
        check_gzip_deterministic_header(buf.getvalue(), "t1.json.gz")
    expect_fail("T1_gzip_mtime", t1)

    # T2: Corrupted shard byte on disk inside a temp clone of manifest + shard 0.
    def t2() -> None:
        with tempfile.TemporaryDirectory() as td:
            tr = Path(td)
            (tr / "data").mkdir()
            (tr / "solve.cpp").write_bytes((REPO_ROOT / "solve.cpp").read_bytes())
            (tr / "data" / "manifest.json").write_bytes((REPO_ROOT / "data" / "manifest.json").read_bytes())
            for i in range(16):
                b = bytearray((REPO_ROOT / "data" / f"results_{i}.json.gz").read_bytes())
                if i == 0:
                    b[-1] ^= 0x01
                (tr / "data" / f"results_{i}.json.gz").write_bytes(bytes(b))
            load_and_verify_bundle(tr)
    expect_fail("T2_shard_byte_flip", t2)

    # T3: Inflated tau_E^Ohm / tau_A above Proposition 1 exact Poincaré ceiling S / (8 pi^2).
    def t3() -> None:
        bad = copy.deepcopy(shards[0])
        r = bad["timeseries"][-1]
        r["eps_B"] = r["E_B"] * (4.0 * math.pi ** 2) / (r["S"] * r["tau_A"])  # gives 2x ceiling
        audit_shard_row(bad, 0)
    expect_fail("T3_poincare_ceiling", t3)

    # T4: Helicity realizability violation |H_M| > (l_B/pi) E_B.
    def t4() -> None:
        bad = copy.deepcopy(shards[14])
        r = bad["timeseries"][-1]
        r["H_M"] = 1.05 * (r["l_B"] / math.pi) * r["E_B"]
        audit_shard_row(bad, 14)
    expect_fail("T4_helicity_realizability", t4)

    # T5: Corrupted sigma_M breaking exact 2*pi code-bias identity.
    def t5() -> None:
        bad = copy.deepcopy(shards[14])
        bad["timeseries"][-1]["sigma_M"] *= 1.01
        audit_shard_row(bad, 14)
    expect_fail("T5_sigma_M_2pi", t5)

    # T6: Corrupted final magnetic spectrum breaking Parseval sum.
    def t6() -> None:
        bad = copy.deepcopy(shards[3])
        bad["spectrum_B_final"][2] += 1e-6
        audit_shard_row(bad, 3)
    expect_fail("T6_parseval_spectrum", t6)

    # T7: Tampered S_late_mean summary entry.
    def t7() -> None:
        bad = copy.deepcopy(shards[7])
        bad["summary"]["S_late_mean"] += 0.5
        audit_shard_row(bad, 7)
    expect_fail("T7_summary_S_late", t7)

    # T8: Tampered exponent_p_E summary entry.
    def t8() -> None:
        bad = copy.deepcopy(shards[11])
        bad["summary"]["exponent_p_E"] += 0.01
        audit_shard_row(bad, 11)
    expect_fail("T8_exponent_p_E", t8)

    # T9: Swapped f_tail values breaking perfect k_SP Spearman rank ordering.
    def t9() -> None:
        bad_rows = copy.deepcopy(rows)
        bad_rows[10]["f_tail"], bad_rows[11]["f_tail"] = bad_rows[11]["f_tail"], bad_rows[10]["f_tail"]
        check_resolution_ranking(bad_rows)
    expect_fail("T9_kSP_rank_swap", t9)

    # T10: Fabricated alpha=0.25 expectation rejected by verify_empirical_regressions.
    def t10() -> None:
        verify_empirical_regressions(rows, expected_a_bounds=(0.20, 0.30))
    expect_fail("T10_fabricated_alpha_025", t10)

    # T11: Wrong outflow viscosity exponent in Proposition 3 LSU13 check.
    def t11() -> None:
        verify_prop3_reconnection_and_grid(lsu_outflow_exp=sp.Rational(1, 4))
    expect_fail("T11_wrong_lsu13_exp", t11)

    # T12: Forbidden private identifier caught by actual privacy scanner.
    def t12() -> None:
        fake_tok = "sl" + "urm"
        _scan_text_privacy_and_hygiene(f"ok line with {fake_tok} here\n", "t12.txt")
    expect_fail("T12_privacy_scanner", t12)

    return 12


def main() -> None:
    verify_stat_cdfs()
    manifest, shards, _ = load_and_verify_bundle(REPO_ROOT)
    rows = [audit_shard_row(obj, i) for i, obj in enumerate(shards)]
    rho_sp_all, rho_eta_all, rho_sp_nz, rho_eta_nz = check_resolution_ranking(rows)

    pr1 = verify_prop1_symbolic_and_arb()
    pr2 = verify_prop2_scaling_algebra()
    reg, inter = verify_empirical_regressions(rows)
    bnv = verify_bnv24_2pi_comparison(rows)
    pr3 = verify_prop3_reconnection_and_grid()
    lm1 = verify_lemma1_helicity_crossover()

    n_tamper = run_tamper_tests(shards, rows)
    n_text, n_gz = privacy_and_hygiene_scan(REPO_ROOT)

    # Compute summary audit diagnostics across all 16 shards.
    max_eb0 = max(r["err_eb0"] for r in rows)
    max_ebf = max(r["err_ebf"] for r in rows)
    max_euf = max(r["err_euf"] for r in rows)
    max_tau = max(r["max_tau_err"] for r in rows)
    max_sig_err = max(r["max_sig_ratio_err"] for r in rows)
    max_ohm_ratio = max(r["ohm_ceil_ratio"] for r in rows)
    max_bal_all = max(abs(r["bal_all"]) for r in rows)
    max_bal_late_trap = max(abs(r["bal_late_trap"]) for r in rows)
    max_bal_late_pl = max(abs(r["bal_late_pl"]) for r in rows)
    n_keta_over_max = sum(1 for r in rows if r["k_eta_max"] > K_DEALIAS)
    n_keta_over_60 = sum(1 for r in rows if r["k_eta_60"] > K_DEALIAS)
    n_ksp_over_60 = sum(1 for r in rows if r["kSP_60"] > K_DEALIAS)
    n_sig_gt_010 = sum(1 for r in rows if abs(r["sig_true_60"]) > 0.10)
    min_Re = min(r["Re_late"] for r in rows)
    max_Re = max(r["Re_late"] for r in rows)
    min_pS = min(r["p_S"] for r in rows)
    max_pS = max(r["p_S"] for r in rows)
    min_lB_L = min(r["lB_over_L_60"] for r in rows)
    max_lB_L = max(r["lB_over_L_60"] for r in rows)
    min_pIH = min(r["p_IH12"] for r in rows)
    max_pIH = max(r["p_IH12"] for r in rows)
    max_sig_t = max(r["max_sig_true"] for r in rows)
    sig_t_14 = abs(rows[14]["sig_true_60"])
    max_ih13 = max(r["IH1_over_IH3_60"] for r in rows)
    min_ih13 = min(r["IH1_over_IH3_60"] for r in rows)
    # Ohmic prefactor c_SP_ohm = tauR_ohm / (S^{1/2} (1+Pm)^{1/4}) across S >= 140 (tasks 1..15)
    c_sp_ohm = [r["tauR_ohm_late"] / (math.sqrt(r["S_late"]) * (1.0 + r["P_m"]) ** 0.25) for r in rows if r["S_late"] >= 140.0]

    def fmt_fit(key: str) -> str:
        f = reg[key]
        return (
            f"n={f['n']} C={fmt_bracket(f['C'], 4)} "
            f"a={fmt_bracket(f['a'], 4)}+/-{fmt_bracket(f['se_a'], 4)} "
            f"b={fmt_bracket(f['b'], 4)}+/-{fmt_bracket(f['se_b'], 4)} "
            f"R2={fmt_bracket(f['R2'], 5)} "
            f"F(0.5,0.25)={fmt_bracket(f['F_05_025'], 2)} p={fmt_bracket(f['p_05_025'], 5)} "
            f"F(0.5,0.5)={fmt_bracket(f['F_05_05'], 2)} (p={float(f['p_05_05'].mid()):.2e}) "
            f"F(0.25,0)={fmt_bracket(f['F_025_0'], 1)} (p={float(f['p_025_0'].mid()):.2e})"
        )

    def fmt_inter(key: str) -> str:
        it = inter[key]
        return (
            f"n={it['n']} g={fmt_bracket(it['g'], 4)}+/-{fmt_bracket(it['se_g'], 4)} "
            f"t={fmt_bracket(it['t_g'], 3)} p={fmt_bracket(it['p_g'], 5)} "
            f"R2={fmt_bracket(it['R2'], 5)}"
        )

    print("PC-5818 PMF MHD DECAY PARTIAL RESULT VERIFIED")
    print(f"flint_dps: {ctx.dps}")
    print(
        f"bundle: solve_cpp_sha256={manifest['solve_cpp_sha256'][:16]} "
        f"shards={manifest['shard_count']} raw_bytes={manifest['total_raw_bytes']} "
        f"gz_bytes={manifest['total_gz_bytes']}"
    )
    print(
        f"audit_parseval: max_eb0={max_eb0:.2e} max_ebf={max_ebf:.2e} "
        f"max_euf={max_euf:.2e} max_tau_err={max_tau:.2e} max_sig_2pi_err={max_sig_err:.2e}"
    )
    print(
        f"audit_energy_balance: max_abs_bal_all={max_bal_all:.4f} "
        f"task12_0_05={rows[12]['bal_0_05']:+.4f} "
        f"max_abs_bal_30_60_trap={max_bal_late_trap:.5f} max_abs_bal_30_60_pl={max_bal_late_pl:.5f}"
    )
    print(
        f"audit_resolution: k_dealias={K_DEALIAS:.2f} keta_max_over={n_keta_over_max}/16 "
        f"keta60_over={n_keta_over_60}/16 kSP60_over={n_ksp_over_60}/16 "
        f"spearman_kSP={rho_sp_all:.6f} spearman_keta={rho_eta_all:.6f} "
        f"spearman_nz_kSP={rho_sp_nz:.6f} spearman_nz_keta={rho_eta_nz:.6f}"
    )
    print(
        f"audit_box_and_helicity: lB_over_L=[{min_lB_L:.3f},{max_lB_L:.3f}] "
        f"p_IH12=[{min_pIH:.3f},{max_pIH:.3f}] IH1_over_IH3=[{min_ih13:.3f},{max_ih13:.3f}] "
        f"max_abs_sigma_M_true={max_sig_t:.4f} task14_sigma_M_true={sig_t_14:.4f} "
        f"sig_gt_010={n_sig_gt_010}/16 p_S=[{min_pS:.3f},{max_pS:.3f}]"
    )
    print(
        f"audit_Re_late: range=[{min_Re:.1f},{max_Re:.1f}] "
        f"task12={rows[12]['Re_late']:.1f} task8={rows[8]['Re_late']:.1f} task13={rows[13]['Re_late']:.1f}"
    )
    print(
        f"prop1_exact: inv_8pi2={pr1['inv_8pi2']} conv_8_3={pr1['conv_factor_8_3']} "
        f"conv_2pi={pr1['conv_factor_2pi']} sigma_bias_2pi={pr1['sigma_M_bias_2pi']} "
        f"max_ohm_ceil_ratio={max_ohm_ratio:.4f} hel_ceil_pass=16/16"
    )
    print(
        f"prop2_algebra: 12/12 exact table laws PASS conformal_invariance=PASS "
        f"hosking_SP_pE={pr2['hosking_sp_pE']} hosking_SP_pl={pr2['hosking_sp_pl']}"
    )
    print(f"reg_all16_1pPm: {fmt_fit('all16_pm1')}")
    print(f"reg_all16_Pm: {fmt_fit('all16_pm')}")
    print(f"reg_kSP60_12: {fmt_fit('ksp60_res_12')}")
    print(f"reg_ftail_11: {fmt_fit('ftail_001_11')}")
    print(f"reg_all16_ohm: {fmt_fit('all16_ohm')}")
    print(f"reg_kSP60_ohm_12: {fmt_fit('ksp60_res_ohm_12')}")
    print(f"reg_sig_lt_010_8: {fmt_fit('sig_lt_010_8')}")
    print(f"reg_sig_lt_010_ohm_8: {fmt_fit('sig_lt_010_ohm_8')}")
    print(f"reg_inter_all16_tauR: {fmt_inter('all16_tauR')}")
    print(f"reg_inter_kSP60_tauR: {fmt_inter('ksp60_12_tauR')}")
    print(f"reg_inter_all16_ohm: {fmt_inter('all16_ohm')}")
    print(f"reg_inter_kSP60_ohm: {fmt_inter('ksp60_12_ohm')}")
    print(f"reg_cSP_ohm_Sge140: min={min(c_sp_ohm):.4f} max={max(c_sp_ohm):.4f} count={len(c_sp_ohm)}")
    print(
        f"bnv24_2pi: S2pi=[{arb_bracket(bnv['S2pi_min'], 1)[0]}, {arb_bracket(bnv['S2pi_max'], 1)[1]}] "
        f"Re2pi=[{arb_bracket(bnv['Re2pi_bnv_min'], 1)[0]}, {arb_bracket(bnv['Re2pi_bnv_max'], 1)[1]}] "
        f"task3_Lu={fmt_bracket(bnv['t3_Lu'], 2)} task3_CM={fmt_bracket(bnv['t3_CM'], 3)} "
        f"slope_t3_M5={fmt_bracket(bnv['slope_t3_m5'], 4)} slope_M4_M2={fmt_bracket(bnv['slope_m4_m2'], 4)}"
    )
    print(
        f"prop3_reconn_grid: PMW84=PASS LSU13=PASS "
        f"Sc_Pm1={pr3['grid_table'][1]['Sc']} Sc_Pm64={pr3['grid_table'][64]['Sc']} "
        f"Nmin_1x_Sc={pr3['grid_table'][64]['N_min_1x']} Nmin_4x_Sc={pr3['grid_table'][64]['N_min_4x']} "
        f"Nmin_1x_EW_S1e12_Pm1e6={pr3['N_min_1x_S1e12_Pm1e6']}"
    )
    print(
        f"lemma1_hel_cross: fast_sig1e-2={lm1['hosking_fast_a0']['sig_0.01']} "
        f"SP_sig1e-2={lm1['hosking_sp_a05']['sig_0.01']} res_sig1e-2={lm1['hosking_res_a1']['sig_0.01']}"
    )
    print(f"tamper_tests: {n_tamper}/{n_tamper} PASSED")
    print(
        f"privacy_and_hygiene: PASS (text_files={n_text}, gz_files={n_gz}, "
        "0 CRLF, 0 trailing ws, 0 draft markers, 0 private matches)"
    )


if __name__ == "__main__":
    main()
