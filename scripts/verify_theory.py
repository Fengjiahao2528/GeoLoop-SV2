#!/usr/bin/env python3
"""
Symbolic (SymPy) and numerical verification for all theoretical results in GeoLoop-SV2:
  1. Proposition 1: Exact finite-horizon teacher EMA unrolling with frame skipping and shift contraction.
  2. Corollary 1: Frame-scale log-decay rate, effective half-life, and exact momentum-squaring ratio.
  3. Proposition 2: Single-logit sigmoid focal-loss expected gradient risk across positive/soft/ignore zones.
  4. Lemma 1: Exact step-size upper bound for zero-weight-decay AdamW (0 <= beta1 < sqrt(beta2) < 1).
  5. Proposition 3: Forward-invariant parameter ball and block-window teacher tracking bound.
  6. Counterexamples 1 & 2: Zero-update starvation and faster bias absorption under constant pseudo-label bias.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp


def run_verifications() -> dict:
    results = {}

    print("[1/6] Proposition 1: Finite-horizon unrolling and convex weight decomposition")
    n_sym = 4
    T0, theta0, theta_star = sp.symbols("T0 theta0 theta_star", real=True)
    a = sp.symbols(f"a1:{n_sym + 1}", positive=True)
    b = sp.symbols(f"b1:{n_sym + 1}", real=True)
    S = sp.symbols(f"S1:{n_sym + 1}", real=True)

    T_rec = T0
    for t in range(n_sym):
        T_tilde = (1 - b[t]) * T_rec + b[t] * theta0
        T_rec = a[t] * T_tilde + (1 - a[t]) * S[t]

    def phi(k: int, n_end: int):
        prod = sp.Integer(1)
        for j in range(k, n_end):
            prod *= a[j] * (1 - b[j])
        return prod

    w_init = phi(0, n_sym)
    w_src = [phi(t + 1, n_sym) * a[t] * b[t] for t in range(n_sym)]
    w_s = [phi(t + 1, n_sym) * (1 - a[t]) for t in range(n_sym)]

    T_closed = w_init * T0 + sum(w_src[t] * theta0 for t in range(n_sym)) + sum(w_s[t] * S[t] for t in range(n_sym))
    assert sp.simplify(sp.expand(T_rec - T_closed)) == 0
    assert sp.simplify(sp.expand(w_init + sum(w_src) + sum(w_s))) == 1

    err_rec = sp.expand(T_rec - theta_star)
    err_decomp = sp.expand(
        w_init * (T0 - theta_star)
        + sum(w_src[t] * (theta0 - theta_star) for t in range(n_sym))
        + sum(w_s[t] * (S[t] - theta_star) for t in range(n_sym))
    )
    assert sp.simplify(err_rec - err_decomp) == 0
    results["prop1_symbolic_unrolling"] = {"verified": True, "horizon_tested": n_sym, "weight_sum": 1}

    print("[2/6] Corollary 1: Frame-scale log-decay rate and squared-momentum half-life")
    ubar_sym, q_sym = sp.symbols("ubar q", positive=True)
    lam_q = -ubar_sym * sp.log(q_sym)
    lam_q2 = -ubar_sym * sp.log(q_sym**2)
    assert sp.simplify(lam_q2 / lam_q) == 2
    assert sp.simplify((sp.log(2) / lam_q2) / (sp.log(2) / lam_q)) == sp.Rational(1, 2)
    results["cor1_squaring_identity"] = {"verified": True, "decay_ratio": 2, "half_life_ratio": 0.5}

    print("[3/6] Proposition 2: Single-logit focal-loss gradient risk thresholds")
    p, af, gam = sp.symbols("p af gam", positive=True)
    z = sp.symbols("z", real=True)
    sig = 1 / (1 + sp.exp(-z))
    L1 = -af * (1 - sig) ** gam * sp.log(sig)
    L0 = -(1 - af) * sig**gam * sp.log(1 - sig)
    g1 = sp.simplify(sp.diff(L1, z).subs(sp.exp(-z), (1 - p) / p))
    g0 = sp.simplify(sp.diff(L0, z).subs(sp.exp(-z), (1 - p) / p))
    g1_fn = sp.lambdify((p, af, gam), g1, "numpy")
    g0_fn = sp.lambdify((p, af, gam), g0, "numpy")

    a_pos, b_pos, pi_s = sp.symbols("a b pi_s", positive=True)
    g_star = -pi_s * a_pos + (1 - pi_s) * b_pos
    R_s = b_pos / (a_pos + b_pos)
    assert sp.simplify(((b_pos - g_star) ** 2 - g_star**2).subs(pi_s, R_s / 2)) == 0
    assert sp.simplify(g_star.subs(pi_s, R_s)) == 0
    w_star = (pi_s - R_s) / (1 - R_s)
    assert sp.simplify(-w_star * a_pos - g_star) == 0
    assert sp.simplify((g_star**2 - (-a_pos - g_star) ** 2).subs(pi_s, (1 + R_s) / 2)) == 0

    focal_pts = {}
    for pv in (0.15, 0.18, 0.25, 0.30, 0.40):
        g1v = float(g1_fn(pv, 0.25, 2.0))
        g0v = float(g0_fn(pv, 0.25, 2.0))
        assert g1v < 0 and g0v > 0
        Rv = g0v / (g0v - g1v)
        focal_pts[f"{pv:.2f}"] = {
            "g1": round(g1v, 6),
            "g0": round(g0v, 6),
            "R": round(Rv, 6),
            "R_half_pct": round(50.0 * Rv, 2),
            "R_pct": round(100.0 * Rv, 2),
            "hard_pos_pct": round(50.0 * (1.0 + Rv), 2),
        }
    R_18 = focal_pts["0.18"]["R"]
    pi_min_80 = R_18 + 0.5 * 0.80 * (1.0 - R_18)
    pi_opt_80 = R_18 + 0.80 * (1.0 - R_18)
    results["prop2_focal_trizone"] = {
        "verified": True,
        "checkpoints": focal_pts,
        "w_soft_0p80_at_0p18": {
            "pi_beats_ignore_pct": round(100 * pi_min_80, 2),
            "pi_unbiased_pct": round(100 * pi_opt_80, 2),
        },
    }

    print("[4/6] Lemma 1: Zero-weight-decay AdamW finite-step bound")
    x1 = sp.Symbol("x1", nonnegative=True)
    x2 = sp.Symbol("x2", positive=True)
    sq_ident = sp.simplify((1 - x1) ** 2 - (1 - x2) * (1 - x1**2 / x2) - (x2 - x1) ** 2 / x2)
    assert sq_ident == 0
    b1, b2 = 0.9, 0.999
    C_beta = (1.0 - b1) / math.sqrt((1.0 - b2) * (1.0 - b1**2 / b2))
    t_adv = 5000
    k = np.arange(1, t_adv + 1)
    g_adv = (b1 / b2) ** (t_adv - k)
    m_hat = ((1.0 - b1) * np.sum((b1 ** (t_adv - k)) * g_adv)) / (1.0 - b1**t_adv)
    v_hat = ((1.0 - b2) * np.sum((b2 ** (t_adv - k)) * (g_adv**2))) / (1.0 - b2**t_adv)
    ratio_adv = float(m_hat / np.sqrt(v_hat))
    assert ratio_adv <= C_beta + 1e-12
    results["lemma1_adamw_bound"] = {
        "verified": True,
        "beta1": b1,
        "beta2": b2,
        "C_beta": round(C_beta, 6),
        "adversarial_t5000": round(ratio_adv, 6),
    }

    print("[5/6] Proposition 3: Forward-invariant ball and block-window tracking bound")
    alpha_min, Dmax, bT, at_sym = sp.symbols("alpha_min Dmax bT at", positive=True)
    R_def = (1 - alpha_min) * Dmax / alpha_min
    assert sp.simplify((1 - alpha_min) * (R_def + Dmax) - R_def) == 0
    assert sp.simplify(at_sym * (1 - bT) * R_def + (1 - at_sym) * R_def - R_def - (-at_sym * bT * R_def)) == 0

    rng = np.random.RandomState(42)
    for _ in range(2000):
        W = int(rng.randint(1, 8))
        K = int(rng.randint(1, 20))
        q_max = float(rng.uniform(0.5, 0.99))
        delta = float(rng.uniform(0.0, 0.5))
        e = float(rng.uniform(0.0, 20.0))
        e0 = e
        eS_all = []
        for _ in range(K):
            u = rng.randint(0, 2, size=W)
            u[rng.randint(0, W)] = 1
            qv = rng.uniform(0.2, q_max, size=W)
            av = 1.0 - u * (1.0 - qv)
            eS_blk = rng.uniform(0.0, 10.0, size=W)
            eS_all.extend(eS_blk.tolist())
            e_prev = e
            for j in range(W):
                e = av[j] * e + (1.0 - av[j]) * eS_blk[j] + delta
            Pk = float(np.prod(av))
            assert Pk <= q_max + 1e-12
            assert e <= Pk * e_prev + (1.0 - Pk) * float(np.max(eS_blk)) + W * delta + 1e-10
        eS_max = max(eS_all)
        rhs = (q_max**K) * max(e0 - eS_max, 0.0) + eS_max + (W * delta) / (1.0 - q_max)
        assert e <= rhs + 1e-9
    results["prop3_invariance_and_block"] = {"verified": True, "random_trajectories_verified": 2000}

    print("[6/6] Counterexamples 1 & 2: Starvation and constant-bias absorption")
    for _ in (0.994, 0.994**2, 0.93):
        T = 0.0
        for _ in range(500):
            T = 1.0 * T + 0.0 * 1.0
        assert T == 0.0
    n_c2, q_base = 100, 0.994
    err_slow = 1.0 - q_base**n_c2
    err_fast = 1.0 - (q_base**2) ** n_c2
    assert err_fast > err_slow
    results["counterexamples"] = {
        "ce1_zero_update": {"verified": True, "T_N": 0.0, "H_eff": "inf"},
        "ce2_biased_pl": {
            "verified": True,
            "N": n_c2,
            "q": q_base,
            "err_slow": round(err_slow, 4),
            "err_fast": round(err_fast, 4),
            "ratio": round(err_fast / err_slow, 3),
        },
    }
    print("All theoretical assertions passed.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify GeoLoop-SV2 theoretical results.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "theory_verification.json",
        help="Output JSON path for verification report.",
    )
    args = parser.parse_args()
    res = run_verifications()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
