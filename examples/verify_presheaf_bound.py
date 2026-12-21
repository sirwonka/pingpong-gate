#!/usr/bin/env python3
"""R&D Lab Showcase: Decoherence-Gated Presheaf Bound & Sheaf Contextuality LP.

Numerically audits the closed-form Decoherence-Gated Presheaf bounds across finite
ensembles (2,000 random mixed-bath CPTP trials, a 41-point Horodecki EWFS angle
sweep, and a 7-point exact 64-vertex GHZ sheaf LP sweep).

Excluded from the zero-dependency `pingpong-gate` wheel (`only-include = ["pingpong_cli.py"]`).
Run standalone with NumPy:

    uv run --with numpy python examples/verify_presheaf_bound.py
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def trace_distance(rho0: np.ndarray, rho1: np.ndarray) -> float:
    diff = 0.5 * (rho0 - rho1 + (rho0 - rho1).conj().T)
    eigvals = np.linalg.eigvalsh(diff)
    return 0.5 * float(np.sum(np.abs(eigvals)))


def uhlmann_fidelity(rho0: np.ndarray, rho1: np.ndarray) -> float:
    w0, v0 = np.linalg.eigh(0.5 * (rho0 + rho0.conj().T))
    w1, v1 = np.linalg.eigh(0.5 * (rho1 + rho1.conj().T))
    sqrt_rho0 = (v0 * np.sqrt(np.clip(w0, 0.0, None))) @ v0.conj().T
    sqrt_rho1 = (v1 * np.sqrt(np.clip(w1, 0.0, None))) @ v1.conj().T
    svals = np.linalg.svd(sqrt_rho0 @ sqrt_rho1, compute_uv=False)
    return float(np.sum(svals))


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z_mat = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / math.sqrt(
        2.0
    )
    q_mat, r_mat = np.linalg.qr(z_mat)
    diag = np.diag(r_mat)
    phase = diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0)
    return q_mat * phase


def random_density_matrix(dim: int, rng: np.random.Generator) -> np.ndarray:
    ginibre = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho = ginibre @ ginibre.conj().T
    return rho / np.trace(rho)


def verify_cptp_duality(n_trials: int = 2000) -> dict:
    rng = np.random.default_rng(20261220)
    max_sum_sq = 0.0
    max_violation = 0.0
    for trial in range(n_trials):
        d_bath = int(rng.choice([2, 3, 4, 6]))
        if trial % 2 == 0:
            sigma = random_density_matrix(d_bath, rng)
        else:
            sigma = np.diag([1.0] + [0.0] * (d_bath - 1)).astype(np.complex128)
        v0 = haar_unitary(d_bath, rng)
        v1 = haar_unitary(d_bath, rng)

        rho0 = v0 @ sigma @ v0.conj().T
        rho1 = v1 @ sigma @ v1.conj().T

        g_cpl = trace_distance(rho0, rho1)
        v_coh = abs(complex(np.trace(v1.conj().T @ v0 @ sigma)))
        fid = uhlmann_fidelity(rho0, rho1)

        _require(v_coh <= fid + 1e-12, f"coherence exceeded fidelity: {v_coh} > {fid}")
        sum_sq = v_coh**2 + g_cpl**2
        fid_sum_sq = fid**2 + g_cpl**2
        max_sum_sq = max(max_sum_sq, sum_sq, fid_sum_sq)
        max_violation = max(max_violation, sum_sq - 1.0, fid_sum_sq - 1.0)

    _require(max_violation <= 1e-12, f"duality bound violated by {max_violation}")
    return {"trials": n_trials, "max_V2_plus_G2": round(max_sum_sq, 10), "violations": 0}


def verify_ewfs_horodecki_and_baumann() -> dict:
    pauli_z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)

    phi_plus = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2.0)
    rho_init = np.outer(phi_plus, phi_plus.conj())

    max_diff = 0.0
    for g_cpl in np.linspace(0.0, 1.0, 41):
        gamma = math.sqrt(max(0.0, 1.0 - g_cpl**2))
        k0 = np.array([[1.0, 0.0], [0.0, gamma]], dtype=np.complex128)
        k1 = np.array([[0.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma**2))]], dtype=np.complex128)
        kraus0 = np.kron(k0, np.eye(2))
        kraus1 = np.kron(k1, np.eye(2))
        rho = kraus0 @ rho_init @ kraus0.conj().T + kraus1 @ rho_init @ kraus1.conj().T

        best_s = 0.0
        for theta in np.linspace(0.0, 0.5 * math.pi, 401):
            b0 = math.cos(theta) * pauli_z + math.sin(theta) * pauli_x
            b1 = math.cos(theta) * pauli_z - math.sin(theta) * pauli_x
            op = (
                np.kron(pauli_z, b0)
                + np.kron(pauli_z, b1)
                + np.kron(pauli_x, b0)
                - np.kron(pauli_x, b1)
            )
            val = float(np.real(np.trace(rho @ op)))
            best_s = max(best_s, val)

        analytic_s = 2.0 * math.sqrt(2.0 - g_cpl**2)
        max_diff = max(max_diff, abs(best_s - analytic_s))

    _require(max_diff < 1e-4, f"Horodecki curve mismatch: {max_diff}")

    g_test = 0.85
    gamma = math.sqrt(1.0 - g_test**2)
    ang = 0.35
    n0 = np.array([math.cos(ang), math.sin(ang)])
    n1 = np.array([-math.sin(ang), math.cos(ang)])
    psi0 = np.array([1.0, 0.0])
    psi1 = np.array([gamma, math.sqrt(1.0 - gamma**2)])

    m0 = np.diag([np.vdot(n0, psi0), np.vdot(n0, psi1)])
    m1 = np.diag([np.vdot(n1, psi0), np.vdot(n1, psi1)])
    meas0, meas1 = np.kron(m0, np.eye(2)), np.kron(m1, np.eye(2))

    sub0 = meas0 @ rho_init @ meas0.conj().T
    sub1 = meas1 @ rho_init @ meas1.conj().T
    p0 = float(np.real(np.trace(sub0)))
    p1 = float(np.real(np.trace(sub1)))
    rho_c0, rho_c1 = sub0 / p0, sub1 / p1

    th_fixed = 0.25 * math.pi
    b0 = math.cos(th_fixed) * pauli_z + math.sin(th_fixed) * pauli_x
    b1 = math.cos(th_fixed) * pauli_z - math.sin(th_fixed) * pauli_x
    chsh_op = (
        np.kron(pauli_z, b0) + np.kron(pauli_z, b1) + np.kron(pauli_x, b0) - np.kron(pauli_x, b1)
    )
    s_c0 = float(np.real(np.trace(rho_c0 @ chsh_op)))
    s_c1 = float(np.real(np.trace(rho_c1 @ chsh_op)))
    s_uncond = p0 * s_c0 + p1 * s_c1
    bound = 2.0 * math.sqrt(2.0 - g_test**2)
    _require(s_uncond <= bound + 1e-12, "unconditioned average exceeded duality bound")

    return {
        "max_horodecki_numeric_error": round(max_diff, 7),
        "baumann_postselection_check": {
            "G_CPL": g_test,
            "S_branch_0": round(s_c0, 4),
            "S_branch_1": round(s_c1, 4),
            "S_unconditioned_avg": round(s_uncond, 4),
            "unconditioned_duality_bound": round(bound, 4),
        },
    }


def _solve_ncf_lp(mat: np.ndarray, rhs: np.ndarray) -> float:
    rows, cols = mat.shape
    tab = np.zeros((rows + 1, cols + rows + 1), dtype=np.float64)
    tab[:rows, :cols] = mat
    tab[:rows, cols : cols + rows] = np.eye(rows)
    tab[:rows, -1] = np.maximum(rhs, 0.0)
    tab[rows, :cols] = -1.0

    for _ in range(5000):
        neg_cols = np.where(tab[rows, :-1] < -1e-11)[0]
        if len(neg_cols) == 0:
            break
        col = int(neg_cols[0])
        col_vals = tab[:rows, col]
        pos_rows = np.where(col_vals > 1e-11)[0]
        _require(len(pos_rows) > 0, "unbounded noncontextual-fraction LP")
        ratios = tab[pos_rows, -1] / col_vals[pos_rows]
        min_ratio = np.min(ratios)
        cand_rows = pos_rows[np.where(np.abs(ratios - min_ratio) <= 1e-12)[0]]
        row = int(cand_rows[0])

        tab[row, :] /= tab[row, col]
        for r_idx in range(rows + 1):
            if r_idx != row and abs(tab[r_idx, col]) > 1e-15:
                tab[r_idx, :] -= tab[r_idx, col] * tab[row, :]

    return float(tab[rows, -1])


def ghz_contextual_fraction_exact(v1: float, v2: float, v3: float) -> tuple[float, float]:
    pauli_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)

    ghz = np.zeros(8, dtype=np.complex128)
    ghz[0] = 1.0 / math.sqrt(2.0)
    ghz[7] = 1.0 / math.sqrt(2.0)
    rho = np.outer(ghz, ghz.conj())

    for idx, vk in enumerate((v1, v2, v3)):
        ops = [np.eye(2, dtype=np.complex128)] * 3
        ops[idx] = pauli_y
        y_k = np.kron(np.kron(ops[0], ops[1]), ops[2])
        rho = 0.5 * (1.0 + vk) * rho + 0.5 * (1.0 - vk) * (y_k @ rho @ y_k)

    proj = {
        "A": {+1: 0.5 * (np.eye(2) + pauli_y), -1: 0.5 * (np.eye(2) - pauli_y)},
        "B": {+1: 0.5 * (np.eye(2) + pauli_x), -1: 0.5 * (np.eye(2) - pauli_x)},
    }
    contexts = [("B", "B", "B"), ("B", "A", "A"), ("A", "B", "A"), ("A", "A", "B")]

    emp: list[float] = []
    mermin_val = 0.0
    signs = [+1.0, -1.0, -1.0, -1.0]
    for c_idx, ctx in enumerate(contexts):
        exp_c = 0.0
        for s1, s2, s3 in itertools.product((+1, -1), repeat=3):
            p_op = np.kron(np.kron(proj[ctx[0]][s1], proj[ctx[1]][s2]), proj[ctx[2]][s3])
            prob = float(np.real(np.trace(rho @ p_op)))
            emp.append(prob)
            exp_c += (s1 * s2 * s3) * prob
        mermin_val += signs[c_idx] * exp_c

    det_cols: list[list[float]] = []
    for a1, b1, a2, b2, a3, b3 in itertools.product((+1, -1), repeat=6):
        assign = {"A": (a1, a2, a3), "B": (b1, b2, b3)}
        col: list[float] = []
        for ctx in contexts:
            target = (assign[ctx[0]][0], assign[ctx[1]][1], assign[ctx[2]][2])
            for s1, s2, s3 in itertools.product((+1, -1), repeat=3):
                col.append(1.0 if (s1, s2, s3) == target else 0.0)
        det_cols.append(col)

    inc_mat = np.array(det_cols).T
    ncf = _solve_ncf_lp(inc_mat, np.array(emp))
    return mermin_val, max(0.0, 1.0 - ncf)


def verify_ghz_sheaf_transition() -> dict:
    m_single, cf_single = ghz_contextual_fraction_exact(0.0, 1.0, 1.0)
    _require(abs(m_single - 2.0) < 1e-10, f"expected M=2.0, got {m_single}")
    _require(cf_single < 1e-9, f"expected CF=0.0 under single-wing CPL, got {cf_single}")

    sweep = []
    max_formula_err = 0.0
    for g_val in (0.0, 0.3, 0.5, 0.7, 0.8029295, 0.85, 1.0):
        vis = math.sqrt(max(0.0, 1.0 - g_val**2))
        m_val, cf_val = ghz_contextual_fraction_exact(vis, vis, vis)
        expected_m = 3.0 * vis + vis**3
        _require(abs(m_val - expected_m) < 1e-10, "GHZ Mermin polynomial mismatch")
        expected_cf = max(0.0, (expected_m - 2.0) / 2.0)
        max_formula_err = max(max_formula_err, abs(cf_val - expected_cf))
        sweep.append(
            {
                "G_CPL": round(g_val, 6),
                "V": round(vis, 6),
                "M_GHZ": round(m_val, 6),
                "CF_sheaf_LP": round(cf_val, 6),
            }
        )

    _require(max_formula_err < 1e-8, f"sheaf LP mismatch: {max_formula_err}")
    return {
        "single_wing_full_CPL": {"M_GHZ": round(m_single, 6), "CF_sheaf_LP": round(cf_single, 6)},
        "max_CF_analytic_err_vs_half_excess": round(max_formula_err, 9),
        "symmetric_sweep": sweep,
    }


def main() -> int:
    report = {
        "1_cptp_duality": verify_cptp_duality(2000),
        "2_ewfs_horodecki_and_baumann": verify_ewfs_horodecki_and_baumann(),
        "3_ghz_markiewicz_zukowski_sheaf": verify_ghz_sheaf_transition(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
