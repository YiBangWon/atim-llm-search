"""Compare the simulator-based time model with ATiM's real-UPMEM measurements and fit the
transfer-model constants.

Inputs
  logs/validate/<op>_<m>_<n>_<k>.jsonl  simulator records (kernel cycles, host time, transfers)
  atim_read/evaluation/results/result_{poly,gptj}.csv  ATiM authors' hardware times (ms)
Output
  calibration.json  fitted constants + per-workload table + rank correlations
"""
import csv
import glob
import json
import math
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
DPUS_PER_RANK = 64


def load_hw():
    hw = {}
    for name in ["result_poly.csv", "result_gptj.csv"]:
        with open(os.path.join(ROOT, "atim_read/evaluation/results", name)) as f:
            rows = list(csv.reader(f))
        head = rows[0]
        for r in rows[1:]:
            if not r or not r[1]:
                continue
            op = r[1]
            try:
                dims = [int(float(x)) for x in r[2:5]]
            except ValueError:
                continue
            col = {h: v for h, v in zip(head, r)}
            try:
                hw[(op, *dims)] = (
                    float(col["ATiM-H2D"]),
                    float(col["ATiM-Kernel"]),
                    float(col["ATiM-After"]),
                )
            except (ValueError, KeyError):
                pass
    return hw


def load_sim():
    sim = {}
    for path in glob.glob(os.path.join(ROOT, "logs/validate/*.jsonl")):
        tag = os.path.basename(path)[:-6].split("_")
        if len(tag) != 4:
            continue
        lines = [json.loads(l) for l in open(path) if l.strip()]
        if not lines:
            continue
        rec = lines[-1]
        rec["host_before_s"] = float(np.median([l["host_before_s"] for l in lines]))
        rec["host_after_s"] = float(np.median([l["host_after_s"] for l in lines]))
        sim[(tag[0], int(tag[1]), int(tag[2]), int(tag[3]))] = rec
    return sim


def xfer_features(xfers, after):
    """Features for one side (before/after kernel): [n_calls_push, rank_bytes_push,
    n_calls_bcast, rank_bytes_bcast, n_calls_one, bytes_one]"""
    f = np.zeros(6)
    for kind, to_dpu, b, n, aft in xfers:
        if aft != after:
            continue
        rank_bytes = b * min(DPUS_PER_RANK, n)
        if kind == 0:
            f[0] += 1
            f[1] += rank_bytes
        elif kind == 1:
            f[2] += 1
            f[3] += rank_bytes
        else:
            f[4] += 1
            f[5] += b
    return f


def nnls_fit(X, y):
    from scipy.optimize import nnls

    coef, _ = nnls(X, y)
    return coef


def main():
    hw, sim = load_hw(), load_sim()
    keys = sorted(k for k in sim if k in hw)
    print(f"matched workloads: {len(keys)} (sim {len(sim)}, hw {len(hw)})")

    cyc = np.array([sim[k]["kernel_cycles"] for k in keys], float)
    hk = np.array([hw[k][1] for k in keys]) * 1e-3  # s
    # kernel: hw = c0 + cycles * s_per_cycle
    A = np.vstack([np.ones_like(cyc), cyc]).T
    c0, spc = np.linalg.lstsq(A, hk, rcond=None)[0]
    pred_k = c0 + spc * cyc
    print(f"kernel fit: launch={c0*1e6:.1f} us, effective freq={1/spc/1e6:.1f} MHz "
          f"(raw 350 MHz -> sim/hw ratio)")

    out = {"n": len(keys)}
    # H2D side: hw_h2d - host_before = features . coef
    Xb = np.array([xfer_features(sim[k]["xfers"], 0) for k in keys])
    yb = np.array([hw[k][0] * 1e-3 - sim[k]["host_before_s"] for k in keys])
    Xa = np.array([xfer_features(sim[k]["xfers"], 1) for k in keys])
    ya = np.array([hw[k][2] * 1e-3 - sim[k]["host_after_s"] for k in keys])
    cb = nnls_fit(Xb, np.maximum(yb, 0))
    ca = nnls_fit(Xa, np.maximum(ya, 0))
    pred_b = np.array([sim[k]["host_before_s"] for k in keys]) + Xb @ cb
    pred_a = np.array([sim[k]["host_after_s"] for k in keys]) + Xa @ ca

    def bw(c):
        return (1 / c / 1e9) if c > 0 else float("inf")

    params = {
        "freq_mhz": 1 / spc / 1e6,
        "launch_us": c0 * 1e6,
        "a_h2d_us": cb[0] * 1e6, "bw_h2d_rank_GBs": bw(cb[1]),
        "a_bc_us": cb[2] * 1e6, "bw_bc_rank_GBs": bw(cb[3]),
        "a_one_us": cb[4] * 1e6, "bw_one_GBs": bw(cb[5]),
        "a_d2h_us": ca[0] * 1e6, "bw_d2h_rank_GBs": bw(ca[1]),
    }
    print("fitted:", json.dumps({k: round(v, 3) for k, v in params.items()}))

    hw_tot = np.array([sum(hw[k]) for k in keys]) * 1e-3
    pred_tot = pred_b + pred_k + pred_a
    def corr(a, b):
        return float(stats.spearmanr(a, b).correlation), float(stats.pearsonr(np.log(a), np.log(b))[0])
    def mape(a, b):
        return float(np.mean(np.abs(a - b) / b) * 100)
    res = {
        "kernel": {"spearman_logpearson": corr(pred_k, hk), "mape_pct": mape(pred_k, hk)},
        "h2d": {"spearman_logpearson": corr(pred_b, np.array([hw[k][0] for k in keys]) * 1e-3),
                "mape_pct": mape(pred_b, np.array([hw[k][0] for k in keys]) * 1e-3)},
        "after": {"spearman_logpearson": corr(pred_a, np.array([hw[k][2] for k in keys]) * 1e-3),
                  "mape_pct": mape(pred_a, np.array([hw[k][2] for k in keys]) * 1e-3)},
        "total": {"spearman_logpearson": corr(pred_tot, hw_tot), "mape_pct": mape(pred_tot, hw_tot)},
    }
    print(json.dumps(res, indent=1))
    table = []
    for i, k in enumerate(keys):
        table.append({"workload": "_".join(map(str, k)),
                      "hw_ms": [round(x, 4) for x in hw[k]],
                      "sim_ms": [round(pred_b[i] * 1e3, 4), round(pred_k[i] * 1e3, 4), round(pred_a[i] * 1e3, 4)],
                      "cycles": int(cyc[i])})
    out.update({"params": params, "accuracy": res, "table": table})
    # env string for ATIM_SIM_PARAMS (order defined in upmem_device_api.cc)
    env = [params["freq_mhz"], params["launch_us"], params["a_h2d_us"], params["bw_h2d_rank_GBs"], 1e6,
           params["a_d2h_us"], params["bw_d2h_rank_GBs"], 1e6, params["a_bc_us"], params["bw_bc_rank_GBs"],
           params["a_one_us"], params["bw_one_GBs"], DPUS_PER_RANK]
    env = [min(v, 1e6) for v in env]
    out["ATIM_SIM_PARAMS"] = ",".join(f"{v:.6g}" for v in env)
    print("ATIM_SIM_PARAMS=" + out["ATIM_SIM_PARAMS"])
    with open(os.path.join(ROOT, "calibration.json"), "w") as f:
        json.dump(out, f, indent=1)
    for row in table:
        print(row["workload"], "hw", row["hw_ms"], "sim", row["sim_ms"])


if __name__ == "__main__":
    main()
