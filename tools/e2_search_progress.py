"""E2：探索の進み方を，反復ごとの記録（raw/<タグ>_history.csv）から集計する（指示書 T7．2026-11-12）．

再実行はしない．読むのは seed 1・2 の history.csv だけ（$T_{\\max}$ なしの 8 手順 × 160 本 ＝ 1,280 本）．
history.csv の列（roost/alns.py）：it（反復），destroy・repair（使った演算子），accepted（採択），new_best（最良の更新），
  cur_kwh（今の解），cur_ncr_stops（今の解の NCR の数），best_kwh（最良値），temperature（焼きなましの温度）

ジョブごとに出す量
  gain_kwh       出発点の値 − 最後の最良値（この 5000 反復で良くなった量）
  it50, it80, it95  良くなった量の 50%・80%・95% に達した反復
  n_new_best     最良を更新した回数
  late_gain_pct  反復 2501 以降に良くなった量の割合 [%]
  wander_pct     今の解が最良値より 1% 以上悪い反復の割合 [%]（焼きなましで最良から離れている時間）
  演算子ごと     最良を更新した回数と，その更新で良くなった量 [kWh]（壊す演算子・直す演算子それぞれ）
注意：「トラックが寄る客が最後に変わった反復」は反復ごとの解が残っていないので，この記録からは出せない．

書くもの
  analysis_s12/E2_progress_jobs_s12.csv   1 ジョブ 1 行
  analysis_s12/E2_progress_ops_s12.csv    手順 × 演算子 1 行（使用・採択・最良更新・良くなった量）
  figs/E2_progress_1_探索の進み方.png / .pdf

使い方（ROOST フォルダで）
  python tools/e2_search_progress.py --out results/20261105_e2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2_seminar as S  # noqa: E402

plt = S.plt
PROCS = ["m2", "m3", "m4", "m5", "m2_from-m2", "m3_from-m3", "m4_from-m2", "m5_from-m3"]
PROC_JA = {"m2": "(2) 初期解から", "m3": "(3) 初期解から", "m4": "(4) 初期解から", "m5": "(5) 初期解から",
           "m2_from-m2": "(2)→(2)", "m3_from-m3": "(3)→(3)", "m4_from-m2": "(2)→(4)", "m5_from-m3": "(3)→(5)"}
NCR_OPS = ("ncr_open", "ncr_close", "ncr_move")


def one_job(path: Path, start_kwh: float):
    """1 本の history.csv から，進み方の量と，演算子ごとの最良更新を出す．"""
    h = pd.read_csv(path, usecols=["it", "destroy", "repair", "accepted", "new_best", "cur_kwh", "cur_ncr_stops", "best_kwh"])
    best = h["best_kwh"].to_numpy()
    final = float(best[-1])
    gain = start_kwh - final
    out = dict(gain_kwh=gain, n_new_best=int(h["new_best"].sum()),
               wander_pct=float((h["cur_kwh"].to_numpy() > best * 1.01).mean() * 100))
    prev = np.r_[start_kwh, best[:-1]]                 # その反復の直前の最良値
    step = np.where(h["new_best"].to_numpy(), prev - best, 0.0)      # その反復で良くなった量
    if gain > 1e-9:
        frac = (start_kwh - best) / gain               # 反復ごとの「良くなった量の割合」
        for p in (50, 80, 95):
            out[f"it{p}"] = int(h["it"].to_numpy()[np.argmax(frac >= p / 100 - 1e-12)])
        out["late_gain_pct"] = float(step[h["it"].to_numpy() > 2500].sum() / gain * 100)
    nb = h[h["new_best"]].assign(step=step[h["new_best"].to_numpy()])
    # 最良を更新したときの NCR の数の変化（直前の反復の今の解と比べる）
    dn = h["cur_ncr_stops"].diff().fillna(0)[h["new_best"]]
    out["new_best_ncr_plus"] = int((dn > 0).sum())
    out["new_best_ncr_minus"] = int((dn < 0).sum())
    ops = []
    for kind in ("destroy", "repair"):
        g = nb.groupby(kind)["step"].agg(["size", "sum"])
        for op, r in g.iterrows():
            ops.append(dict(kind=kind, op=op, new_best=int(r["size"]), gain_kwh=float(r["sum"])))
    # 終盤（反復 2501 以降）の最良更新を，壊す演算子ごとに
    late = nb[nb["it"] > 2500]
    out["late_new_best"] = len(late)
    out["late_new_best_ncr_ops"] = int(late["destroy"].isin(NCR_OPS).sum())
    out["late_gain_ncr_open_kwh"] = float(late[late["destroy"] == "ncr_open"]["step"].sum())
    out["late_gain_kwh"] = float(late["step"].sum())
    return out, ops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/20261105_e2")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src = Path(a.out); dst = src / "analysis_s12"; figs = src / "figs"
    W = S.Writer(a.overwrite)
    jobs = pd.read_csv(dst / "E2_jobs_s12.csv", encoding="utf-8-sig")
    assert set(jobs["seed"].unique()) <= {1, 2}
    jobs["proc"] = jobs["tag"].str.replace(r"^n\d+m\d+_[a-z]+_b\d+_", "", regex=True).str.replace(r"_s\d$", "", regex=True)
    jobs = jobs[jobs["proc"].isin(PROCS)]
    types = pd.read_csv(dst / "E2_seminar_T2_pairs_s12.csv", encoding="utf-8-sig")[["stage", "seed", "type", "type_ja"]]

    rows, oprows = [], []
    for _, j in jobs.iterrows():
        o, ops = one_job(src / "raw" / f"{j['tag']}_history.csv", float(j["initial_kwh"]))
        rows.append(dict(tag=j["tag"], stage=j["stage"], n=j["n"], terrain=j["terrain"], battery=j["battery"], seed=j["seed"],
                         proc=j["proc"], start_kwh=j["initial_kwh"], best_kwh=j["best_kwh"], **o))
        for r in ops:
            oprows.append(dict(tag=j["tag"], proc=j["proc"], **r))
    pj = pd.DataFrame(rows).merge(types, on=["stage", "seed"], how="left")
    W.csv(pj, dst / "E2_progress_jobs_s12.csv")

    print("===== 手順ごと（160 本ずつ．中央値）=====")
    g = pj.groupby("proc").agg(jobs=("tag", "size"), improved=("gain_kwh", lambda s: int((s > 1e-9).sum())), gain_kwh=("gain_kwh", "median"),
                               it50=("it50", "median"), it80=("it80", "median"), it95=("it95", "median"),
                               it80_q90=("it80", lambda s: s.quantile(0.9)), it95_q90=("it95", lambda s: s.quantile(0.9)),
                               n_new_best=("n_new_best", "median"), late_gain_pct=("late_gain_pct", "median"),
                               late_any=("late_new_best", lambda s: int((s > 0).sum())), wander_pct=("wander_pct", "median")).reindex(PROCS)
    print(g.round(1).to_string())
    for proc in ("m4_from-m2", "m5_from-m3"):
        d = pj[pj["proc"] == proc]
        print(f"\n--- {PROC_JA[proc]}：地形・電池・型ごと（中央値）---")
        print(d.groupby("battery")[["gain_kwh", "it80", "it95", "late_gain_pct", "wander_pct"]].median().round(1).to_string())
        print(d.groupby("terrain")[["gain_kwh", "it80", "it95", "late_gain_pct", "wander_pct"]].median().reindex(S.TERRAINS).round(1).to_string())
        if proc == "m4_from-m2":
            print(d.groupby("type_ja")[["gain_kwh", "it80", "it95", "late_gain_pct", "wander_pct"]].median().round(1).to_string())
        print(f"反復 2501 以降に最良を更新した本数 {(d.late_new_best > 0).sum()}/160，4001 以降が最後の更新の本数 "
              f"{int((jobs[jobs.proc == proc].last_improvement_it > 4000).sum())}/160")
        print(f"終盤（2501 以降）の最良更新 延べ {int(d.late_new_best.sum())} 回のうち，壊す側が NCR の演算子 {int(d.late_new_best_ncr_ops.sum())} 回．"
              f"終盤に良くなった量 合計 {d.late_gain_kwh.sum():.2f} kWh のうち ncr_open {d.late_gain_ncr_open_kwh.sum():.2f} kWh．"
              f"全体で良くなった量 合計 {d.gain_kwh.sum():.2f} kWh")
        print(f"最良更新のとき NCR が増えた {int(d.new_best_ncr_plus.sum())} 回／減った {int(d.new_best_ncr_minus.sum())} 回／更新 延べ {int(d.n_new_best.sum())} 回")

    # ---- 演算子ごと：使用・採択（result.json から．E2_jobs の列）と，最良更新・良くなった量（history から）----
    op = pd.DataFrame(oprows).groupby(["proc", "kind", "op"]).agg(new_best=("new_best", "sum"), gain_kwh=("gain_kwh", "sum")).reset_index()
    used = []
    for proc in PROCS:
        d = jobs[jobs["proc"] == proc]
        for c in d.columns:
            for kind in ("destroy", "repair"):
                if c.startswith(kind + "_") and c.endswith("_used"):
                    name = c[len(kind) + 1:-5]
                    used.append(dict(proc=proc, kind=kind, op=name, used=d[c].sum(), accepted=d[f"{kind}_{name}_accepted"].sum()))
    op = pd.DataFrame(used).merge(op, on=["proc", "kind", "op"], how="left").fillna({"new_best": 0, "gain_kwh": 0.0})
    op = op[op["used"] > 0]
    op["accept_pct"] = op["accepted"] / op["used"] * 100
    op["new_best_per_1000"] = op["new_best"] / op["used"] * 1000
    op["gain_share_pct"] = op["gain_kwh"] / op.groupby(["proc", "kind"])["gain_kwh"].transform("sum") * 100
    op["gain_per_1000_used_kwh"] = op["gain_kwh"] / op["used"] * 1000
    op.insert(1, "proc_ja", op["proc"].map(PROC_JA))
    W.csv(op, dst / "E2_progress_ops_s12.csv")
    print("\n===== 演算子ごと =====")
    for proc in ("m4", "m4_from-m2", "m5_from-m3"):
        print(f"--- {PROC_JA[proc]} ---")
        print(op[op["proc"] == proc][["kind", "op", "used", "accept_pct", "new_best", "new_best_per_1000", "gain_kwh", "gain_share_pct", "gain_per_1000_used_kwh"]].round(2).to_string(index=False))

    # ---- 図：良くなった量の何 % に達したかの曲線（中央値と 10〜90%）を，(2)→(4) と (3)→(5) で ----
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.6))
    grid = np.arange(1, 5001)
    for ax, proc in zip(axs, ("m4_from-m2", "m5_from-m3")):
        for bat in S.BATTERIES:
            curves = []
            for _, j in jobs[(jobs["proc"] == proc) & (jobs["battery"] == bat)].iterrows():
                b = pd.read_csv(src / "raw" / f"{j['tag']}_history.csv", usecols=["best_kwh"])["best_kwh"].to_numpy()
                gain = j["initial_kwh"] - b[-1]
                if gain > 1e-9:
                    curves.append((j["initial_kwh"] - b) / gain * 100)
            C = np.array(curves)
            ax.fill_between(grid, np.percentile(C, 10, axis=0), np.percentile(C, 90, axis=0), color=S.COL[bat], alpha=0.15, linewidth=0)
            ax.plot(grid, np.median(C, axis=0), color=S.COL[bat], lw=2, label=f"{S.BATTERY_JA[bat]}（{len(C)} 本）")
        ax.axhline(80, color=S.INK2, lw=0.9, ls="--")
        ax.set_xlim(0, 5000); ax.set_ylim(0, 101)
        S.style(ax)
        ax.set_xlabel("反復", color=S.INK2, fontsize=11)
        ax.set_ylabel("良くなった量のうち，その反復までに得た割合 [%]", color=S.INK2, fontsize=11)
        ax.set_title(f"{PROC_JA[proc]}（線 ＝ 中央値，帯 ＝ 10%〜90%，破線 ＝ 80%）", fontsize=11.5, color=S.INK, loc="left")
        ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    fig.suptitle("NCR を許した続行の探索：改善はいつ得られるか（seed 1・2）", fontsize=14, color=S.INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
    W.fig(fig, figs / "E2_progress_1_探索の進み方")
    print("\n作ったファイル：", ", ".join(W.made))


if __name__ == "__main__":
    main()
