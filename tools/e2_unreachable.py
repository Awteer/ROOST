"""E2：「NCR なしでは届かない客」を数え，NCR の価値・型との関係を見る（指示書 T4．2026-11-12）．

「届かない客」の定義（舞台ごと．seed によらない）
  客 j はドローンで運べる重さ（drone_ok）とする．出撃 (a, j, b) ＝ 地点 a で発進 → 客 j → 地点 b で回収．
  エネルギーは 往路 out_e[a, j] ＋ 復路 back_e[j, b]（roost/tables.py．実験と同じ表）．電池は cap．
  * 往復なしの定義（(2) の世界）：a と b を「デポと j 以外の客」から選び，a ≠ b とする．
      どの (a, b) でも電池を超える ⇔ 最小値 e_noncr_sortie > cap  →  unreach_noloop
  * 往復ありの定義（(3) の世界）：a ＝ b（停車往復）も許す．
      どの (a, b) でも電池を超える ⇔ 最小値 e_noncr_any > cap     →  unreach_loop
  NCR 候補も発進・回収点に使えるとしたときの最小値が e_all_sortie（a ≠ b），e_all_any（a ＝ b も可）．
  「救える候補」：候補 r を発進点か回収点に使う出撃（相手は r 以外の全地点）で電池に収まるものがある候補．
注意：ここで見ているのは電池だけ．「a と b の両方にトラックが寄る経路が安いか」「時間」は見ていない．

読むもの（seed 1・2 だけ）
  stages/<舞台>.json は使わず，実験と同じ関数（tools/batch_e2.py の build_problem）で舞台を作り直す
  analysis_s12/E2_jobs_s12.csv，analysis_s12/E2_seminar_T2_pairs_s12.csv（型．tools/e2_seminar.py が作る）
  raw/<舞台>_m4_from-m2_s<seed>_best.json，raw/<舞台>_m5_from-m3_s<seed>_best.json（seed 1・2）
書くもの
  analysis_s12/E2_unreach_customers_s12.csv  1 舞台・客 1 行
  analysis_s12/E2_unreach_stage_s12.csv      1 舞台 1 行（届かない客の数）
  analysis_s12/E2_unreach_use_s12.csv        1 舞台・seed 1 行（(2)→(4)，(3)→(5) の解での扱い）
  figs/E2_unreach_1_届かない客と価値.png / .pdf

使い方（ROOST フォルダで．XIAO が ROOST の隣にあること）
  python tools/e2_unreachable.py --out results/20261105_e2
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2_seminar as S  # noqa: E402  図の見た目と書き出し係を借りる
import batch_e2 as B  # noqa: E402    実験と同じ舞台の作り方
from roost.tables import build_tables  # noqa: E402
from xiao.params import EnergyParams  # noqa: E402

plt = S.plt
EPS = 1e-12


def drone_tables(layout: str, terrain: str, battery: str):
    """ドローンの表だけ作る．トラックの地形の積分は要らないので terrain を外して速くする
    （ドローンのエネルギーは両端の標高だけで決まるので，値は実験と同じ）．"""
    prob = replace(B.build_problem(layout, terrain, True), terrain=None)
    ep = EnergyParams()
    ep = replace(ep, drone=replace(ep.drone, battery_kwh=B.BATTERIES[battery]))
    return prob, build_tables(prob, ep)


def best2(vals: np.ndarray):
    """配列の最小と 2 番目に小さい値，最小の位置．a ≠ b の最小を速く求めるのに使う．"""
    i = int(np.argmin(vals))
    v1 = float(vals[i])
    rest = np.delete(vals, i)
    return v1, (float(rest.min()) if len(rest) else float("inf")), i


def min_pair(out: np.ndarray, back: np.ndarray, distinct: bool) -> float:
    """min over (a, b) of out[a] + back[b]．distinct なら a ≠ b（同じ添字は同じ地点）．"""
    if not distinct:
        return float(out.min() + back.min())
    o1, o2, io = best2(out)
    b1, b2, ib = best2(back)
    return o1 + b1 if io != ib else min(o1 + b2, o2 + b1)


def analyse_stage(layout: str, terrain: str, battery: str):
    prob, T = drone_tables(layout, terrain, battery)
    n, cap = prob.n, T.cap_b
    stage = B.stage_name(layout, terrain, battery)
    rows, rescuers = [], {}
    for j in range(1, n + 1):
        p = prob.point(j)
        base = dict(stage=stage, layout=layout, n=n, terrain=terrain, battery=battery, customer=j,
                    x_km=p.x_km, y_km=p.y_km, z_m=p.z_m, demand_kg=prob.demand(j), drone_ok=bool(T.drone_ok[j]))
        if not T.drone_ok[j]:
            rows.append(base)
            continue
        loc_c = np.array([a for a in range(0, n + 1) if a != j])               # デポと，j 以外の客
        loc_r = np.array([prob.ncr_loc(e) for e in range(prob.n_ncr)])         # NCR 候補
        oc = np.array([T.out_e[a, j] for a in loc_c]); bc = np.array([T.back_e[j, a] for a in loc_c])
        orr = np.array([T.out_e[a, j] for a in loc_r]); br = np.array([T.back_e[j, a] for a in loc_r])
        oa, ba = np.r_[oc, orr], np.r_[bc, br]                                 # 全地点
        e_ns, e_na = min_pair(oc, bc, True), min_pair(oc, bc, False)
        e_as, e_aa = min_pair(oa, ba, True), min_pair(oa, ba, False)
        # 救える候補：r を発進点（相手は r 以外で復路が最小の地点）か回収点に使って電池に収まる候補
        res_nl, res_lp = [], []
        b1, b2, ib = best2(ba); o1, o2, io = best2(oa)
        for e in range(prob.n_ncr):
            k = len(loc_c) + e
            m_nl = min(orr[e] + (b1 if ib != k else b2), br[e] + (o1 if io != k else o2))     # 相手は r 以外
            m_lp = min(m_nl, orr[e] + br[e])                                                  # r での往復も可
            if m_nl <= cap + EPS:
                res_nl.append(e)
            if m_lp <= cap + EPS:
                res_lp.append(e)
        un_nl, un_lp = e_ns > cap + EPS, e_na > cap + EPS
        rescuers[j] = (res_nl, res_lp)
        rows.append(dict(base, cap_kwh=cap, e_noncr_sortie=e_ns, e_noncr_any=e_na, e_all_sortie=e_as, e_all_any=e_aa,
                         e_ncr_loop_min=float((orr + br).min()),
                         unreach_noloop=un_nl, unreach_loop=un_lp,
                         rescuable_noloop=un_nl and e_as <= cap + EPS, rescuable_loop=un_lp and e_aa <= cap + EPS,
                         never_noloop=e_as > cap + EPS, never_loop=e_aa > cap + EPS,
                         over_pct_noloop=(e_ns / cap - 1) * 100, n_rescuers_noloop=len(res_nl), n_rescuers_loop=len(res_lp)))
    return rows, rescuers


def solution_use(src: Path, stage: str, seed: int, proc: str, targets: list[int], rescuers: dict, which: int) -> dict:
    """最良解（best.json）で，届かない客 targets がどう配られたかを数える．which：0 ＝ 往復なしの定義，1 ＝ 往復あり．"""
    sol = json.loads((src / "raw" / f"{stage}_{proc}_s{seed}_best.json").read_text(encoding="utf-8"))
    uid = {s["uid"]: s for s in sol["stops"]}
    used_ncr = {s["ref"] for s in sol["stops"] if s["kind"] == "ncr"}        # 解で使われた NCR 候補の番号
    by_drone = by_drone_ncr = 0
    need = set()                                                              # 届かない客を救える候補の全体
    for j in targets:
        need |= set(rescuers[j][which])
        h = sol["drone"].get(str(j))
        if h is None:
            continue                                                          # トラックが寄った
        by_drone += 1
        ends = [uid[h["at"]]] if h["type"] == "loop" else [uid[h["launch"]], uid[h["retrieve"]]]
        by_drone_ncr += int(any(s["kind"] == "ncr" for s in ends))
    # ドローンの配達のうち，発進か回収に NCR を使ったものの数と，その中で届かない客あての数
    ncr_trips = ncr_trips_target = 0
    for j, h in sol["drone"].items():
        ends = [uid[h["at"]]] if h["type"] == "loop" else [uid[h["launch"]], uid[h["retrieve"]]]
        if any(s["kind"] == "ncr" for s in ends):
            ncr_trips += 1
            ncr_trips_target += int(int(j) in targets)
    return dict(targets=len(targets), by_drone=by_drone, by_drone_via_ncr=by_drone_ncr, used_ncr=len(used_ncr),
                used_ncr_rescuer=len(used_ncr & need), rescuer_candidates=len(need),
                ncr_trips=ncr_trips, ncr_trips_to_targets=ncr_trips_target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/20261105_e2")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    src = Path(a.out); dst = src / "analysis_s12"; figs = src / "figs"
    W = S.Writer(a.overwrite)
    pairs = pd.read_csv(dst / "E2_seminar_T2_pairs_s12.csv", encoding="utf-8-sig")      # 往復なしの 160 組（型つき）
    val = pd.read_csv(dst / "E2_ncr_value_s12.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(dst / "E2_jobs_s12.csv", encoding="utf-8-sig").set_index("tag")

    # ---- 1. 舞台ごとに届かない客を数える ----
    crow, res_all = [], {}
    for lay in B.LAYOUTS:
        for ter in B.TERRAINS:
            for bat in B.BATTERIES:
                r, rs = analyse_stage(lay, ter, bat)
                crow += r
                res_all[B.stage_name(lay, ter, bat)] = rs
    cust = pd.DataFrame(crow)
    W.csv(cust, dst / "E2_unreach_customers_s12.csv")
    ok = cust[cust["drone_ok"]].copy()
    for c in ("unreach_noloop", "unreach_loop", "rescuable_noloop", "rescuable_loop", "never_noloop", "never_loop"):
        ok[c] = ok[c].astype(bool)
    stg = ok.groupby(["stage", "layout", "n", "terrain", "battery"]).agg(
        n_drone_ok=("customer", "size"), unreach_noloop=("unreach_noloop", "sum"), unreach_loop=("unreach_loop", "sum"),
        rescuable_noloop=("rescuable_noloop", "sum"), rescuable_loop=("rescuable_loop", "sum"),
        never_noloop=("never_noloop", "sum"), never_loop=("never_loop", "sum")).reset_index()
    # 届かない客の荷物の合計と，デポからの平均距離（重みの候補）
    un = ok[ok["unreach_noloop"]]
    stg = stg.merge(un.groupby("stage").agg(unreach_noloop_demand_kg=("demand_kg", "sum"),
                                            unreach_noloop_over_pct_median=("over_pct_noloop", "median")).reset_index(),
                    on="stage", how="left").fillna({"unreach_noloop_demand_kg": 0.0})
    W.csv(stg, dst / "E2_unreach_stage_s12.csv")
    print("===== 届かない客の数（舞台ごと．ドローンで運べる客のうち）=====")
    print(stg.groupby(["battery", "n"])[["n_drone_ok", "unreach_noloop", "unreach_loop", "never_noloop"]].agg(["mean", "max"]).round(2).to_string())
    print(stg.groupby(["battery", "terrain"])[["unreach_noloop", "unreach_loop"]].mean().round(2).to_string())
    print(stg[stg.battery == "b030"].pivot(index="layout", columns="terrain", values="unreach_noloop").to_string())
    print("届かない客（往復なしの定義）が 1 人以上いる舞台", int((stg.unreach_noloop > 0).sum()), "/ 80．電池 1.5 では", int((stg[stg.battery == 'b150'].unreach_noloop > 0).sum()))
    print("電池の超過 [%]（届かない客，往復なしの定義）：", un["over_pct_noloop"].describe()[["count", "min", "25%", "50%", "75%", "max"]].round(1).to_dict())

    # ---- 2. NCR の価値・型との関係（往復なし．160 組）----
    m = pairs.merge(stg[["stage", "unreach_noloop", "unreach_loop", "never_noloop", "unreach_noloop_demand_kg"]], on="stage")
    lp = val[val["comparison"] == "loop"].merge(stg[["stage", "unreach_loop", "unreach_noloop"]], on="stage")
    print("\n===== 順位相関（往復なし，160 組）=====")
    crs = []
    for name, d in (("全 160 組", m), ("電池 0.30 の 80 組", m[m.battery == "b030"])):
        for y in ("value_pct", "d_truck_kwh", "d_drone_kwh", "angle_deg"):
            for x in ("unreach_noloop", "unreach_noloop_demand_kg", "n_heavy"):
                crs.append(dict(group=name, x=x, y=y, spearman=S.spearman(d[x], d[y]), n=len(d)))
    crs.append(dict(group="往復あり 全 160 組", x="unreach_loop", y="value_pct", spearman=S.spearman(lp["unreach_loop"], lp["value_pct"]), n=len(lp)))
    lpb = lp[lp.battery == "b030"]
    crs.append(dict(group="往復あり 電池 0.30", x="unreach_loop", y="value_pct", spearman=S.spearman(lpb["unreach_loop"], lpb["value_pct"]), n=len(lpb)))
    cr = pd.DataFrame(crs)
    print(cr.round(2).to_string(index=False))
    print("\n届かない客の数ごと（往復なし）：")
    m["u_bin"] = pd.cut(m["unreach_noloop"], [-1, 0, 1, 2, 4, 99], labels=["0", "1", "2", "3-4", "5+"])
    print(m.groupby("u_bin", observed=True).agg(pairs=("stage", "size"), value_median=("value_pct", "median"), d_truck_median=("d_truck_kwh", "median"),
                                 d_drone_median=("d_drone_kwh", "median"), yorimichi=("type", lambda s: int((s == "yorimichi").sum()))).round(2).to_string())
    print("型 × 届かない客の有無：")
    print(pd.crosstab(m["type_ja"], m["unreach_noloop"] > 0).to_string())

    # ---- 3. (2)→(4)，(3)→(5) の解で，届かない客がどう配られたか ----
    urows = []
    for _, r in stg.iterrows():
        tn = ok[(ok.stage == r.stage) & ok.unreach_noloop & ~ok.never_noloop]["customer"].tolist()
        tl = ok[(ok.stage == r.stage) & ok.unreach_loop & ~ok.never_loop]["customer"].tolist()
        for seed in (1, 2):                                   # seed 3 は読まない
            u = solution_use(src, r.stage, seed, "m4_from-m2", tn, res_all[r.stage], 0)
            v = solution_use(src, r.stage, seed, "m5_from-m3", tl, res_all[r.stage], 1)
            # 確認：(2)→(2) の解では，届かない客はトラックが寄っているはず
            tset = set(map(int, str(jobs.loc[f"{r.stage}_m2_from-m2_s{seed}", "truck_customer_set"]).split(";")))
            urows.append(dict(stage=r.stage, battery=r.battery, terrain=r.terrain, n=r.n, seed=seed,
                              m2_truck_visits_all_targets=set(tn) <= tset,
                              **{f"noloop_{k}": x for k, x in u.items()}, **{f"loop_{k}": x for k, x in v.items()}))
    use = pd.DataFrame(urows)
    W.csv(use, dst / "E2_unreach_use_s12.csv")
    print("\n===== 解での扱い =====")
    print("確認：(2)→(2) の解で届かない客に全部トラックが寄っている組", int(use.m2_truck_visits_all_targets.sum()), "/", len(use))
    for pre, nm in (("noloop", "(2)→(4)"), ("loop", "(3)→(5)")):
        t = use[use[f"{pre}_targets"] > 0]
        print(f"{nm}：救える届かない客 延べ {int(t[f'{pre}_targets'].sum())} 人（{len(t)} 組）のうち，ドローンで配られた {int(t[f'{pre}_by_drone'].sum())} 人"
              f"（うち NCR を発進か回収に使った {int(t[f'{pre}_by_drone_via_ncr'].sum())} 人）．"
              f" 使われた NCR 延べ {int(t[f'{pre}_used_ncr'].sum())} か所のうち「救える候補」{int(t[f'{pre}_used_ncr_rescuer'].sum())} か所．"
              f" NCR を使う配達 延べ {int(t[f'{pre}_ncr_trips'].sum())} 回のうち届かない客あて {int(t[f'{pre}_ncr_trips_to_targets'].sum())} 回")
        a_ = use
        print(f"   全 160 組：使われた NCR 延べ {int(a_[f'{pre}_used_ncr'].sum())} か所，NCR を使う配達 延べ {int(a_[f'{pre}_ncr_trips'].sum())} 回，うち届かない客あて {int(a_[f'{pre}_ncr_trips_to_targets'].sum())} 回")
    W.csv(cr, dst / "E2_unreach_corr_s12.csv")

    # ---- 図：届かない客の数と，Δトラック・NCR の価値（往復なし）----
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.8))
    rng = np.random.default_rng(0)
    for ax, y, yl in zip(axs, ("d_truck_kwh", "value_pct"), ("Δトラック [kWh]（(2)→(4) − (2)→(2)）", "NCR の価値 [%]")):
        for bat in S.BATTERIES:
            for tp, fill in (("kumikae", True), ("yorimichi", False)):
                d = m[(m.battery == bat) & (m.type == tp)]
                ax.scatter(d["unreach_noloop"] + rng.uniform(-0.18, 0.18, len(d)), d[y], s=36, marker=S.MRK[bat],
                           facecolor=S.COL[bat] if fill else "white", edgecolor=S.COL[bat] if not fill else "white", linewidth=1.2 if not fill else 0.6, zorder=3)
        md = m.groupby("unreach_noloop")[y].median()
        ax.plot(md.index, md.values, color=S.INK, lw=1.6, zorder=2)
        ax.axhline(0, color=S.INK2, lw=1)
        S.style(ax)
        ax.set_xticks(sorted(m["unreach_noloop"].unique()))
        ax.set_xlim(-0.6, m["unreach_noloop"].max() + 0.6)
        ax.set_xlabel("NCR なしでは届かない客の数（往復なしの定義，舞台ごと）", color=S.INK2, fontsize=11)
        ax.set_ylabel(yl, color=S.INK2, fontsize=11)
        ax.set_title(f"順位相関 {S.spearman(m['unreach_noloop'], m[y]):+.2f}（160 組．黒線は中央値）", fontsize=11.5, color=S.INK, loc="left")
    from matplotlib.lines import Line2D
    axs[0].legend(handles=[Line2D([], [], marker=S.MRK[b], color=S.COL[b], ls="", ms=8, label=S.BATTERY_JA[b]) for b in S.BATTERIES]
                  + [Line2D([], [], marker="o", mfc=S.INK2, mec=S.INK2, ls="", ms=7, label="塗り ＝ 組み替え型"),
                     Line2D([], [], marker="o", mfc="white", mec=S.INK2, ls="", ms=7, label="白抜き ＝ 寄り道型")],
                  frameon=False, fontsize=10, loc="lower left")
    fig.suptitle("NCR なしでは届かない客がいる舞台では，トラックが大きく減り，NCR の価値が大きい", fontsize=14, color=S.INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
    W.fig(fig, figs / "E2_unreach_1_届かない客と価値")
    print("\n作ったファイル：", ", ".join(W.made))


if __name__ == "__main__":
    main()
