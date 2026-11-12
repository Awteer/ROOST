"""E2：(2)→(4) の解で使われた NCR 候補と使われなかった候補を，探索の途中で計算できる量で比べる（指示書 T6．2026-11-12）．

考え方
  出発点は (2)→(2) の最良解（NCR なしの解）．その解を見ただけで候補 r ごとに計算できる量を作り，
  (2)→(4) の最良解で r が使われたか（1/0）を説明できるかを見る．1 行 ＝ 1 舞台・seed・候補（160 × 120 ＝ 19,200 行）．
  量はどれもノード（候補）ごとに定義でき，全体の傾きを引くなどの「地形全体の知識」は使わない（11/8 の方針）．

候補 r ごとの量（(2) の解 ＝ トラックの停車の列と，ドローンの客ごとの出撃 を使う）
  dist_route_km     r から (2) のトラックの停車（デポ・寄る客）までの最短の距離 [km]
  ins_truck_kwh     r を (2) のトラック経路の一番安い位置に差し込むときのトラックのエネルギーの増加 [kWh]
  cover_n           r での停車往復で電池に収まる軽い客の数（覆う客の数）
  cover_kg          その客の荷物の合計 [kg]
  cover_truck_n     覆う客のうち，(2) の解でトラックが寄っている客の数（ドローンに移せる候補）
  cover_unreach     r が「NCR なしでは届かない客」（tools/e2_unreachable.py の往復なしの定義）を救える候補か（1/0）
  drone_save_kwh    (2) でドローンが配る客 j について，max(0, 今の出撃のエネルギー − r での往復のエネルギー) の合計 [kWh]
  handover_kwh      (2) でトラックが寄る軽い客 j について，max(0, j を経路から外す節約 − r での往復のエネルギー) の合計 [kWh]
  net_gain_kwh      drone_save_kwh ＋ handover_kwh − ins_truck_kwh（差し込みの費用を引いた見込み）
  z_m               標高 [m]
  dz_nb_m           r の標高 − 格子の隣（最大 8 点）の標高の平均 [m]（負 ＝ 周りより低い ＝ 谷）
  in_pool           今の ncr_open の候補に入るか（dist_route_km ≦ D．D ＝ デポと客の広がりの 0.25 倍．roost/moves.py と同じ）
近似：トラックのエネルギーは積載を「全荷物の半分＋ドローンの機体」に固定して計算する（経路上の位置で積載は変わるが，
  候補どうしを比べる目安なので固定した）．

書くもの
  analysis_s12/E2_ncrfeat_rows_s12.csv     1 舞台・seed・候補 1 行
  analysis_s12/E2_ncrfeat_summary_s12.csv  量ごとの「使われた／使われない」の中央値，AUC，ロジスティック回帰の係数
  figs/E2_ncrfeat_1_量ごとの見分けやすさ.png / .pdf

使い方（ROOST フォルダで．XIAO が ROOST の隣にあること．数分かかる）
  python tools/e2_ncr_features.py --out results/20261105_e2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import e2_seminar as S  # noqa: E402
import batch_e2 as B  # noqa: E402

plt = S.plt
EPS = 1e-12
FEATS = ["dist_route_km", "ins_truck_kwh", "cover_n", "cover_kg", "cover_truck_n", "cover_unreach", "drone_save_kwh",
         "handover_kwh", "net_gain_kwh", "z_m", "dz_nb_m"]
FEAT_JA = {"dist_route_km": "経路からの距離", "ins_truck_kwh": "差し込みのエネルギー", "cover_n": "覆う客の数", "cover_kg": "覆う客の荷物",
           "cover_truck_n": "覆う客のうちトラックが寄る客", "cover_unreach": "届かない客を救える", "drone_save_kwh": "ドローンの節約見込み",
           "handover_kwh": "トラック→ドローンの付け替え見込み", "net_gain_kwh": "差し引きの見込み", "z_m": "標高", "dz_nb_m": "周りとの標高差（谷らしさ）"}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """AUC（使われた候補の方が score が大きい確率．0.5 ＝ 見分けられない）．順位から計算する．"""
    r = pd.Series(score).rank().to_numpy()
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def logit_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 50) -> np.ndarray:
    """ロジスティック回帰（ニュートン法．X は切片の列つき）．scikit-learn を使わずに書いた．"""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def layout_terrain_rows(args) -> list[dict]:
    """1 つの（配置，地形）について，電池 2 種 × seed 2 つ × 候補 120 点の行を作る（並列で呼ぶ単位）．"""
    src, lay, ter, unreach, jobs = args
    prob = B.build_problem(lay, ter, True)          # 実験と同じ舞台（NCR 候補つき）
    T = B.build_T(prob, "b150")                     # 実験と同じ表（トラックは地形の上で積分）．作るのに数秒かかるので 1 回だけ
    rows = []
    for bat in B.BATTERIES:
        T.cap_b = B.BATTERIES[bat]                  # 表の中身は電池によらない．違うのは電池の容量だけ
        rows += stage_rows(src, prob, T, lay, ter, bat, unreach, jobs)
    return rows


def stage_rows(src: Path, prob, T, lay: str, ter: str, bat: str, unreach: pd.DataFrame, jobs: pd.DataFrame) -> list[dict]:
    stage = B.stage_name(lay, ter, bat)
    n, R, cap = prob.n, prob.n_ncr, T.cap_b
    w_fix = sum(prob.demands_kg) / 2 + T.m_d_kg     # トラックの積載の目安（固定）
    te = lambda a, b: T.truck_energy(a, b, w_fix) if a != b else 0.0   # noqa: E731
    light = [j for j in range(1, n + 1) if T.drone_ok[j]]
    rl = [prob.ncr_loc(e) for e in range(R)]
    loop_e = {(e, j): T.trip(rl[e], j, rl[e])[0] for e in range(R) for j in light}       # r での往復のエネルギー
    pts = [prob.point(a) for a in range(n + 1)]
    span = max(math.hypot(p.x_km - q.x_km, p.y_km - q.y_km) for p in pts for q in pts)
    D = 0.25 * span                                 # 今の ncr_open の半径（roost/moves.py）
    # 格子の隣（0.5 km 間隔．斜めも含めて最大 8 点）との標高差
    xy = np.array([[prob.point(a).x_km, prob.point(a).y_km, prob.point(a).z_m] for a in rl])
    dz_nb = []
    for e in range(R):
        d = np.hypot(xy[:, 0] - xy[e, 0], xy[:, 1] - xy[e, 1])
        nb = (d > 1e-9) & (d < B.SPACING_KM * 1.5)
        dz_nb.append(float(xy[e, 2] - xy[nb, 2].mean()))
    # 届かない客（往復なしの定義）と，それを救える候補：e2_unreachable.py と同じ判定をここでも行う
    ust = unreach[(unreach.stage == stage) & (unreach.unreach_noloop == True)]["customer"].astype(int).tolist()   # noqa: E712
    locs_all = list(range(n + 1)) + rl
    rescuer = set()
    for j in ust:
        for e in range(R):
            r = rl[e]
            m = min(min(T.out_e[r, j] + T.back_e[j, b] for b in locs_all if b not in (j, r)),
                    min(T.out_e[a, j] + T.back_e[j, r] for a in locs_all if a not in (j, r)))
            if m <= cap + EPS:
                rescuer.add(e)
    rows = []
    for seed in (1, 2):                              # seed 3 は読まない
        sol2 = json.loads((src / "raw" / f"{stage}_m2_from-m2_s{seed}_best.json").read_text(encoding="utf-8"))
        used = set(map(int, str(jobs.loc[f"{stage}_m4_from-m2_s{seed}", "ncr_refs"]).split(";"))) if isinstance(jobs.loc[f"{stage}_m4_from-m2_s{seed}", "ncr_refs"], str) else set()
        uid = {s["uid"]: s for s in sol2["stops"]}
        loc = lambda s: 0 if s["kind"] == "depot" else s["ref"]      # noqa: E731  (2) の解には NCR がない
        route = [loc(s) for s in sol2["stops"]]
        if route[-1] != 0:
            route = route + [0]                      # デポに戻る
        arcs = list(zip(route[:-1], route[1:]))
        truck_c = [a for a in route if a != 0]
        # (2) でトラックが寄る軽い客 j を経路から外したときの節約
        save = {}
        for i in range(1, len(route) - 1):
            j = route[i]
            if j != 0 and T.drone_ok[j]:
                save[j] = te(route[i - 1], j) + te(j, route[i + 1]) - te(route[i - 1], route[i + 1])
        # (2) でドローンが配る客の，今の出撃のエネルギー
        cur = {int(j): T.trip(loc(uid[h["launch"]]), int(j), loc(uid[h["retrieve"]]))[0] for j, h in sol2["drone"].items() if h["type"] != "loop"}
        for e in range(R):
            r = rl[e]
            cov = [j for j in light if loop_e[e, j] <= cap + EPS]
            ins = min(te(a, r) + te(r, b) - te(a, b) for a, b in arcs)
            dsave = sum(max(0.0, cur[j] - loop_e[e, j]) for j in cov if j in cur)
            hand = sum(max(0.0, save[j] - loop_e[e, j]) for j in cov if j in save)
            dr = min(T.dist[a][r] for a in set(route))
            rows.append(dict(stage=stage, layout=lay, n=n, terrain=ter, battery=bat, seed=seed, ref=e, used=int(e in used),
                             dist_route_km=dr, ins_truck_kwh=ins, cover_n=len(cov), cover_kg=sum(prob.demand(j) for j in cov),
                             cover_truck_n=sum(1 for j in cov if j in save), cover_unreach=int(e in rescuer),
                             drone_save_kwh=dsave, handover_kwh=hand, net_gain_kwh=dsave + hand - ins,
                             z_m=float(xy[e, 2]), dz_nb_m=dz_nb[e], in_pool=int(dr <= D + EPS)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/20261105_e2")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=4, help="並列の数")
    a = ap.parse_args()
    src = Path(a.out); dst = src / "analysis_s12"; figs = src / "figs"
    W = S.Writer(a.overwrite)
    W.check(dst / "E2_ncrfeat_rows_s12.csv")
    jobs = pd.read_csv(dst / "E2_jobs_s12.csv", encoding="utf-8-sig").set_index("tag")
    unreach = pd.read_csv(dst / "E2_unreach_customers_s12.csv", encoding="utf-8-sig")
    import multiprocessing as mp
    tasks = [(src, lay, ter, unreach, jobs) for lay in B.LAYOUTS for ter in B.TERRAINS]     # 40 個
    rows = []
    with mp.Pool(a.workers) as pool:
        for k, part in enumerate(pool.imap(layout_terrain_rows, tasks), start=1):
            rows += part
            print(f"{k}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    W.csv(df, dst / "E2_ncrfeat_rows_s12.csv")
    analyse(df, dst, figs, W)
    print("\n作ったファイル：", ", ".join(W.made))


def analyse(df: pd.DataFrame, dst: Path, figs: Path, W) -> None:
    y = df["used"].to_numpy()
    print(f"行 {len(df)}，使われた候補 {int(y.sum())}（{y.mean() * 100:.1f}%）")
    # ---- 今の ncr_open の候補の範囲 ----
    print(f"今の ncr_open の範囲（経路から D 以内）に入る候補 {df.in_pool.mean() * 100:.1f}%．使われた候補のうち範囲内 {df[df.used == 1].in_pool.mean() * 100:.1f}%")
    # ---- 量ごと：中央値と AUC（全体，電池ごと，地形ごと）----
    srow = []
    for f in FEATS:
        r = dict(feature=f, feature_ja=FEAT_JA[f], median_used=df[df.used == 1][f].median(), median_unused=df[df.used == 0][f].median(),
                 auc_all=auc(df[f].to_numpy(), y))
        for bat in S.BATTERIES:
            d = df[df.battery == bat]
            r[f"auc_{bat}"] = auc(d[f].to_numpy(), d["used"].to_numpy())
        for ter in S.TERRAINS:
            d = df[df.terrain == ter]
            r[f"auc_{ter}"] = auc(d[f].to_numpy(), d["used"].to_numpy())
        # 舞台・seed の中で順位を付けたときの AUC（舞台ごとの大きさの違いを除く．探索の中での選び方に近い）
        rk = df.groupby(["stage", "seed"])[f].rank(pct=True).to_numpy()
        r["auc_within_stage"] = auc(rk, y)
        srow.append(r)
    sm = pd.DataFrame(srow)
    # ---- ロジスティック回帰：客 20 人の舞台で係数を決め，客 25 人の舞台で確かめる（README の Q4 の約束）----
    def design(d, cols, mu=None, sd=None):
        X = d[cols].to_numpy(dtype=float)
        mu = X.mean(axis=0) if mu is None else mu
        sd = X.std(axis=0) if sd is None else sd
        sd = np.where(sd > 0, sd, 1.0)
        return np.c_[np.ones(len(d)), (X - mu) / sd], mu, sd

    models = {"全部の量": [f for f in FEATS if f != "net_gain_kwh"],        # net_gain は他の 3 つの和なので外す
              "距離だけ": ["dist_route_km"],
              "距離＋覆う客": ["dist_route_km", "cover_n", "cover_truck_n"],
              "エネルギーの見込みだけ": ["ins_truck_kwh", "drone_save_kwh", "handover_kwh"],
              "差し引きの見込みだけ": ["net_gain_kwh"]}
    tr, te_ = df[df.n == 20], df[df.n == 25]
    print("\n===== ロジスティック回帰（客 20 人で決め，客 25 人で確かめる）=====")
    mrows = []
    for name, cols in models.items():
        Xtr, mu, sd = design(tr, cols)
        w = logit_fit(Xtr, tr["used"].to_numpy(dtype=float))
        Xte, _, _ = design(te_, cols, mu, sd)
        # 上位 k 個に入る割合：舞台・seed の中で点数の高い順に 12 個（1 割）・24 個（2 割）を取ったとき，使われた候補の何割を拾うか
        sc = te_.assign(score=Xte @ w)
        sc["rk"] = sc.groupby(["stage", "seed"])["score"].rank(ascending=False, method="first")
        hit12 = sc[(sc.used == 1)]["rk"].le(12).mean() * 100
        hit24 = sc[(sc.used == 1)]["rk"].le(24).mean() * 100
        mrows.append(dict(model=name, auc_train_n20=auc(Xtr @ w, tr["used"].to_numpy()), auc_test_n25=auc(Xte @ w, te_["used"].to_numpy()),
                          top12_hit_pct=hit12, top24_hit_pct=hit24, coef=dict(zip(cols, np.round(w[1:], 2)))))
        if name == "全部の量":
            sm["logit_coef_std"] = sm["feature"].map(dict(zip(cols, w[1:])))
    mm = pd.DataFrame(mrows)
    print(mm.drop(columns="coef").round(3).to_string(index=False))
    for _, r in mm.iterrows():
        print(" ", r["model"], r["coef"])
    # 比べる相手：今の選び方（範囲内から一様）で 12 個・24 個を取ったときに拾える割合の期待値
    pool = te_.groupby(["stage", "seed"]).agg(pool=("in_pool", "sum")).reset_index()
    u = te_[te_.used == 1].merge(pool, on=["stage", "seed"])
    for k in (12, 24):
        print(f"今の選び方（範囲内から一様に {k} 個）で拾える割合の期待値 {np.mean(u.in_pool * np.minimum(1, k / u.pool)) * 100:.1f}%（客 25 人）")
    W.csv(sm, dst / "E2_ncrfeat_summary_s12.csv")
    W.csv(mm.assign(coef=mm["coef"].astype(str)), dst / "E2_ncrfeat_models_s12.csv")
    print("\n===== 量ごと =====")
    print(sm[["feature_ja", "median_used", "median_unused", "auc_all", "auc_within_stage", "auc_b150", "auc_b030", "auc_flat", "auc_slope", "auc_undul", "auc_atami", "logit_coef_std"]].round(3).to_string(index=False))

    # ---- 図：量ごとの AUC（電池別）．0.5 から離れるほど見分けやすい ----
    fig, ax = plt.subplots(figsize=(10.5, 6))
    order = sm.assign(d=(sm["auc_within_stage"] - 0.5).abs()).sort_values("d")
    yy = np.arange(len(order))
    for k, bat in enumerate(S.BATTERIES):
        ax.barh(yy + (0.5 - k) * 0.36, order[f"auc_{bat}"] - 0.5, left=0.5, height=0.32, color=S.COL[bat], label=S.BATTERY_JA[bat])
    ax.plot(order["auc_within_stage"], yy, "D", color=S.INK, ms=6, label="舞台の中での順位で測った値（全体）", zorder=4)
    ax.axvline(0.5, color=S.INK2, lw=1)
    ax.set_yticks(yy); ax.set_yticklabels(order["feature_ja"], fontsize=11, color=S.INK)
    S.style(ax); ax.grid(axis="y", visible=False); ax.grid(axis="x", color=S.GRID, lw=0.8)
    ax.set_xlim(0.1, 0.9)
    ax.set_xlabel("AUC（使われた候補の方が値が大きい確率．0.5 ＝ 見分けられない，0.5 より小 ＝ 小さいほど使われる）", color=S.INK2, fontsize=10.5)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("(2) の解から計算した候補ごとの量で，(2)→(4) で使われる NCR を見分けられるか（seed 1・2，19,200 行）", fontsize=11.5, color=S.INK, loc="left")
    fig.tight_layout()
    W.fig(fig, figs / "E2_ncrfeat_1_量ごとの見分けやすさ")


if __name__ == "__main__":
    main()
