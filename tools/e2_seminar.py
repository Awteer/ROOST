"""E2 のゼミ用（2026-11-13）の点検表・主表・図を作る（2026-11-12）．

指示書「実験 E2 の解析」の P0（T0 データの点検，T1 NCR の価値の全体像，T2 2 つの型）に対応する．
読むもの（どれも seed 1・2 だけ．seed 3 のファイルは開かない）
  results/20261105_e2/analysis_s12/E2_jobs_s12.csv       1 ジョブ 1 行（tools/e2_tables.py が作った表）
  results/20261105_e2/analysis_s12/E2_ncr_value_s12.csv  1 舞台・seed・比較 1 行（NCR あり と なし の差）
  results/20261105_e2/stages/<舞台>.json                 典型例の図に使う舞台の地点
  results/20261105_e2/raw/<タグ>_best.json               典型例 2 つ × 2 手順 ＝ 4 本だけ（seed 2）
書くもの（既存のファイルと同じ名前は使わない．あれば止まる．作り直すときは --overwrite）
  analysis_s12/E2_seminar_*_s12.csv   表（UTF-8 BOM 付き）
  figs/E2_seminar_*.png / .pdf        図（文字は日本語）

使い方（ROOST フォルダで）
  python tools/e2_seminar.py --out results/20261105_e2

言葉の約束（tools/batch_e2.py，tools/run_alns.py の MODES で確認した）
  (2) m2：NCR なし・停車往復なし（Xiao 型）      (3) m3：NCR なし・停車往復あり
  (4) m4：NCR あり・停車往復なし                 (5) m5：NCR あり・停車往復あり
  「(2)→(4)」＝ 初期解から (2) で 5000 反復した最良解を出発点に，(4) でさらに 5000 反復（タグ m4_from-m2）
  noloop ＝ (2)→(4) と (2)→(2) の差（往復なしの NCR の価値）．loop ＝ (3)→(5) と (3)→(3) の差（往復あり）
  NCR の価値 [%] ＝ (NCR あり − NCR なし) ÷ NCR なし × 100．負 ＝ NCR で総エネルギーが減った
  T_max ＝ 倍率 r × T_ref（T_ref ＝ 同じ舞台・seed の (2) の最良解の完了時刻）．r は 1.0〜0.8 の 8 水準
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---- 図の共通設定 ----
# 日本語フォント：PC（Windows）なら Yu Gothic か Meiryo，なければ Noto Sans CJK JP などを順に探す
from matplotlib import font_manager as _fm  # noqa: E402
_have = {f.name for f in _fm.fontManager.ttflist}                      # この PC に入っているフォントの名前
_jp = [f for f in ("Yu Gothic", "Meiryo", "MS Gothic", "Noto Sans CJK JP", "IPAexGothic") if f in _have]
if not _jp:
    print("注意：日本語フォントが見つからない．図の文字が □ になる")
plt.rcParams["font.family"] = _jp[:1] + ["sans-serif"]                 # 見つかった最初の 1 つを使う
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42          # PDF に文字を埋め込む（スライドで文字化けしないように）
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"      # 文字の色（濃い・薄い）と目盛り線の色
COL = {"b150": "#2a78d6", "b030": "#eb6834"}           # 電池の色（色覚の違いがあっても区別できる組を確認済み）
MRK = {"b150": "o", "b030": "^"}                       # 色だけに頼らないよう，印の形も変える
BATTERY_JA = {"b150": "電池 1.5 kWh", "b030": "電池 0.30 kWh"}
TERRAINS = ("flat", "slope", "undul", "atami")
TERRAIN_JA = {"flat": "平地", "slope": "傾きだけ", "undul": "起伏だけ", "atami": "熱海型"}
BATTERIES = ("b150", "b030")
TYPE_JA = {"kumikae": "組み替え型", "yorimichi": "寄り道型"}
RATIOS = (1.0, 0.975, 0.95, 0.925, 0.9, 0.875, 0.85, 0.8)   # T_max の倍率（batch_e2.py の TMAX_RATIOS と同じ）
# 地形を作るときの設定（batch_e2.py の TERRAINS と同じ値．batch_e2 を import すると XIAO が要るので写した）
TERRAIN_KW = {"flat": dict(slope=0.0, ridge_amp_m=0.0, noise_rms_m=0.0), "slope": dict(ridge_amp_m=0.0, noise_rms_m=0.0),
              "undul": dict(slope=0.0), "atami": dict()}


def rcode(r: float) -> str:
    """倍率 0.85 → 比較の名前 'noloop_T0850'．"""
    return f"noloop_T{int(round(r * 1000)):04d}"


def spearman(a: pd.Series, b: pd.Series) -> float:
    """順位相関（scipy を使わず，順位に直してから普通の相関を取る）．"""
    return float(a.rank().corr(b.rank()))


def q(v, p):
    """分位点（空なら NaN）．"""
    v = np.asarray(v, dtype=float)
    return float(np.percentile(v, p)) if len(v) else float("nan")


def style(ax):
    """軸の見た目：枠は左と下だけ，目盛り線は薄く．"""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


class Writer:
    """既存のファイルを上書きしないための書き出し係．"""

    def __init__(self, overwrite: bool):
        self.overwrite = overwrite
        self.made: list[str] = []

    def check(self, p: Path):
        if p.exists() and not self.overwrite:
            sys.exit(f"すでにある：{p}（作り直すなら --overwrite を付ける）")

    def csv(self, df: pd.DataFrame, p: Path):
        self.check(p)
        df.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.4f")
        self.made.append(p.name)

    def fig(self, fig, stem: Path):
        for ext in (".png", ".pdf"):
            p = stem.with_suffix(ext)
            self.check(p)
            fig.savefig(p, dpi=200, facecolor="white")
            self.made.append(p.name)
        plt.close(fig)


# =====================================================================================
# T0：データの点検
# =====================================================================================
def t0_check(jobs: pd.DataFrame, val: pd.DataFrame, dst: Path, figs: Path, W: Writer) -> None:
    print("\n===== T0 データの点検 =====")
    # 手順の名前（タグから舞台と seed を取り除いた残り．例 m4_from-m2_T0850）
    jobs = jobs.copy()
    jobs["proc"] = jobs["tag"].str.replace(r"^n\d+m\d+_[a-z]+_b\d+_", "", regex=True).str.replace(r"_s\d$", "", regex=True)
    print("ジョブ数", len(jobs), " seed ごと", jobs["seed"].value_counts().sort_index().to_dict(),
          " 舞台の数", jobs["stage"].nunique(), " 舞台×seed ごとの本数", sorted(jobs.groupby(["stage", "seed"]).size().unique()))

    # (a) 手順ごとの本数と，T_max を守れた解が見つかった割合
    #     best（最良解）は「T_max を守った解の中の最良」だけ（roost/alns.py）．罰金つきの解は best に入らない
    fe = jobs.groupby("proc").agg(jobs=("tag", "size"), feasible=("feasible_found", "sum")).reset_index()
    fe["feasible_rate"] = fe["feasible"] / fe["jobs"]
    # 念のため：最良解の完了時刻が T_max を超えていないか（丸めの誤差 1e-3 分までは許す）
    f = jobs[jobs["feasible_found"] & jobs["tmax_min"].notna()]
    over = f[f["completion_min"] > f["tmax_min"] + 1e-3]
    print("T_max つきで解あり", len(f), "本のうち，完了時刻が T_max を 0.001 分より大きく超えるもの", len(over), "本")
    W.csv(fe, dst / "E2_seminar_T0_feasible_s12.csv")
    print(fe.to_string(index=False))

    # (b) NCR ありの方が悪い組（探索不足の疑い）と，NCR ありだけ T_max を守れなかった組
    both = val[val["status"] == "both"]
    bad = both[both["value_pct"] > 1e-9].assign(kind="NCRありで悪化")
    fail = val[val["status"] == "ncr_only_fail"].assign(kind="NCRありだけ守れず")
    an = pd.concat([bad, fail])[["kind", "stage", "seed", "comparison", "kwh_without", "kwh_with", "value_pct"]]
    W.csv(an.sort_values(["comparison", "stage", "seed"]), dst / "E2_seminar_T0_anomalies_s12.csv")
    cnt = val.groupby(["comparison", "status"]).size().unstack(fill_value=0)
    cnt["NCRありで悪化"] = bad.groupby("comparison").size().reindex(cnt.index, fill_value=0)
    print(cnt.to_string())

    # (c) 続行（(2)→(2)，(3)→(3)）で良くなった本数：NCR なしの探索が足りているかの目安
    for a, b in (("m2", "m2_from-m2"), ("m3", "m3_from-m3")):
        x = jobs[jobs["proc"] == a].set_index(["stage", "seed"])["best_kwh"]
        y = jobs[jobs["proc"] == b].set_index(["stage", "seed"])["best_kwh"]
        d = (y - x) / x * 100
        print(f"({a[1]})→({a[1]}) の続行で良くなった本数 {(d < -1e-9).sum()}/{len(d)}，最大の改善 {d.min():.2f}%")

    # (d) seed 1 と seed 2 の差（同じ舞台）
    rows = []
    for p in ("m2", "m3", "m2_from-m2", "m4_from-m2", "m3_from-m3", "m5_from-m3"):
        w = jobs[jobs["proc"] == p].pivot(index="stage", columns="seed", values="best_kwh")
        d = ((w[2] - w[1]) / w[[1, 2]].mean(axis=1) * 100).abs()
        rows.append(dict(what=f"最良値 {p} [%]", n=len(d), identical=int((d < 1e-9).sum()), abs_median=d.median(),
                         abs_q90=d.quantile(0.9), abs_max=d.max(), corr="", spearman=""))
    piv = {}
    for c in ("noloop", "loop"):
        w = val[val["comparison"] == c].pivot(index="stage", columns="seed", values="value_pct")
        piv[c] = w
        d = (w[2] - w[1]).abs()
        rows.append(dict(what=f"NCRの価値 {c} [ポイント]", n=len(d), identical=int((d < 1e-9).sum()), abs_median=d.median(),
                         abs_q90=d.quantile(0.9), abs_max=d.max(), corr=w[1].corr(w[2]), spearman=spearman(w[1], w[2])))
        print(f"NCR の価値 {c}：seed の差の絶対値の中央値 {d.median():.2f} ポイント（90% 点 {d.quantile(0.9):.2f}，最大 {d.max():.2f}），"
              f"価値の絶対値の中央値 {w.stack().abs().median():.2f}%，相関 {w[1].corr(w[2]):.3f}，順位相関 {spearman(w[1], w[2]):.3f}")
    W.csv(pd.DataFrame(rows), dst / "E2_seminar_T0_seeddiff_s12.csv")

    # 図：seed 1 と seed 2 の NCR の価値（往復なし・往復あり）．対角線に近いほど探索の乱数に左右されない
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))
    bat_of = val.drop_duplicates("stage").set_index("stage")["battery"]
    for ax, c, name in zip(axs, ("noloop", "loop"), ("往復なし：(2)→(4) と (2)→(2) の差", "往復あり：(3)→(5) と (3)→(3) の差")):
        w = piv[c]
        lo = min(w.min().min(), -1) * 1.05
        ax.plot([lo, 0.5], [lo, 0.5], color=INK2, lw=1, ls="--", zorder=1)
        for bat in BATTERIES:
            s = w[bat_of.reindex(w.index) == bat]
            ax.scatter(s[1], s[2], s=34, marker=MRK[bat], color=COL[bat], edgecolor="white", linewidth=0.6, label=BATTERY_JA[bat], zorder=3)
        ax.set_xlim(lo, 0.5)
        ax.set_ylim(lo, 0.5)
        ax.set_aspect("equal")
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_xlabel("seed 1 の NCR の価値 [%]", color=INK2, fontsize=11)
        ax.set_ylabel("seed 2 の NCR の価値 [%]", color=INK2, fontsize=11)
        ax.set_title(f"{name}\n相関 {w[1].corr(w[2]):.2f}（80 舞台．破線は seed 1 ＝ seed 2）", fontsize=11.5, color=INK, loc="left")
    axs[0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.suptitle("NCR の価値は探索の乱数（seed）を変えてもほぼ再現する", fontsize=14, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    W.fig(fig, figs / "E2_seminar_0_seed再現性")


# =====================================================================================
# T1：NCR の価値の全体像
# =====================================================================================
def t1_value(val: pd.DataFrame, dst: Path, figs: Path, W: Writer) -> None:
    print("\n===== T1 NCR の価値の全体像 =====")
    val = val.copy()
    val["d_kwh"] = val["kwh_with"] - val["kwh_without"]      # NCR の価値を kWh で（負 ＝ 減った）

    # ---- 主表：比較 × 地形 × 電池 × 客数（各 10 組 ＝ 5 配置 × 2 seed），と客数をまとめた行（20 組）----
    rows = []
    for c, cj in (("noloop", "往復なし (2)→(4)"), ("loop", "往復あり (3)→(5)")):
        for bat in BATTERIES:
            for ter in TERRAINS:
                for n in (20, 25, "20+25"):
                    g = val[(val["comparison"] == c) & (val["battery"] == bat) & (val["terrain"] == ter)]
                    if n != "20+25":
                        g = g[g["n"] == n]
                    rows.append(dict(comparison=c, comparison_ja=cj, battery=bat, terrain=ter, terrain_ja=TERRAIN_JA[ter], n=n,
                                     pairs=len(g), pct_median=g["value_pct"].median(), pct_q10=q(g["value_pct"], 10),
                                     pct_q90=q(g["value_pct"], 90), kwh_median=g["d_kwh"].median(),
                                     kwh_q10=q(g["d_kwh"], 10), kwh_q90=q(g["d_kwh"], 90),
                                     d_truck_kwh_median=g["d_truck_kwh"].median(), d_drone_kwh_median=g["d_drone_kwh"].median(),
                                     ncr_stops_median=g["ncr_stops_with"].median(), sorties_median=g["sorties_with"].median(),
                                     loops_median=g["loops_with"].median()))
    tab = pd.DataFrame(rows)
    W.csv(tab, dst / "E2_seminar_T1_value_s12.csv")
    show = tab[tab["n"] == "20+25"][["comparison_ja", "battery", "terrain_ja", "pairs", "pct_median", "pct_q10", "pct_q90",
                                       "kwh_median", "ncr_stops_median", "sorties_median", "loops_median"]]
    print(show.round(2).to_string(index=False))
    for c in ("noloop", "loop"):
        g = val[val["comparison"] == c]
        print(c, "全体の中央値", round(g["value_pct"].median(), 2), "%  電池別",
              g.groupby("battery")["value_pct"].median().round(2).to_dict(), " 客数別", g.groupby("n")["value_pct"].median().round(2).to_dict())

    # ---- T_max の掃引 ----
    # 比べられるのは (2)→(2) と (2)→(4) の両方が T_max を守れた組だけ．T_max を締めると守れない組が増えて
    # 顔ぶれが変わるので，「T_max なし〜0.875 倍のすべてで両方守れた組」（同じ顔ぶれ）でも中央値を出す
    key = ["stage", "seed"]
    comps = ["noloop"] + [rcode(r) for r in RATIOS]
    st = val[val["comparison"].isin(comps)].pivot(index=key, columns="comparison", values="status")
    panel_cols = ["noloop"] + [rcode(r) for r in RATIOS if r >= 0.875]
    panel = st.index[(st[panel_cols] == "both").all(axis=1)]
    bat_of = val.drop_duplicates(key).set_index(key)["battery"]
    trows = []
    for c, lab in zip(comps, ["なし"] + [f"{r:g}" for r in RATIOS]):
        g = val[val["comparison"] == c].set_index(key)
        for bat in ("all",) + BATTERIES:
            gb = g if bat == "all" else g[g["battery"] == bat]
            b = gb[gb["status"] == "both"]
            pn = [k for k in panel if bat == "all" or bat_of[k] == bat]
            in_panel = b.loc[b.index.intersection(pn)] if c in panel_cols else b.iloc[0:0]
            trows.append(dict(tmax_ratio=lab, battery=bat, pairs=len(gb), both=len(b),
                              rescued=int((gb["status"] == "rescued").sum()), both_fail=int((gb["status"] == "both_fail").sum()),
                              ncr_only_fail=int((gb["status"] == "ncr_only_fail").sum()), worse_with_ncr=int((b["value_pct"] > 1e-9).sum()),
                              pct_median_both=b["value_pct"].median(), pct_q10_both=q(b["value_pct"], 10), pct_q90_both=q(b["value_pct"], 90),
                              panel_pairs=len(in_panel), pct_median_panel=in_panel["value_pct"].median() if len(in_panel) else np.nan,
                              d_completion_min_median_both=b["d_completion_min"].median()))
    tm = pd.DataFrame(trows)
    W.csv(tm, dst / "E2_seminar_T1_tmax_s12.csv")
    print(tm.round(2).to_string(index=False))
    # T_max を締めたときの変化の向き：同じ顔ぶれの組ごとに，「0.875 倍の価値 − T_max なしの価値」の符号を数える
    pv = val[val["comparison"].isin(panel_cols)].pivot(index=key, columns="comparison", values="value_pct").loc[panel]
    d = pv[rcode(0.875)] - pv["noloop"]
    d1 = pv[rcode(0.875)] - pv[rcode(1.0)]
    print(f"同じ顔ぶれ {len(panel)} 組：T_max なし→0.875 倍で価値が大きくなった（より負）組 {(d < -1e-9).sum()}，差の中央値 {d.median():+.2f} ポイント．"
          f"1.0 倍→0.875 倍では {(d1 < -1e-9).sum()} 組，差の中央値 {d1.median():+.2f} ポイント")

    # ---- 図：(a) 往復なし (b) 往復あり の点の図，(c) T_max の折れ線 ----
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    rng = np.random.default_rng(0)                    # 点が重ならないよう横に少しずらす（図を作り直しても同じ位置）
    ylo = np.floor(val[val["comparison"].isin(["noloop", "loop"])]["value_pct"].min()) - 0.5
    for ax, c, name in zip(axs[:2], ("noloop", "loop"), ("(a) 往復なし：(2)→(4) と (2)→(2) の差", "(b) 往復あり：(3)→(5) と (3)→(3) の差")):
        for i, ter in enumerate(TERRAINS):
            for k, bat in enumerate(BATTERIES):
                g = val[(val["comparison"] == c) & (val["battery"] == bat) & (val["terrain"] == ter)]["value_pct"].to_numpy()
                x0 = i + (k - 0.5) * 0.4
                ax.scatter(x0 + rng.uniform(-0.11, 0.11, len(g)), g, s=20, marker=MRK[bat], color=COL[bat], alpha=0.55, linewidth=0, zorder=2)
                ax.plot([x0, x0], [q(g, 10), q(g, 90)], color=INK, lw=1.2, zorder=3)         # 縦線：10%〜90%
                ax.plot([x0 - 0.15, x0 + 0.15], [np.median(g)] * 2, color=INK, lw=2.4, zorder=4)   # 横線：中央値
                ax.text(x0, 0.6, f"{np.median(g):.1f}", ha="center", va="bottom", fontsize=10.5, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels([TERRAIN_JA[t] for t in TERRAINS], fontsize=11.5, color=INK)
        ax.set_ylim(ylo, 2.2)
        style(ax)
        ax.set_ylabel("NCR の価値 [%]（負 ＝ NCR で総エネルギーが減った）", color=INK2, fontsize=10.5)
        ax.set_title(name, fontsize=12, color=INK, loc="left")
    axs[0].legend(handles=[Line2D([], [], marker=MRK[b], color=COL[b], ls="", ms=8, label=BATTERY_JA[b]) for b in BATTERIES],
                  frameon=False, fontsize=10.5, loc="lower left")
    ax = axs[2]
    labs = ["なし"] + [f"{r:g}" for r in RATIOS]
    for bat in BATTERIES:
        t = tm[tm["battery"] == bat].set_index("tmax_ratio").loc[labs]
        xs = np.arange(len(labs))
        np_ = len(panel_cols)
        ax.plot(xs[:np_], t["pct_median_panel"].to_numpy()[:np_], "-", marker=MRK[bat], color=COL[bat], lw=2, ms=7, zorder=3)
        ax.plot(xs, t["pct_median_both"].to_numpy(), ":", marker=MRK[bat], color=COL[bat], lw=1.3, ms=5, mfc="white", zorder=2)
        ax.text(xs[np_ - 1] + 0.12, t["pct_median_panel"].to_numpy()[np_ - 1], f"{BATTERY_JA[bat]}\n（同じ {int(t['panel_pairs'].iloc[0])} 組）",
                color=INK, fontsize=9.5, va="center")
    ta = tm[tm["battery"] == "all"].set_index("tmax_ratio").loc[labs]
    for x, (_, r) in enumerate(ta.iterrows()):
        ax.text(x, ylo + 0.25, f"{int(r['both'])}\n{int(r['rescued'])}", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.text(len(labs) - 0.45, ylo + 2.0, "下の数字　上段：両方が T_max を守れて比べられた組の数（160 組中）\n　　　　　下段：NCR ありだけが T_max を守れた組の数",
            ha="right", va="bottom", fontsize=9, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontsize=10.5, color=INK)
    ax.set_xlim(-0.6, len(labs) - 0.3)
    ax.set_ylim(ylo, 2.2)
    style(ax)
    ax.set_xlabel("T_max の倍率（T_max ＝ 倍率 × (2) の最良解の完了時刻）", color=INK2, fontsize=10.5)
    ax.set_ylabel("NCR の価値の中央値 [%]", color=INK2, fontsize=10.5)
    ax.set_title("(c) T_max を締めたとき（往復なし）", fontsize=12, color=INK, loc="left")
    fig.suptitle("NCR の価値：地形 4 種 × 電池 2 種（seed 1・2，160 組）", fontsize=15, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.905, "(a)(b)：T_max なし．1 点 ＝ 1 舞台・seed（各 20 点）．数字と横線は中央値，縦線は 10%〜90%．　"
             "(c)：実線 ＝ なし〜0.875 倍のすべてで両方が守れた同じ組，点線 ＝ その倍率で比べられた組すべて",
             fontsize=10.5, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=2.5)
    W.fig(fig, figs / "E2_seminar_1_NCRの価値")


# =====================================================================================
# T2：2 つの型
# =====================================================================================
def t2_types(val: pd.DataFrame, dst: Path, figs: Path, W: Writer) -> pd.DataFrame:
    print("\n===== T2 2 つの型 =====")
    g = val[val["comparison"] == "noloop"].copy()       # (2)→(2) から (2)→(4) への変化，T_max なし，160 組
    # 向き：横軸 Δトラック，縦軸 Δドローン の平面での角度．NCR で悪くならないので Δトラック＋Δドローン ≦ 0 の半平面だけに点がある．
    # その半平面が切れ目なく並ぶよう，角度を −225°〜−45° で表す（−225° と −45° が「価値 0」の境，−135° が真ん中）
    ang = np.degrees(np.arctan2(g["d_drone_kwh"], g["d_truck_kwh"]))
    g["angle_deg"] = np.where(ang > 0, ang - 360.0, ang)
    # 型の分け方（11/9 決定）：Δドローン < Δトラック（ドローンの減り方の方が大きい）なら寄り道型，そうでなければ組み替え型．境目は −135°
    g["type"] = np.where(g["d_drone_kwh"] < g["d_truck_kwh"], "yorimichi", "kumikae")
    g["type_ja"] = g["type"].map(TYPE_JA)
    cols = ["stage", "n", "layout", "terrain", "battery", "seed", "kwh_without", "kwh_with", "value_pct", "d_truck_kwh", "d_drone_kwh",
            "angle_deg", "type", "type_ja", "truck_customers_without", "truck_customers_with", "ncr_stops_with", "sorties_with", "n_heavy"]
    W.csv(g[cols], dst / "E2_seminar_T2_pairs_s12.csv")
    print("型の数", g["type_ja"].value_counts().to_dict(), " 境目付近（−150°〜−120°）", int(((g["angle_deg"] > -150) & (g["angle_deg"] < -120)).sum()), "組")
    print(g.groupby("type_ja")[["d_truck_kwh", "d_drone_kwh", "value_pct"]].median().round(2).to_string())
    # seed 1 と seed 2 で型が同じ舞台の数
    tp = g.pivot(index="stage", columns="seed", values="type")
    print("seed 1 と 2 で型が同じ舞台", int((tp[1] == tp[2]).sum()), "/", len(tp))

    # 内訳の表：地形 × 電池 × 客数
    cnt = g.groupby(["terrain", "battery", "n", "type"]).size().unstack(fill_value=0).reindex(columns=["kumikae", "yorimichi"], fill_value=0)
    cnt = cnt.reindex(pd.MultiIndex.from_product([TERRAINS, BATTERIES, (20, 25)], names=["terrain", "battery", "n"]), fill_value=0).reset_index()
    cnt.insert(1, "terrain_ja", cnt["terrain"].map(TERRAIN_JA))
    cnt = cnt.rename(columns={"kumikae": "組み替え型", "yorimichi": "寄り道型"})
    W.csv(cnt, dst / "E2_seminar_T2_counts_s12.csv")
    print(cnt.to_string(index=False))
    wide = g.groupby(["battery", "terrain", "type_ja"]).size().unstack(fill_value=0).reindex(pd.MultiIndex.from_product([BATTERIES, TERRAINS]), fill_value=0)
    print(wide.to_string())

    # ---- 図：左 散布図，右 向きのヒストグラム ----
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 6.3), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]
    lim_x = (np.floor(g["d_truck_kwh"].min() * 2) / 2 - 0.1, 1.0)
    lim_y = (-1.0, np.ceil(g["d_drone_kwh"].max() * 2) / 2 + 0.1)
    xx = np.array([lim_x[0], lim_x[1]])
    ax.fill_between(xx, -xx, lim_y[1] + 5, color="#f0efec", zorder=0)             # Δトラック＋Δドローン > 0：NCR で悪化する側（点はない）
    ax.plot(xx, -xx, color=INK2, lw=1, zorder=1)
    ax.plot([-1.0, 0], [-1.0, 0], color=INK, lw=1.4, ls="--", zorder=1, label="型の境目（−135°）")
    ax.axhline(0, color=GRID, lw=0.9, zorder=1)
    ax.axvline(0, color=GRID, lw=0.9, zorder=1)
    for bat in BATTERIES:
        s = g[g["battery"] == bat]
        ax.scatter(s["d_truck_kwh"], s["d_drone_kwh"], s=38, marker=MRK[bat], color=COL[bat], edgecolor="white", linewidth=0.6, label=BATTERY_JA[bat], zorder=3)
    ax.set_xlim(*lim_x)
    ax.set_ylim(*lim_y)
    style(ax)          # 縦と横の目盛りの幅は同じにしていない（横に長い図なので）．境目は Δドローン ＝ Δトラック の線
    ax.grid(False)
    ax.set_xlabel("Δトラック [kWh]（(2)→(4) − (2)→(2)）", color=INK2, fontsize=11)
    ax.set_ylabel("Δドローン [kWh]", color=INK2, fontsize=11)
    nk, ny = int((g["type"] == "kumikae").sum()), int((g["type"] == "yorimichi").sum())
    ax.text(lim_x[0] + 0.1, -0.17, f"組み替え型 {nk} 組（境目の左上）\nトラックが大きく減り，ドローンは少し増える", fontsize=11, color=INK, va="top", ha="left")
    ax.annotate(f"寄り道型 {ny} 組（境目の右下）\nトラックはほぼそのまま，\nドローンが減る", xy=(-0.12, -0.42), xytext=(-2.5, -0.5),
                fontsize=11, color=INK, va="top", ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
    ax.text(lim_x[1] - 0.05, lim_y[1] - 0.08, "NCR で悪化する側\n（点はない）", fontsize=9.5, color=INK2, ha="right", va="top")
    ax.legend(frameon=False, fontsize=10.5, loc="lower left", bbox_to_anchor=(0.0, 0.0))
    ax.set_title("(a) NCR を許したときのトラックとドローンのエネルギーの変化\n（往復なし，T_max なし．1 点 ＝ 1 舞台・seed，160 組）", fontsize=11, color=INK, loc="left")

    ax = axs[1]
    bins = np.arange(-225, -44, 10)
    hs = [g[g["battery"] == b]["angle_deg"].to_numpy() for b in BATTERIES]
    ax.hist(hs, bins=bins, stacked=True, color=[COL[b] for b in BATTERIES], edgecolor="white", linewidth=1.2, label=[BATTERY_JA[b] for b in BATTERIES])
    ax.axvline(-135, color=INK, lw=1.4, ls="--")
    style(ax)
    ax.set_xticks([-225, -180, -135, -90, -45])
    ax.set_xticklabels(["−225°\n価値 0\n（トラック減＝ドローン増）", "−180°\nトラックだけ減る", "−135°\n境目", "−90°\nドローンだけ減る", "−45°\n価値 0"], fontsize=9.5, color=INK)
    ax.set_ylabel("組の数", color=INK2, fontsize=11)
    top = ax.get_ylim()[1] * 1.15
    ax.set_ylim(0, top)
    ax.text(-180, top * 0.97, f"組み替え型 {nk} 組", ha="center", va="top", fontsize=11, color=INK)
    ax.text(-90, top * 0.97, f"寄り道型 {ny} 組", ha="center", va="top", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=10.5, loc="center right")
    ax.set_title("(b) 変化の向き（左の図の原点から見た角度，10° 刻み）\n山が 2 つに分かれ，境目の近くは少ない", fontsize=11, color=INK, loc="left")
    fig.suptitle("NCR の効き方には 2 つの型がある", fontsize=14.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2)
    W.fig(fig, figs / "E2_seminar_2_二つの型")
    return g


# =====================================================================================
# T2 の典型例：経路の図（描き方は tools/plot_e2_sheets.py の draw と同じ約束）
# =====================================================================================
def load_terrain_module(root: Path):
    """roost/terrain.py だけをファイルから直接読む（roost を丸ごと import すると XIAO が要るため）．"""
    spec = importlib.util.spec_from_file_location("roost_terrain_only", root / "roost" / "terrain.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["roost_terrain_only"] = mod
    spec.loader.exec_module(mod)
    return mod


def draw_route(ax, tm, st: dict, sol: dict, title: str) -> None:
    half = st["side_km"] / 2
    ter = tm.make_terrain(replace(tm.TerrainSpec(side_km=st["side_km"], seed=st["terrain_seed"]), **TERRAIN_KW[st["terrain"]]))
    ax.imshow(ter.z, origin="lower", extent=[-half, half, -half, half], cmap="terrain", vmin=-60, vmax=650, alpha=0.8, interpolation="bilinear")
    ax.contour(ter.xs, ter.ys, ter.z, levels=np.arange(0, 900, 50), colors="k", linewidths=0.3, alpha=0.55)   # 等高線 50 m
    ax.set_xlim(-half - 0.12, half + 0.12)
    ax.set_ylim(-half - 0.12, half + 0.12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    dep, cs, ncr, ok = st["depot"], st["customers"], st["ncr_points"], st["drone_ok"]

    def pos(s):            # 停車（デポ・客・NCR）の座標
        if s["kind"] == "depot":
            return dep[:2]
        if s["kind"] == "customer":
            return cs[s["ref"] - 1][:2]
        return ncr[s["ref"]][:2]

    uid = {s["uid"]: s for s in sol["stops"]}
    P = [pos(s) for s in sol["stops"]] + [dep[:2]]       # トラックはデポに戻る
    ax.plot([p[0] for p in P], [p[1] for p in P], "-", color="#1f3a93", lw=2.2, zorder=3)
    for j, h in sol["drone"].items():                    # ドローン：客 j への配り方
        c = cs[int(j) - 1][:2]
        if h["type"] == "loop":                          # 停車往復（この図の手順では出ない）
            a = pos(uid[h["at"]])
            ax.plot([a[0], c[0]], [a[1], c[1]], "--", color="#d35400", lw=1.2, zorder=4)
        else:                                            # 出撃：発進点 → 客 → 回収点
            a, b = pos(uid[h["launch"]]), pos(uid[h["retrieve"]])
            ax.plot([a[0], c[0], b[0]], [a[1], c[1], b[1]], ":", color="#8e44ad", lw=1.7, zorder=4)
    tc = {s["ref"] for s in sol["stops"] if s["kind"] == "customer"}
    for k, c in enumerate(cs, start=1):
        if not ok[k - 1]:
            ax.plot(c[0], c[1], "D", ms=8, mfc="r", mec="k", zorder=6)
        elif k in tc:
            ax.plot(c[0], c[1], "o", ms=7.5, mfc="#1f3a93", mec="w", zorder=5)
        else:
            ax.plot(c[0], c[1], "o", ms=6.5, mfc="w", mec="#d35400", mew=1.5, zorder=5)
    for s in sol["stops"]:
        if s["kind"] == "ncr":
            p = ncr[s["ref"]]
            ax.plot(p[0], p[1], "^", ms=10, mfc="#f1c40f", mec="k", zorder=6)
    ax.plot(dep[0], dep[1], "s", ms=10, color="r", zorder=7, clip_on=False)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")


def t2_examples(jobs: pd.DataFrame, types: pd.DataFrame, src: Path, figs: Path, W: Writer) -> None:
    print("\n===== T2 典型例 =====")
    tm = load_terrain_module(Path(__file__).resolve().parents[1])
    ex = [("n20m1_undul_b030", 2, "組み替え型"), ("n20m5_atami_b150", 2, "寄り道型")]
    J = jobs.set_index("tag")
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 14.8))
    for i, (stg, seed, tname) in enumerate(ex):
        st = json.loads((src / "stages" / f"{stg}.json").read_text(encoding="utf-8"))
        row = types[(types["stage"] == stg) & (types["seed"] == seed)].iloc[0]
        assert row["type_ja"] == tname, (stg, row["type_ja"])        # 表の型と例の呼び名が合っているか
        n, m = st["layout"].split(".")
        for k, (proc, pj) in enumerate((("m2_from-m2", "(2)→(2) NCR なし"), ("m4_from-m2", "(2)→(4) NCR あり"))):
            tag = f"{stg}_{proc}_s{seed}"
            sol = json.loads((src / "raw" / f"{tag}_best.json").read_text(encoding="utf-8"))
            r = J.loc[tag]
            # 題は 3 行．左：例の名前／手順と合計／数．右：手順と合計／数／NCR の価値
            l1 = f"{pj}：合計 {r['best_kwh']:.2f} kWh（トラック {r['truck_kwh']:.2f}／ドローン {r['drone_kwh']:.2f}）"
            l2 = f"トラックが寄る客 {int(r['truck_customers'])} 人，NCR {int(r['ncr_stops'])} か所，出撃 {int(r['sorties'])} 回"
            if k == 0:
                ttl = f"【{tname}の例】客 {n} 人・配置 {m}・{TERRAIN_JA[st['terrain']]}・{BATTERY_JA[st['battery']]}・seed {seed}\n{l1}\n{l2}"
            else:
                ttl = (f"{l1}\n{l2}\nNCR の価値 {row['value_pct']:+.1f}%（Δトラック {row['d_truck_kwh']:+.2f}，"
                       f"Δドローン {row['d_drone_kwh']:+.2f} kWh）")
            draw_route(axs[i, k], tm, st, sol, ttl)
            print(tag, f"合計 {r['best_kwh']:.3f} トラック {r['truck_kwh']:.3f} ドローン {r['drone_kwh']:.3f} 寄る客 {int(r['truck_customers'])} NCR {int(r['ncr_stops'])} 出撃 {int(r['sorties'])}")
    hd = [Line2D([], [], color="#1f3a93", lw=2.2, label="トラック"),
          Line2D([], [], color="#8e44ad", ls=":", lw=1.7, label="ドローン（発進→客→回収）"),
          Line2D([], [], marker="s", color="r", ls="", ms=9, label="デポ（港）"),
          Line2D([], [], marker="^", mfc="#f1c40f", mec="k", ls="", ms=10, label="使われた NCR"),
          Line2D([], [], marker="o", mfc="#1f3a93", mec="w", ls="", ms=8, label="トラックが寄る客"),
          Line2D([], [], marker="o", mfc="w", mec="#d35400", mew=1.5, ls="", ms=7, label="ドローンで配る客"),
          Line2D([], [], marker="D", mfc="r", mec="k", ls="", ms=8, label="重い客（必ずトラック）")]
    fig.legend(handles=hd, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle("2 つの型の典型例（1 辺 5 km，等高線 50 m，色は標高）", fontsize=14.5, color=INK, x=0.02, ha="left")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.07, wspace=0.04, hspace=0.20)
    W.fig(fig, figs / "E2_seminar_3_型の典型例")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/20261105_e2", help="結果フォルダ（analysis_s12/，stages/，raw/ がある所）")
    ap.add_argument("--overwrite", action="store_true", help="このスクリプトが前に作ったファイルを作り直す")
    a = ap.parse_args()
    src = Path(a.out)
    dst = src / "analysis_s12"
    figs = src / "figs"
    jobs = pd.read_csv(dst / "E2_jobs_s12.csv", encoding="utf-8-sig")
    val = pd.read_csv(dst / "E2_ncr_value_s12.csv", encoding="utf-8-sig")
    assert set(jobs["seed"].unique()) <= {1, 2}, "seed 1・2 以外が混じっている"     # seed 3 を読まない確認
    W = Writer(a.overwrite)
    t0_check(jobs, val, dst, figs, W)
    t1_value(val, dst, figs, W)
    types = t2_types(val, dst, figs, W)
    t2_examples(jobs, types, src, figs, W)
    print("\n作ったファイル：", ", ".join(W.made))


if __name__ == "__main__":
    main()
