# -*- coding: utf-8 -*-
"""
stage2_k_viz.py — 实验 K 结果可视化（2×2 诊断总图）

依赖：results/expK_forecast.csv（exp_K 已生成，逐数据集 RMSE/覆盖率）
产出：figures/figK_prediction.png（覆盖式保存）、results/expK_param_diag.csv

四个面板：
    A  dataset 0 预测带 vs 真实轨迹（k=5 / k=7，逐日 95% 带）
    B  逐数据集 95% 预测带覆盖率（20 个数据集，名义 95% 参照线）
    C  随机模型 vs 确定性 ODE 配对 RMSE（对角线 = 打平）
    D  短窗口拟合的参数崩溃诊断（40 次拟合的 β̂–γ̂，log 轴，真值 ★）

用法：python stage2_k_viz.py（约 2–4 分钟）
"""

import csv
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import stage2_inference as si
import stage2_experiments as se

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

N, T = 763, 14
KS = (5, 7)
C_K5, C_K7 = "#4daf4a", "#377eb8"
N_SIMS = 2000


def sim_dataset(m):
    return se.sim_conditional(N, se.BETA_BASE, se.GAMMA, 1, T, 50,
                              se.SEED + 110000 + m, "peak", 50)


def short_fit(I_tr):
    nll = lambda th: -si.loglik_school(I_tr, N, np.exp(th[0]),
                                       np.exp(th[1]), 1)
    r = si.fit_mle(nll, starts=((np.log(se.BETA_BASE), np.log(se.GAMMA)),))
    return np.exp(r["theta"])


def predict_ensemble(I_tr, b, g, k, m):
    """由前 k 天数据给出逐日预测 (均值, 2.5%, 97.5%)，共 horizon 天。"""
    _, states = si.loglik_school(I_tr, N, b, g, 1, return_states=True)
    pS = se.filtered_S(states[k], 0)
    horizon = T - k
    rng = np.random.default_rng(se.SEED + 120000 + m * 10 + k)
    preds = np.empty((N_SIMS, horizon), dtype=np.int64)
    for s in range(N_SIMS):
        S_k = int(rng.choice(len(pS), p=pS))
        preds[s] = se.forward_I(N, S_k, int(I_tr[-1]), b, g, horizon,
                                se.SEED + 130000 + s)
    return (preds.mean(axis=0),
            np.quantile(preds, 0.025, axis=0),
            np.quantile(preds, 0.975, axis=0))


def main():
    # ---- 读取 exp_K 已生成的逐数据集结果 ----
    with open(os.path.join(RES_DIR, "expK_forecast.csv"),
              encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    cov5 = [float(r["sto_coverage"]) for r in rows if r["k"] == "5"]
    cov7 = [float(r["sto_coverage"]) for r in rows if r["k"] == "7"]
    sto5 = [float(r["sto_rmse"]) for r in rows if r["k"] == "5"]
    det5 = [float(r["det_rmse"]) for r in rows if r["k"] == "5"]
    sto7 = [float(r["sto_rmse"]) for r in rows if r["k"] == "7"]
    det7 = [float(r["det_rmse"]) for r in rows if r["k"] == "7"]

    # 覆盖率均值直接取 expK_summary.csv，保证与报告表格数字一致
    with open(os.path.join(RES_DIR, "expK_summary.csv"),
              encoding="utf-8-sig") as f:
        summ_rows = {}
        for r in csv.DictReader(f):
            if r["coverage"]:
                summ_rows[int(r["k"])] = r
    mean_cov = {k: float(summ_rows[k]["coverage"]) for k in KS}

    # ---- 短窗口参数（20 数据集 × 2 起点 = 40 次拟合）+ dataset 0 预测带 ----
    param_rows = []
    n_boundary = 0
    ep0 = None
    for m in range(20):
        ep = sim_dataset(m)
        if m == 0:
            ep0 = ep
        for k in KS:
            I_tr = ep["I"][:k]
            try:
                b, g = short_fit(I_tr)
                ok = True
            except RuntimeError:
                b, g, ok = np.nan, np.nan, False
                print(f"  dataset {m} k={k}: 拟合失败，跳过", flush=True)
            if ok and g < 0.01:
                n_boundary += 1
            param_rows.append(dict(
                dataset=m, k=k,
                beta=round(float(b), 4) if ok else None,
                gamma=round(float(g), 4) if ok else None,
                R0=round(float(b) / float(g), 2) if ok and g > 1e-8 else None,
                boundary=int(ok and g < 0.01)))
    print(f"  40 次短窗口拟合完成，其中 γ̂<0.01（似然边界）{n_boundary} 次",
          flush=True)

    with open(os.path.join(RES_DIR, "expK_param_diag.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "k", "beta", "gamma",
                                          "R0", "boundary"])
        w.writeheader()
        w.writerows(param_rows)

    bands = {}
    for k in KS:
        I_tr = ep0["I"][:k]
        b, g = short_fit(I_tr)
        mean_p, lo, hi = predict_ensemble(I_tr, b, g, k, 0)
        obs = ep0["I"][k:]
        cov = float(np.mean((obs >= lo) & (obs <= hi)))
        bands[k] = dict(mean=mean_p, lo=lo, hi=hi, obs=obs, cov=cov, b=b, g=g)
        print(f"  dataset 0 k={k}: β̂={b:.2f}, γ̂={g:.2f}, "
              f"覆盖率 {cov:.3f}", flush=True)

    # ---- 2×2 总图 ----
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))

    # A：预测带 vs 真实轨迹
    ax = axes[0, 0]
    days = np.arange(1, T + 1)
    ax.plot(days, ep0["I"], "o-", color="black", lw=1.8, ms=4.5, zorder=5,
            label="真实轨迹（观测）")
    for k, c in ((5, C_K5), (7, C_K7)):
        d = bands[k]
        fut = days[k:]
        ax.fill_between(fut, d["lo"], d["hi"], color=c, alpha=0.22, zorder=2)
        ax.plot(fut, d["mean"], "--", color=c, lw=1.7, zorder=4,
                label=f"k={k} 95% 预测带（覆盖率 {d['cov']:.0%}）")
        ax.axvline(k + 0.5, color="gray", ls=":", lw=1.1, zorder=1)
        ax.text(k + 0.25, 452, f"k={k}", color="gray", fontsize=9, ha="center")
    ax.annotate("峰值 307\n预测带擦肩而过",
                xy=(8, 307), xytext=(10.6, 330), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.1))
    ax.text(0.85, 55,
            f"k=5 plug-in: $\\hat{{\\beta}}$={bands[5]['b']:.2f}, "
            f"$\\hat{{\\gamma}}$={bands[5]['g']:.2f}\n"
            f"k=7 plug-in: $\\hat{{\\beta}}$={bands[7]['b']:.2f}, "
            f"$\\hat{{\\gamma}}$={bands[7]['g']:.2f}\n"
            f"（真值 β=1.5, γ=0.5）",
            fontsize=8.5, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.9))
    ax.set(xlim=(0.8, 14.3), ylim=(0, 470), xlabel="天数",
           ylabel="在床人数 $I_t$", title="预测带 vs 真实轨迹（dataset 0）")
    ax.legend(fontsize=8, loc="upper left")

    # B：逐数据集覆盖率
    ax = axes[0, 1]
    xs = np.arange(20)
    rngj = np.random.default_rng(7)
    ax.plot(xs - 0.18 + rngj.uniform(-0.06, 0.06, 20), cov5, "o",
            color=C_K5, ms=6, alpha=0.85,
            label=f"k=5（均值 {mean_cov[5]:.1%}）")
    ax.plot(xs + 0.18 + rngj.uniform(-0.06, 0.06, 20), cov7, "s",
            color=C_K7, ms=6, alpha=0.85,
            label=f"k=7（均值 {mean_cov[7]:.1%}）")
    ax.axhline(0.95, color="red", ls="--", lw=1.6, label="名义水平 95%")
    for k, c in ((5, C_K5), (7, C_K7)):
        m_ = mean_cov[k]
        ax.plot([-0.5, 19.5], [m_, m_], color=c, lw=1.6, alpha=0.9)
        ax.text(19.7, m_, f"{m_:.1%}", color=c, fontsize=9, va="center")
    n0_5 = sum(v == 0.0 for v in cov5)
    n0_7 = sum(v == 0.0 for v in cov7)
    ax.text(0.4, 1.0, f"覆盖率为 0 的数据集：k=5 有 {n0_5} 个，k=7 有 {n0_7} 个",
            fontsize=9, color="dimgray", va="top")
    ax.set(xlim=(-0.8, 21.6), ylim=(0, 1.06), xlabel="数据集编号",
           ylabel="覆盖率", title="逐数据集 95% 预测带覆盖率")
    ax.set_xticks(range(0, 20, 2))
    ax.legend(fontsize=8.5, loc="upper right")

    # C：随机 vs ODE 配对 RMSE
    ax = axes[1, 0]
    w5 = sum(s < d for s, d in zip(sto5, det5))
    w7 = sum(s < d for s, d in zip(sto7, det7))
    ax.plot(det5, sto5, "s", color=C_K5, ms=6.5, alpha=0.85,
            label=f"k=5（随机胜 {w5} / ODE 胜 {20 - w5}）")
    ax.plot(det7, sto7, "D", color=C_K7, ms=6, alpha=0.85,
            label=f"k=7（随机胜 {w7} / ODE 胜 {20 - w7}）")
    ax.plot([0, 510], [0, 510], color="gray", ls="--", lw=1.3, label="打平线 y=x")
    ax.set(xlim=(0, 510), ylim=(0, 510), xlabel="确定性 ODE RMSE",
           ylabel="随机模型 RMSE",
           title="点预测精度对比（对角线以上 = 随机模型更差）")
    ax.set_aspect("equal")
    ax.legend(fontsize=8.5, loc="upper center")

    # D：短窗口参数崩溃诊断
    ax = axes[1, 1]
    for k, c, mk in ((5, C_K5, "o"), (7, C_K7, "s")):
        pr = [r for r in param_rows if r["k"] == k and r["beta"] is not None]
        b_all = np.asarray([r["beta"] for r in pr])
        g_all = np.asarray([r["gamma"] for r in pr])
        bd = np.asarray([r["boundary"] for r in pr], dtype=bool)
        g_plot = np.clip(g_all, 0.002, None)
        ax.scatter(b_all[~bd], g_plot[~bd], marker=mk, color=c, s=34,
                   alpha=0.85, label=f"k={k} 拟合（$\\hat{{\\gamma}}$>0.01）")
        if bd.any():
            ax.scatter(b_all[bd], np.full(bd.sum(), 0.002), marker="v",
                       facecolors="none", edgecolors=c, s=60, lw=1.4,
                       label=f"k={k}：$\\hat{{\\gamma}}\\to 0$（似然边界）")
    ax.plot(1.5, 0.5, "*", color="#e41a1c", ms=24, mec="darkred",
            zorder=6, label="真值（β=1.5, γ=0.5）")
    ax.annotate("真值", xy=(1.5, 0.5), xytext=(1.95, 0.95), fontsize=10,
                color="#e41a1c", fontweight="bold")
    ax.annotate("$\\hat{{\\gamma}}$=33.6（真值 0.5）",
                xy=(2.282, 33.6), xytext=(3.5, 60), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.1))
    ax.annotate("$\\hat{{\\gamma}}\\to 0$：$\\hat{{R}}_0$ 爆至 $10^{{14}}$ 量级",
                xy=(1.2, 0.0021), xytext=(0.72, 0.02), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.1))
    ax.text(0.55, 130, "β–γ 在爬坡期深度混淆：\n5–7 天上升段数据无法同时识别两者",
            fontsize=9.5, color="dimgray", va="top")
    ax.set(xscale="log", yscale="log", xlim=(0.5, 6), ylim=(0.002, 200),
           xlabel="$\\hat{\\beta}$（log 轴）", ylabel="$\\hat{\\gamma}$（log 轴）",
           title="短窗口拟合的参数崩溃（40 次拟合）")
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("实验 K：样本外预测诊断——覆盖率塌缩、点预测打平、参数识别崩溃"
                 "（N=763, β=1.5, γ=0.5, $I_0$=1, 20 个合成疫情，峰值≥50）",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = os.path.join(FIG_DIR, "figK_prediction.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


if __name__ == "__main__":
    main()
