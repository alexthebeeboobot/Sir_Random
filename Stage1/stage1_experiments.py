# -*- coding: utf-8 -*-
"""
Stage1 验证实验（实验 A–F，含 B2）

用法：
    python stage1_experiments.py          运行全部实验
    python stage1_experiments.py A B      只运行指定实验（A–F 或 B2）

输出：
    figures/*.png   固定文件名，每次运行覆盖
    results/*.csv   汇总表格（UTF-8-SIG，Excel 可直接打开）

实验清单：
    A  Δt 收敛性：链二项（Δt=1/0.5/0.2/0.1/0.05）→ Gillespie 参照
    B  流体极限：随机轨迹均值/95% 区间 vs 确定性 ODE 曲线
    B2 流体极限的 N 收敛性：多个人口规模（固定 I0 与 I0∝N 两种场景）
    C  理论对照：灭绝概率 vs (1/R0)^I0；暴发分支最终规模 vs 最终规模方程
    D  分布刻画：最终规模（双峰）、峰值、结束时间的分布
    E  参数扫描：R0 × I0 网格（5×4），链二项 Δt=0.02 × 10000 次 + Gillespie 抽查
    F  蒙特卡洛误差：估计量随重复次数的收敛
"""

import csv
import os
import sys
import time

# 控制台中文输出（Git Bash 下避免乱码）
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sir_models import (deterministic_solution, extinction_prob_theory,
                        final_size_theory, gillespie, chain_binomial_many,
                        summarize)

# 中文字体（Windows）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 全局默认参数（N=763 与寄宿学校流感数据同规模，便于 Stage2 对接）
# ----------------------------------------------------------------------
N = 763
GAMMA = 0.5            # 平均病程 2 天（流感典型量级）
BETA_BASE = 1.5        # R0 = 3
I0_BASE = 3
T_MAX = 60.0           # 模拟 60 天
CUTOFF_FRAC = 0.05     # 最终规模 < 5%N 视为小规模熄灭
CUTOFF = int(CUTOFF_FRAC * N)
SEED = 20261206

T_GRID = np.arange(0.0, T_MAX + 1e-9, 0.5)   # 0.5 天分辨率的公共网格


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  图已保存: figures/{name}")


def write_csv(rows, name):
    path = os.path.join(RES_DIR, name)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  表已保存: results/{name}")


def ecdf(x):
    """经验分布函数：返回 (x 排序值, 累计比例)。"""
    x = np.sort(np.asarray(x, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


# ----------------------------------------------------------------------
# 实验 A：Δt 收敛性
# ----------------------------------------------------------------------

def exp_A():
    print("\n===== 实验 A：链二项 Δt 收敛性（vs Gillespie） =====")
    dts = [1.0, 0.5, 0.2, 0.1, 0.05]
    n_reps = 2000

    # Gillespie 参照
    ref_fs = np.empty(n_reps)
    ref_I = np.empty((n_reps, len(T_GRID)))
    for s in range(n_reps):
        r = gillespie(N, BETA_BASE, GAMMA, I0_BASE, T_MAX,
                      seed=SEED + s, t_grid=T_GRID)
        ref_fs[s] = r["final_size"]
        ref_I[s] = r["grid_I"]
    ref_summ = summarize(ref_fs, cutoff=CUTOFF)

    print(f"  Gillespie 参照: 灭绝频率 {ref_summ['extinction_prob']:.3f}, "
          f"最终规模均值 {ref_summ['final_size_mean']:.1f}")

    curves = {}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    # 链二项线条颜色：Δt 从小到大 = 蓝 → 青 → 绿 → 橙 → 红，色相跨度大、对比度高
    # （dts 为降序 [1.0, ..., 0.05]，故颜色按 红 → ... → 蓝 排列，与 Δt 一一对应）
    colors = ["#d62728", "#ff7f00", "#2ca02c", "#17becf", "#1f77b4"]

    ax1.plot(T_GRID, ref_I.mean(axis=0), color="black", lw=2.5,
             label="Gillespie 参照")
    ax2.plot(*ecdf(ref_fs), color="black", lw=2.5, label="Gillespie 参照")

    print(f"  {'Δt':>5} | {'灭绝频率':>8} | {'最终规模均值':>10} | "
          f"{'与参照相对差':>12}")
    for dt, c in zip(dts, colors):
        many = chain_binomial_many(
            N, BETA_BASE, GAMMA, I0_BASE, T_MAX, dt, n_reps,
            seed=SEED, record_trajectory=True,
            record_every=max(1, int(round(0.5 / dt))))
        fs = many["final_size"].astype(float)
        summ = summarize(fs, cutoff=CUTOFF)
        rel = (summ["final_size_mean"] - ref_summ["final_size_mean"]) \
            / ref_summ["final_size_mean"]
        print(f"  {dt:>5.2f} | {summ['extinction_prob']:>8.3f} | "
              f"{summ['final_size_mean']:>10.1f} | {rel:>12.2%}")
        mean_I = many["grid_I"].mean(axis=0)
        ax1.plot(many["grid_t"], mean_I, color=c, lw=1.8, alpha=0.8,
                 label=f"链二项 Δt={dt:g}")
        ax2.plot(*ecdf(fs), color=c, lw=1.6, alpha=0.8, label=f"Δt={dt:g}")

    ax1.set(xlabel="时间（天）", ylabel="平均感染者数 I(t)",
            title="平均曲线随 Δt 收敛")
    ax1.legend(fontsize=8)
    ax2.set(xlabel="最终规模", ylabel="经验分布函数",
            title="最终规模分布随 Δt 收敛")
    ax2.legend(fontsize=8)
    fig.suptitle(f"实验 A：链二项近似的 Δt 收敛性（N={N}, β={BETA_BASE}, "
                 f"γ={GAMMA}, I0={I0_BASE}, 每组 {n_reps} 次）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "figA_dt_convergence.png")


# ----------------------------------------------------------------------
# 实验 B：流体极限
# ----------------------------------------------------------------------

def exp_B():
    print("\n===== 实验 B：流体极限（随机均值 vs 确定性曲线） =====")
    n_reps = 1000
    I_all = np.empty((n_reps, len(T_GRID)))
    for s in range(n_reps):
        r = gillespie(N, BETA_BASE, GAMMA, I0_BASE, T_MAX,
                      seed=SEED + s, t_grid=T_GRID)
        I_all[s] = r["grid_I"]

    t_d, S_d, I_d, R_d = deterministic_solution(N, BETA_BASE, GAMMA,
                                                 I0_BASE, T_MAX,
                                                 n_points=len(T_GRID))
    mean = I_all.mean(axis=0)
    lo = np.quantile(I_all, 0.025, axis=0)
    hi = np.quantile(I_all, 0.975, axis=0)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    rng = np.random.default_rng(SEED)
    for s in rng.choice(n_reps, 25, replace=False):
        ax.plot(T_GRID, I_all[s], color="0.8", lw=0.8, zorder=1)
    ax.fill_between(T_GRID, lo, hi, color="#1f77b4", alpha=0.18,
                    label="95% 区间（2.5–97.5 分位）", zorder=2)
    ax.plot(T_GRID, mean, color="#d62728", lw=2.5,
            label="随机轨迹均值", zorder=3)
    ax.plot(t_d, I_d, color="#1f77b4", lw=2.2, ls="--",
            label="确定性 ODE 曲线", zorder=4)
    ax.set(xlabel="时间（天）", ylabel="感染者数 I(t)",
           title=f"实验 B：流体极限（N={N}, β={BETA_BASE}, γ={GAMMA}, "
                 f"I0={I0_BASE}, {n_reps} 条 Gillespie 轨迹）")
    ax.legend(fontsize=10)
    fig.tight_layout()
    save_fig(fig, "figB_fluid_limit.png")

    # 覆盖比例：确定性曲线落入 95% 区间的天数比例
    inside = np.mean((I_d >= lo) & (I_d <= hi))
    print(f"  确定性曲线落在 95% 预测区间内的天数比例: {inside:.2%}")
    print(f"  峰值对照: 随机轨迹均值峰值 {mean.max():.1f} vs "
          f"确定性峰值 {I_d.max():.1f}")


# ----------------------------------------------------------------------
# 实验 B2：流体极限的 N 收敛性
# ----------------------------------------------------------------------

def exp_B2():
    print("\n===== 实验 B2：流体极限的 N 收敛性 =====")
    Ns = [100, 500, 1000, 5000, 10000, 50000, 100000]
    dt = 0.01
    n_reps = 2000
    scenarios = [
        ("固定 I0=3", lambda N: 3),
        ("缩放 I0=0.4%N", lambda N: max(1, int(round(0.004 * N)))),
    ]
    colors_N = plt.cm.turbo(np.linspace(0.05, 0.95, len(Ns)))

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    for si, (name, i0_fn) in enumerate(scenarios):
        ax_curves = axes[si, 0]
        ax_metrics = axes[si, 1]
        metric = {"gap": [], "peak_gap": [], "halfwidth": []}
        for N, c in zip(Ns, colors_N):
            I0 = i0_fn(N)
            t_d, S_d, I_d, R_d = deterministic_solution(
                N, BETA_BASE, GAMMA, I0, T_MAX, n_points=len(T_GRID))
            many = chain_binomial_many(
                N, BETA_BASE, GAMMA, I0, T_MAX, dt, n_reps,
                seed=SEED + N, record_trajectory=True, record_every=50)
            grid_I = many["grid_I"].astype(float)
            mean_I = grid_I.mean(axis=0)
            lo, hi = np.quantile(grid_I, [0.025, 0.975], axis=0)
            peaks = many["peak"].astype(float)
            fs = many["final_size"].astype(float)

            gap = float(np.max(np.abs(mean_I - I_d)) / N)
            peak_gap = float((I_d.max() - peaks.mean()) / N)
            halfwidth = float((hi - lo)[int(np.argmax(I_d))] / 2 / N)
            extinct = float((fs < 0.05 * N).mean())
            rows.append(dict(scenario=name, N=N, I0=I0, n_reps=n_reps,
                             extinction_prob=round(extinct, 4),
                             mean_curve_gap=round(gap, 5),
                             peak_gap=round(peak_gap, 5),
                             band_halfwidth=round(halfwidth, 5)))
            metric["gap"].append(gap)
            metric["peak_gap"].append(peak_gap)
            metric["halfwidth"].append(halfwidth)
            ax_curves.plot(T_GRID, mean_I / N, color=c, lw=1.6, alpha=0.9,
                           label=f"N={N}")

        ax_curves.plot(t_d, I_d / N, color="black", lw=2.4, ls="--",
                       label="确定性 ODE（缩放）")
        ax_curves.set(xlabel="时间（天）", ylabel="I(t) / N",
                      title=f"{name}：缩放均值曲线随 N 的变化")
        ax_curves.legend(fontsize=7, ncol=2, loc="upper right")

        ax_metrics.loglog(Ns, np.abs(metric["gap"]), "o-", color="#d62728",
                          label="|均值曲线与确定性的最大差距|")
        ax_metrics.loglog(Ns, np.abs(metric["peak_gap"]), "s--",
                          color="#1f77b4",
                          label="|平均峰值与确定性峰值的差距|")
        ax_metrics.loglog(Ns, metric["halfwidth"], "^:", color="#2ca02c",
                          label="峰值时刻 95% 区间半宽（缩放）")
        ax_metrics.set(xlabel="N（对数刻度）", ylabel="缩放差距（对数刻度）",
                       title=f"{name}：三项差距指标随 N 的变化")
        ax_metrics.legend(fontsize=8)
        ax_metrics.grid(True, which="both", alpha=0.3)

    fig.suptitle("实验 B2：流体极限的 N 收敛性（链二项 Δt=0.01，每组 2000 次）",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, "figB2_N_convergence.png")
    write_csv(rows, "expB2_N_convergence.csv")

    print(f"  {'场景':<16}{'N':>8}{'I0':>5}{'灭绝频率':>9}"
          f"{'均值曲线差距':>13}{'峰值差距':>11}{'区间半宽':>11}")
    for r in rows:
        print(f"  {r['scenario']:<16}{r['N']:>8}{r['I0']:>5}"
              f"{r['extinction_prob']:>9.4f}{r['mean_curve_gap']:>13.5f}"
              f"{r['peak_gap']:>11.5f}{r['band_halfwidth']:>11.5f}")


# ----------------------------------------------------------------------
# 实验 C：理论对照
# ----------------------------------------------------------------------

def exp_C():
    print("\n===== 实验 C：理论对照（灭绝概率、最终规模方程） =====")
    I0 = 1
    R0s = [1.5, 2.0, 3.0, 4.0]
    n_reps = 2000
    rows = []

    for R0 in R0s:
        beta = R0 * GAMMA
        fs = np.empty(n_reps)
        for s in range(n_reps):
            r = gillespie(N, beta, GAMMA, I0, T_MAX, seed=SEED + s)
            fs[s] = r["final_size"]
        summ = summarize(fs, cutoff=CUTOFF)
        theory_ext = extinction_prob_theory(R0, I0)
        fs_theory, fs_frac = final_size_theory(N, beta, GAMMA)
        se_ext = np.sqrt(summ["extinction_prob"]
                         * (1 - summ["extinction_prob"]) / n_reps)
        rows.append(dict(
            R0=R0, I0=I0,
            theory_extinction=round(theory_ext, 4),
            sim_extinction=round(summ["extinction_prob"], 4),
            sim_extinction_se=round(se_ext, 4),
            theory_final_size=round(fs_theory, 1),
            major_branch_mean=round(summ.get("final_size_major_mean", np.nan), 1),
            unconditional_mean=round(summ["final_size_mean"], 1),
        ))
        print(f"  R0={R0}: 灭绝频率 {summ['extinction_prob']:.3f} "
              f"(±{se_ext:.3f}) vs 理论 {theory_ext:.3f} | "
              f"暴发分支均值 {summ.get('final_size_major_mean', np.nan):.1f} "
              f"vs 最终规模方程 {fs_theory:.1f}")

    write_csv(rows, "expC_theory_check.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(R0s))
    w = 0.35
    ax.bar(x - w / 2, [r["theory_extinction"] for r in rows], w,
           label="理论 (1/R0)^I0", color="#8da0cb")
    ax.bar(x + w / 2, [r["sim_extinction"] for r in rows], w,
           label="模拟（Gillespie）", color="#fc8d62")
    for i, r in enumerate(rows):
        ax.errorbar(x[i] + w / 2, r["sim_extinction"],
                    yerr=r["sim_extinction_se"], fmt="none",
                    ecolor="black", capsize=3)
    ax.set_xticks(x, [f"R0={v}" for v in R0s])
    ax.set(xlabel="", ylabel="灭绝概率",
           title=f"实验 C：灭绝概率对照（I0={I0}, N={N}, 每组 {n_reps} 次）")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "figC_theory_check.png")


# ----------------------------------------------------------------------
# 实验 D：分布刻画
# ----------------------------------------------------------------------

def exp_D():
    print("\n===== 实验 D：最终规模 / 峰值 / 结束时间分布 =====")
    n_reps = 5000
    fs = np.empty(n_reps)
    peaks = np.empty(n_reps)
    peak_times = np.empty(n_reps)
    end_times = np.empty(n_reps)
    for s in range(n_reps):
        r = gillespie(N, BETA_BASE, GAMMA, I0_BASE, T_MAX, seed=SEED + s)
        fs[s] = r["final_size"]
        peaks[s] = r["peak"]
        peak_times[s] = r["peak_time"]
        end_times[s] = r["end_time"]

    summ = summarize(fs, peaks=peaks, end_times=end_times, cutoff=CUTOFF)
    fs_theory, _ = final_size_theory(N, BETA_BASE, GAMMA)
    print(f"  灭绝概率 {summ['extinction_prob']:.3f} / "
          f"暴发概率 {summ['outbreak_prob']:.3f}")
    print(f"  最终规模: 均值 {summ['final_size_mean']:.1f}, "
          f"SD {summ['final_size_sd']:.1f}, "
          f"95% 区间 [{summ['final_size_q'][0]:.0f}, {summ['final_size_q'][2]:.0f}]")
    print(f"  峰值: 均值 {summ['peak_mean']:.1f}, SD {summ['peak_sd']:.1f}, "
          f"95% 区间 [{summ['peak_q'][0]:.0f}, {summ['peak_q'][2]:.0f}]")
    print(f"  结束时间: 均值 {summ['end_time_mean']:.1f} 天, "
          f"中位数 {summ['end_time_median']:.1f} 天")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    ax.hist(fs, bins=np.arange(0, int(fs.max()) + 3, 2),
            color="#4daf4a", alpha=0.85)
    ax.axvline(CUTOFF, color="red", ls="--", lw=1.6,
               label=f"灭绝判据（{CUTOFF} 人）")
    ax.axvline(fs_theory, color="blue", ls=":", lw=1.8,
               label=f"最终规模方程（{fs_theory:.0f} 人）")
    ax.set(xlabel="最终规模（人）", ylabel="频数", title="最终规模分布（双峰）")
    ax.legend(fontsize=8)

    axes[1].hist(peaks, bins=np.arange(0, int(peaks.max()) + 3, 2),
                 color="#377eb8", alpha=0.85)
    axes[1].set(xlabel="感染峰值（人）", ylabel="频数", title="峰值分布")

    et = end_times[~np.isnan(end_times)]
    axes[2].hist(et, bins=40, color="#ff7f00", alpha=0.85)
    axes[2].set(xlabel="结束时间（天）", ylabel="频数", title="结束时间分布")
    fig.suptitle(f"实验 D：随机结局的分布（N={N}, β={BETA_BASE}, γ={GAMMA}, "
                 f"I0={I0_BASE}, {n_reps} 次）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "figD_distributions.png")


# ----------------------------------------------------------------------
# 实验 E：参数扫描
# ----------------------------------------------------------------------

def exp_E():
    print("\n===== 实验 E：R0 × I0 参数扫描（链二项 Δt=0.02 × 10000） =====")
    R0s = [1.0, 1.5, 2.0, 3.0, 4.0]
    I0s = [1, 2, 5, 10]
    dt = 0.02
    n_reps = 10000
    rows = []

    for R0 in R0s:
        beta = R0 * GAMMA
        for I0 in I0s:
            many = chain_binomial_many(
                N, beta, GAMMA, I0, T_MAX, dt, n_reps,
                seed=SEED + int(R0 * 100) + I0)
            fs = many["final_size"].astype(float)
            summ = summarize(fs, peaks=many["peak"], cutoff=CUTOFF)
            theory_ext = extinction_prob_theory(R0, I0) if R0 > 1.0 else 1.0
            rows.append(dict(
                R0=R0, I0=I0, method=f"chain-binomial dt={dt:g}",
                extinction_prob=round(summ["extinction_prob"], 4),
                theory_extinction=round(theory_ext, 4),
                final_size_mean=round(summ["final_size_mean"], 1),
                final_size_sd=round(summ["final_size_sd"], 1),
                peak_mean=round(summ["peak_mean"], 1),
            ))

    # Gillespie 抽查（最敏感的 I0=1 行，1000 次/组）
    print("  Gillespie 抽查 I0=1 ...")
    for R0 in R0s:
        beta = R0 * GAMMA
        fs = np.empty(1000)
        pk = np.empty(1000)
        for s in range(1000):
            r = gillespie(N, beta, GAMMA, 1, T_MAX, seed=SEED + s)
            fs[s] = r["final_size"]
            pk[s] = r["peak"]
        summ = summarize(fs, peaks=pk, cutoff=CUTOFF)
        rows.append(dict(
            R0=R0, I0=1, method="gillespie spot-check",
            extinction_prob=round(summ["extinction_prob"], 4),
            theory_extinction=round(
                extinction_prob_theory(R0, 1) if R0 > 1.0 else 1.0, 4),
            final_size_mean=round(summ["final_size_mean"], 1),
            final_size_sd=round(summ["final_size_sd"], 1),
            peak_mean=round(summ["peak_mean"], 1),
        ))
        print(f"    R0={R0}, I0=1: 链二项灭绝 "
              f"{next(r['extinction_prob'] for r in rows if r['R0']==R0 and r['method'].startswith('chain')):.3f} "
              f"vs Gillespie {summ['extinction_prob']:.3f}")

    write_csv(rows, "expE_sweep_results.csv")

    # 热图（只取链二项行）
    cb = [r for r in rows if r["method"].startswith("chain")]
    ext = np.array([[r["extinction_prob"] for r in cb if r["R0"] == R0]
                    for R0 in R0s])
    theory = np.array([[r["theory_extinction"] for r in cb if r["R0"] == R0]
                       for R0 in R0s])
    fsize = np.array([[r["final_size_mean"] for r in cb if r["R0"] == R0]
                      for R0 in R0s])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
    for ax, M, title in [
            (axes[0], ext, "模拟灭绝概率（链二项 Δt=0.02）"),
            (axes[1], theory, "理论灭绝概率 $(1/R_0)^{I_0}$"),
            (axes[2], fsize, "最终规模均值（人）")]:
        im = ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(len(I0s)), [f"I0={v}" for v in I0s])
        ax.set_yticks(range(len(R0s)), [f"R0={v}" for v in R0s])
        for i in range(len(R0s)):
            for j in range(len(I0s)):
                ax.text(j, i, f"{M[i, j]:.2f}" if title.startswith("模拟")
                        or title.startswith("理论") else f"{M[i, j]:.0f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] < 0.5 * (M.min() + M.max())
                        else "black")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"实验 E：参数扫描（N={N}, γ={GAMMA}, 每组 {n_reps} 次）",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "figE_sweep_heatmaps.png")


# ----------------------------------------------------------------------
# 实验 F：蒙特卡洛误差
# ----------------------------------------------------------------------

def exp_F():
    print("\n===== 实验 F：蒙特卡洛误差收敛 =====")
    n_reps = 10000
    many = chain_binomial_many(N, BETA_BASE, GAMMA, I0_BASE, T_MAX, 0.02,
                               n_reps, seed=SEED)
    fs = many["final_size"].astype(float)
    ns = [100, 200, 500, 1000, 2000, 5000, 10000]

    ext_est = [(fs[:n] < CUTOFF).mean() for n in ns]
    mean_est = [fs[:n].mean() for n in ns]
    p_full = (fs < CUTOFF).mean()
    sd_full = fs.std()
    ext_se = [np.sqrt(p_full * (1 - p_full) / n) for n in ns]
    mean_se = [sd_full / np.sqrt(n) for n in ns]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].errorbar(ns, ext_est, yerr=2 * np.array(ext_se),
                     marker="o", capsize=3, color="#e41a1c")
    axes[0].axhline(p_full, color="gray", ls="--", lw=1.4,
                    label=f"全样本值 {p_full:.4f}")
    axes[0].set_xscale("log")
    axes[0].set(xlabel="重复次数 n", ylabel="灭绝概率估计",
                title="灭绝概率（±2 SE）")
    axes[0].legend(fontsize=8)

    axes[1].errorbar(ns, mean_est, yerr=2 * np.array(mean_se),
                     marker="o", capsize=3, color="#377eb8")
    axes[1].axhline(fs.mean(), color="gray", ls="--", lw=1.4,
                    label=f"全样本值 {fs.mean():.1f}")
    axes[1].set_xscale("log")
    axes[1].set(xlabel="重复次数 n", ylabel="最终规模均值估计",
                title="最终规模均值（±2 SE）")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"实验 F：蒙特卡洛误差随重复次数收敛（N={N}, β={BETA_BASE}, "
                 f"γ={GAMMA}, I0={I0_BASE}）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "figF_mc_error.png")

    print(f"  灭绝概率: 1000 次时 {ext_est[3]:.4f} → "
          f"10000 次时 {ext_est[-1]:.4f}")
    print(f"  最终规模均值: 1000 次时 {mean_est[3]:.1f} → "
          f"10000 次时 {mean_est[-1]:.1f}")


# ----------------------------------------------------------------------

EXPERIMENTS = [("A", exp_A), ("B", exp_B), ("B2", exp_B2), ("C", exp_C),
               ("D", exp_D), ("E", exp_E), ("F", exp_F)]


def main():
    which = [a.upper() for a in sys.argv[1:]]
    allowed = list("ABCDEF") + ["B2"]
    if which:
        for a in which:
            if a not in allowed:
                print(f"未知实验代号: {a}（可选 A, B, B2, C, D, E, F）")
                sys.exit(1)
    else:
        which = list("ABCDEF")

    for letter, fn in EXPERIMENTS:
        if letter in which:
            t0 = time.time()
            fn()
            print(f"[实验 {letter} 完成，用时 {time.time() - t0:.1f} 秒]")


if __name__ == "__main__":
    main()
