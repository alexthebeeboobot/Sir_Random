# -*- coding: utf-8 -*-
"""
stage2_l_holdout.py — 实验 L 留出法预测检验

前 12 天（1/24–2/4，估计变点之前）拟合，预测后 7 天（2/5–2/11），三个场景：
    ① 单 β 外推：只用训练段估计的 β 前推（诚实预测者）
    ② 先知 β₂：用全样本分段拟合的 β₂ 前推（隔离"水平错误"与"机制错误"）
    ③ 事后拟合：全样本分段模型（观测递推，作为上限参照）

产出：figures/figL_holdout.png、results/expL_holdout.csv
用法：python stage2_l_holdout.py（约 1 分钟）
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

N, I0, GAMMA = 59270000, 444, 0.2
SEED = 20261206
N_SIMS = 2000
K_TR = 12                      # 训练天数（1/24–2/4）
HORIZON = 7                    # 预测天数（2/5–2/11）


def load_window():
    with open(os.path.join(HERE, "data", "covid_hubei.csv"),
              encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    idx0 = next(i for i, r in enumerate(rows) if r["date"] == "1/24/20")
    idx1 = next(i for i, r in enumerate(rows) if r["date"] == "2/11/20")
    y = np.asarray([int(r["new_confirmed"]) for r in rows[idx0:idx1 + 1]],
                   dtype=np.int64)
    return y


def state_after(y_up_to):
    """用观测值确定性递推，返回 (I, S)（截至 y_up_to 最后一天之后）。"""
    I, S = I0, N - I0
    for yt in y_up_to:
        I = I + yt - GAMMA * I
        S = S - yt
    return I, S


def fitted_means(b1, b2, cp, T, y=None):
    """与 exp_L 相同的样本内期望曲线（用观测 y 更新 I、S）。"""
    I_prev, S = I0, N - I0
    means = []
    for t in range(T):
        b = b2 if t >= cp else b1
        means.append(S * (1.0 - np.exp(-b * I_prev / N)))
        yt = y[t] if y is not None else means[-1]
        I_prev = I_prev + yt - GAMMA * I_prev
        S -= yt
    return np.asarray(means)


def forward_means(beta_use, I_start, S_start, horizon):
    """真前推：用模型自身均值更新状态。"""
    I, S = I_start, S_start
    means = np.empty(horizon)
    for t in range(horizon):
        m = S * (1.0 - np.exp(-beta_use * I / N))
        means[t] = m
        S -= m
        I = I + m - GAMMA * I
    return means


def forward_band(beta_use, I_start, S_start, horizon, seed):
    """2000 条随机前推轨迹（二项抽样），返回 (2.5%, 97.5%) 逐日分位数。"""
    sims = np.empty((N_SIMS, horizon))
    for s in range(N_SIMS):
        rng = np.random.default_rng(seed + s)
        I, S = I_start, S_start
        for t in range(horizon):
            m = rng.binomial(int(S), 1.0 - np.exp(-beta_use * I / N))
            sims[s, t] = m
            S -= m
            I = I + m - GAMMA * I
    return (np.quantile(sims, 0.025, axis=0),
            np.quantile(sims, 0.975, axis=0))


def main():
    y = load_window()
    T = len(y)
    print(f"窗口 {T} 天: {list(y)}", flush=True)
    y_tr, y_te = y[:K_TR], y[K_TR:]

    # ---- 全样本拟合（复现 exp_L，供参照与 β₂ 先知值） ----
    nll_c = lambda th: -si.loglik_incidence_tvb(
        y, N, np.exp(th[0]), np.exp(th[0]), GAMMA, I0, 0)
    res_c = si.fit_mle(nll_c, starts=((np.log(0.3),),))
    b_c = np.exp(res_c["theta"][0])
    best = None
    for cp in range(4, T - 4):
        nll_p = lambda th: -si.loglik_incidence_tvb(
            y, N, np.exp(th[0]), np.exp(th[1]), GAMMA, I0, cp)
        for x0 in ((np.log(0.3), np.log(0.2)), (np.log(0.2), np.log(0.3))):
            try:
                r = si.fit_mle(nll_p, starts=(x0,))
                if best is None or r["nll"] < best["nll"]:
                    best = dict(cp=cp, nll=r["nll"], theta=r["theta"])
            except RuntimeError:
                continue
    b1, b2 = np.exp(best["theta"])
    cp_best = best["cp"]
    print(f"全样本复现: 常数 β={b_c:.4f}; 分段 β1={b1:.4f}, β2={b2:.4f}, "
          f"cp={cp_best}", flush=True)

    # ---- 训练段单 β 拟合 ----
    nll_tr = lambda th: -si.loglik_incidence_tvb(
        y_tr, N, np.exp(th[0]), np.exp(th[0]), GAMMA, I0, 0)
    res_tr = si.fit_mle(nll_tr, starts=((np.log(0.3),), (np.log(0.5),)))
    b_tr = np.exp(res_tr["theta"][0])
    print(f"前 {K_TR} 天单 β 拟合: β̂={b_tr:.4f}（R0={b_tr/GAMMA:.2f}）",
          flush=True)

    # ---- 三个场景的预测 ----
    I_st, S_st = state_after(y_tr)
    pred_tr = forward_means(b_tr, I_st, S_st, HORIZON)
    pred_or = forward_means(b2, I_st, S_st, HORIZON)
    fit_full = fitted_means(b1, b2, cp_best, T, y)[K_TR:]
    fit_const = fitted_means(b_c, b_c, 0, T, y)[K_TR:]

    lo_tr, hi_tr = forward_band(b_tr, I_st, S_st, HORIZON, SEED + 140000)
    lo_or, hi_or = forward_band(b2, I_st, S_st, HORIZON, SEED + 150000)
    cov_tr = float(np.mean((y_te >= lo_tr) & (y_te <= hi_tr)))
    cov_or = float(np.mean((y_te >= lo_or) & (y_te <= hi_or)))

    def rmse(p): return float(np.sqrt(np.mean((p - y_te) ** 2)))
    def mae(p): return float(np.mean(np.abs(p - y_te)))

    scenarios = [
        dict(name="单β外推（前12天拟合）", rmse=rmse(pred_tr), mae=mae(pred_tr),
             coverage=cov_tr),
        dict(name="先知β₂（全样本估计）", rmse=rmse(pred_or), mae=mae(pred_or),
             coverage=cov_or),
        dict(name="全样本分段（事后拟合）", rmse=rmse(fit_full),
             mae=mae(fit_full), coverage=None),
        dict(name="全样本常数（事后拟合）", rmse=rmse(fit_const),
             mae=mae(fit_const), coverage=None),
    ]
    with open(os.path.join(RES_DIR, "expL_holdout.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "rmse", "mae",
                                          "coverage"])
        w.writeheader()
        for s in scenarios:
            w.writerow(dict(scenario=s["name"], rmse=round(s["rmse"], 1),
                            mae=round(s["mae"], 1),
                            coverage=round(s["coverage"], 3)
                            if s["coverage"] is not None else None))
    for s in scenarios:
        cov_s = f"{s['coverage']:.1%}" if s["coverage"] is not None else "—"
        print(f"  {s['name']}: RMSE={s['rmse']:.0f}, MAE={s['mae']:.0f}, "
              f"覆盖率 {cov_s}", flush=True)

    # ---- 图：左 = 时间序列（log 轴），右 = RMSE 对比 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    ax = axes[0]
    days = np.arange(1, T + 1)
    y_plot = y.astype(float)
    y_plot[y_plot == 0] = np.nan
    ax.plot(days, y_plot, "o-", color="black", lw=1.6, ms=4.2,
            label="观测每日新增（1/29 报告 0 例，图上略）")
    ax.plot(days[:K_TR], fitted_means(b_tr, b_tr, 99, K_TR, y_tr),
            color="#2ca02c", ls="--", lw=1.8,
            label=f"训练段拟合（$\\hat{{\\beta}}$={b_tr:.2f}）")
    ax.plot(days[K_TR:], fit_full, color="gray", ls=":", lw=1.6,
            label="全样本分段（事后视角）")
    ax.plot(days[K_TR:], pred_tr, color="#d62728", lw=2,
            label=f"单β外推（RMSE={rmse(pred_tr):.0f}）")
    ax.fill_between(days[K_TR:], lo_tr, hi_tr, color="#d62728", alpha=0.18)
    ax.plot(days[K_TR:], pred_or, color="#377eb8", lw=2,
            label=f"先知 $\\beta_2$（RMSE={rmse(pred_or):.0f}）")
    ax.fill_between(days[K_TR:], lo_or, hi_or, color="#377eb8", alpha=0.18)
    ax.axvline(K_TR + 0.5, color="gray", ls=":", lw=1.2)
    ax.text(K_TR + 0.2, 0.55 * ax.get_ylim()[1], "训练 | 预测",
            rotation=90, fontsize=8.5, color="dimgray")
    ax.set(xlabel="天数（第 1 天 = 2020-01-24）", ylabel="每日新增确诊（log 轴）",
           yscale="log", ylim=(80, 26000),
           title="留出法：前 12 天拟合 → 后 7 天预测")
    ax.legend(fontsize=7.8, loc="upper left")

    ax2 = axes[1]
    names = [s["name"] for s in scenarios]
    rm = [s["rmse"] for s in scenarios]
    cols = ["#d62728", "#377eb8", "#8da0cb", "#b3b3b3"]
    bars = ax2.bar(range(len(rm)), rm, 0.55, color=cols, alpha=0.88)
    for b, s in zip(bars, scenarios):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 40,
                 f"{s['rmse']:.0f}", ha="center", fontsize=9)
    tick_names = [n.replace("（", "\n（").replace("β₂", r"$\beta_2$")
                  for n in names]
    ax2.set_xticks(range(len(rm)), tick_names, fontsize=8.5)
    ax2.set(ylabel="后 7 天 RMSE",
            title=f"后 7 天 RMSE 对比（覆盖：外推 {cov_tr:.0%}，先知 {cov_or:.0%}）")
    ax2.set_ylim(0, max(rm) * 1.18)
    fig.suptitle("实验 L 留出法检验：变点是事后发现，跨变点预测超出模型能力",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "figL_holdout.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


if __name__ == "__main__":
    main()
