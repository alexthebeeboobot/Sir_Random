# -*- coding: utf-8 -*-
"""
Stage3 方向一：贝叶斯预测分布（对参数后验积分，验证负结果的处方是否有效）

实验 M：重做实验 K 的样本外预测（20 个合成学校疫情 × k=5/7），
        把 plug-in（点估计 + 前向系综）升级为贝叶斯预测分布：
            p(y_fut | y_obs) = ∫ p(y_fut | θ) · p(θ | y_obs) dθ
        后验由 MH-MCMC（log 空间，弱信息 log-normal 先验）给出，
        预测带由后验样本 × 前向轨迹混合得到。
        对照设计：状态初始化与 plug-in 完全相同（MLE 滤波分布），
        唯一区别是 θ 从后验抽样而非点估计——隔离"参数不确定性"这一因子。

实验 L-Bayes：COVID 留出法两个场景（单 β 外推 / 先知 β₂）加贝叶斯预测带，
        检验参数不确定性传播能否修复覆盖率（预期：带宽变大，但结构性变点
        导致的水平错误无法由参数后验修复——为方向三埋下伏笔）。

用法：python stage3_predictive.py（约 10 分钟）
产出：figures/figM_prediction.png、figures/figL_bayes.png
      results/expM_forecast.csv、expM_summary.csv、expM_prior_sens.csv、
      results/expL_bayes.csv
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
from scipy.special import logsumexp

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STAGE2 = os.path.join(_PROJ, "Stage2")
if _STAGE2 not in sys.path:
    sys.path.insert(0, _STAGE2)
import stage2_inference as si    # noqa: E402
import stage2_experiments as se  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 公共参数（学校机制，与实验 K 完全一致）
# ----------------------------------------------------------------------
N, GAMMA, BETA = 763, 0.5, 1.5
SEED = 20261206

# 先验：宽对数正态（中心取 Stage1 基线配置，σ 在 log 尺度取 1.5/1.0，
# 主要起避免短窗口下 γ→0 边界崩溃的作用；敏感性检验见 expM_prior_sens.csv）
PRIOR_MU = (np.log(1.5), np.log(0.5))
PRIOR_SD = (1.5, 1.0)


def write_csv(rows, name):
    with open(os.path.join(RES_DIR, name), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def logpost_school(th, I_tr, mu=PRIOR_MU, sd=PRIOR_SD):
    if not np.all(np.isfinite(th)):
        return -np.inf
    b, g = np.exp(th)
    lp = si.loglik_school(I_tr, N, b, g, 1)
    lp += -0.5 * ((th[0] - mu[0]) / sd[0]) ** 2
    lp += -0.5 * ((th[1] - mu[1]) / sd[1]) ** 2
    return lp


def plug_in(I_tr, k, horizon, m):
    """实验 K 的 plug-in 流程原样复现（相同起点、相同种子）。"""
    nll_k = lambda th: -si.loglik_school(I_tr, N, np.exp(th[0]),
                                         np.exp(th[1]), 1)
    r = si.fit_mle(nll_k, starts=((np.log(BETA), np.log(GAMMA)),))
    b_k, g_k = np.exp(r["theta"])
    _, states = si.loglik_school(I_tr, N, b_k, g_k, 1, return_states=True)
    pS = se.filtered_S(states[k], 0)
    rng = np.random.default_rng(SEED + 120000 + m * 10 + k)
    n_sims = 2000
    preds = np.empty((n_sims, horizon), dtype=np.int64)
    for s in range(n_sims):
        S_k = int(rng.choice(len(pS), p=pS))
        preds[s] = se.forward_I(N, S_k, int(I_tr[-1]), b_k, g_k, horizon,
                                SEED + 130000 + s)
    return dict(preds=preds, mle=(b_k, g_k), pS=pS, theta=r["theta"])


def fit_bayes(I_tr, theta_mle, seed, mu=PRIOR_MU, sd=PRIOR_SD,
              n_iter=3000, burn=1000, thin=5):
    res = si.mh_sample(lambda th: logpost_school(th, I_tr, mu, sd),
                       np.asarray(theta_mle, dtype=float),
                       n_iter=n_iter, seed=seed)
    post = np.exp(res["chain"][burn::thin])
    return dict(post=post, acc=res["accept_rate"])


def predict_bayes(post, pS, I_k, horizon, n_per=6, seed0=None):
    rng = np.random.default_rng(seed0)
    n_post = len(post)
    preds = np.empty((n_post * n_per, horizon), dtype=np.int64)
    idx = 0
    for s in range(n_post):
        b, g = post[s]
        for q in range(n_per):
            S_k = int(rng.choice(len(pS), p=pS))
            preds[idx] = se.forward_I(N, S_k, I_k, b, g, horizon,
                                      seed0 + 100000 * s + q)
            idx += 1
    return preds


def metrics(preds, obs_fut):
    mean_p = preds.mean(axis=0)
    rmse = float(np.sqrt(np.mean((mean_p - obs_fut) ** 2)))
    mae = float(np.mean(np.abs(mean_p - obs_fut)))
    cov = float(np.mean((obs_fut >= np.quantile(preds, 0.025, axis=0)) &
                        (obs_fut <= np.quantile(preds, 0.975, axis=0))))
    crps = float(np.mean([si.crps_sample(preds[:, j], obs_fut[j])
                          for j in range(len(obs_fut))]))
    return rmse, mae, cov, crps


# ----------------------------------------------------------------------
# 实验 M：K 的贝叶斯预测版
# ----------------------------------------------------------------------

def exp_M():
    print("\n===== 实验 M：贝叶斯预测分布（实验 K 重做，方向一） =====", flush=True)
    T, M, ks = 14, 20, [5, 7]
    agg = {k: dict(plug=dict(rmse=[], mae=[], cov=[], crps=[]),
                   bayes=dict(rmse=[], mae=[], cov=[], crps=[])) for k in ks}
    rows = []
    store = {}

    for m in range(M):
        ep = se.sim_conditional(N, BETA, GAMMA, 1, T, 50,
                                SEED + 110000 + m, "peak", 50)
        I_full = ep["I"]
        for k in ks:
            I_tr = I_full[:k]
            horizon = T - k
            obs_fut = I_full[k:]

            # ---- plug-in（复现实验 K） ----
            pl = plug_in(I_tr, k, horizon, m)
            r_p = metrics(pl["preds"], obs_fut)

            # ---- 贝叶斯预测分布 ----
            fb = fit_bayes(I_tr, pl["theta"],
                           seed=SEED + 210000 + m * 10 + k)
            bp = predict_bayes(fb["post"], pl["pS"], int(I_tr[-1]), horizon,
                               n_per=6, seed0=SEED + 220000 + m * 10 + k)
            r_b = metrics(bp, obs_fut)

            b_post = float(fb["post"][:, 0].mean())
            g_post = float(fb["post"][:, 1].mean())
            rows.append(dict(
                dataset=m, k=k,
                plug_rmse=round(r_p[0], 2), plug_mae=round(r_p[1], 2),
                plug_cov=round(r_p[2], 3), plug_crps=round(r_p[3], 2),
                bayes_rmse=round(r_b[0], 2), bayes_mae=round(r_b[1], 2),
                bayes_cov=round(r_b[2], 3), bayes_crps=round(r_b[3], 2),
                beta_mle=round(float(pl["mle"][0]), 4),
                gamma_mle=round(float(pl["mle"][1]), 4),
                beta_post=round(b_post, 4), gamma_post=round(g_post, 4),
                acc=round(fb["acc"], 2),
                boundary=int(pl["mle"][1] < 0.01)))
            for key, val in zip(("rmse", "mae", "cov", "crps"), r_p):
                agg[k]["plug"][key].append(val)
            for key, val in zip(("rmse", "mae", "cov", "crps"), r_b):
                agg[k]["bayes"][key].append(val)
            store[(m, k)] = dict(pl=pl, bp=bp, obs=obs_fut, I_full=I_full,
                                 post=fb["post"])
            print(f"  m={m:2d} k={k}: plug 覆盖 {r_p[2]:.2f} → "
                  f"贝叶斯 {r_b[2]:.2f} | CRPS {r_p[3]:.0f} → {r_b[3]:.0f}",
                  flush=True)
    write_csv(rows, "expM_forecast.csv")

    # 与实验 K 的 CSV 核对 plug-in 复现
    k_csv = os.path.join(_STAGE2, "results", "expK_forecast.csv")
    with open(k_csv, encoding="utf-8-sig") as f:
        k_rows = {tuple(map(int, (r["dataset"], r["k"]))): r
                  for r in csv.DictReader(f)}
    diffs = [abs(r["plug_rmse"] - float(k_rows[(r["dataset"], r["k"])]
                                        ["sto_rmse"]))
             for r in rows]
    print(f"  plug-in 与 expK_forecast.csv 的最大 RMSE 差异: {max(diffs):.2e}",
          flush=True)

    summ = []
    for k in ks:
        for meth in ("plug", "bayes"):
            d = agg[k][meth]
            summ.append(dict(k=k, method=("plug-in" if meth == "plug"
                                          else "贝叶斯预测"),
                             rmse=round(float(np.mean(d["rmse"])), 2),
                             mae=round(float(np.mean(d["mae"])), 2),
                             coverage=round(float(np.mean(d["cov"])), 3),
                             crps=round(float(np.mean(d["crps"])), 2)))
    write_csv(summ, "expM_summary.csv")
    for k in ks:
        p, b = agg[k]["plug"], agg[k]["bayes"]
        print(f"  k={k}: 覆盖率 plug {np.mean(p['cov']):.2%} → "
              f"贝叶斯 {np.mean(b['cov']):.2%} | CRPS "
              f"{np.mean(p['crps']):.1f} → {np.mean(b['crps']):.1f} | "
              f"RMSE {np.mean(p['rmse']):.1f} → {np.mean(b['rmse']):.1f}",
              flush=True)

    # ---- 先验敏感性（3 个数据集 × k=7，先验中心故意偏移） ----
    sens = []
    mu_s, sd_s = (np.log(0.6), np.log(1.0)), PRIOR_SD
    for m in (0, 1, 2):
        ep = se.sim_conditional(N, BETA, GAMMA, 1, T, 50,
                                SEED + 110000 + m, "peak", 50)
        I_full = ep["I"]
        k = 7
        I_tr = I_full[:k]
        pl = plug_in(I_tr, k, T - k, m)
        fb = fit_bayes(I_tr, pl["theta"], seed=SEED + 230000 + m,
                       mu=mu_s, sd=sd_s)
        bp = predict_bayes(fb["post"], pl["pS"], int(I_tr[-1]), T - k,
                           n_per=6, seed0=SEED + 240000 + m)
        cov = metrics(bp, I_full[k:])[2]
        base_cov = [r for r in rows
                    if r["dataset"] == m and r["k"] == k][0]["bayes_cov"]
        sens.append(dict(dataset=m, k=k, prior="偏移中心",
                         bayes_cov=round(cov, 3),
                         cov_default_prior=base_cov))
        print(f"  敏感性 m={m} k=7: 偏移先验覆盖率 {cov:.2f} "
              f"（默认先验 {base_cov}）", flush=True)
    write_csv(sens, "expM_prior_sens.csv")

    # ---- 图：2×2 诊断 ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))

    # A：dataset 0（k=7）预测带对比
    ax = axes[0, 0]
    d0 = store[(0, 7)]
    days = np.arange(1, T + 1)
    lo_p = np.quantile(d0["pl"]["preds"], 0.025, axis=0)
    hi_p = np.quantile(d0["pl"]["preds"], 0.975, axis=0)
    lo_b = np.quantile(d0["bp"], 0.025, axis=0)
    hi_b = np.quantile(d0["bp"], 0.975, axis=0)
    ax.fill_between(days[7:], lo_p, hi_p, color="#fc8d62", alpha=0.28,
                    label="plug-in 95% 带")
    ax.plot(days[7:], d0["pl"]["preds"].mean(axis=0), color="#e6550d",
            ls="--", lw=1.6, label="plug-in 预测均值")
    ax.fill_between(days[7:], lo_b, hi_b, color="#377eb8", alpha=0.24,
                    label="贝叶斯预测 95% 带")
    ax.plot(days[7:], d0["bp"].mean(axis=0), color="#377eb8", lw=2,
            label="贝叶斯预测均值")
    ax.plot(days, d0["I_full"], "o-", color="black", lw=1.8, ms=4,
            label="观测（在床人数）")
    ax.axvline(7.5, color="gray", ls=":", lw=1.2)
    ax.annotate(f"峰值 {d0['I_full'].max()}",
                xy=(8, d0['I_full'].max()), xytext=(9.5, d0['I_full'].max() * 0.9),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set(xlabel="天数", ylabel="在床人数",
           title="A. dataset 0（k=7）：plug-in 窄带 vs 贝叶斯宽带")
    ax.legend(fontsize=7.6, loc="upper right")

    # B：覆盖率对比
    ax = axes[0, 1]
    labels = ["k=5\nplug-in", "k=5\n贝叶斯", "k=7\nplug-in", "k=7\n贝叶斯"]
    covs = [np.mean(agg[5]["plug"]["cov"]), np.mean(agg[5]["bayes"]["cov"]),
            np.mean(agg[7]["plug"]["cov"]), np.mean(agg[7]["bayes"]["cov"])]
    cols = ["#fc8d62", "#377eb8", "#fc8d62", "#377eb8"]
    bars = ax.bar(labels, covs, 0.55, color=cols, alpha=0.9)
    for b, v in zip(bars, covs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.0%}",
                ha="center", fontsize=9.5)
    ax.axhline(0.95, color="#d62728", ls="--", lw=1.4, label="名义 95%")
    ax.set(ylim=(0, 1.06), ylabel="95% 预测带覆盖率",
           title="B. 覆盖率：plug-in vs 贝叶斯（20 数据集均值）")
    ax.legend(fontsize=8)

    # C：CRPS 对比
    ax = axes[1, 0]
    crp = [np.mean(agg[5]["plug"]["crps"]), np.mean(agg[5]["bayes"]["crps"]),
           np.mean(agg[7]["plug"]["crps"]), np.mean(agg[7]["bayes"]["crps"])]
    bars = ax.bar(labels, crp, 0.55, color=cols, alpha=0.9)
    for b, v in zip(bars, crp):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}",
                ha="center", fontsize=9.5)
    ax.set(ylabel="CRPS（越低越好）",
           title="C. CRPS：plug-in vs 贝叶斯（20 数据集均值）")

    # D：参数崩溃数据集的贝叶斯后验（先验把后验从 γ→0 边界拉回）
    ax = axes[1, 1]
    bd = next(((m, k) for m in range(M) for k in ks
               if store[(m, k)]["pl"]["mle"][1] < 0.01), None)
    m_bd, k_bd = bd if bd is not None else (0, 7)
    d_bd = store[(m_bd, k_bd)]
    post = d_bd["post"]
    ax.scatter(post[:, 0], post[:, 1], s=7, alpha=0.35, color="#377eb8",
               label="后验样本（MCMC）")
    b_mle, g_mle = d_bd["pl"]["mle"]
    g_plot = max(g_mle, 0.002)
    ax.plot([b_mle], [g_plot], "v", color="#d62728", ms=11,
            label="plug-in MLE")
    ax.plot([post[:, 0].mean()], [post[:, 1].mean()], "*", color="#4daf4a",
            ms=16, label="后验均值")
    ax.annotate("plug-in 落在 γ→0 边界", xy=(b_mle, g_plot),
                xytext=(b_mle * 0.55, g_plot * 30), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set(xscale="log", yscale="log", xlabel=r"$\beta$（log 轴）",
           ylabel=r"$\gamma$（log 轴）",
           title=f"D. 崩溃数据集（m={m_bd}, k={k_bd}）的 $\\beta$–$\\gamma$ 后验")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("实验 M（方向一）：贝叶斯预测分布重做实验 K——"
                 "参数后验积分替代 plug-in 点估计", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(FIG_DIR, "figM_prediction.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


# ----------------------------------------------------------------------
# 实验 L-Bayes：COVID 留出法的贝叶斯预测带
# ----------------------------------------------------------------------

N_C, I0_C, GAMMA_C = 59270000, 444, 0.2
K_TR, HORIZON = 12, 7


def load_window():
    with open(os.path.join(_STAGE2, "data", "covid_hubei.csv"),
              encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    idx0 = next(i for i, r in enumerate(rows) if r["date"] == "1/24/20")
    idx1 = next(i for i, r in enumerate(rows) if r["date"] == "2/11/20")
    return np.asarray([int(r["new_confirmed"]) for r in rows[idx0:idx1 + 1]],
                      dtype=np.int64)


def state_after_c(y_up_to):
    I, S = I0_C, N_C - I0_C
    for yt in y_up_to:
        I = I + yt - GAMMA_C * I
        S = S - yt
    return I, S


def forward_means_c(beta_use, I_start, S_start, horizon):
    I, S = I_start, S_start
    means = np.empty(horizon)
    for t in range(horizon):
        m = S * (1.0 - np.exp(-beta_use * I / N_C))
        means[t] = m
        S -= m
        I = I + m - GAMMA_C * I
    return means


def forward_band_c(beta_use, I_start, S_start, horizon, seed, n_sims=2000):
    sims = np.empty((n_sims, horizon))
    for s in range(n_sims):
        rng = np.random.default_rng(seed + s)
        I, S = I_start, S_start
        for t in range(horizon):
            m = rng.binomial(int(S), 1.0 - np.exp(-beta_use * I / N_C))
            sims[s, t] = m
            S -= m
            I = I + m - GAMMA_C * I
    return sims


def grid_post(loglik_fn, lo, hi, n=400, mu=np.log(0.4), sd=1.5):
    """一维 β 后验（log 网格 + 宽对数正态先验），返回 (grid_beta, w)。"""
    g = np.linspace(lo, hi, n)
    lp = np.empty(n)
    for i, x in enumerate(g):
        ll = loglik_fn(x)
        lp[i] = ll - 0.5 * ((x - mu) / sd) ** 2 if np.isfinite(ll) else -np.inf
    lp -= logsumexp(lp)
    return np.exp(g), np.exp(lp)


def forward_mix(betas, I_start, S_start, horizon, n_per, seed):
    """后验样本 × 前向轨迹的混合预测（返回轨迹矩阵）。"""
    rng = np.random.default_rng(seed)
    sims = np.empty((len(betas) * n_per, horizon))
    idx = 0
    for b in betas:
        for q in range(n_per):
            I, S = I_start, S_start
            for t in range(horizon):
                m = rng.binomial(int(S), 1.0 - np.exp(-b * I / N_C))
                sims[idx, t] = m
                S -= m
                I = I + m - GAMMA_C * I
            idx += 1
    return sims


def exp_L_bayes():
    print("\n===== 实验 L-Bayes：COVID 留出法的贝叶斯预测带（方向一） =====",
          flush=True)
    y = load_window()
    T = len(y)
    y_tr, y_te = y[:K_TR], y[K_TR:]

    # 训练段单 β 拟合（与留出法相同）
    nll_tr = lambda th: -si.loglik_incidence_tvb(
        y_tr, N_C, np.exp(th[0]), np.exp(th[0]), GAMMA_C, I0_C, 0)
    r_tr = si.fit_mle(nll_tr, starts=((np.log(0.3),), (np.log(0.5),)))
    b_tr = np.exp(r_tr["theta"][0])

    # 全样本分段拟合（取 β₂ 作先知值，与留出法相同）
    best = None
    for cp in range(4, T - 4):
        nll_p = lambda th: -si.loglik_incidence_tvb(
            y, N_C, np.exp(th[0]), np.exp(th[1]), GAMMA_C, I0_C, cp)
        for x0 in ((np.log(0.3), np.log(0.2)), (np.log(0.2), np.log(0.3))):
            try:
                r = si.fit_mle(nll_p, starts=(x0,))
                if best is None or r["nll"] < best["nll"]:
                    best = dict(cp=cp, nll=r["nll"], theta=r["theta"])
            except RuntimeError:
                continue
    b2 = np.exp(best["theta"][1])
    print(f"  b_tr={b_tr:.4f}, b2={b2:.4f}（复现留出法）", flush=True)

    I_st, S_st = state_after_c(y_tr)
    I_st12 = state_after_c(y[:12])[0]

    # ---- 贝叶斯后验 ----
    # 外推场景：后验由前 12 天数据给出
    g_ext, w_ext = grid_post(
        lambda x: si.loglik_incidence_tvb(y_tr, N_C, np.exp(x), np.exp(x),
                                          GAMMA_C, I0_C, 0),
        np.log(0.08), np.log(1.2))
    # 先知场景：后验由变点后 7 天数据给出（先知已知变点位置）
    g_ora, w_ora = grid_post(
        lambda x: si.loglik_incidence_tvb(y_te, N_C, np.exp(x), np.exp(x),
                                          GAMMA_C, I_st12, 0),
        np.log(0.1), np.log(0.6))
    rng = np.random.default_rng(SEED + 250000)
    b_ext = g_ext[rng.choice(len(g_ext), size=800, p=w_ext)]
    b_ora = g_ora[rng.choice(len(g_ora), size=800, p=w_ora)]
    print(f"  外推后验 β 均值 {b_ext.mean():.3f}（plug-in {b_tr:.3f}）；"
          f"先知后验 β₂ 均值 {b_ora.mean():.3f}（plug-in {b2:.3f}）",
          flush=True)

    # ---- 预测（plug-in 复算 + 贝叶斯混合） ----
    plug_tr = forward_band_c(b_tr, I_st, S_st, HORIZON, SEED + 140000)
    plug_or = forward_band_c(b2, I_st, S_st, HORIZON, SEED + 150000)
    mix_tr = forward_mix(b_ext, I_st, S_st, HORIZON, 6, SEED + 260000)
    mix_or = forward_mix(b_ora, I_st, S_st, HORIZON, 6, SEED + 270000)

    def ev(preds, mean_p):
        rmse = float(np.sqrt(np.mean((mean_p - y_te) ** 2)))
        mae = float(np.mean(np.abs(mean_p - y_te)))
        cov = float(np.mean((y_te >= np.quantile(preds, 0.025, axis=0)) &
                            (y_te <= np.quantile(preds, 0.975, axis=0))))
        return rmse, mae, cov

    scen = [
        dict(name="单β外推（plug-in）", mean=forward_means_c(b_tr, I_st, S_st, HORIZON),
             preds=plug_tr),
        dict(name="单β外推（贝叶斯）", mean=mix_tr.mean(axis=0), preds=mix_tr),
        dict(name="先知β₂（plug-in）", mean=forward_means_c(b2, I_st, S_st, HORIZON),
             preds=plug_or),
        dict(name="先知β₂（贝叶斯）", mean=mix_or.mean(axis=0), preds=mix_or),
    ]
    rows = []
    for s in scen:
        rmse, mae, cov = ev(s["preds"], s["mean"])
        s["rmse"], s["mae"], s["cov"] = rmse, mae, cov
        rows.append(dict(scenario=s["name"], rmse=round(rmse, 1),
                         mae=round(mae, 1), coverage=round(cov, 3)))
        print(f"  {s['name']}: RMSE={rmse:.0f}, MAE={mae:.0f}, "
              f"覆盖率 {cov:.1%}", flush=True)
    write_csv(rows, "expL_bayes.csv")

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    ax = axes[0]
    days = np.arange(1, T + 1)
    y_plot = y.astype(float)
    y_plot[y_plot == 0] = np.nan
    lo_pt, hi_pt = np.quantile(plug_tr, 0.025, axis=0), np.quantile(plug_tr, 0.975, axis=0)
    lo_mt, hi_mt = np.quantile(mix_tr, 0.025, axis=0), np.quantile(mix_tr, 0.975, axis=0)
    lo_mo, hi_mo = np.quantile(mix_or, 0.025, axis=0), np.quantile(mix_or, 0.975, axis=0)
    ax.plot(days, y_plot, "o-", color="black", lw=1.6, ms=4.2,
            label="观测每日新增（1/29 报告 0 例，图上略）")
    ax.plot(days[K_TR:], scen[0]["mean"], color="#e6550d", ls=":", lw=1.6,
            label="plug-in 外推（窄带）")
    ax.fill_between(days[K_TR:], lo_pt, hi_pt, color="#e6550d", alpha=0.12)
    ax.plot(days[K_TR:], scen[1]["mean"], color="#d62728", lw=2,
            label=f"贝叶斯外推（覆盖 {scen[1]['cov']:.0%}）")
    ax.fill_between(days[K_TR:], lo_mt, hi_mt, color="#d62728", alpha=0.2)
    ax.plot(days[K_TR:], scen[3]["mean"], color="#377eb8", lw=2,
            label=f"先知 $\\beta_2$ 贝叶斯（覆盖 {scen[3]['cov']:.0%}）")
    ax.fill_between(days[K_TR:], lo_mo, hi_mo, color="#377eb8", alpha=0.2)
    ax.axvline(K_TR + 0.5, color="gray", ls=":", lw=1.2)
    ax.set(xlabel="天数（第 1 天 = 2020-01-24）",
           ylabel="每日新增确诊（log 轴）", yscale="log",
           ylim=(80, max(hi_mt.max(), hi_mo.max()) * 1.35),
           title="留出法：贝叶斯预测带 vs plug-in")
    ax.legend(fontsize=7.6, loc="upper left")

    ax2 = axes[1]
    ax2.plot(g_ext, w_ext, color="#d62728", lw=2,
             label=f"外推场景 β 后验（均值 {b_ext.mean():.3f}）")
    ax2.plot(g_ora, w_ora, color="#377eb8", lw=2,
             label=f"先知场景 $\\beta_2$ 后验（均值 {b_ora.mean():.3f}）")
    ax2.axvline(b_tr, color="#e6550d", ls="--", lw=1.4,
                label=f"plug-in $\\hat{{\\beta}}$={b_tr:.3f}")
    ax2.axvline(b2, color="#377eb8", ls=":", lw=1.4,
                label=f"plug-in $\\beta_2$={b2:.3f}")
    ax2.set(xlabel="β", ylabel="后验权重",
            title="β 的一维后验（log 网格 + 宽先验）")
    ax2.legend(fontsize=8)
    fig.suptitle("方向一·实验 L-Bayes：参数不确定性传播修不修复覆盖率？",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "figL_bayes.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


def main():
    which = [a.upper() for a in sys.argv[1:]]
    if not which or "M" in which:
        exp_M()
    if not which or "L" in which:
        exp_L_bayes()


if __name__ == "__main__":
    main()
