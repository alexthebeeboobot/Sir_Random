# -*- coding: utf-8 -*-
"""
Stage2 统计推断实验（实验 G–L）

用法：
    python stage2_experiments.py          运行全部实验（G–L，约 40–50 分钟）
    python stage2_experiments.py G H      只运行指定实验

输出：
    figures/*.png   固定文件名，每次运行覆盖
    results/*.csv   汇总表格（UTF-8-SIG，Excel 可直接打开）

实验清单：
    G  MLE 抽样性质：合成完整数据上 β̂/γ̂/R̂0 的无偏性、SE 校准
    H  估计方法对比：MLE / 最终规模法 FP / ABC / MCMC（偏差、RMSE、区间宽度、覆盖率）
    I  置信区间覆盖率验证：Wald / profile / bootstrap / FP / ABC / MCMC，
       另含学校机制（HMM）子实验与 Gillespie 误设子实验
    J  流感 1978 真实数据拟合（HMM 精确似然 + 全部区间 + 后验 + P(暴发|数据)）
    K  样本外预测与 CRPS：确定性 ODE vs 随机模型（提前 k 天预测）
    L  时变 β 与 COVID-19 拓展（湖北 1/24–2/11，分段 β，AIC/BIC）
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
from scipy import stats
from scipy.optimize import minimize
from scipy.special import logsumexp

import stage2_inference as si

# 中文字体（Windows）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# 全局默认参数（与 Stage1 一致：N=763 同寄宿学校规模）
# ----------------------------------------------------------------------
N = 763
GAMMA = 0.5            # 平均病程 2 天
BETA_BASE = 1.5        # R0 = 3
I0_BASE = 3
CUTOFF = 38            # 最终规模 < 38 视为小规模熄灭（Stage1 判据）
SEED = 20261206


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  图已保存: figures/{name}", flush=True)


def write_csv(rows, name):
    path = os.path.join(RES_DIR, name)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  表已保存: results/{name}", flush=True)


# ----------------------------------------------------------------------
# 公共工具
# ----------------------------------------------------------------------

def sim_conditional(N_, beta, gamma, I0, T, cutoff, seed, cond_key="final_size",
                    cond_val=None):
    """重复模拟直至满足条件（如最终规模 ≥ cutoff 或峰值 ≥ 阈值）。"""
    cond_val = cutoff if cond_val is None else cond_val
    for i in range(300):
        ep = si.simulate_episode(N_, beta, gamma, I0, T,
                                 seed=seed + i * 100003)
        if ep[cond_key] >= cond_val:
            return ep
    return si.simulate_episode(N_, beta, gamma, I0, T,
                               seed=seed + 300 * 100003)


def fit_quick(nll_fn, x0):
    """快速单起点点估计（Nelder-Mead，无 Hessian），用于 bootstrap。"""
    r = minimize(nll_fn, np.asarray(x0, dtype=float), method="Nelder-Mead",
                 options=dict(xatol=1e-5, fatol=1e-7, maxiter=800))
    return np.exp(np.asarray(r.x, dtype=float))


def r0_from_theta(theta):
    return float(np.exp(theta[0] - theta[1]))


def profile_r0(nll_fn, theta_mle):
    """R0 的 profile 似然区间：在 (r=logβ-logγ, g=logγ) 参数化下 profile r。"""
    th = np.asarray(theta_mle, dtype=float)

    def nll_r(x):
        r, g = x
        return nll_fn(np.array([r + g, g]))

    th_r = np.array([th[0] - th[1], th[1]])
    H = si.numerical_hessian(nll_r, th_r)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    se_r = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    lo, hi = si.profile_ci(nll_r, th_r, 0, se_all=se_r)
    # profile_ci 已返回原空间（R0 单位），无需再 exp
    return (float(lo) if lo is not None else None,
            float(hi) if hi is not None else None)


def in_ci(x, ci):
    return ci is not None and ci[0] is not None and ci[1] is not None \
        and ci[0] <= x <= ci[1]


def gillespie_daily(N_, beta, gamma, I0, T, seed=None):
    """按 CTMC 定义（Gillespie 事件模拟）生成轨迹并按天汇总 (y_t, K_t)。

    用于实验 I 的误设检验：数据来自真实 CTMC（连续时间），
    而似然用 Δt=1 的链二项近似——二者之间的差异即模型误设。
    """
    rng = np.random.default_rng(seed)
    S, I = int(N_ - I0), int(I0)
    ys = np.zeros(T, dtype=np.int64)
    Ks = np.zeros(T, dtype=np.int64)
    t = 0.0
    while t < T and I > 0:
        lam = beta * S * I / N_
        mu = gamma * I
        a = lam + mu
        if a <= 0:
            break
        t_new = t + rng.exponential(1.0 / a)
        if t_new >= T:
            break
        if rng.random() < lam / a:
            S -= 1
            I += 1
            ys[int(t_new)] += 1
        else:
            I -= 1
            Ks[int(t_new)] += 1
        t = t_new
    return dict(y=ys, K=Ks, final_size=int(ys.sum()))


def abc_r0(obs_stats, sim_fn, prior_fn, n_sims=600, keep_frac=0.04, seed=0):
    th, _ = si.abc_estimate(obs_stats, sim_fn, prior_fn, n_sims, keep_frac,
                            seed=seed)
    r0s = th[:, 0] / th[:, 1]
    return dict(est=float(np.median(r0s)),
                ci=(float(np.quantile(r0s, 0.025)),
                    float(np.quantile(r0s, 0.975))),
                n=len(r0s))


def mcmc_r0(logpost, x0, n_iter=1500, tune=500, seed=0):
    mc = si.mh_sample(logpost, np.asarray(x0, dtype=float), n_iter,
                      step=0.2, tune=tune, seed=seed)
    chain = mc["chain"][tune:]
    r0 = np.exp(chain[:, 0] - chain[:, 1])
    return dict(est=float(np.median(r0)),
                ci=(float(np.quantile(r0, 0.025)),
                    float(np.quantile(r0, 0.975))),
                accept=float(mc["accept_rate"]))


def prior_wide():
    """β ~ U(0.4, 4.0), γ ~ U(0.15, 1.2)（覆盖 R0 真值 1.5–4 的先验）。"""
    rng = np.random.default_rng()
    return float(rng.uniform(0.4, 4.0)), float(rng.uniform(0.15, 1.2))


def stats_fn(b, g, s, T, N_, I0):
    e = si.simulate_episode(N_, b, g, I0, T, seed=s)
    return np.array([e["final_size"] / N_, e["peak"] / N_, e["peak_day"] / T])


def filtered_S(loga, lo):
    """由滤波 log 概率（未归一）得到 S 的分布（返回 p, lo）。"""
    loga = np.asarray(loga, dtype=float)
    mx = float(np.max(loga))
    if not np.isfinite(mx):
        return None
    p = np.exp(loga - mx)
    return p / p.sum()


def forward_I(N_, S0, I0, beta, gamma, T, seed):
    """从 (S0, I0) 出发的 Δt=1 链二项前向轨迹（返回每日末 I）。"""
    rng = np.random.default_rng(seed)
    S, I = int(S0), int(I0)
    p_rec = 1.0 - np.exp(-gamma)
    out = np.empty(T, dtype=np.int64)
    for t in range(T):
        p_inf = 1.0 - np.exp(-beta * I / N_) if I > 0 else 0.0
        K = int(rng.binomial(I, p_rec))
        y = int(rng.binomial(S, p_inf))
        S -= y
        I += y - K
        out[t] = I
    return out


# ----------------------------------------------------------------------
# 实验 G：MLE 抽样性质
# ----------------------------------------------------------------------

def exp_G():
    print("\n===== 实验 G：MLE 抽样性质（合成完整数据，条件化暴发） =====",
          flush=True)
    T, M = 30, 400
    rows, ests = [], dict(beta=[], gamma=[], R0=[])
    for m in range(M):
        ep = sim_conditional(N, BETA_BASE, GAMMA, I0_BASE, T, CUTOFF,
                             SEED + m, "final_size", CUTOFF)
        nll = lambda th, e=ep: -si.loglik_complete(
            e["y"], e["K"], N, np.exp(th[0]), np.exp(th[1]), I0_BASE)
        r = si.fit_mle(nll)
        b, g = np.exp(r["theta"])
        r0 = b / g
        ests["beta"].append(b)
        ests["gamma"].append(g)
        ests["R0"].append(r0)
        rows.append(dict(dataset=m, final_size=ep["final_size"],
                         beta_hat=round(b, 4), gamma_hat=round(g, 4),
                         R0_hat=round(r0, 4),
                         se_logbeta=round(r["se"][0], 5),
                         se_loggamma=round(r["se"][1], 5),
                         cov_logbg=round(float(r["cov"][0, 1]), 6)))
        if (m + 1) % 100 == 0:
            print(f"  {m + 1}/{M} 完成", flush=True)
    write_csv(rows, "expG_mle_sampling.csv")

    summ = []
    for name, arr, truth in [("beta", ests["beta"], BETA_BASE),
                             ("gamma", ests["gamma"], GAMMA),
                             ("R0", ests["R0"], BETA_BASE / GAMMA)]:
        a = np.asarray(arr)
        summ.append(dict(param=name, truth=truth,
                         mean=round(a.mean(), 4), sd=round(a.std(ddof=1), 4),
                         bias=round(a.mean() - truth, 4),
                         rmse=round(np.sqrt(np.mean((a - truth) ** 2)), 4)))
    # SE 校准（z 分数）
    zb = (np.log(np.asarray(ests["beta"]) / BETA_BASE)
          / np.asarray([r["se_logbeta"] for r in rows]))
    zg = (np.log(np.asarray(ests["gamma"]) / GAMMA)
          / np.asarray([r["se_loggamma"] for r in rows]))
    summ.append(dict(param="z_logbeta", truth=0, mean=round(zb.mean(), 3),
                     sd=round(zb.std(ddof=1), 3), bias=0, rmse=0))
    summ.append(dict(param="z_loggamma", truth=0, mean=round(zg.mean(), 3),
                     sd=round(zg.std(ddof=1), 3), bias=0, rmse=0))
    write_csv(summ, "expG_summary.csv")
    print("  β̂: 均值 %.4f (SD %.4f) vs 真值 %.1f | γ̂: 均值 %.4f vs %.1f"
          % (np.mean(ests["beta"]), np.std(ests["beta"]), BETA_BASE,
             np.mean(ests["gamma"]), GAMMA), flush=True)
    print("  z 分数（SE 校准）: logβ 均值 %.2f SD %.2f | logγ 均值 %.2f SD %.2f"
          % (zb.mean(), zb.std(), zg.mean(), zg.std()), flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, arr, truth, name in [
            (axes[0], ests["beta"], BETA_BASE, r"$\hat{\beta}$"),
            (axes[1], ests["gamma"], GAMMA, r"$\hat{\gamma}$"),
            (axes[2], ests["R0"], BETA_BASE / GAMMA, r"$\hat{R}_0$")]:
        a = np.asarray(arr)
        ax.hist(a, bins=36, color="#4daf4a", alpha=0.85)
        ax.axvline(truth, color="red", ls="--", lw=1.8,
                   label=f"真值 {truth:g}")
        ax.axvline(a.mean(), color="blue", ls=":", lw=1.8,
                   label=f"均值 {a.mean():.3f}")
        ax.set(xlabel=name, ylabel="频数", title=f"{name} 的抽样分布")
        ax.legend(fontsize=8)
    fig.suptitle(f"实验 G：MLE 抽样性质（N={N}, β={BETA_BASE}, γ={GAMMA}, "
                 f"$I_0$={I0_BASE}, T={T}, {M} 个数据集，条件化最终规模≥{CUTOFF}）",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "figG_mle_sampling.png")

    # QQ-plot：z 分数的正态性定量检验（直方图的主观性补充）
    se_b = np.asarray([r["se_logbeta"] for r in rows])
    se_g = np.asarray([r["se_loggamma"] for r in rows])
    cov_bg = np.asarray([r["cov_logbg"] for r in rows])
    zb = np.log(np.asarray(ests["beta"]) / BETA_BASE) / se_b
    zg = np.log(np.asarray(ests["gamma"]) / GAMMA) / se_g
    se_r = np.sqrt(np.clip(se_b ** 2 + se_g ** 2 - 2.0 * cov_bg, 0.0, None))
    zr = np.log(np.asarray(ests["R0"]) / (BETA_BASE / GAMMA)) / se_r
    zs = [("logβ", zb), ("logγ", zg), ("logR0", zr)]
    titles = [r"QQ-plot: $z_{\log\beta}$", r"QQ-plot: $z_{\log\gamma}$",
              r"QQ-plot: $z_{\log R_0}$"]
    fig2, axes2 = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (z, ttl) in zip(axes2, zip([zb, zg, zr], titles)):
        (xq, yq) = stats.probplot(z, dist="norm")[0]
        ax.scatter(xq, yq, s=12, color="#4daf4a", alpha=0.65)
        lo_, hi_ = min(xq.min(), yq.min()), max(xq.max(), yq.max())
        ax.plot([lo_, hi_], [lo_, hi_], "r--", lw=1.5, label="y=x（正态）")
        ax.set(xlabel="理论分位数 N(0,1)", ylabel="样本分位数", title=ttl)
        ax.legend(fontsize=8)
    ps = "，".join(f"{name} {stats.shapiro(z).pvalue:.2f}"
                   for name, z in zs)
    fig2.suptitle(f"实验 G：z 分数的 QQ-plot（{M} 个数据集；Shapiro p: {ps}）",
                  fontsize=12)
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig2, "figG_qq.png")


# ----------------------------------------------------------------------
# 实验 H：估计方法对比（MLE / FP / ABC / MCMC）
# ----------------------------------------------------------------------

def exp_H():
    print("\n===== 实验 H：估计方法对比（MLE/FP/ABC/MCMC，R0=3） =====", flush=True)
    T, M = 40, 200
    R0_TRUE = BETA_BASE / GAMMA
    rows, per = [], dict(MLE=[], FP=[], ABC=[], MCMC=[])

    for m in range(M):
        ep = sim_conditional(N, BETA_BASE, GAMMA, I0_BASE, T, CUTOFF,
                             SEED + 10000 + m, "final_size", CUTOFF)
        # MLE
        t0 = time.time()
        nll = lambda th, e=ep: -si.loglik_complete(
            e["y"], e["K"], N, np.exp(th[0]), np.exp(th[1]), I0_BASE)
        r = si.fit_mle(nll)
        r0_mle, ci_mle = si.r0_delta_ci(r["theta"], r["cov"])
        per["MLE"].append(dict(est=r0_mle, ci=ci_mle,
                               time=time.time() - t0))
        # FP（最终规模法，只用最终攻击率）
        t0 = time.time()
        z = (ep["final_size"] + I0_BASE) / N
        fp = si.fp_estimate(z, N)
        per["FP"].append(dict(est=fp["R0"], ci=fp["ci"],
                              time=time.time() - t0))
        # ABC
        t0 = time.time()
        obs_stats = np.array([ep["final_size"] / N, ep["peak"] / N,
                              ep["peak_day"] / T])
        abc = abc_r0(obs_stats,
                     lambda b, g, s: stats_fn(b, g, s, T, N, I0_BASE),
                     prior_wide, n_sims=600, keep_frac=0.04, seed=m)
        per["ABC"].append(dict(est=abc["est"], ci=abc["ci"],
                               time=time.time() - t0))
        # MCMC（完整数据 logpost + 弱先验）
        t0 = time.time()
        logpost = lambda th, e=ep: (
            si.loglik_complete(e["y"], e["K"], N, np.exp(th[0]),
                               np.exp(th[1]), I0_BASE)
            - 0.5 * (th[0] ** 2 + th[1] ** 2) / 1.5 ** 2
            if np.all(np.isfinite(th)) else -np.inf)
        mc = mcmc_r0(logpost, np.log([BETA_BASE, GAMMA]),
                     n_iter=1500, tune=500, seed=m)
        per["MCMC"].append(dict(est=mc["est"], ci=mc["ci"],
                                time=time.time() - t0))

        for meth in ("MLE", "FP", "ABC", "MCMC"):
            d = per[meth][-1]
            rows.append(dict(dataset=m, method=meth, R0_est=round(d["est"], 4),
                             ci_lo=round(d["ci"][0], 4),
                             ci_hi=round(d["ci"][1], 4),
                             time_s=round(d["time"], 3)))
        if (m + 1) % 50 == 0:
            print(f"  {m + 1}/{M} 完成", flush=True)
    write_csv(rows, "expH_method_comparison.csv")

    summ = []
    for meth in ("MLE", "FP", "ABC", "MCMC"):
        ests = np.asarray([d["est"] for d in per[meth]])
        cov = np.mean([in_ci(R0_TRUE, d["ci"]) for d in per[meth]])
        width = np.median([d["ci"][1] - d["ci"][0] for d in per[meth]])
        summ.append(dict(method=meth,
                         bias=round(ests.mean() - R0_TRUE, 4),
                         rmse=round(np.sqrt(np.mean((ests - R0_TRUE) ** 2)), 4),
                         coverage=round(cov, 4),
                         median_width=round(width, 4),
                         mean_time_s=round(np.mean([d["time"] for d in per[meth]]), 3)))
        print(f"  {meth}: 偏差 {ests.mean()-R0_TRUE:+.3f}, RMSE "
              f"{np.sqrt(np.mean((ests-R0_TRUE)**2)):.3f}, 覆盖率 {cov:.2%}, "
              f"中位宽度 {width:.2f}", flush=True)
    write_csv(summ, "expH_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    data = [np.asarray([d["est"] for d in per[m]]) for m in ("MLE", "FP", "ABC", "MCMC")]
    bp = axes[0].boxplot(data, tick_labels=["MLE", "FP", "ABC", "MCMC"],
                         patch_artist=True)
    for patch, c in zip(bp["boxes"], ["#4daf4a", "#377eb8", "#ff7f00", "#e41a1c"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    axes[0].axhline(R0_TRUE, color="black", ls="--", lw=1.6, label=f"真值 {R0_TRUE:g}")
    axes[0].set(ylabel=r"$\hat{R}_0$", title=f"各方法 $R_0$ 估计分布（{M} 个数据集）")
    axes[0].legend(fontsize=8)

    meths = [s["method"] for s in summ]
    x = np.arange(len(meths))
    w = 0.38
    axes[1].bar(x - w / 2, [abs(s["bias"]) for s in summ], w,
                label="|偏差|", color="#fc8d62")
    axes[1].bar(x + w / 2, [s["rmse"] for s in summ], w,
                label="RMSE", color="#8da0cb")
    axes[1].set_xticks(x, meths)
    axes[1].set(ylabel="", title="估计精度对比")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"实验 H：估计方法对比（N={N}, $R_0$={R0_TRUE:g}, $I_0$={I0_BASE}, "
                 f"T={T}, {M} 个数据集，条件化最终规模≥{CUTOFF}）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "figH_methods.png")


# ----------------------------------------------------------------------
# 实验 I：置信区间覆盖率验证
# ----------------------------------------------------------------------

def exp_I():
    print("\n===== 实验 I：置信区间覆盖率验证 =====", flush=True)
    T, M = 30, 150
    R0s = [1.5, 2.0, 3.0, 4.0]
    types = ["Wald-R0", "profile-R0", "FP-delta", "ABC", "MCMC",
             "Wald-beta", "Wald-gamma"]
    cov_dict = {(r0, t): dict(covered=[], widths=[]) for r0 in R0s for t in types}

    # 断点续跑：跳过 partial CSV 中已完成的 R0 组，并把其聚合值载回
    done_r0s, loaded_agg = set(), {}
    partial_path = os.path.join(HERE, "results", "expI_coverage_partial.csv")
    if os.path.exists(partial_path):
        with open(partial_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["ci_type"] not in types:
                    continue
                key = (float(row["R0"]), row["ci_type"])
                loaded_agg[key] = dict(coverage=float(row["coverage"]),
                                       median_width=float(row["median_width"]),
                                       n=int(row["n"]))
        for r0 in R0s:
            if all((r0, t) in loaded_agg for t in types):
                done_r0s.add(r0)
    if done_r0s:
        print(f"  检测到已完成 R0 组: {sorted(done_r0s)}，跳过重算", flush=True)

    for R0t in R0s:
        if R0t in done_r0s:
            continue
        beta_t = R0t * GAMMA
        for m in range(M):
            ep = sim_conditional(N, beta_t, GAMMA, I0_BASE, T, CUTOFF,
                                 SEED + 30000 + int(R0t * 100) + m,
                                 "final_size", CUTOFF)
            nll = lambda th, e=ep: -si.loglik_complete(
                e["y"], e["K"], N, np.exp(th[0]), np.exp(th[1]), I0_BASE)
            r = si.fit_mle(nll)
            # Wald（log 空间回代；R0 用 delta 法）
            ci_b = si.wald_ci(r["theta"][0], r["se"][0])
            ci_g = si.wald_ci(r["theta"][1], r["se"][1])
            r0_hat, ci_r0 = si.r0_delta_ci(r["theta"], r["cov"])
            d = cov_dict[(R0t, "Wald-R0")]
            d["covered"].append(in_ci(R0t, ci_r0))
            d["widths"].append(ci_r0[1] - ci_r0[0])
            d = cov_dict[(R0t, "Wald-beta")]
            d["covered"].append(in_ci(beta_t, ci_b))
            d["widths"].append(ci_b[1] - ci_b[0])
            d = cov_dict[(R0t, "Wald-gamma")]
            d["covered"].append(in_ci(GAMMA, ci_g))
            d["widths"].append(ci_g[1] - ci_g[0])
            # profile（R0 重参数化）
            ci_p = profile_r0(nll, r["theta"])
            d = cov_dict[(R0t, "profile-R0")]
            d["covered"].append(in_ci(R0t, ci_p))
            d["widths"].append((ci_p[1] - ci_p[0]) if ci_p[0] is not None
                               else np.nan)
            # FP
            z = (ep["final_size"] + I0_BASE) / N
            fp = si.fp_estimate(z, N)
            d = cov_dict[(R0t, "FP-delta")]
            d["covered"].append(in_ci(R0t, fp["ci"]))
            d["widths"].append(fp["ci"][1] - fp["ci"][0])
            # ABC
            obs_stats = np.array([ep["final_size"] / N, ep["peak"] / N,
                                  ep["peak_day"] / T])
            abc = abc_r0(obs_stats,
                         lambda b, g, s: stats_fn(b, g, s, T, N, I0_BASE),
                         prior_wide, n_sims=600, keep_frac=0.04, seed=m)
            d = cov_dict[(R0t, "ABC")]
            d["covered"].append(in_ci(R0t, abc["ci"]))
            d["widths"].append(abc["ci"][1] - abc["ci"][0])
            # MCMC
            logpost = lambda th, e=ep: (
                si.loglik_complete(e["y"], e["K"], N, np.exp(th[0]),
                                   np.exp(th[1]), I0_BASE)
                - 0.5 * (th[0] ** 2 + th[1] ** 2) / 1.5 ** 2
                if np.all(np.isfinite(th)) else -np.inf)
            mc = mcmc_r0(logpost, np.log([beta_t, GAMMA]),
                         n_iter=1500, tune=500, seed=m)
            d = cov_dict[(R0t, "MCMC")]
            d["covered"].append(in_ci(R0t, mc["ci"]))
            d["widths"].append(mc["ci"][1] - mc["ci"][0])
        print(f"  R0={R0t} 完成（{M} 数据集）", flush=True)
        # 增量落盘：每组 R0 完成后立即写出当前累计结果（防中途崩溃丢数据）
        partial = []
        for r0 in R0s:
            for t in types:
                d = cov_dict[(r0, t)]
                if not d["covered"]:
                    continue
                partial.append(dict(R0=r0, ci_type=t,
                                    coverage=round(np.mean(d["covered"]), 4),
                                    median_width=round(np.nanmedian(d["widths"]), 4),
                                    n=len(d["covered"])))
        write_csv(partial, "expI_coverage_partial.csv")

    cov_rows = []
    for r0 in R0s:
        for t in types:
            d = cov_dict[(r0, t)]
            if not d["covered"] and (r0, t) in loaded_agg:
                a = loaded_agg[(r0, t)]
                cov_rows.append(dict(R0=r0, ci_type=t, coverage=a["coverage"],
                                     median_width=a["median_width"], n=a["n"]))
                continue
            cov_rows.append(dict(R0=r0, ci_type=t,
                                 coverage=round(np.mean(d["covered"]), 4),
                                 median_width=round(np.nanmedian(d["widths"]), 4),
                                 n=len(d["covered"])))
    write_csv(cov_rows, "expI_coverage.csv")

    # ---- I-1：bootstrap 子实验（R0=3，M=40，B=80） ----
    print("  bootstrap 子实验（R0=3, M=40, B=80）...", flush=True)
    R0t = 3.0
    beta_t = R0t * GAMMA
    M_b, B_b = 40, 80
    covered, widths = [], []
    for m in range(M_b):
        ep = sim_conditional(N, beta_t, GAMMA, I0_BASE, T, CUTOFF,
                             SEED + 50000 + m, "final_size", CUTOFF)
        nll = lambda th, e=ep: -si.loglik_complete(
            e["y"], e["K"], N, np.exp(th[0]), np.exp(th[1]), I0_BASE)
        r = si.fit_mle(nll)
        x0 = r["theta"]

        def sim_b(seed):
            th = x0
            e = si.simulate_episode(N, np.exp(th[0]), np.exp(th[1]),
                                    I0_BASE, T, seed=seed)
            return e

        def fit_b(data):
            nll_b = lambda th: -si.loglik_complete(
                data["y"], data["K"], N, np.exp(th[0]), np.exp(th[1]), I0_BASE)
            b = fit_quick(nll_b, x0)
            return [b[0], b[1], b[0] / b[1]]

        lo, hi = si.bootstrap_ci(fit_b, sim_b, B_b, level=0.95,
                                 cond_fn=lambda e: e["final_size"] >= CUTOFF,
                                 max_tries=200, seed=SEED + 60000 + m)
        ci = (lo[2], hi[2])
        covered.append(in_ci(R0t, ci))
        widths.append(ci[1] - ci[0])
        if (m + 1) % 10 == 0:
            print(f"    {m + 1}/{M_b} 完成", flush=True)
    cov_rows.append(dict(R0=3.0, ci_type="bootstrap",
                         coverage=round(np.mean(covered), 4),
                         median_width=round(np.median(widths), 4),
                         n=len(covered)))
    write_csv(cov_rows, "expI_coverage.csv")

    # ---- I-2：学校机制（HMM）子实验 ----
    print("  学校机制 HMM 子实验（R0=3, I0=1, T=14, M=40, 条件化峰值≥50）...",
          flush=True)
    M_s, T_s = 40, 14
    covered_b, covered_g, covered_r0 = [], [], []
    widths_b, widths_g, widths_r0 = [], [], []
    for m in range(M_s):
        ep = sim_conditional(N, beta_t, GAMMA, 1, T_s, 50, SEED + 70000 + m,
                             "peak", 50)
        nll = lambda th, e=ep: -si.loglik_school(e["I"], N, np.exp(th[0]),
                                                 np.exp(th[1]), 1)
        r = si.fit_mle(nll, starts=((np.log(beta_t), np.log(GAMMA)),))
        ci_b = si.wald_ci(r["theta"][0], r["se"][0])
        ci_g = si.wald_ci(r["theta"][1], r["se"][1])
        _, ci_r0 = si.r0_delta_ci(r["theta"], r["cov"])
        covered_b.append(in_ci(beta_t, ci_b))
        covered_g.append(in_ci(GAMMA, ci_g))
        covered_r0.append(in_ci(R0t, ci_r0))
        widths_b.append(ci_b[1] - ci_b[0])
        widths_g.append(ci_g[1] - ci_g[0])
        widths_r0.append(ci_r0[1] - ci_r0[0])
        if (m + 1) % 10 == 0:
            print(f"    {m + 1}/{M_s} 完成", flush=True)
    school_rows = [
        dict(target="beta", coverage=round(np.mean(covered_b), 4),
             median_width=round(np.median(widths_b), 4)),
        dict(target="gamma", coverage=round(np.mean(covered_g), 4),
             median_width=round(np.median(widths_g), 4)),
        dict(target="R0", coverage=round(np.mean(covered_r0), 4),
             median_width=round(np.median(widths_r0), 4)),
    ]
    write_csv(school_rows, "expI_school_coverage.csv")
    print(f"  学校机制 Wald 覆盖率: β {np.mean(covered_b):.2%}, "
          f"γ {np.mean(covered_g):.2%}, R0 {np.mean(covered_r0):.2%}",
          flush=True)

    # ---- I-3：Gillespie 误设子实验 ----
    print("  Gillespie 误设子实验（数据来自 CTMC，似然用链二项）...", flush=True)
    M_g = 100
    covered_gil, covered_gil_r0 = [], []
    for m in range(M_g):
        ep = gillespie_daily(N, beta_t, GAMMA, I0_BASE, T, seed=SEED + 80000 + m)
        if ep["final_size"] < CUTOFF:
            continue
        nll = lambda th, e=ep: -si.loglik_complete(
            e["y"], e["K"], N, np.exp(th[0]), np.exp(th[1]), I0_BASE)
        try:
            r = si.fit_mle(nll)
        except RuntimeError:
            continue
        ci_b = si.wald_ci(r["theta"][0], r["se"][0])
        _, ci_r0 = si.r0_delta_ci(r["theta"], r["cov"])
        covered_gil.append(in_ci(beta_t, ci_b))
        covered_gil_r0.append(in_ci(R0t, ci_r0))
    gil_rows = [dict(target="beta（Gillespie 数据）",
                     coverage=round(np.mean(covered_gil), 4), median_width=0),
                dict(target="R0（Gillespie 数据）",
                     coverage=round(np.mean(covered_gil_r0), 4),
                     median_width=0)]
    write_csv(gil_rows, "expI_gillespie_coverage.csv")
    print(f"  Gillespie 数据下链二项 Wald 覆盖率: β {np.mean(covered_gil):.2%}, "
          f"R0 {np.mean(covered_gil_r0):.2%}（有效样本 {len(covered_gil)}）",
          flush=True)

    # ---- 汇总图：各 CI 类型 × 各 R0 的覆盖率 ----
    fig, ax = plt.subplots(figsize=(11, 5.2))
    main_types = ["Wald-R0", "profile-R0", "FP-delta", "ABC", "MCMC",
                  "bootstrap"]
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(R0s)))
    n_grp = len(main_types)
    w = 0.8 / len(R0s)
    for gi, t in enumerate(main_types):
        for ri, r0 in enumerate(R0s):
            hit = [r for r in cov_rows if r["ci_type"] == t and r["R0"] == r0]
            if not hit:
                continue
            cov = hit[0]["coverage"]
            n_i = hit[0]["n"]
            se_c = np.sqrt(cov * (1 - cov) / max(n_i, 1))
            x = gi + (ri - (len(R0s) - 1) / 2) * w
            ax.bar(x, cov, w * 0.92, color=colors[ri], alpha=0.88,
                   label=f"$R_0$={r0}" if gi == 0 else None)
            ax.errorbar(x, cov, yerr=1.96 * se_c, fmt="none",
                        ecolor="black", capsize=3, lw=0.9)
    ax.axhline(0.95, color="red", ls="--", lw=1.6, label="名义水平 95%")
    ax.set_xticks(range(n_grp), main_types)
    ax.set(ylabel="覆盖率", ylim=(0, 1.06),
           title=f"实验 I：95% 区间覆盖率（每组 {M} 数据集；"
                 f"bootstrap 仅 $R_0$=3, {M_b} 数据集）")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_fig(fig, "figI_coverage.png")


# ----------------------------------------------------------------------
# 实验 J：流感 1978 真实数据拟合
# ----------------------------------------------------------------------

def exp_J():
    print("\n===== 实验 J：英国寄宿学校流感 1978（HMM 精确似然） =====", flush=True)
    # 读数据：in_bed 观测（t=1..14），I0=1（t=0 引入的首例，未观测）
    with open(os.path.join(HERE, "data", "flu1978.csv"),
              encoding="utf-8-sig") as f:
        rows_in = list(csv.DictReader(f))
    I_obs = np.asarray([int(r["in_bed"]) for r in rows_in], dtype=np.int64)
    dates = [r["date"] for r in rows_in]
    T = len(I_obs)
    print(f"  观测 {T} 天: {list(I_obs)}", flush=True)

    # 主似然：全状态空间（只利用观测在床序列本身的信息）
    nll = lambda th: -si.loglik_school(I_obs, N, np.exp(th[0]),
                                       np.exp(th[1]), 1)
    t0 = time.time()
    res = si.fit_mle(nll, starts=((np.log(1.5), np.log(0.5)),
                                  (np.log(2.0), np.log(0.6)),
                                  (np.log(3.0), np.log(1.0))))
    print(f"  HMM-MLE（3 起点，全状态空间）: β̂={np.exp(res['theta'][0]):.4f}, "
          f"γ̂={np.exp(res['theta'][1]):.4f}, R̂0={r0_from_theta(res['theta']):.4f}, "
          f"nll={res['nll']:.3f}（{time.time()-t0:.0f}s）", flush=True)
    # 敏感性对照：把最终规模 512 硬性并入似然（S 下界 251）会显著改变 MLE，
    # 说明该截断不是"纯计算捷径"——它等价于条件化"最终感染 ≤ 512"。
    # 因此主分析用全状态空间，512 只用于 FP 方法与事后攻击率核对。
    s_lower = 763 - 512
    nll_t = lambda th: -si.loglik_school(I_obs, N, np.exp(th[0]),
                                         np.exp(th[1]), 1, s_lower=s_lower)
    res_t = si.fit_mle(nll_t, starts=(res["theta"],))
    print(f"  敏感性对照（条件化最终感染≤512）: β̂={np.exp(res_t['theta'][0]):.4f}, "
          f"γ̂={np.exp(res_t['theta'][1]):.4f}, "
          f"R̂0={r0_from_theta(res_t['theta']):.4f}（明显偏离主拟合）", flush=True)

    b_hat, g_hat = np.exp(res["theta"])
    r0_hat = b_hat / g_hat
    ci_b = si.wald_ci(res["theta"][0], res["se"][0])
    ci_g = si.wald_ci(res["theta"][1], res["se"][1])
    _, ci_r0_delta = si.r0_delta_ci(res["theta"], res["cov"])
    fp = si.fp_estimate(512 / 763, 763)

    sum_rows = [
        dict(quantity="beta", method="HMM-MLE", est=round(b_hat, 4),
             lo=round(ci_b[0], 4), hi=round(ci_b[1], 4),
             note="Wald（log 空间）"),
        dict(quantity="gamma", method="HMM-MLE", est=round(g_hat, 4),
             lo=round(ci_g[0], 4), hi=round(ci_g[1], 4),
             note="Wald（log 空间）"),
        dict(quantity="R0", method="HMM-MLE delta", est=round(r0_hat, 4),
             lo=round(ci_r0_delta[0], 4), hi=round(ci_r0_delta[1], 4),
             note="delta 法"),
        dict(quantity="R0", method="FP（最终规模 512/763）",
             est=round(fp["R0"], 4), lo=round(fp["ci"][0], 4),
             hi=round(fp["ci"][1], 4), note="delta 法"),
    ]
    write_csv(sum_rows, "expJ_fit_summary.csv")

    # profile 似然区间（β、γ、R0）
    print("  profile 似然区间（β/γ/R0）...", flush=True)
    t0 = time.time()
    p_b = si.profile_ci(nll, res["theta"], 0, se_all=res["se"])
    p_g = si.profile_ci(nll, res["theta"], 1, se_all=res["se"])
    p_r0 = profile_r0(nll, res["theta"])
    print(f"  profile: β [{p_b[0]:.3f}, {p_b[1]:.3f}], "
          f"γ [{p_g[0]:.3f}, {p_g[1]:.3f}], "
          f"R0 [{p_r0[0]:.3f}, {p_r0[1]:.3f}]（{time.time()-t0:.0f}s）",
          flush=True)
    sum_rows.extend([
        dict(quantity="beta", method="profile", est=round(b_hat, 4),
             lo=round(p_b[0], 4), hi=round(p_b[1], 4), note="profile 似然"),
        dict(quantity="gamma", method="profile", est=round(g_hat, 4),
             lo=round(p_g[0], 4), hi=round(p_g[1], 4), note="profile 似然"),
        dict(quantity="R0", method="profile", est=round(r0_hat, 4),
             lo=round(p_r0[0], 4), hi=round(p_r0[1], 4), note="profile 似然"),
    ])

    # bootstrap（参数 bootstrap，条件化峰值≥50）
    print("  bootstrap（B=100，条件化峰值≥50）...", flush=True)
    t0 = time.time()

    def sim_b(seed):
        e = si.simulate_episode(N, b_hat, g_hat, 1, T, seed=seed)
        return e

    def fit_b(data):
        nll_b = lambda th: -si.loglik_school(data["I"], N, np.exp(th[0]),
                                             np.exp(th[1]), 1)
        b = fit_quick(nll_b, res["theta"])
        if b[1] < 0.02 or b[0] / b[1] > 100.0:   # 剔除退化拟合
            raise RuntimeError("退化拟合")
        return [b[0], b[1], b[0] / b[1]]

    lo, hi = si.bootstrap_ci(fit_b, sim_b, 100, level=0.95,
                             cond_fn=lambda e: e["peak"] >= 50,
                             max_tries=200, seed=SEED)
    print(f"  bootstrap 95%: β [{lo[0]:.3f}, {hi[0]:.3f}], "
          f"γ [{lo[1]:.3f}, {hi[1]:.3f}], R0 [{lo[2]:.3f}, {hi[2]:.3f}]"
          f"（{time.time()-t0:.0f}s）", flush=True)
    sum_rows.extend([
        dict(quantity="beta", method="bootstrap", est=round(b_hat, 4),
             lo=round(lo[0], 4), hi=round(hi[0], 4), note="B=100 参数 bootstrap"),
        dict(quantity="gamma", method="bootstrap", est=round(g_hat, 4),
             lo=round(lo[1], 4), hi=round(hi[1], 4), note="B=100 参数 bootstrap"),
        dict(quantity="R0", method="bootstrap", est=round(r0_hat, 4),
             lo=round(lo[2], 4), hi=round(hi[2], 4), note="B=100 参数 bootstrap"),
    ])

    # ABC 后验
    print("  ABC 后验（n=5000, 保留 2%）...", flush=True)
    obs_stats = np.array([512 / 763, 298 / 763, 6 / 14.0])
    abc = abc_r0(obs_stats,
                 lambda b, g, s: stats_fn(b, g, s, 14, N, 1),
                 prior_wide, n_sims=5000, keep_frac=0.02, seed=SEED)
    print(f"  ABC: R0 中位数 {abc['est']:.3f}, 95% 区间 "
          f"[{abc['ci'][0]:.3f}, {abc['ci'][1]:.3f}]", flush=True)

    # MCMC 后验（HMM logpost + 弱先验）
    print("  MCMC 后验（8000 次迭代，HMM logpost）...", flush=True)
    t0 = time.time()

    def logpost(th):
        th = np.asarray(th, dtype=float)
        lp = si.loglik_school(I_obs, N, np.exp(th[0]), np.exp(th[1]), 1)
        if not np.isfinite(lp):
            return -np.inf
        return lp - 0.5 * (th[0] ** 2 + th[1] ** 2) / 1.5 ** 2

    mc = si.mh_sample(logpost, res["theta"], n_iter=8000, tune=3000,
                      step=0.12, seed=SEED)
    chain = mc["chain"][3000:]
    r0_mc = np.exp(chain[:, 0] - chain[:, 1])
    print(f"  MCMC: R0 中位数 {np.median(r0_mc):.3f}, 95% 可信区间 "
          f"[{np.quantile(r0_mc, 0.025):.3f}, {np.quantile(r0_mc, 0.975):.3f}], "
          f"接受率 {mc['accept_rate']:.2f}（{time.time()-t0:.0f}s）", flush=True)
    sum_rows.append(dict(quantity="R0", method="ABC", est=round(abc["est"], 4),
                         lo=round(abc["ci"][0], 4), hi=round(abc["ci"][1], 4),
                         note="百分位可信区间"))
    sum_rows.append(dict(quantity="R0", method="MCMC",
                         est=round(float(np.median(r0_mc)), 4),
                         lo=round(float(np.quantile(r0_mc, 0.025)), 4),
                         hi=round(float(np.quantile(r0_mc, 0.975)), 4),
                         note="百分位可信区间"))
    write_csv(sum_rows, "expJ_fit_summary.csv")

    # P(暴发 | 前 k 天数据)：MAP 拟合 + 滤波状态初始化 + 前向模拟
    print("  P(暴发|前 k 天数据)（k=3,5,7,10）...", flush=True)
    prob_rows = []
    for k in (3, 5, 7, 10):
        I_k = I_obs[:k]
        best = None
        for x0 in ((np.log(1.2), np.log(0.5)), (np.log(1.8), np.log(0.4))):
            lp_k = lambda th: (
                si.loglik_school(I_k, N, np.exp(th[0]), np.exp(th[1]), 1)
                - 0.5 * (th[0] ** 2 + th[1] ** 2) / 1.5 ** 2)
            try:
                r_k = minimize(lambda th: -lp_k(th), np.asarray(x0, float),
                               method="Nelder-Mead",
                               options=dict(xatol=1e-5, fatol=1e-7,
                                            maxiter=800))
                if best is None or r_k.fun < best.fun:
                    best = r_k
            except Exception:
                continue
        if best is None or not np.isfinite(best.fun):
            print(f"    k={k}: 拟合失败", flush=True)
            continue
        th_k = best.x
        b_k, g_k = np.exp(th_k)
        _, states = si.loglik_school(I_k, N, b_k, g_k, 1, return_states=True)
        pS = filtered_S(states[k], 0)
        if pS is None:
            print(f"    k={k}: 滤波分布为空", flush=True)
            continue
        n_sims = 2000
        rng = np.random.default_rng(SEED + k)
        p_rec = 1.0 - np.exp(-g_k)
        finals = np.empty(n_sims)
        for s in range(n_sims):
            S_k = int(rng.choice(len(pS), p=pS))
            S, I = S_k, int(I_k[-1])
            for _ in range(30):          # 前推 30 天直至疫情结束
                if I <= 0:
                    break
                p_inf = 1.0 - np.exp(-b_k * I / N)
                K = int(rng.binomial(I, p_rec))
                y = int(rng.binomial(S, p_inf))
                S -= y
                I += y - K
            finals[s] = N - S            # 总感染 = N - 最终易感数
        p_out = float(np.mean(finals >= CUTOFF))
        prob_rows.append(dict(k=k, beta_map=round(b_k, 4),
                              gamma_map=round(g_k, 4),
                              R0_map=round(b_k / g_k, 4),
                              p_outbreak=round(p_out, 4),
                              n_sims=n_sims))
        print(f"    k={k}: β̂={b_k:.3f}, γ̂={g_k:.3f}, "
              f"P(暴发)={p_out:.3f}", flush=True)
    write_csv(prob_rows, "expJ_outbreak_prob.csv")

    # 隐含攻击率核对：理论最终规模 vs 观测 512
    fs_theory, _ = si.final_size_theory(N, b_hat, g_hat)
    sims_full = np.empty(10000)
    for s in range(10000):
        sims_full[s] = (si.simulate_episode(N, b_hat, g_hat, 1, 40,
                                            seed=SEED + 95000 + s)["final_size"]
                        + 1)
    p_512 = float(np.mean(sims_full >= 512))
    major = sims_full[sims_full >= CUTOFF]
    print(f"  隐含攻击率核对: 理论最终规模（暴发分支）{fs_theory:.0f} vs 观测 512; "
          f"无条件模拟中 P(最终≥512)={p_512:.3f}, 暴发分支均值 {major.mean():.0f}",
          flush=True)

    # 图 1：观测 + ODE 拟合 + 预测带（条件化在暴发分支：峰值 ≥ 50）
    t_d, S_d, I_d, R_d = si.deterministic_solution(N, b_hat, g_hat, 1, T,
                                                   n_points=T + 1)
    ode_fit = si.fit_ode_lsq(I_obs, N, T)
    n_sims = 2000
    I_pred = np.empty((n_sims, T))
    got = 0
    for s in range(n_sims * 5):
        e = si.simulate_episode(N, b_hat, g_hat, 1, T, seed=SEED + 96000 + s)
        if e["peak"] < 50:
            continue
        I_pred[got] = e["I"]
        got += 1
        if got >= n_sims:
            break
    I_pred = I_pred[:got]
    mean_pred = I_pred.mean(axis=0)
    lo_pred = np.quantile(I_pred, 0.025, axis=0)
    hi_pred = np.quantile(I_pred, 0.975, axis=0)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.fill_between(range(1, T + 1), lo_pred, hi_pred, color="#1f77b4",
                    alpha=0.16,
                    label=f"95% 预测区间（{got} 条暴发分支轨迹）")
    ax.plot(range(1, T + 1), mean_pred, color="#d62728", lw=2.2,
            label="暴发分支均值（HMM-MLE 参数）")
    ax.plot(range(1, T + 1), I_obs, "o-", color="black", lw=2,
            label="观测（在床人数）")
    ax.plot(range(1, T + 1), I_d[1:], color="#2ca02c", ls="--", lw=1.8,
            label="确定性 ODE（同参数）")
    ax.set(xlabel="天数（第 1 天 = 1978-01-22）", ylabel="在床人数",
           title=f"实验 J：流感 1978 拟合（$\\hat{{\\beta}}$={b_hat:.3f}, "
                 f"$\\hat{{\\gamma}}$={g_hat:.3f}, $\\hat{{R}}_0$={r0_hat:.2f}）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_fig(fig, "figJ_fit.png")

    # 图 2：各方法区间/后验对比
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    methods = ["Wald(delta)", "profile", "bootstrap", "ABC", "MCMC"]
    cis = [ci_r0_delta, p_r0, (lo[2], hi[2]), abc["ci"],
           (float(np.quantile(r0_mc, 0.025)), float(np.quantile(r0_mc, 0.975)))]
    ests_pt = [r0_hat, r0_hat, r0_hat, abc["est"], float(np.median(r0_mc))]
    for i, (m, c, pt) in enumerate(zip(methods, cis, ests_pt)):
        # 区间用线段表示：细横线 + 两端竖短须，中点为点估计
        ax.plot([c[0], c[1]], [i, i], color="#377eb8", lw=1.8,
                solid_capstyle="butt", zorder=3)
        ax.plot([c[0], c[0]], [i - 0.18, i + 0.18], color="#377eb8", lw=1.8,
                zorder=3)
        ax.plot([c[1], c[1]], [i - 0.18, i + 0.18], color="#377eb8", lw=1.8,
                zorder=3)
        ax.plot([pt], [i], "o", color="black", ms=5, zorder=4)
    ax.axvline(fp["R0"], color="#ff7f00", ls="--", lw=1.6,
               label=f"FP 估计 {fp['R0']:.3f}")
    ax.set_yticks(range(len(methods)), methods)
    ax.set(xlabel="$R_0$", title="实验 J：$R_0$ 的区间估计与后验对比（名义 95%）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_fig(fig, "figJ_posteriors.png")

    # 图 3：P(暴发 | 前 k 天)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = [r["k"] for r in prob_rows]
    ps = [r["p_outbreak"] for r in prob_rows]
    ax.bar([str(k) for k in ks], ps, color="#4daf4a", alpha=0.85)
    for i, p in enumerate(ps):
        ax.text(i, p + 0.01, f"{p:.2f}", ha="center", fontsize=10)
    ax.set(xlabel="已观测天数 k", ylabel="P(暴发 | 前 k 天数据)",
           ylim=(0, 1.05),
           title="实验 J：随观测累积的暴发概率（实际结局：暴发，最终 512 人）")
    fig.tight_layout()
    save_fig(fig, "figJ_outbreak_prob.png")
    print(f"  ODE LSQ 拟合对照: β={ode_fit['beta']:.3f}, γ={ode_fit['gamma']:.3f}, "
          f"SSE={ode_fit['sse']:.1f}", flush=True)


# ----------------------------------------------------------------------
# 实验 K：样本外预测与 CRPS（确定性 vs 随机）
# ----------------------------------------------------------------------

def exp_K():
    print("\n===== 实验 K：样本外预测与 CRPS（提前 k 天） =====", flush=True)
    T, M = 14, 20
    ks = [5, 7]
    agg = {k: dict(sto=dict(rmse=[], mae=[], cov=[], crps=[]),
                   det=dict(rmse=[], mae=[])) for k in ks}
    rows = []

    for m in range(M):
        ep = sim_conditional(N, BETA_BASE, GAMMA, 1, T, 50, SEED + 110000 + m,
                             "peak", 50)
        I_full = ep["I"]
        for k in ks:
            I_tr = I_full[:k]
            # 随机模型：HMM-MLE + 滤波状态初始化 + 前向系综
            nll_k = lambda th: -si.loglik_school(I_tr, N, np.exp(th[0]),
                                                 np.exp(th[1]), 1)
            r = si.fit_mle(nll_k, starts=((np.log(BETA_BASE), np.log(GAMMA)),))
            b_k, g_k = np.exp(r["theta"])
            _, states = si.loglik_school(I_tr, N, b_k, g_k, 1,
                                         return_states=True)
            pS = filtered_S(states[k], 0)
            n_sims = 2000
            rng = np.random.default_rng(SEED + 120000 + m * 10 + k)
            horizon = T - k
            preds = np.empty((n_sims, horizon), dtype=np.int64)
            for s in range(n_sims):
                S_k = int(rng.choice(len(pS), p=pS))
                preds[s] = forward_I(N, S_k, int(I_tr[-1]), b_k, g_k,
                                     horizon, SEED + 130000 + s)
            obs_fut = I_full[k:]
            mean_p = preds.mean(axis=0)
            rmse = float(np.sqrt(np.mean((mean_p - obs_fut) ** 2)))
            mae = float(np.mean(np.abs(mean_p - obs_fut)))
            cov = float(np.mean((obs_fut >= np.quantile(preds, 0.025, axis=0))
                                & (obs_fut <= np.quantile(preds, 0.975, axis=0))))
            crps = float(np.mean([si.crps_sample(preds[:, j], obs_fut[j])
                                  for j in range(horizon)]))
            agg[k]["sto"]["rmse"].append(rmse)
            agg[k]["sto"]["mae"].append(mae)
            agg[k]["sto"]["cov"].append(cov)
            agg[k]["sto"]["crps"].append(crps)
            # 确定性模型：ODE 最小二乘外推
            ode = si.fit_ode_lsq(I_tr, N, k)
            t_d, S_d, I_d, R_d = si.deterministic_solution(
                N, ode["beta"], ode["gamma"], ode["I0"], T, n_points=T + 1)
            det_pred = I_d[1:]
            rmse_d = float(np.sqrt(np.mean((det_pred[k:] - obs_fut) ** 2)))
            mae_d = float(np.mean(np.abs(det_pred[k:] - obs_fut)))
            agg[k]["det"]["rmse"].append(rmse_d)
            agg[k]["det"]["mae"].append(mae_d)
            rows.append(dict(dataset=m, k=k,
                             sto_rmse=round(rmse, 2), sto_mae=round(mae, 2),
                             sto_coverage=round(cov, 3), sto_crps=round(crps, 2),
                             det_rmse=round(rmse_d, 2), det_mae=round(mae_d, 2)))
        if (m + 1) % 5 == 0:
            print(f"  {m + 1}/{M} 数据集完成", flush=True)
    write_csv(rows, "expK_forecast.csv")

    summ = []
    for k in ks:
        for meth in ("sto", "det"):
            d = agg[k][meth]
            summ.append(dict(k=k, method=("随机模型" if meth == "sto"
                                          else "确定性 ODE"),
                             rmse=round(np.mean(d["rmse"]), 2),
                             mae=round(np.mean(d["mae"]), 2),
                             coverage=round(np.mean(d["cov"]), 3)
                             if meth == "sto" else None,
                             crps=round(np.mean(d["crps"]), 2)
                             if meth == "sto" else None))
    write_csv(summ, "expK_summary.csv")
    for k in ks:
        print(f"  k={k}: 随机 RMSE {np.mean(agg[k]['sto']['rmse']):.1f} vs "
              f"确定 RMSE {np.mean(agg[k]['det']['rmse']):.1f} | 随机 MAE "
              f"{np.mean(agg[k]['sto']['mae']):.1f} vs 确定 MAE "
              f"{np.mean(agg[k]['det']['mae']):.1f} | 覆盖率 "
              f"{np.mean(agg[k]['sto']['cov']):.2%} | CRPS "
              f"{np.mean(agg[k]['sto']['crps']):.1f}", flush=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    x = np.arange(2)
    w = 0.38
    for ax, metric in [(axes[0], "rmse"), (axes[1], "mae")]:
        sto = [np.mean(agg[k]["sto"][metric]) for k in ks]
        det = [np.mean(agg[k]["det"][metric]) for k in ks]
        ax.bar(x - w / 2, sto, w, label="随机模型（预测均值）", color="#4daf4a")
        ax.bar(x + w / 2, det, w, label="确定性 ODE 外推", color="#fc8d62")
        ax.set_xticks(x, [f"k={k}" for k in ks])
        ax.set(ylabel=metric.upper(),
               title=f"{metric.upper()}（20 个数据集的均值）")
        ax.legend(fontsize=8)
    fig.suptitle(f"实验 K：样本外预测对比（N={N}, β={BETA_BASE}, γ={GAMMA}, "
                 f"$I_0$=1, 共 {M} 个合成疫情）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "figK_forecast.png")


# ----------------------------------------------------------------------
# 实验 L：时变 β 与 COVID-19 拓展
# ----------------------------------------------------------------------

def exp_L():
    print("\n===== 实验 L：时变 β 与 COVID-19 拓展（湖北 1/24–2/11） =====",
          flush=True)
    with open(os.path.join(HERE, "data", "covid_hubei.csv"),
              encoding="utf-8-sig") as f:
        rows_in = list(csv.DictReader(f))
    # 窗口：1/24–2/11（避开 2/12–13 临床诊断口径变更导致的 +14840 跳变）
    idx0 = next(i for i, r in enumerate(rows_in) if r["date"] == "1/24/20")
    idx1 = next(i for i, r in enumerate(rows_in) if r["date"] == "2/11/20")
    window = rows_in[idx0:idx1 + 1]
    y = np.asarray([int(r["new_confirmed"]) for r in window], dtype=np.int64)
    I0_cov = 444                      # 1/23 累计确诊
    N_cov = 59270000                  # 湖北人口
    GAMMA_C = 0.2                     # 传染期固定为 5 天
    T_c = len(y)
    print(f"  窗口 {T_c} 天（1/24–2/11），I0={I0_cov}，N={N_cov:,}", flush=True)
    print(f"  每日新增: {list(y)}", flush=True)

    # 常数 β 模型
    nll_c = lambda th: -si.loglik_incidence_tvb(
        y, N_cov, np.exp(th[0]), np.exp(th[0]), GAMMA_C, I0_cov, 0)
    res_c = si.fit_mle(nll_c, starts=((np.log(0.3),),))
    b_c = np.exp(res_c["theta"][0])
    aic_c = 2 * 1 + 2 * res_c["nll"]
    bic_c = np.log(T_c) * 1 + 2 * res_c["nll"]
    print(f"  常数 β: β̂={b_c:.4f}（R0={b_c/GAMMA_C:.2f}）, nll={res_c['nll']:.2f}, "
          f"AIC={aic_c:.1f}, BIC={bic_c:.1f}", flush=True)

    # 分段 β：网格化变点 + 两参数 MLE
    best = None
    for cp in range(4, T_c - 4):
        nll_p = lambda th: -si.loglik_incidence_tvb(
            y, N_cov, np.exp(th[0]), np.exp(th[1]), GAMMA_C, I0_cov, cp)
        for x0 in ((np.log(0.3), np.log(0.2)), (np.log(0.2), np.log(0.3))):
            try:
                r = si.fit_mle(nll_p, starts=(x0,))
                if best is None or r["nll"] < best["nll"]:
                    best = dict(cp=cp, nll=r["nll"], theta=r["theta"],
                                se=r["se"], cov=r["cov"])
            except RuntimeError:
                continue
    b1, b2 = np.exp(best["theta"])
    k_p = 3                          # β1, β2, cp
    aic_p = 2 * k_p + 2 * best["nll"]
    bic_p = np.log(T_c) * k_p + 2 * best["nll"]
    print(f"  分段 β: 变点 cp={best['cp']}（对应 1/24 + {best['cp']} 天）, "
          f"β1={b1:.4f}（R0={b1/GAMMA_C:.2f}）, β2={b2:.4f}"
          f"（R0={b2/GAMMA_C:.2f}）, nll={best['nll']:.2f}, "
          f"AIC={aic_p:.1f}, BIC={bic_p:.1f}", flush=True)
    print(f"  ΔAIC={aic_c - aic_p:+.1f}（>0 支持分段）, ΔBIC={bic_c - bic_p:+.1f}",
          flush=True)

    # 拟合曲线（期望新增 = S_t·(1-exp(-βI/N))，I 由确定性递推重构）
    def fitted_means(b1_, b2_, cp_):
        I_prev = I0_cov
        S = N_cov - I0_cov
        means = []
        for t in range(T_c):
            b = b2_ if t >= cp_ else b1_
            p = 1.0 - np.exp(-b * I_prev / N_cov)
            means.append(S * p)
            I_prev = I_prev + y[t] - GAMMA_C * I_prev
            S -= y[t]
        return np.asarray(means)

    rows = [
        dict(model="常数 β", beta1=round(b_c, 5), beta2=None, cp=None,
             R0_1=round(b_c / GAMMA_C, 3), R0_2=None,
             nll=round(res_c["nll"], 2), AIC=round(aic_c, 1),
             BIC=round(bic_c, 1)),
        dict(model="分段 β", beta1=round(b1, 5), beta2=round(b2, 5),
             cp=best["cp"], R0_1=round(b1 / GAMMA_C, 3),
             R0_2=round(b2 / GAMMA_C, 3), nll=round(best["nll"], 2),
             AIC=round(aic_p, 1), BIC=round(bic_p, 1)),
    ]
    write_csv(rows, "expL_covid_fit.csv")

    fig, ax = plt.subplots(figsize=(9.5, 5))
    days = np.arange(1, T_c + 1)
    ax.plot(days, y, "o-", color="black", lw=1.6, ms=4, label="观测每日新增")
    ax.plot(days, fitted_means(b_c, b_c, 0), color="#2ca02c", lw=2,
            label=f"常数 β 拟合（$R_0$={b_c/GAMMA_C:.2f}）")
    ax.plot(days, fitted_means(b1, b2, best["cp"]), color="#d62728", lw=2,
            label=f"分段 β 拟合（$R_0$: {b1/GAMMA_C:.2f}→{b2/GAMMA_C:.2f}）")
    ax.axvline(best["cp"] + 0.5, color="red", ls="--", lw=1.4,
               label=f"估计变点（第 {best['cp']} 天后）")
    ax.set(xlabel="天数（第 1 天 = 2020-01-24）", ylabel="每日新增确诊",
           title=f"实验 L：湖北 COVID-19 早期（γ={GAMMA_C} 固定, "
                 f"ΔAIC={aic_c-aic_p:+.1f}）")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_fig(fig, "figL_covid.png")


# ----------------------------------------------------------------------

EXPERIMENTS = [("G", exp_G), ("H", exp_H), ("I", exp_I),
               ("J", exp_J), ("K", exp_K), ("L", exp_L)]


def main():
    which = [a.upper() for a in sys.argv[1:]]
    if which:
        for a in which:
            if a not in "GHIJKL":
                print(f"未知实验代号: {a}（可选 G–L）")
                sys.exit(1)
    else:
        which = list("GHIJKL")

    for letter, fn in EXPERIMENTS:
        if letter in which:
            t0 = time.time()
            fn()
            print(f"[实验 {letter} 完成，用时 {time.time() - t0:.1f} 秒]",
                  flush=True)


if __name__ == "__main__":
    main()
