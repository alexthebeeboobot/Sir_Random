# -*- coding: utf-8 -*-
"""
Stage2 统计推断层（参数估计、置信区间、方法对比、真实数据拟合）

与 Stage1 的继承关系：
- 模型定义（Δt=1 链二项更新式）与 Stage1 `sir_models.chain_binomial` 完全一致；
- 本模块的 `simulate_episode` 即 Δt=1 链二项的数据生成器（先抽康复、再抽感染）；
- 理论参照量（最终规模方程、灭绝概率）直接从 Stage1 `sir_models` import。

本模块提供：
1. 数据生成：simulate_episode（记录每日新增 y 与每日康复 K，完整数据）
2. 对数似然：
   - loglik_complete      完整数据 (y, K 均观测)
   - loglik_school        仅观测每日在床数 I(t)（S 隐藏，前向算法精确边际化）
   - loglik_incidence_tvb 仅观测每日新增（γ 固定，分段常数 β，用于 COVID 拓展）
3. 估计与区间：
   - fit_mle / wald_ci / profile_ci / bootstrap_ci（MLE + 三种区间构造）
   - fp_estimate           最终规模法（final_size_theory 的反函数）+ delta 法
   - abc_estimate          近似贝叶斯计算（ABC）
   - mh_sample             手写 Metropolis–Hastings（MCMC 后验）
4. 预测与评估：predict_ensemble、crps_sample、fit_ode_lsq（确定性对照）
"""

import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.special import logsumexp, gammaln
from scipy.stats import norm, chi2

# 复用 Stage1 的模型模块（理论参照量 + 确定性 SIR + Gillespie）
_STAGE1_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "Stage1")
if _STAGE1_DIR not in sys.path:
    sys.path.insert(0, _STAGE1_DIR)
from sir_models import deterministic_solution, extinction_prob_theory, \
    final_size_theory, gillespie  # noqa: E402

__all__ = [
    "simulate_episode", "loglik_complete", "loglik_school",
    "loglik_incidence_tvb", "fit_mle", "numerical_hessian", "wald_ci",
    "r0_delta_ci", "profile_ci", "bootstrap_ci", "fp_estimate",
    "abc_estimate", "mh_sample", "predict_ensemble", "crps_sample",
    "fit_ode_lsq",
]

# ----------------------------------------------------------------------
# 数值工具
# ----------------------------------------------------------------------

# 整数阶乘对数查找表（小 n 快速 log 二项概率）
_MAXN = 3000
_LG = np.append([0.0], np.cumsum(np.log(np.arange(1, _MAXN + 2))))


def _logbinom(k, n, p):
    """向量化 log Binomial(k; n, p)。k、n 可广播，p 为标量或同形数组。"""
    kb, nb, pb = np.broadcast_arrays(np.asarray(k, float), np.asarray(n, float),
                                     np.asarray(p, float))
    out = np.full(kb.shape, -np.inf)
    ok = (kb >= 0) & (kb <= nb) & (nb >= 0) & (pb > 0) & (pb < 1)
    if np.any(ok):
        kk, nn, pp = kb[ok], nb[ok], pb[ok]
        ki = kk.astype(np.int64)
        ni = nn.astype(np.int64)
        big = ni + 1 >= len(_LG)
        val = np.empty(kk.shape)
        if np.any(big):
            val[big] = (gammaln(nn[big] + 1.0) - gammaln(kk[big] + 1.0)
                        - gammaln(nn[big] - kk[big] + 1.0)
                        + kk[big] * np.log(pp[big])
                        + (nn[big] - kk[big]) * np.log1p(-pp[big]))
        if np.any(~big):
            sm = ~big
            # _LG[i] = log(i!)，故 log C(n,k) = _LG[n] - _LG[k] - _LG[n-k]
            val[sm] = (_LG[ni[sm]] - _LG[ki[sm]]
                       - _LG[ni[sm] - ki[sm]]
                       + kk[sm] * np.log(pp[sm])
                       + (nn[sm] - kk[sm]) * np.log1p(-pp[sm]))
        out[ok] = val
    out[(pb == 0) & (kb == 0) & (nb >= 0)] = 0.0
    out[(pb == 1) & (kb == nb) & (nb >= 0)] = 0.0
    return out


# ----------------------------------------------------------------------
# 数据生成（Δt=1 链二项，更新式与 Stage1 chain_binomial 一致：先康复后感染）
# ----------------------------------------------------------------------

def simulate_episode(N, beta, gamma, I0, T, seed=None):
    """生成一条 Δt=1 链二项轨迹，返回 dict。

    y[t]  第 t 天新增感染数（t=0..T-1）
    K[t]  第 t 天康复数
    I[t]  第 t 天末在床（感染）人数
    S[t]  第 t 天初易感人数（用于似然）
    final_size / peak / peak_day
    """
    rng = np.random.default_rng(seed)
    S, I = int(N - I0), int(I0)
    p_rec = 1.0 - np.exp(-gamma)
    ys, Ks, Is = [], [], []
    for t in range(T):
        p_inf = 1.0 - np.exp(-beta * I / N) if I > 0 else 0.0
        K = int(rng.binomial(I, p_rec))
        y = int(rng.binomial(S, p_inf))
        S -= y
        I += y - K
        ys.append(y)
        Ks.append(K)
        Is.append(I)
    y = np.asarray(ys, dtype=np.int64)
    K = np.asarray(Ks, dtype=np.int64)
    I = np.asarray(Is, dtype=np.int64)
    cum = np.concatenate([[0], np.cumsum(y)[:-1]])
    S_arr = (N - I0) - cum
    return dict(y=y, K=K, I=I, S=S_arr, final_size=int(cum[-1]) + int(y[-1]),
                peak=int(I.max()), peak_day=int(np.argmax(I)) + 1)


def predict_ensemble(S0, I0, N, beta, gamma, T_horizon, n_sims, seed=None):
    """从状态 (S0, I0) 出发，向量化模拟 n_sims 条 Δt=1 链二项轨迹。

    返回 (n_sims, T_horizon) 的每日末在床人数 I 与 (n_sims,) 的最终新增合计。
    """
    rng = np.random.default_rng(seed)
    p_rec = 1.0 - np.exp(-gamma)
    S = np.full(n_sims, S0, dtype=np.int64)
    I = np.full(n_sims, I0, dtype=np.int64)
    I_grid = np.zeros((n_sims, T_horizon), dtype=np.int64)
    for t in range(T_horizon):
        p_inf = 1.0 - np.exp(-beta * I / N)
        p_inf = np.where(I > 0, p_inf, 0.0)
        K = rng.binomial(I, p_rec)
        y = rng.binomial(S, p_inf)
        S -= y
        I += y - K
        I_grid[:, t] = I
    return I_grid


# ----------------------------------------------------------------------
# 对数似然
# ----------------------------------------------------------------------

def loglik_complete(y, K, N, beta, gamma, I0):
    """完整数据似然：观测每日新增 y 与每日康复 K（I、S 均可反推）。

    log L = Σ_t [ log Bin(y_t; S_{t-1}, 1-e^{-β I_{t-1}/N})
                 + log Bin(K_t; I_{t-1}, 1-e^{-γ}) ]
    """
    y = np.asarray(y, dtype=float)
    K = np.asarray(K, dtype=float)
    if beta <= 0 or gamma <= 0:
        return -np.inf
    cumY = np.concatenate([[0.0], np.cumsum(y)[:-1]])
    S = N - I0 - cumY
    I_prev = I0 + np.concatenate([[0.0], np.cumsum(y - K)[:-1]])
    if np.any(S < 0) or np.any(I_prev < 0) or np.any(y < 0) or np.any(K < 0):
        return -np.inf
    p_inf = 1.0 - np.exp(-beta * I_prev / N)
    p_rec = 1.0 - np.exp(-gamma)
    ll = (float(_logbinom(y, S, p_inf).sum())
          + float(_logbinom(K, I_prev, p_rec).sum()))
    return ll


def loglik_school(I_obs, N, beta, gamma, I0, s_lower=None,
                  return_states=False):
    """仅观测每日末在床人数 I_obs（长度 T）时的精确似然（前向算法）。

    状态：S（易感数）隐藏；I 由观测给定。转移：
        y = S_{t-1} - S_t,  K = y - (I_t - I_{t-1})
        P = Bin(y; S_{t-1}, p_inf) * Bin(K; I_{t-1}, p_rec)
    s_lower: S 的下界（如已知最终感染总数时 N - 总感染数），用于缩小状态空间。

    return_states=True 时返回 (ll, loga_list)，loga_list[t] 为第 t 天末的
    滤波对数概率 log P(S_t | I_1..I_t)，供预测初始化用。
    """
    I_obs = np.asarray(I_obs, dtype=np.int64)
    T = len(I_obs)
    if beta <= 0 or gamma <= 0:
        return (-np.inf, []) if return_states else -np.inf
    p_rec = 1.0 - np.exp(-gamma)
    if p_rec <= 0.0:                       # γ 下溢到 0 时避免 log(0) 产生 NaN
        p_rec = 1e-300
    lo = int(s_lower) if s_lower is not None else 0
    if N - I0 < lo:
        return (-np.inf, []) if return_states else -np.inf
    n_states = N - I0 - lo + 1            # 状态数（S ∈ [lo, N-I0]）

    logC = _LG                             # logC[n] = log(n!)
    loga = np.full(n_states, -np.inf)      # 索引 0 对应 S = lo
    loga[N - I0 - lo] = 0.0
    s_lo, s_hi = lo, N - I0                # 当前 loga 有限支撑的 S 范围
    states = [loga.copy()]

    I_prev = I0
    for t in range(T):
        b_obs = int(I_obs[t])
        dI = b_obs - I_prev
        if I_prev > 0:
            p_inf = 1.0 - np.exp(-beta * I_prev / N)
            if p_inf <= 0.0:               # β 极大时下溢保护
                p_inf = 1e-300
            log_p, log_q = np.log(p_inf), np.log1p(-p_inf)
        else:
            p_inf, log_p, log_q = 0.0, -np.inf, 0.0
        # 对每个可能的 y（新增感染数）：K = y - dI 随之唯一确定
        y_lo, y_hi = max(0, dI), dI + I_prev
        new = np.full(n_states, -np.inf)
        for y in range(y_lo, y_hi + 1):
            K = y - dI
            if K < 0 or K > I_prev:
                continue
            logK = (logC[I_prev] - logC[K] - logC[I_prev - K]
                    + K * np.log(p_rec) + (I_prev - K) * np.log1p(-p_rec))
            a_lo = max(lo, s_lo - y)       # S_cu 的可行范围
            a_hi = s_hi - y               # S_cu ≤ S_pr - y ≤ s_hi - y
            if a_lo > a_hi:
                continue
            scu = np.arange(a_lo, a_hi + 1, dtype=np.int64)
            spr = scu + y
            lby = (logC[spr] - logC[y] - logC[spr - y]
                   + (y * log_p if y > 0 else 0.0)
                   + (spr - y) * log_q)
            new[scu - lo] = np.logaddexp(new[scu - lo], loga[spr - lo] + lby + logK)
        finite = np.where(np.isfinite(new))[0]
        if len(finite) == 0:
            return (-np.inf, states) if return_states else -np.inf
        s_lo, s_hi = lo + int(finite[0]), lo + int(finite[-1])
        loga = new
        states.append(loga.copy())
        I_prev = b_obs

    ll = float(logsumexp(loga))
    return (ll, states) if return_states else ll


def loglik_incidence_tvb(y, N, beta1, beta2, gamma, I0, cp):
    """仅观测每日新增 y 时的似然（COVID 拓展用）。

    γ 固定（传染期 1/γ 天），感染人数按确定性递推
        I_t = I_{t-1} + y_t - γ I_{t-1}
    重构；传染率 β 分段常数：第 cp 天（0 起）及以后为 β2，之前为 β1。
    """
    y = np.asarray(y, dtype=float)
    T = len(y)
    if beta1 <= 0 or beta2 <= 0 or gamma <= 0:
        return -np.inf
    I_prev = I0
    cumY = np.concatenate([[0.0], np.cumsum(y)[:-1]])
    S = N - I0 - cumY
    if np.any(S < 0):
        return -np.inf
    ll = 0.0
    for t in range(T):
        beta = beta2 if t >= cp else beta1
        p_inf = 1.0 - np.exp(-beta * I_prev / N)
        ll += float(_logbinom(np.asarray([y[t]]), np.asarray([S[t]]), p_inf)[0])
        I_prev = I_prev + y[t] - gamma * I_prev
    return ll


# ----------------------------------------------------------------------
# MLE 与区间构造
# ----------------------------------------------------------------------

def numerical_hessian(f, x, h=1e-3):
    """中心差分数值 Hessian。"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    H = np.zeros((n, n))
    fx = f(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h
        H[i, i] = (f(x + ei) - 2.0 * fx + f(x - ei)) / (h * h)
        for j in range(i):
            ej = np.zeros(n)
            ej[j] = h
            v = (f(x + ei + ej) - f(x + ei - ej)
                 - f(x - ei + ej) + f(x - ei - ej)) / (4.0 * h * h)
            H[i, j] = H[j, i] = v
    return H


def fit_mle(nll_fn,
            starts=((np.log(1.5), np.log(0.5)),
                    (np.log(0.8), np.log(0.2)),
                    (np.log(2.5), np.log(1.0)))):
    """最大化对数似然（等价最小化 nll_fn，参数在 log 空间）。

    返回 dict(theta, nll, hess, cov, se)。
    """
    best = None
    for x0 in starts:
        try:
            r = minimize(nll_fn, np.asarray(x0, dtype=float),
                         method="Nelder-Mead",
                         options=dict(xatol=1e-7, fatol=1e-10, maxiter=3000))
            r = minimize(nll_fn, r.x, method="BFGS",
                         options=dict(gtol=1e-8, maxiter=600))
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            continue
    if best is None or not np.isfinite(best.fun):
        raise RuntimeError("MLE 优化失败")
    theta = np.asarray(best.x, dtype=float)
    H = numerical_hessian(nll_fn, theta)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return dict(theta=theta, nll=float(best.fun), hess=H, cov=cov, se=se)


def wald_ci(theta, se, level=0.95):
    """Wald 区间（log 参数空间，返回原空间）。"""
    z = norm.ppf(1.0 - (1.0 - level) / 2.0)
    return (float(np.exp(theta - z * se)), float(np.exp(theta + z * se)))


def r0_delta_ci(theta, cov, level=0.95):
    """由 (log β, log γ) 的 MLE 与协方差给出 R0=β/γ 的 delta 法区间。"""
    z = norm.ppf(1.0 - (1.0 - level) / 2.0)
    lr = theta[0] - theta[1]
    v = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    sd = np.sqrt(max(v, 0.0))
    return (float(np.exp(lr)),
            (float(np.exp(lr - z * sd)), float(np.exp(lr + z * sd))))


def profile_ci(nll_fn, theta_mle, index, se_all=None, alpha=0.05, width=6.0,
               n_points=12):
    """profile likelihood 置信区间（第 index 维，log 空间）。

    se_all: theta_mle 的 SE 向量（fit_mle 给出），决定网格跨度与内层优化边界；
    se_all=None 时用粗步长 0.3。内层 1D 优化用有界黄金分割（minimize_scalar
    bounded），比逐点 Nelder-Mead 快数倍。返回 (lower, upper)，找不到根时为
    (None, None)。
    """
    thresh = 0.5 * chi2.ppf(1.0 - alpha, 1.0)
    theta_mle = np.asarray(theta_mle, dtype=float)
    nll_mle = nll_fn(theta_mle)
    other = 1 - index
    if se_all is None:
        se_all = np.full(len(theta_mle), 0.3)
    se_i = float(se_all[index]) if np.isfinite(se_all[index]) else 0.3
    se_o = float(se_all[other]) if np.isfinite(se_all[other]) else 0.3

    def prof(x):
        def f(r):
            th = theta_mle.copy()
            th[index] = x
            th[other] = r            # minimize_scalar 传标量
            return nll_fn(th)
        res = minimize_scalar(f, bounds=(theta_mle[other] - 4.0 * se_o,
                                         theta_mle[other] + 4.0 * se_o),
                              method="bounded",
                              options=dict(xatol=1e-6, maxiter=200))
        return float(res.fun)

    span = width * se_i
    grid = theta_mle[index] + np.linspace(-span, span, 2 * n_points + 1)
    roots = []
    for side in (grid[grid <= theta_mle[index]], grid[grid >= theta_mle[index]]):
        prev_x = prev_v = None
        for x in side:
            v = prof(x) - nll_mle - thresh
            if prev_v is not None and prev_v * v < 0 and np.isfinite(prev_v):
                root = brentq(lambda z: prof(z) - nll_mle - thresh,
                              prev_x, x, xtol=1e-6)
                roots.append(float(root))
                break
            prev_x, prev_v = x, v
    roots = sorted(roots)
    if len(roots) == 2:
        return float(np.exp(roots[0])), float(np.exp(roots[1]))
    if len(roots) == 1:
        return (float(np.exp(roots[0])), None)
    return (None, None)


def bootstrap_ci(fit_fn, sim_fn, B, level=0.95, cond_fn=None, max_tries=200,
                 seed=None):
    """参数 bootstrap 区间。

    fit_fn(seed)    由一份模拟数据拟合，返回估计量数组（如 [beta, gamma, R0]）
    sim_fn(seed)    由 MLE 参数生成一份新数据（闭包）
    cond_fn(data)   可选拒绝条件（如仅保留暴发分支样本），返回 bool
    返回分位数数组 (lo, hi)（逐估计量）。
    """
    rng = np.random.default_rng(seed)
    ests = []
    for b in range(B):
        for _ in range(max_tries):
            s = int(rng.integers(0, 2 ** 31))
            data = sim_fn(s)
            if cond_fn is None or cond_fn(data):
                break
        else:
            continue
        try:
            ests.append(np.asarray(fit_fn(data), dtype=float))
        except Exception:
            continue
    if len(ests) < 5:
        raise RuntimeError("bootstrap 有效样本过少")
    ests = np.vstack(ests)
    q = [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0]
    lo = np.quantile(ests, q[0], axis=0)
    hi = np.quantile(ests, q[1], axis=0)
    return lo, hi


# ----------------------------------------------------------------------
# 最终规模法（近似 FP）
# ----------------------------------------------------------------------

def fp_estimate(z, N):
    """最终比例法：由 z = 最终感染比例反解 R0 = -ln(1-z)/z。

    即 Stage1 final_size_theory 的反函数。delta 法 SE 用 Var(z)=z(1-z)/N。
    全体感染（z=1）时 R0 发散，用连续性修正 z ← 1 - 0.5/N 给出有限值
    （R0 ≈ ln(2N)），使区间构造不崩溃（该区域 delta 法本身已不可靠）。
    返回 dict(R0, se, ci)。
    """
    if not (0.0 < z <= 1.0):
        raise ValueError("z 必须在 (0,1] 内")
    if z >= 1.0 - 0.5 / N:
        z = 1.0 - 0.5 / N
    R0 = -np.log1p(-z) / z
    se_z = np.sqrt(z * (1.0 - z) / N)
    dR = (z / (1.0 - z) + np.log1p(-z)) / (z * z)
    se = dR * se_z
    ci = (R0 - 1.96 * se, R0 + 1.96 * se)
    return dict(R0=float(R0), se=float(se), ci=(float(ci[0]), float(ci[1])))


# ----------------------------------------------------------------------
# ABC（近似贝叶斯计算）
# ----------------------------------------------------------------------

def abc_estimate(obs_stats, sim_fn, prior_fn, n_sims=3000, keep_frac=0.02,
                 seed=None):
    """ABC：先验抽样 → 模拟 → 按汇总统计量距离接受。

    prior_fn()              返回 (beta, gamma) 抽样
    sim_fn(beta, gamma, seed) 返回汇总统计量数组（与 obs_stats 同形）
    返回 (theta_samples (n_acc, 2), dists)。
    """
    rng = np.random.default_rng(seed)
    n_acc = max(int(n_sims * keep_frac), 1)
    thetas = np.zeros((n_sims, 2))
    stats = np.zeros((n_sims, len(obs_stats)))
    for i in range(n_sims):
        b, g = prior_fn()
        thetas[i] = (b, g)
        stats[i] = sim_fn(b, g, int(rng.integers(0, 2 ** 31)))
    scale = np.std(stats, axis=0)
    scale[scale == 0] = 1.0
    dists = np.sqrt(np.mean(((stats - np.asarray(obs_stats)) / scale) ** 2,
                            axis=1))
    idx = np.argsort(dists)[:n_acc]
    return thetas[idx], dists[idx]


# ----------------------------------------------------------------------
# MCMC（Metropolis–Hastings）
# ----------------------------------------------------------------------

def mh_sample(logpost_fn, x0, n_iter=10000, step=0.15, tune=3000, seed=None):
    """MH 采样（log 参数空间，高斯随机游走提议）。

    tune 步内每 200 步按接受率自适应调整步长（目标 ~0.25）。
    返回 dict(chain (n_iter, d), accept_rate, nll)。
    """
    rng = np.random.default_rng(seed)
    d = len(x0)
    x = np.asarray(x0, dtype=float)
    lp = logpost_fn(x)
    chain = np.zeros((n_iter, d))
    acc = 0
    acc_win = 0
    nlls = np.zeros(n_iter)
    for it in range(n_iter):
        prop = x + step * rng.standard_normal(d)
        lp_p = logpost_fn(prop)
        if np.isfinite(lp_p) and (lp_p >= lp
                                  or np.log(rng.random()) < lp_p - lp):
            x, lp = prop, lp_p
            acc += 1
            acc_win += 1
        chain[it] = x
        nlls[it] = lp
        if it < tune and (it + 1) % 200 == 0:
            rate = acc_win / 200.0
            step *= np.exp((rate - 0.25) / 40.0)
            step = float(np.clip(step, 1e-4, 1.0))
            acc_win = 0
    return dict(chain=chain, accept_rate=float(acc / n_iter), nll=nlls)


# ----------------------------------------------------------------------
# 预测评估工具
# ----------------------------------------------------------------------

def crps_sample(samples, obs):
    """样本形式的 CRPS：E|X-obs| - 0.5 E|X-X'|。"""
    s = np.asarray(samples, dtype=float)
    m = len(s)
    if m > 1200:                       # 大样本用二次抽样控制 O(m^2)
        rng = np.random.default_rng(1)
        s = rng.choice(s, 1200, replace=False)
    return float(np.mean(np.abs(s - obs))
                 - 0.5 * np.mean(np.abs(s[:, None] - s[None, :])))


def fit_ode_lsq(I_obs, N, T_days, x0=(np.log(1.5), np.log(0.5), np.log(1.0))):
    """确定性 SIR 最小二乘拟合（对照方法）。

    I_obs: 第 1..T_days 天的在床观测（长度 T_days）。
    返回 dict(beta, gamma, I0, sse, fitted_I)。
    """
    I_obs = np.asarray(I_obs, dtype=float)

    def sse(th):
        beta, gamma, i0 = (np.exp(th[0]), np.exp(th[1]), np.exp(th[2]))
        try:
            t, S, I, R = deterministic_solution(N, beta, gamma, i0, T_days,
                                                 n_points=T_days + 1)
        except Exception:
            return 1e12
        return float(np.sum((I[1:] - I_obs) ** 2))

    best = None
    for x0_i in (x0, (np.log(0.9), np.log(0.9), np.log(2.0))):
        try:
            r = minimize(sse, np.asarray(x0_i, dtype=float),
                         method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-8, maxiter=2000))
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            continue
    th = best.x
    beta, gamma, i0 = (np.exp(th[0]), np.exp(th[1]), np.exp(th[2]))
    t, S, I, R = deterministic_solution(N, beta, gamma, i0, T_days,
                                         n_points=T_days + 1)
    return dict(beta=float(beta), gamma=float(gamma), I0=float(i0),
                sse=float(best.fun), fitted_I=I[1:])
