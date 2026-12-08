# -*- coding: utf-8 -*-
"""
随机 SIR 模型核心模块（Stage1）

包含：
1. 解析理论参照量：最终规模方程、分支过程灭绝概率近似
2. 确定性 SIR（ODE 数值解）
3. 连续时间 Markov 链精确模拟（Gillespie 直接法）
4. 离散时间链二项近似（含向量化批量版本，供大规模 Monte Carlo 用）
5. 多次模拟结果的汇总统计

统一参数约定：
    N       总人口（固定，S+I+R=N）
    beta    传染率（/天）
    gamma   康复率（/天），平均病程 = 1/gamma
    I0      初始感染者数
    t_max   模拟时长（天）
基本再生数 R0 = beta / gamma。
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

__all__ = [
    "final_size_theory",
    "extinction_prob_theory",
    "deterministic_solution",
    "gillespie",
    "chain_binomial",
    "chain_binomial_many",
    "summarize",
]


# ----------------------------------------------------------------------
# 理论参照量
# ----------------------------------------------------------------------

def final_size_theory(N, beta, gamma):
    """最终规模方程 z = 1 - exp(-R0*z) 的非零解，返回 (最终规模人数, 占 N 比例)。

    R0 <= 1 时无非零解，返回 (0.0, 0.0)。
    """
    R0 = beta / gamma
    if R0 <= 1.0:
        return 0.0, 0.0
    z = brentq(lambda z: z - 1.0 + np.exp(-R0 * z), 1e-12, 1.0 - 1e-12)
    return z * N, z


def extinction_prob_theory(R0, I0):
    """分支过程近似的灭绝概率 (1/R0)^I0（R0 > 1 时的经典近似，大 N 极限）。"""
    return (1.0 / R0) ** I0


# ----------------------------------------------------------------------
# 确定性 SIR
# ----------------------------------------------------------------------

def deterministic_solution(N, beta, gamma, I0, t_max, n_points=601):
    """解确定性 SIR 微分方程，返回 (t, S, I, R) 四个等长数组。"""
    def rhs(t, y):
        S, I, R = y
        return [-beta * S * I / N,
                beta * S * I / N - gamma * I,
                gamma * I]

    t = np.linspace(0.0, t_max, n_points)
    sol = solve_ivp(rhs, (0.0, t_max), [N - I0, float(I0), 0.0],
                    t_eval=t, rtol=1e-8, atol=1e-10)
    return sol.t, sol.y[0], sol.y[1], sol.y[2]


# ----------------------------------------------------------------------
# Gillespie 直接法（连续时间精确模拟）
# ----------------------------------------------------------------------

def gillespie(N, beta, gamma, I0, t_max, seed=None, t_grid=None):
    """Gillespie 直接法模拟一条 CTMC 轨迹。

    返回 dict：
        t, S, I, R      事件发生时刻的状态序列（t[0]=0）
        final_size      最终规模（累计移除人数 R）
        ended           疫情是否已结束（I 先降到 0；若在 t_max 内未结束为 False）
        peak            感染峰值 max I(t)（含 I0）
        peak_time       峰值首次达到的时刻
        end_time        疫情结束时刻（I 首次为 0；未结束则为 nan）
        grid_S/I/R      若给定 t_grid，重采样到网格上的轨迹（用于多条轨迹求均值）
    """
    rng = np.random.default_rng(seed)
    S, I, R = N - I0, I0, 0
    t = 0.0
    ts, Ss, Is, Rs = [0.0], [S], [I], [R]

    while I > 0 and t < t_max:
        lam = beta * S * I / N          # 总感染率
        mu = gamma * I                  # 总康复率
        a = lam + mu
        if a <= 0.0:
            break
        t += rng.exponential(1.0 / a)   # 等待时间 ~ Exp(a)
        if t > t_max:
            break
        if rng.random() < lam / a:      # 事件类型按比率抽样
            S -= 1
            I += 1
        else:
            I -= 1
            R += 1
        ts.append(t)
        Ss.append(S)
        Is.append(I)
        Rs.append(R)

    ts = np.asarray(ts, dtype=float)
    Ss = np.asarray(Ss, dtype=float)
    Is = np.asarray(Is, dtype=float)
    Rs = np.asarray(Rs, dtype=float)

    out = dict(
        t=ts, S=Ss, I=Is, R=Rs,
        final_size=int(R),
        ended=(I == 0),
        peak=int(Is.max()),
        peak_time=float(ts[int(np.argmax(Is))]),
        end_time=float(ts[-1]) if I == 0 else np.nan,
    )
    if t_grid is not None:
        out["grid_S"] = np.interp(t_grid, ts, Ss)
        out["grid_I"] = np.interp(t_grid, ts, Is)
        out["grid_R"] = np.interp(t_grid, ts, Rs)
    return out


# ----------------------------------------------------------------------
# 链二项近似（离散时间）
# ----------------------------------------------------------------------

def chain_binomial(N, beta, gamma, I0, t_max, dt, seed=None):
    """链二项近似模拟一条轨迹（时间步长 dt）。返回结构与 gillespie 相同。"""
    rng = np.random.default_rng(seed)
    n_steps = int(np.ceil(t_max / dt))
    p_rec = 1.0 - np.exp(-gamma * dt)
    S, I, R = N - I0, I0, 0
    ts, Ss, Is, Rs = [0.0], [S], [I], [R]

    for k in range(1, n_steps + 1):
        if I == 0:
            break
        p_inf = 1.0 - np.exp(-beta * I / N * dt)
        K_rec = int(rng.binomial(I, p_rec))   # 原感染者康复数
        K_inf = int(rng.binomial(S, p_inf))   # 新感染数（先抽康复再抽感染）
        S -= K_inf
        I += K_inf - K_rec
        R += K_rec
        ts.append(k * dt)
        Ss.append(S)
        Is.append(I)
        Rs.append(R)

    ts = np.asarray(ts, dtype=float)
    Ss = np.asarray(Ss, dtype=float)
    Is = np.asarray(Is, dtype=float)
    Rs = np.asarray(Rs, dtype=float)

    out = dict(
        t=ts, S=Ss, I=Is, R=Rs,
        final_size=int(R),
        ended=(I == 0),
        peak=int(Is.max()),
        peak_time=float(ts[int(np.argmax(Is))]),
        end_time=float(ts[-1]) if I == 0 else np.nan,
    )
    return out


def chain_binomial_many(N, beta, gamma, I0, t_max, dt, n_reps,
                        seed=None, record_trajectory=False, record_every=1):
    """向量化的链二项近似：在同一时间网格上同时推进 n_reps 条轨迹。

    与单条版完全相同的时间步更新，但用 numpy 数组一次处理全部轨迹，
    速度远快于 Python 循环（10000 条 × 1200 步约 1 秒量级）。

    返回 dict：
        final_size, peak, peak_time, end_time, ended   长度 n_reps 的数组
        grid_I      (n_reps, n_grid) 的 I(t) 轨迹（仅当 record_trajectory=True）
        grid_t      轨迹记录用的时间网格
    """
    rng = np.random.default_rng(seed)
    n_steps = int(np.ceil(t_max / dt))
    p_rec = 1.0 - np.exp(-gamma * dt)

    S = np.full(n_reps, N - I0, dtype=np.int64)
    I = np.full(n_reps, I0, dtype=np.int64)
    R = np.zeros(n_reps, dtype=np.int64)

    peak = I.copy()
    peak_time = np.zeros(n_reps)
    end_time = np.full(n_reps, np.nan)
    ended = np.zeros(n_reps, dtype=bool)

    grid_t = None
    grid_I = None
    if record_trajectory:
        idx = np.arange(0, n_steps + 1, record_every)
        if idx[-1] != n_steps:
            idx = np.append(idx, n_steps)
        grid_t = idx * dt
        grid_I = np.zeros((n_reps, len(idx)), dtype=np.int64)
        grid_I[:, 0] = I
        next_rec = 1

    for k in range(1, n_steps + 1):
        p_inf = 1.0 - np.exp(-beta * I / N * dt)
        K_rec = rng.binomial(I, p_rec)
        K_inf = rng.binomial(S, p_inf)
        S -= K_inf
        I += K_inf - K_rec
        R += K_rec

        new_peak = I > peak
        peak[new_peak] = I[new_peak]
        peak_time[new_peak] = k * dt

        new_end = (~ended) & (I == 0)
        end_time[new_end] = k * dt
        ended |= new_end

        if record_trajectory and next_rec < len(idx) and k == idx[next_rec]:
            grid_I[:, next_rec] = I
            next_rec += 1

    return dict(
        final_size=R.astype(np.int64),
        peak=peak,
        peak_time=peak_time,
        end_time=end_time,
        ended=ended,
        grid_I=grid_I,
        grid_t=grid_t,
    )


# ----------------------------------------------------------------------
# 汇总统计
# ----------------------------------------------------------------------

def summarize(final_sizes, peaks=None, peak_times=None, end_times=None, cutoff=None):
    """由多次模拟的汇总量计算统计量。

    cutoff：灭绝判据（final_size < cutoff 视为"小规模熄灭"）。
    返回 dict 含：灭绝概率、暴发概率、最终规模/峰值的均值、标准差与 2.5%/50%/97.5% 分位数、
    结束时间均值/中位数，以及暴发分支（major）与小规模分支（minor）的条件统计量。
    """
    fs = np.asarray(final_sizes, dtype=float)
    n = len(fs)
    if cutoff is None:
        cutoff = -np.inf
    minor = fs < cutoff
    n_minor = int(minor.sum())
    n_major = n - n_minor

    def q3(x):
        return (float(np.quantile(x, 0.025)),
                float(np.quantile(x, 0.5)),
                float(np.quantile(x, 0.975)))

    out = dict(
        n_reps=n,
        cutoff=float(cutoff),
        extinction_prob=n_minor / n,
        outbreak_prob=n_major / n,
        final_size_mean=float(fs.mean()),
        final_size_sd=float(fs.std(ddof=1)) if n > 1 else np.nan,
        final_size_q=q3(fs),
    )
    if peaks is not None:
        pk = np.asarray(peaks, dtype=float)
        out["peak_mean"] = float(pk.mean())
        out["peak_sd"] = float(pk.std(ddof=1)) if n > 1 else np.nan
        out["peak_q"] = q3(pk)
    if end_times is not None:
        et = np.asarray(end_times, dtype=float)
        out["end_time_mean"] = float(np.nanmean(et))
        out["end_time_median"] = float(np.nanmedian(et))
    if n_major > 0:
        out["final_size_major_mean"] = float(fs[~minor].mean())
        out["final_size_major_sd"] = float(fs[~minor].std(ddof=1)) if n_major > 1 else np.nan
        if peaks is not None:
            out["peak_major_mean"] = float(np.asarray(peaks)[~minor].mean())
    if n_minor > 0:
        out["final_size_minor_mean"] = float(fs[minor].mean())
        out["final_size_minor_max"] = float(fs[minor].max())
    return out
