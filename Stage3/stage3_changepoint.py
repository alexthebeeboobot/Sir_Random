# -*- coding: utf-8 -*-
"""
Stage3 方向三：时变 β 的贝叶斯变点检测（序贯，"事后发现 → 实时推断"）

三层设计：
1. 朴素版：逐日（t=6..19）"常数 β vs 分段 β"的 BIC 权重模型概率
   （BIC = 边际似然的 Laplace 近似）→ 负结果：第 5 天（1/29）的 0 报告
   使二项似然认为任何微小起伏都"无限显著"，第 6 天即假阳性（P=1.00）；
2. 噪声校准版：quasi-LR 统计量 G_t = Δdeviance / φ，阈值 χ²₁(0.95)=3.84，
   仅比较"近 5 天内发生变点"（cp ∈ [t−5, t−2]）。φ 用三种校准
   （前 12 天全部 Pearson / 近 5 天 / 稳健 MAD），展示检测延迟对噪声
   校准的敏感度，并用检测当日的分段拟合做前推预测；
3. 全样本（t=19）对 (β1, β2, cp) 跑完整 MCMC（cp 离散均匀先验），
   给出变点后验分布，与实验 L 的网格搜索结果（cp=12）互证。

用法：python stage3_changepoint.py（约 2 分钟）
产出：figures/figN_detection.png
      results/expN_detection.csv、expN_cp_posterior.csv、expN_summary.csv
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
from scipy.optimize import minimize

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STAGE2 = os.path.join(_PROJ, "Stage2")
if _STAGE2 not in sys.path:
    sys.path.insert(0, _STAGE2)
import stage2_inference as si  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

N, I0, GAMMA = 59270000, 444, 0.2
SEED = 20261206
T = 19
CHI_THRESH = 3.84          # χ²₁ 的 95% 分位（quasi-LR 检测阈值）


def write_csv(rows, name):
    with open(os.path.join(RES_DIR, name), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_window():
    with open(os.path.join(_STAGE2, "data", "covid_hubei.csv"),
              encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    idx0 = next(i for i, r in enumerate(rows) if r["date"] == "1/24/20")
    idx1 = next(i for i, r in enumerate(rows) if r["date"] == "2/11/20")
    return np.asarray([int(r["new_confirmed"]) for r in rows[idx0:idx1 + 1]],
                      dtype=np.int64)


def nll_const(y_seg, I_start):
    def f(th):
        return -si.loglik_incidence_tvb(y_seg, N, np.exp(th[0]),
                                        np.exp(th[0]), GAMMA, I_start, 0)
    return f


def nll_seg(y_seg, I_start, cp):
    def f(th):
        return -si.loglik_incidence_tvb(y_seg, N, np.exp(th[0]),
                                        np.exp(th[1]), GAMMA, I_start, cp)
    return f


def fit_quick(nll_fn, starts):
    """快速点估计（NM 多起点，无 Hessian）。"""
    best = None
    for x0 in starts:
        try:
            r = minimize(nll_fn, np.asarray(x0, dtype=float),
                         method="Nelder-Mead",
                         options=dict(xatol=1e-6, fatol=1e-8, maxiter=1500))
            if best is None or r.fun < best.fun:
                best = r
        except Exception:
            continue
    return best


def state_after(y_up_to):
    I, S = I0, N - I0
    for yt in y_up_to:
        I = I + yt - GAMMA * I
        S = S - yt
    return I, S


def fitted_means(b1, b2, cp, T_, y):
    """与实验 L 相同的样本内期望曲线（用观测 y 更新状态）。"""
    I_prev, S = I0, N - I0
    means = []
    for t in range(T_):
        b = b2 if t >= cp else b1
        means.append(S * (1.0 - np.exp(-b * I_prev / N)))
        yt = y[t]
        I_prev = I_prev + yt - GAMMA * I_prev
        S -= yt
    return np.asarray(means)


def forward_piecewise(b1, b2, cp, I_start, S_start, horizon, t0):
    """t0（0 索引绝对日）起前推 horizon 天，第 d 天用 β₂ iff d ≥ cp。"""
    I, S = I_start, S_start
    means = np.empty(horizon)
    for j in range(horizon):
        d = t0 + j
        b = b2 if d >= cp else b1
        m = S * (1.0 - np.exp(-b * I / N))
        means[j] = m
        S -= m
        I = I + m - GAMMA * I
    return means


def fit_seg_best(yt, cp_lo, cp_hi):
    """在 cp ∈ [cp_lo, cp_hi] 内找最优分段拟合，返回 (cp, nll, beta1, beta2)。"""
    best2 = None
    for cp in range(cp_lo, cp_hi + 1):
        r2 = fit_quick(nll_seg(yt, I0, cp),
                       ((np.log(0.3), np.log(0.2)),
                        (np.log(0.2), np.log(0.3))))
        if best2 is None or r2.fun < best2[1].fun:
            best2 = (cp, r2)
    cp2, r2 = best2
    return cp2, r2.fun, float(np.exp(r2.x[0])), float(np.exp(r2.x[1]))


def pearson_phi(y_seg, I_start, beta):
    """常数拟合下的 Pearson 离散度：mean[(y−μ)²/μ]。"""
    I_prev, S = I_start, N - I0
    res = []
    for t in range(len(y_seg)):
        mu = S * (1.0 - np.exp(-beta * I_prev / N))
        res.append((y_seg[t] - mu) / np.sqrt(max(mu, 1e-6)))
        I_prev = I_prev + y_seg[t] - GAMMA * I_prev
        S -= y_seg[t]
    return np.asarray(res)


def exp_N():
    print("\n===== 实验 N：贝叶斯变点检测（方向三） =====", flush=True)
    y = load_window()
    print(f"窗口 {T} 天: {list(y)}", flush=True)

    # ---- 1. 朴素版：BIC 权重（任意 cp），预期假阳性 ----
    raw_p = []
    for t in range(6, T + 1):
        yt = y[:t]
        r1 = fit_quick(nll_const(yt, I0), ((np.log(0.3),), (np.log(0.5),)))
        cp2, nll2, _, _ = fit_seg_best(yt, 4, t - 2)
        bic1 = 2.0 * r1.fun + 1.0 * np.log(t)
        bic2 = 2.0 * nll2 + 2.0 * np.log(t)
        w2 = 1.0 / (1.0 + np.exp((bic2 - bic1) / 2.0))
        raw_p.append(w2)
        print(f"  [朴素] t={t:2d}: P(变点)={w2:.3f}  cp̂={cp2}", flush=True)

    # ---- 2. 噪声校准版：quasi-LR（三种 φ 校准 × 近期窗口 cp∈[t−5, t−2]）----
    r_tr = fit_quick(nll_const(y[:12], I0),
                     ((np.log(0.3),), (np.log(0.5),)))
    b_tr = float(np.exp(r_tr.x[0]))

    r_full = pearson_phi(y[:12], I0, b_tr)
    phi_full = float(np.mean(r_full ** 2))
    phi_rob = float((1.4826 * np.median(np.abs(r_full - np.median(r_full)))) ** 2)
    r_recent = pearson_phi(y[7:12], state_after(y[:7])[0],
                           float(np.exp(fit_quick(
                               nll_const(y[7:12], state_after(y[:7])[0]),
                               ((np.log(0.3),), (np.log(0.5),))).x[0])))
    phi_recent = float(np.mean(r_recent ** 2))
    phis = [("full", "前12天全窗口", phi_full),
            ("recent", "近5天", phi_recent),
            ("robust", "稳健MAD", phi_rob)]
    print(f"  φ 校准: 前12天={phi_full:.1f}, 近5天={phi_recent:.1f}, "
          f"稳健MAD={phi_rob:.1f}", flush=True)

    G_curves = {}
    detections = {}
    for key, name, phi in phis:
        Gs, det = [], None
        for t in range(8, T + 1):
            yt = y[:t]
            r1 = fit_quick(nll_const(yt, I0),
                           ((np.log(0.3),), (np.log(0.5),)))
            cp2, nll2, b1, b2 = fit_seg_best(yt, max(4, t - 5), t - 2)
            G = 2.0 * (r1.fun - nll2) / phi
            Gs.append(G)
            if det is None and G > CHI_THRESH:
                det = dict(t=t, cp=cp2, b1=b1, b2=b2, G=G)
        G_curves[key] = np.asarray(Gs)
        detections[key] = det
        if det is not None:
            print(f"  [{name}] 检测 τ={det['t']}（G={det['G']:.2f}, "
                  f"cp̂={det['cp']}, β̂1={det['b1']:.3f}, "
                  f"β̂2={det['b2']:.3f}）", flush=True)
        else:
            print(f"  [{name}] 未触发（G 全程 < 3.84）", flush=True)

    out_rows = []
    for i, t in enumerate(range(8, T + 1)):
        out_rows.append(dict(
            t=t, G_full=round(float(G_curves["full"][i]), 2),
            G_recent=round(float(G_curves["recent"][i]), 2),
            G_robust=round(float(G_curves["robust"][i]), 2)))
    write_csv(out_rows, "expN_detection.csv")

    # ---- 3. 检测规则留出法（与诚实外推/事后分段同窗口对比） ----
    I_st12, S_st12 = state_after(y[:12])
    plug_mean = forward_piecewise(b_tr, b_tr, 99, I_st12, S_st12, 7, 12)

    cpf, nllf, b1f, b2f = fit_seg_best(y, 4, T - 5)
    hind_mean = fitted_means(b1f, b2f, cpf, T, y)[12:]
    print(f"  全样本分段复现: β1={b1f:.4f}, β2={b2f:.4f}, cp={cpf}",
          flush=True)

    summ_rows = []
    for key, det in detections.items():
        if det is None:
            continue
        tau = det["t"]
        I_stt, S_stt = state_after(y[:tau])
        dm = forward_piecewise(det["b1"], det["b2"], det["cp"],
                               I_stt, S_stt, T - tau, tau)
        w0 = max(12, tau)
        y_w = y[w0:]
        rmse = float(np.sqrt(np.mean((dm[w0 - tau:] - y_w) ** 2)))
        mae = float(np.mean(np.abs(dm[w0 - tau:] - y_w)))
        rmse_plug = float(np.sqrt(np.mean((plug_mean[w0 - 12:] - y_w) ** 2)))
        rmse_hind = float(np.sqrt(np.mean((hind_mean[w0 - 12:] - y_w) ** 2)))
        summ_rows.append(dict(
            scenario=f"检测规则（φ={key}，τ=第{tau}天）", tau=tau,
            window_start=w0 + 1, rmse=round(rmse, 1), mae=round(mae, 1),
            plug_rmse_same=round(rmse_plug, 1),
            hind_rmse_same=round(rmse_hind, 1)))
        print(f"  [预测] φ={key} τ={tau}（窗口第 {w0 + 1}–19 天）: "
              f"RMSE={rmse:.0f}（诚实外推 {rmse_plug:.0f}，"
              f"事后 {rmse_hind:.0f}）", flush=True)
    write_csv(summ_rows, "expN_summary.csv")

    # ---- 4. 全样本 (β1, β2, cp) 贝叶斯后验（cp 离散） ----
    def logpost(th, cp):
        b1, b2 = np.exp(th)
        lp = si.loglik_incidence_tvb(y, N, b1, b2, GAMMA, I0, cp)
        lp += -0.5 * ((th[0] - np.log(0.35)) / 1.5) ** 2
        lp += -0.5 * ((th[1] - np.log(0.35)) / 1.5) ** 2
        return lp

    rng = np.random.default_rng(SEED + 310000)
    x = np.array([np.log(b1f), np.log(b2f)])
    cp = cpf
    lp = logpost(x, cp)
    n_iter, burn = 60000, 10000
    track = np.zeros((n_iter, 3))
    step, acc, accw = 0.12, 0, 0
    for it in range(n_iter):
        cpp = int(rng.integers(4, T - 4)) if rng.random() < 0.4 else cp
        xp = x + step * rng.standard_normal(2)
        lpp = logpost(xp, cpp) if np.all(np.isfinite(xp)) else -np.inf
        if np.isfinite(lpp) and (lpp >= lp or np.log(rng.random()) < lpp - lp):
            x, cp, lp = xp, cpp, lpp
            acc += 1
            accw += 1
        track[it] = (x[0], x[1], cp)
        if it < 30000 and (it + 1) % 100 == 0:
            step *= np.exp((accw / 100.0 - 0.25) / 8.0)
            step = float(np.clip(step, 1e-4, 0.8))
            accw = 0
    post = track[burn::5]
    cps, counts = np.unique(post[:, 2].astype(int), return_counts=True)
    prob = counts / counts.sum()
    cp_rows = [dict(cp=int(c), prob=round(float(p), 4))
               for c, p in zip(cps, prob)]
    write_csv(cp_rows, "expN_cp_posterior.csv")
    p_cp12 = float(prob[np.where(cps == 12)[0][0]]) if 12 in cps else 0.0
    print(f"  MCMC（t=19）: 接受率 {acc / n_iter:.2f}, "
          f"P(cp=12)={p_cp12:.2f}, β1 后验均值 "
          f"{np.exp(post[:, 0]).mean():.3f}, β2 后验均值 "
          f"{np.exp(post[:, 1]).mean():.3f}", flush=True)

    # ---- 图：3 面板 ----
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    ax = axes[0]
    ts = np.arange(8, T + 1)
    ax.plot(ts, G_curves["full"], "o-", color="#377eb8", lw=2, ms=5,
            label="φ=前 12 天全窗口")
    ax.plot(ts, G_curves["recent"], "s--", color="#4daf4a", lw=1.8, ms=5,
            label="φ=近 5 天")
    ax.plot(ts, G_curves["robust"], "^:", color="#fc8d62", lw=1.8, ms=5,
            label="φ=稳健 MAD")
    ax.axhline(CHI_THRESH, color="#d62728", ls="--", lw=1.5,
               label="阈值 $\\chi^2_1(0.95)$=3.84")
    ax.axvline(12.5, color="gray", ls=":", lw=1.4)
    ax.text(12.5, 11.2, "实际变点 2/5", fontsize=8.5, color="dimgray",
            ha="center")
    for key, det in detections.items():
        if det is None:
            continue
        ax.plot([det["t"]], [det["G"]], "*", color="#d62728", ms=15)
    ax.text(0.02, 0.97, "朴素二项比较：t=6 即 P=1.00\n（报告噪声假阳性）",
            transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round", fc="#fff7e6", ec="#fc8d62", lw=0.8))
    ax.set(xlabel="观测天数 t（第 1 天 = 2020-01-24）",
           ylabel="$G_t$ = Δdeviance / φ",
           ylim=(0, 12),
           title="A. 噪声校准检测统计量（近期窗口 cp∈[t−5, t−2]）")
    ax.legend(fontsize=7.6, loc="upper left")

    ax = axes[1]
    days = np.arange(1, T + 1)
    y_plot = y.astype(float)
    y_plot[y_plot == 0] = np.nan
    ax.plot(days, y_plot, "o-", color="black", lw=1.6, ms=4.2,
            label="观测每日新增")
    ax.plot(days[:12], fitted_means(b_tr, b_tr, 99, 12, y[:12]),
            color="#2ca02c", ls="--", lw=1.6, label="训练段拟合")
    ax.plot(days[12:], plug_mean, color="#e6550d", lw=1.8,
            label="诚实外推（单β）")
    ax.plot(days[12:], hind_mean, color="gray", ls=":", lw=1.8,
            label="事后分段")
    for key, det in detections.items():
        if det is None:
            continue
        tau = det["t"]
        I_stt, S_stt = state_after(y[:tau])
        dm = forward_piecewise(det["b1"], det["b2"], det["cp"],
                               I_stt, S_stt, T - tau, tau)
        ax.plot(days[tau:], dm, "o-", lw=2, ms=4.5,
                label=f"检测前推（φ={key}，τ=第{tau}天）")
    ax.axvline(12.5, color="gray", ls=":", lw=1.1)
    ax.set(xlabel="天数（第 1 天 = 2020-01-24）",
           ylabel="每日新增确诊（log 轴）", yscale="log",
           ylim=(80, plug_mean.max() * 1.8),
           title="B. 检测规则前推 vs 诚实外推 / 事后")
    ax.legend(fontsize=7.2, loc="upper left")

    ax = axes[2]
    cps_all = np.arange(4, T - 4)
    prob_all = np.array([float(prob[np.where(cps == c)[0][0]])
                         if c in cps else 0.0 for c in cps_all])
    cols = ["#d62728" if c == 12 else "#377eb8" for c in cps_all]
    ax.bar(cps_all, prob_all, color=cols, alpha=0.9)
    ax.axvline(cpf - 0.4, color="#ff7f00", ls="--", lw=1.6,
               label=f"实验 L 网格结果 cp={cpf}")
    ax.set(xlabel="变点 cp（0 索引天，cp 日起用 $\\beta_2$）",
           ylabel="后验概率",
           title=f"C. 变点后验（t=19 全样本 MCMC，P(cp=12)={p_cp12:.2f}）")
    ax.legend(fontsize=8)

    fig.suptitle("实验 N（方向三）：贝叶斯变点检测——变点何时能被实时发现？",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "figN_detection.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"已保存 {out}", flush=True)


if __name__ == "__main__":
    exp_N()
