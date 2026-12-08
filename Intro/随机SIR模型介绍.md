---
pagetitle: "随机 SIR 模型与传染病模拟"
lang: zh-CN
documentclass: ctexart
fontsize: 11pt
papersize: a4
geometry: "top=2.2cm,bottom=2.2cm,left=2.4cm,right=2.4cm"
CJKmainfont: "Microsoft YaHei"
CJKsansfont: "Microsoft YaHei"
mainfont: "Latin Modern Roman"
sansfont: "Latin Modern Sans"
monofont: "Consolas"
mathfont: "Latin Modern Math"
linestretch: 1.12
toc: true
toc-depth: 2
numbersections: true
colorlinks: true
linkcolor: accent
urlcolor: accent
---

```{=latex}
\begin{titlepage}
\centering
\vspace*{2.2cm}

{\fontsize{30}{38}\selectfont\bfseries 随机 SIR 模型\par}
\vspace{0.35cm}
{\fontsize{30}{38}\selectfont\bfseries 与传染病模拟\par}
\vspace{1.0cm}
{\Large 概率统计课程学习资料\par}
\vspace{0.5cm}
{\large 从离散时间蒙特卡洛到连续时间 Markov 链\par}

\vspace{1.6cm}
\begin{tikzpicture}[
  state/.style={draw=accent,fill=accent!6,rounded corners=3pt,minimum width=3.0cm,minimum height=1.55cm,align=center,font=\large},
  arrow/.style={->,line width=1.1pt,draw=accent}
]
\node[state] (s) at (0,0) {$\mathbf{S}$\\易感者};
\node[state] (i) at (4.6,0) {$\mathbf{I}$\\感染者};
\node[state] (r) at (9.2,0) {$\mathbf{R}$\\移除者};
\draw[arrow] (s) -- (i) node[midway,above,font=\small]{感染};
\draw[arrow] (i) -- (r) node[midway,above,font=\small]{康复};
\end{tikzpicture}

\vfill
{\large 2026 年 11 月 30 日\par}
\vspace{0.6cm}
\end{titlepage}
```

\newpage

# 随机 SIR 模型是什么

## 用三个整数描述人群状态

在任意时刻 $t$，随机 SIR 模型用三个随机变量描述疫情：

$$
X(t)=(S(t),I(t),R(t))
$$

其中：

- $S(t)$：易感者人数；
- $I(t)$：感染者人数；
- $R(t)$：移除者人数，通常指康复且获得免疫的人。

总人口固定：

$$
S(t)+I(t)+R(t)=N
$$

与确定性模型最大的区别是：**确定性模型中的 $S,I,R$ 是普通函数，而随机模型中的 $S,I,R$ 是随时间变化的整数随机变量。**

```{=latex}
\begin{center}
\begin{tikzpicture}[
  state/.style={draw=accent,fill=accent!6,rounded corners=3pt,minimum width=3.1cm,minimum height=1.55cm,align=center},
  arrow/.style={->,line width=1.1pt,draw=accent}
]
\node[state] (s) at (0,0) {$S(t)$\\易感者};
\node[state] (i) at (4.8,0) {$I(t)$\\感染者};
\node[state] (r) at (9.6,0) {$R(t)$\\移除者};
\draw[arrow] (s) -- (i) node[midway,above,font=\small]{感染：$S-1,\ I+1$};
\draw[arrow] (i) -- (r) node[midway,above,font=\small]{康复：$I-1,\ R+1$};
\end{tikzpicture}
\end{center}
```

## 两种基本事件

模型只考虑两类事件：

| 事件 | 状态变化 | 单位时间发生率 |
|---|---|---|
| 一个人被感染 | $(S,I,R)\to(S-1,I+1,R)$ | $\lambda=\beta SI/N$ |
| 一个感染者康复 | $(S,I,R)\to(S,I-1,R+1)$ | $\mu=\gamma I$ |

其中：

- $\beta$：传染率；
- $\gamma$：康复率；
- $\beta SI/N$：标准发生率假设下的总感染率；
- $\gamma I$：总康复率。

例如，当 $N=1000,S=999,I=1,\beta=0.3$ 时：

$$
\lambda=\frac{0.3\times999\times1}{1000}\approx0.30
$$

这表示在当前状态下，平均每小时大约发生 $0.30$ 次感染，并不意味着一定发生 $0.30$ 次感染。实际发生的只能是整数次：可能没有感染，也可能发生一次感染。

```{=latex}
\begin{keybox}{理解“率”的关键}
率是单位时间内事件发生的平均强度，不是每步必然发生的事件数。随机模型通过抽样决定一次事件是否发生、何时发生，从而保留真实数量的整数波动。
\end{keybox}
```

## 为什么称为 Markov 链

随机 SIR 模型具有 **Markov 性质**：

> 已知当前状态 $(S,I,R)$ 后，下一段时间发生什么，只取决于当前状态，而与人群此前如何达到这一状态无关。

例如，同样是有 $10$ 个感染者，无论他们是刚刚出现，还是已经传播了很久，下一时刻的感染率和康复率都相同。

在**连续时间**版本中，它是一个连续时间 Markov 链；在**离散时间**版本中，它是一个离散时间 Markov 链。

## 与确定性 SIR 模型的区别

确定性 SIR 模型写成微分方程：

$$
\frac{dS}{dt}=-\frac{\beta SI}{N}
$$

$$
\frac{dI}{dt}=\frac{\beta SI}{N}-\gamma I
$$

$$
\frac{dR}{dt}=\gamma I
$$

它描述的是“平均趋势”。随机模型则进一步考虑：

- 感染事件何时发生；
- 每段时间内究竟感染多少人；
- 疫情会不会在早期随机消失；
- 最终感染人数和感染峰值有多少波动。

基本再生数为：

$$
R_0=\frac{\beta}{\gamma}
$$

当 $R_0>1$ 时，只表示平均意义上有继续传播的可能，**并不保证一次具体模拟一定会大规模暴发**。如果初始感染者很少，他们可能全部康复，疫情会在造成明显传播前结束。

\newpage

# 离散时间蒙特卡洛模拟

## 基本思路

离散时间模拟把连续时间切成长度为 $\Delta t$ 的小段，例如：

$$
\Delta t=0.1\text{ 天}
$$

然后反复执行：

1. 根据当前 $S,I,R$ 计算感染概率和康复概率；
2. 用随机数抽取本步的感染人数与康复人数；
3. 更新 $S,I,R$；
4. 推进到下一时刻。

**关键点在于：不能简单地把期望人数四舍五入。** 如果期望感染人数是 $3$，实际人数可能是 $0,1,2,3,4,\ldots$，而且这些结果出现的概率不同。正是这种随机抽样保留了疫情的波动。

## 一种常用的离散时间近似

在较小的时间步长下，可以取：

$$
p_{\mathrm{inf}}
=
1-\exp\left(-\frac{\beta I}{N}\Delta t\right)
$$

$$
p_{\mathrm{rec}}
=
1-\exp(-\gamma\Delta t)
$$

然后抽取：

$$
K_{\mathrm{rec}}\sim\operatorname{Binomial}(I,p_{\mathrm{rec}})
$$

$$
K_{\mathrm{inf}}\sim\operatorname{Binomial}(S,p_{\mathrm{inf}})
$$

更新为：

$$
S'=S-K_{\mathrm{inf}}
$$

$$
I'=I+K_{\mathrm{inf}}-K_{\mathrm{rec}}
$$

$$
R'=R+K_{\mathrm{rec}}
$$

这里先抽取原感染者的康复人数，再抽取易感者的感染人数，可以避免本步刚感染的人在同一时间步内立即康复。当 $\Delta t$ 较小时，这种模型能较好地近似连续时间随机 SIR 过程。

```{=latex}
\begin{keybox}{二项分布的作用}
$K_{\mathrm{inf}}\sim\operatorname{Binomial}(S,p_{\mathrm{inf}})$ 表示：在当前感染率下，$S$ 个易感者中每个人独立地以概率 $p_{\mathrm{inf}}$ 被感染，随机抽取本步实际新增的感染人数。
\end{keybox}
```

## 一个数值例子

假设：

$$
N=1000,\quad S=990,\quad I=10,\quad R=0
$$

$$
\beta=0.3,\quad\gamma=0.1,\quad\Delta t=0.1
$$

感染概率为：

$$
p_{\mathrm{inf}}
=
1-\exp\left(-\frac{0.3\times10}{1000}\times0.1\right)
\approx0.003
$$

因此期望新增感染人数为：

$$
990\times0.003\approx2.97
$$

但实际抽样可能是：

$$
K_{\mathrm{inf}}\in\{0,1,2,3,4,\ldots\}
$$

其中 $2$ 次或 $3$ 次比较常见，$0$ 次和 $7$ 次也可能出现，只是概率较小。

康复概率为：

$$
p_{\mathrm{rec}}=1-e^{-0.1\times0.1}\approx0.00995
$$

因此本步平均康复人数只有：

$$
10\times0.00995\approx0.10
$$

实际抽取结果很可能是 $0$ 人，偶尔是 $1$ 人。于是，有的模拟会净增加感染者，有的模拟感染者数基本不变，个别情况下甚至会减少。

## 单次模拟算法

```text
初始化 S = N - I0，I = I0，R = 0
记录初始状态

对于每一个时间步：
    根据当前 S、I 计算感染概率 p_inf
    根据当前 I 计算康复概率 p_rec

    抽取康复人数 K_rec ~ Binomial(I, p_rec)
    抽取感染人数 K_inf ~ Binomial(S, p_inf)

    S = S - K_inf
    I = I + K_inf - K_rec
    R = R + K_rec

    记录当前状态
```

如果实现时使用正态近似生成二项随机数，要注意 $I$ 或 $S$ 很小时近似可能较差，此时直接逐个进行 Bernoulli 抽样更可靠。

## 为什么叫“蒙特卡洛模拟”

**一次模拟**只得到一条可能的疫情轨迹，称为一个随机实现。

**蒙特卡洛模拟**是在相同参数下独立重复很多次，例如模拟 $1000$ 次，从而估计随机结果的统计规律。

可以得到：

- 感染者人数的均值曲线；
- 曲线波动范围；
- 感染峰值的均值和方差；
- 最终感染规模的分布；
- 疫情规模超过某个阈值的经验概率；
- 不同干预参数下结果的比较。

例如：

$$
\widehat{P}(\text{最终规模}>500)
=
\frac{\text{最终规模超过 500 的模拟次数}}
{\text{模拟总次数}}
$$

需要区分两条曲线：

- **随机模型的均值曲线**：许多随机轨迹的平均；
- **确定性模型的曲线**：直接求解微分方程得到的曲线。

二者通常很接近，但并不等同。随机模型还存在确定性模型无法描述的方差和分位数。

## 两类误差

离散时间蒙特卡洛模拟主要有两类误差：

1. **时间离散误差**：$\Delta t$ 太大时，模型偏离连续时间过程。通常减小 $\Delta t$ 可以降低这种误差。
2. **蒙特卡洛误差**：模拟次数有限，样本均值和经验概率存在随机波动。通常增加模拟次数可以降低这种误差。

因此，在研究时应分别检查：

- 减小 $\Delta t$，结果是否稳定；
- 增加模拟次数，统计结果是否稳定。

\newpage

# 连续时间 Markov 链模拟

## 模拟下一次事件，而不是固定时间步

连续时间模拟不把时间切成固定小段，而是直接回答：

> 在当前状态下，下一次感染或康复还要多久？发生哪一种事件？

假设当前总事件率为：

$$
a=\lambda+\mu
=
\frac{\beta SI}{N}+\gamma I
$$

那么，到下一次事件发生的等待时间满足：

$$
\tau\sim\operatorname{Exponential}(a)
$$

下一次事件为感染的概率是：

$$
P(\text{感染}\mid\text{发生事件})
=
\frac{\lambda}{a}
$$

为康复的概率是：

$$
P(\text{康复}\mid\text{发生事件})
=
\frac{\mu}{a}
$$

模拟完一个事件后，状态改变，总事件率也随之改变，然后重新计算。

```{=latex}
\begin{keybox}{连续时间模拟的核心循环}
计算当前总事件率 $a$ $\rightarrow$ 抽取等待时间 $\tau$ $\rightarrow$ 抽取事件类型 $\rightarrow$ 更新状态 $\rightarrow$ 重新计算 $a$。
\end{keybox}
```

## 为什么等待时间服从指数分布

指数分布对应 Markov 过程中的“无记忆性”。

在很短的时间 $dt$ 内：

$$
P(\text{发生一个事件})\approx a\,dt
$$

$$
P(\text{没有事件})\approx1-a\,dt
$$

这种“下一小段时间内发生事件的概率只取决于当前状态”的结构，正是连续时间 Markov 链。其事件等待时间服从参数为 $a$ 的指数分布。

指数分布的密度为：

$$
f(t)=ae^{-at},\quad t\ge0
$$

因此可以用均匀随机数生成等待时间：

$$
\tau=-\frac{\ln U}{a},\qquad U\sim\operatorname{Uniform}(0,1)
$$

## 连续时间模拟算法

```text
初始化 S = N - I0，I = I0，R = 0，t = 0
记录初始状态

当 I > 0 且 t < T：
    lambda = beta * S * I / N
    mu = gamma * I
    a = lambda + mu

    如果 a = 0：停止

    抽取等待时间 tau ~ Exponential(a)
    如果 t + tau > T：停止

    抽取事件类型：
        以 lambda / a 的概率发生感染
        以 mu / a 的概率发生康复

    更新 S、I、R
    t = t + tau
    记录事件发生时的状态
```

这就是常用的 **Gillespie 直接模拟算法**在 SIR 模型中的形式。

## 与转移矩阵的关系

对于较小的 $N$，也可以不模拟单条轨迹，而直接研究状态概率。

状态空间为：

$$
\mathcal{S}
=
\{(s,i,r):s+i+r=N\}
$$

构造生成矩阵 $Q$，其非对角线元素表示状态转移率，例如：

$$
Q_{(s,i,r),(s-1,i+1,r)}=\frac{\beta si}{N}
$$

$$
Q_{(s,i,r),(s,i-1,r+1)}=\gamma i
$$

对角线元素等于对应行其他元素之和的相反数。

若用行向量 $p(t)$ 表示各状态概率，则：

$$
\frac{dp}{dt}=pQ
$$

因此：

$$
p(t)=p(0)e^{Qt}
$$

但当 $N$ 较大时，状态数量增长很快，矩阵方法可能不如事件模拟高效。

## 两种模拟方法的比较

| 比较项 | 离散时间蒙特卡洛模拟 | 连续时间 Markov 链模拟 |
|---|---|---|
| 时间表示 | $t=0,\Delta t,2\Delta t,\ldots$ | 事件发生在随机连续时刻 |
| 每步随机性 | 二项分布抽取感染、康复人数 | 指数分布抽取等待时间，再抽取事件类型 |
| 是否需要 $\Delta t$ | 需要 | 不需要 |
| 时间离散误差 | 有，受 $\Delta t$ 影响 | 没有时间离散误差 |
| 实现难度 | 较低 | 中等 |
| 教学适用性 | 适合概率论课程入门 | 更适合随机过程或建模课程 |
| 常用名称 | 链二项模型、时间步近似 | Gillespie 模拟、精确事件模拟 |

两者并非完全独立：**当离散时间步长 $\Delta t\to0$ 时，合理的离散时间模型会逼近连续时间随机 SIR 模型。**

\newpage

# 三者的关系与学习建议

## 从平均趋势到随机轨迹

可以把确定性模型、随机模型和模拟方法理解为三个层次：

1. **确定性 SIR 模型**：描述平均变化趋势；
2. **随机 SIR 模型**：用随机过程描述真实个数的波动；
3. **模拟方法**：用离散时间抽样或连续事件抽样，生成随机 SIR 模型的一条条具体轨迹。

```{=latex}
\begin{center}
\begin{tikzpicture}[
  box/.style={draw=accent,fill=accent!5,rounded corners=3pt,minimum width=3.5cm,minimum height=1.2cm,align=center},
  arrow/.style={->,line width=1.0pt,draw=accent}
]
\node[box] (a) at (0,0) {确定性 SIR\\平均趋势};
\node[box] (b) at (5.1,0) {随机 SIR\\概率规律};
\node[box] (c) at (10.2,0) {模拟方法\\具体轨迹};
\draw[arrow] (a) -- (b);
\draw[arrow] (b) -- (c);
\end{tikzpicture}
\end{center}
```

## 大作业实施建议

对于课程大作业，可以按照以下顺序开展：

1. **实现基础模型**：先完成固定 $N,\beta,\gamma,I_0$ 的离散时间模拟；
2. **进行参数实验**：分别改变 $R_0=\beta/\gamma$ 和初始感染人数 $I_0$；
3. **重复模拟**：每组参数至少模拟数百次，观察分布而不只看一条曲线；
4. **统计汇总**：报告最终规模、感染峰值的均值、标准差、分位数和暴发概率；
5. **检查稳健性**：改变 $\Delta t$ 和模拟次数，确认结果不是由任意设置造成；
6. **拓展比较**：条件允许时实现 Gillespie 算法，与离散时间结果比较。

```{=latex}
\begin{keybox}{推荐的研究主线}
以“初始感染人数和基本再生数如何影响随机疫情轨迹”为研究问题，用重复模拟给出统计证据，而不是只展示一条看起来合理的曲线。
\end{keybox}
```

## 模型假设与局限

基础随机 SIR 模型通常假设：

- 人群封闭，不考虑出生、死亡迁入和外部输入病例；
- 每个感染者具有相同的传染能力；
- 个体之间随机混合；
- 康复后长期免疫；
- 不考虑检测延迟、潜伏期和个体行为差异。

因此，它更适合解释传播机制和比较干预效果，不能直接作为现实疫情的精确预测工具。若需要更贴近现实，可以逐步加入潜伏期、随机接触网络、异质性或外部输入病例等机制。

# 附录：主要符号表

```{=latex}
\footnotesize
\renewcommand{\arraystretch}{1.0}
\setlength{\LTpost}{0pt}
```

| 符号 | 含义 |
|---|---|
| $S(t)$ | 时刻 $t$ 的易感者人数 |
| $I(t)$ | 时刻 $t$ 的感染者人数 |
| $R(t)$ | 时刻 $t$ 的移除者人数 |
| $N$ | 固定总人口 |
| $\beta$ | 传染率 |
| $\gamma$ | 康复率 |
| $\lambda=\beta SI/N$ | 当前总感染率 |
| $\mu=\gamma I$ | 当前总康复率 |
| $R_0=\beta/\gamma$ | 基本再生数 |
| $\Delta t$ | 离散时间模拟的时间步长 |
| $p_{\mathrm{inf}}$ | 单个易感者在一个时间步内的感染概率 |
| $p_{\mathrm{rec}}$ | 单个感染者在一个时间步内的康复概率 |
| $K_{\mathrm{inf}},K_{\mathrm{rec}}$ | 一个时间步内的感染与康复人数 |
| $a=\lambda+\mu$ | 连续时间模型中的总事件率 |
| $\tau$ | 到下一次事件的等待时间 |
| $Q$ | 连续时间 Markov 链的生成矩阵 |
| $p(t)$ | 时刻 $t$ 的状态概率行向量 |
