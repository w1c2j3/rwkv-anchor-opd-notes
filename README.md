# RWKV-AnchorOPD：面向长程可验证任务的结果锚定、保号特权在线蒸馏

> **语言 / Language**：**中文** | [English](./README.en.md)  
> **发布日期**：2026-12-28  
> **研究对象**：**RWKV 架构**（面向长程可验证任务的后训练研究）  
> **在线阅读**：[中文网页版](https://w1c2j3.github.io/rwkv-anchor-opd-notes/) | [English Web Version](https://w1c2j3.github.io/rwkv-anchor-opd-notes/en.html)  
> **开源算子**：[Alic-Li/rwkv_lightning_cuda#101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101)（已合入主线）  
> **研究与公开边界**：本研究专门针对 **RWKV 线性状态循环架构**在长程可验证任务上的后训练信用分配问题展开；本文分享 `RWKV-AnchorOPD` 的核心问题诊断、数学不变量设计与已合入开源主线的底层训练算子，相关系统验证与工程打磨仍在持续迭代中。

---

## 0. 一页核心摘要（Executive Summary）

在面向多步推理与长程可验证任务（例如复杂代码修改、多轮环境交互与自检纠错）的后训练中，研究者普遍面临一个经典两难：

1. **纯结果级稀疏监督太“粗”**：一条跨越十几轮、数千 token 的交互轨迹，最终往往只有一个二元或标量结果信号。将同一个常数权重平均摊派给轨迹中的每一个 token，既无法指出“究竟哪一步推理决定了成败”，也会导致长序列梯度方差居高不下。
2. **朴素在线教师蒸馏太“偏”**：一个自然直觉是引入更强的教师模型，对学生生成的在策略轨迹逐 token 提供稠密引导（On-Policy Distillation, OPD）。但在多步可验证任务里，如果教师处于**盲态**（看不到事后验证结果或参考解），教师给出的往往是它自身的语言风格与路径偏好，而非对当前探索是否正确的判断——直接叠加到优化目标里，极易引发方向漂移，甚至把最终正确轨迹里的有效探索压低、把错误轨迹里的流畅废话放大。

为同时解决这两个问题，我们提出 **`RWKV-AnchorOPD`**（Outcome-Anchored, Zero-Mean, Sign-Preserving Privileged On-Policy Distillation），其核心由**三条不可违背的数学不变量**构成：

- **特权差分去偏（Privileged PMI）**：对比同一教师在「引入事后参考上下文 $z$（特权视角）」与「不引入 $z$（盲态视角）」下的条件对数概率差，抵消教师自身的风格先验，只提取与解题正确性直接相关的净信息增益。
- **结果严格锚定与保号（Strict Sign Preservation）**：教师信号绝不允许推翻可验证的终局结果，而是作为严格正值的有界乘法调制器作用于外层结果锚点之上——**通过的轨迹永不在局部变负，失败的轨迹永不在局部变正**。
- **轨内分角色零均值守恒（Within-Trajectory Role-Wise Zero-Mean）**：在单条轨迹内部、按 token 语义角色分别做零均值标准化，同时令结构与格式 token 严格保持中性（调制因子恒为 $1$），保证整条轨迹的净权重总和守恒，只做“高价值决策点的信用重分配”，不制造系统性偏移。

目前，`RWKV-AnchorOPD` 的核心 C++ 训练算子与接口诊断能力已通过 [Alic-Li/rwkv_lightning_cuda#101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101) 合入主线开源，供社区自由检验与接入。

---

## 1. 问题起点：为什么“盲态在线教师蒸馏”会在长程任务中适得其反？

设学生在多步任务中生成了一条轨迹 $\tau = (x_1, x_2, \dots, x_T)$，经外部可验证器判定后得到一个轨迹级结果锚点 $A^{\text{out}} \in \mathbb{R}$（成功为正，失败为负）。我们希望在 $t = 1, \dots, T$ 上分配逐 token 的训练权重 $w_t$。

### 1.1 两种常见路线的结构性缺陷

| 方案 | 信用分配粒度 | 抗教师风格偏置 | 终局结果方向保真 | 轨迹净权重守恒 | 主要隐患 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **纯终局标量分配**（$w_t \equiv A^{\text{out}}$） | 粗（整轨相同） | 天然免疫 | 严格保证 | 天然守恒 | 长轨迹上有效决策与冗余铺垫拿同等权重，收敛慢、信噪比低 |
| **盲态在线教师蒸馏**（直接加权 $\log P_T(x_t\mid h_t)$） | 细（逐 token） | **脆弱** | **易被破坏** | **不守恒** | 教师看不到结果，用自身风格覆盖学生有效探索；易造成局部变号与分布漂移 |
| **`RWKV-AnchorOPD`**（结果锚定 + 保号特权 PMI） | **细（逐 token）** | **差分抵消** | **严格保号** | **轨内零均值守恒** | 需要可构造特权上下文 $z$ 的可验证场景 |

### 1.2 拆解“盲态教师错配”（Blind-Teacher Mismatch）

为什么更强的教师模型在盲态下反而可能帮倒忙？根源在于两个耦合效应：

1. **风格先验掩盖正确性信号**：即使学生采用了一条完全正确且通过验证的解题路径，只要其措辞习惯、思考展开方式或工具调用顺序与教师模型的默认偏好不同，盲态教师就会给出很低的 $\log P_T(x_t \mid h_t)$。如果把这种低概率直接当作负奖励，模型学到的不是“如何把题做对”，而是“放弃自己原本能做对的策略去模仿教师表面文风”。
2. **符号翻转破坏可验证锚点**：在非保号的加性蒸馏公式（例如 $w_t = A^{\text{out}} + \lambda \cdot s_t$）下，当教师在局部给出大幅负信号时，即使整条轨迹已经通过全部验证（$A^{\text{out}} > 0$），部分 token 的净权重 $w_t$ 仍会翻转成负值；反之，失败轨迹（$A^{\text{out}} < 0$）中措辞工整却走偏方向的部分可能被教师翻正。一旦结果锚点失守，训练极易在可验证目标上出现退化。

---

## 2. 核心设计：`RWKV-AnchorOPD` 的三条数学不变量

为了既获得强教师的逐 token 细粒度信用辨识能力，又绝不牺牲可验证结果的严谨锚定，`RWKV-AnchorOPD` 将蒸馏信号与结果锚点严格解耦为三步：

```mermaid
flowchart LR
    H["学生轨迹前缀 h_t 与生成 token x_t"] --> P["特权视角教师 log P_T(x_t | h_t, z)"]
    H --> B["盲态视角教师 log P_T(x_t | h_t)"]
    Z["事后验证参考上下文 z"] --> P
    P --> PMI["特权差分去偏\nPMI_t = log P_priv - log P_blind"]
    B --> PMI
    PMI --> ZN["轨内分角色零均值标准化\n(结构 token 强制中性)"]
    ZN --> MOD["有界保号乘法调制\nm_t = clip(1 ± λ · z̃_t, α_min, α_max)"]
    OUT["可验证终局结果锚点 A_out"] --> MUL["最终 token 权重\nw_t = m_t · A_out"]
    MOD --> MUL
```

### 2.1 不变量一：特权差分去偏（Privileged PMI）

给定同一教师模型 $T$、学生轨迹历史前缀 $h_t$，以及仅在事后可见的参考上下文 $z$（privileged context，例如验证通过后的参考信息），我们不直接使用教师的绝对对数概率，而是计算同一教师在“看到 $z$”与“看不到 $z$”之间的条件逐点互信息增量：

$$\text{PMI}_t = \log P_T(x_t \mid h_t, z) - \log P_T(x_t \mid h_t)$$

从信息论与贝叶斯视角看，这一差分同时具备两层核心含义：

1. **贝叶斯等价——隐式过程势能差分（学生在学什么？）**  
   由条件概率恒等式 $P_T(x_t, z \mid h_t) = P_T(x_t \mid h_t, z)\,P_T(z \mid h_t) = P_T(z \mid h_t, x_t)\,P_T(x_t \mid h_t)$，两边相除立得：

   $$\text{PMI}_t = \log \frac{P_T(x_t \mid h_t, z)}{P_T(x_t \mid h_t)} \;\equiv\; \log \frac{P_T(z \mid h_t, x_t)}{P_T(z \mid h_t)} = \Phi_T(h_{t+1}) - \Phi_T(h_t)$$

   其中 $\Phi_T(h_t) = \log P_T(z \mid h_t)$ 是教师在前缀 $h_t$ 下对可验证目标 $z$ 的后验对数似然。这意味着：左式虽然只需教师两次前向即可高效算得，但它在数学上**严格等价于衡量「学生自己在当前步生成的动作 $x_t$，让整条轨迹通向正确解 $z$ 的后验概率提升了多少」**。教师在此充当的是**零样本隐式过程价值函数**，而轨迹 $(h_t, x_t) \sim \pi_\theta$、终局锚点 $A^{\text{out}}$ 与最终参数更新 $\nabla_\theta \log \pi_\theta(x_t \mid h_t)$ 全部作用在**学生自身策略**上。

2. **为何在跨架构蒸馏中刻意消去盲态师生模仿项？**  
   将一般的特权蒸馏信号拆解为两项：

   $$\log \frac{P_T(x_t \mid h_t, z)}{\pi_\theta(x_t \mid h_t)} = \underbrace{\log \frac{P_T(x_t \mid h_t)}{\pi_\theta(x_t \mid h_t)}}_{\text{盲态师生模仿项}} + \underbrace{\log \frac{P_T(x_t \mid h_t, z)}{P_T(x_t \mid h_t)}}_{\text{特权信息增量项 }(\text{PMI}_t)}$$

   在同模型自蒸馏中，第一项恒为零；但**恰恰在跨架构场景（例如 RWKV 学生与外部异构强教师）下，第一项严重混杂了词表切分粒度、概率标定与表面文风差异，反而是盲态教师错配的主要噪声源**。`RWKV-AnchorOPD` 刻意投影掉第一项、只保留第二项 $\text{PMI}_t$，从而在根源上剥离教师文风偏置：
   - 若 $x_t$ 只是常规语言习惯或固定模板，是否给出 $z$ 几乎不改变教师概率，$\text{PMI}_t \approx 0$；
   - 若 $x_t$ 是直指根因的关键洞察或动作，知道 $z$ 的教师会显著提高置信度，$\text{PMI}_t > 0$；
   - 若 $x_t$ 偏离了正确方向，知道 $z$ 的教师反而会下调置信度，$\text{PMI}_t < 0$。

为防止个别极端长尾 token 支配整条轨迹的方差，对原始信号施加对称截断：

$$\hat{p}_t = \operatorname{clip}\!\big(\text{PMI}_t,\ -c_{\text{pmi}},\ +c_{\text{pmi}}\big)$$

### 2.2 不变量二：轨内分角色零均值守恒（Within-Trajectory Role-Wise Zero-Mean）

有了去偏后的 $\hat{p}_t$，下一个关键问题是：**在什么范围内做标准化？**

如果跨整个 batch 做标准化，不同任务难度与不同轨迹长度会互相污染，还会引入非零的系统偏移（例如当一个 batch 中大多数 token 呈轻微负偏态时，会系统性压低整批样本的更新幅度）。因此，`RWKV-AnchorOPD` 坚持两项约束：

1. **严格限定在单条完整轨迹内部（Within-Trajectory）**：即使长轨迹在工程实现中被分段送入训练，也必须通过统一的 `episode_id` 重新聚合回整条轨迹再计算统计量，避免分段截断破坏零均值守恒。
2. **按语义角色独立归一化 + 结构中性化（Role-Wise + Neutral Mask）**：
   - 语法分隔符、格式壳、协议包装符等不承载决策语义的位置被标记为**中性类（`token_class = 0`）**，其调制因子强制锁定为 $1$，绝不把教师噪声注入格式骨架。
   - 对于承载语义的 token 集合（例如推理思考、关键动作、结论输出等不同语义类 $c > 0$），在单条轨迹内对每一有效类 $S_c$ 分别计算均值 $\mu_c$ 与受保护标准差 $\tilde{\sigma}_c = \max(\sigma_c, \sigma_{\min})$（若某类有效 token 数不足最小阈值，则回退到整条轨迹有效语义 token 集合共享统计量）：

$$\tilde{z}_t = \operatorname{clip}\!\left(\frac{\hat{p}_t - \mu_c}{\tilde{\sigma}_c},\ -z_{\text{clip}},\ +z_{\text{clip}}\right)$$

并对截断后的 $\tilde{z}_t$ 在所属分组内再次执行一次**重中心化（re-centering）**：

$$\bar{z}_t = \tilde{z}_t - \frac{1}{|S_c|}\sum_{j \in S_c} \tilde{z}_j$$

这一步看似细微，却至关重要：即使原始 PMI 分布严重偏态、触及 $\pm z_{\text{clip}}$ 边界，重中心化依然保证在任意输入分布下严格满足：

$$\sum_{t \in S_c} \bar{z}_t = 0$$

### 2.3 不变量三：结果锚定与严格保号调制（Outcome-Anchored Sign-Preserving Modulation）

最后，将零均值信号 $\bar{z}_t$ 以**乘法调制器**的形式作用在外层可验证结果锚点 $A^{\text{out}}$ 之上，并且根据 $A^{\text{out}}$ 的符号自动取反：

$$m_t = \begin{cases}
\operatorname{clip}\!\big(1 + \lambda \bar{z}_t,\ \alpha_{\min},\ \alpha_{\max}\big), & A^{\text{out}} > 0 \\[6pt]
\operatorname{clip}\!\big(1 - \lambda \bar{z}_t,\ \alpha_{\min},\ \alpha_{\max}\big), & A^{\text{out}} < 0 \\[6pt]
1, & \text{中性位置或 } A^{\text{out}} = 0
\end{cases}$$

$$w_t = m_t \cdot A^{\text{out}}, \qquad \text{其中 } 0 < \alpha_{\min} \le 1 \le \alpha_{\max},\ \lambda \ge 0$$

这个对称反号设计具有非常直观的物理含义：

| 轨迹终局结果 | Token 特权 PMI 表现 | 调制因子 $m_t$ | 最终训练行为 |
| :--- | :--- | :---: | :--- |
| **成功轨迹**（$A^{\text{out}} > 0$） | 高 PMI（$\bar{z}_t > 0$，关键正确决策） | $m_t \in (1, \alpha_{\max}]$ | **加倍强化**真正促成成功的决策点 |
| **成功轨迹**（$A^{\text{out}} > 0$） | 低 PMI（$\bar{z}_t < 0$，弯路或冗余尝试） | $m_t \in [\alpha_{\min}, 1)$ | **适度降权**，但仍严格保持正向，绝不惩罚成功轨迹 |
| **失败轨迹**（$A^{\text{out}} < 0$） | 低 PMI（$\bar{z}_t < 0$，导致跑偏的错误步骤） | $m_t \in (1, \alpha_{\max}]$ | **加重抑制**真正导致失败的根因步骤 |
| **失败轨迹**（$A^{\text{out}} < 0$） | 高 PMI（$\bar{z}_t > 0$，失败轨迹中仍合理的铺垫） | $m_t \in [\alpha_{\min}, 1)$ | **减轻误杀**，但仍严格保持负向，绝不错误强化失败轨迹 |

由此直接导出四条硬性数学性质：

1. **零符号翻转（Zero Sign Violations）**：因为 $\alpha_{\min} > 0$，任意位置恒有 $\operatorname{sign}(w_t) = \operatorname{sign}(A^{\text{out}})$。
2. **轨内净权重守恒（Exact Conservation in Unclamped Regime）**：由于 $\sum \bar{z}_t = 0$，未触边界时整条轨迹总梯度质量与纯终局基线严格相等，仅重新聚焦到高信息量决策 token 上。
3. **精确零退化（Exact Identity Reduction）**：当 $\lambda = 0$ 时，$m_t \equiv 1$，$w_t$ 逐位精确退化为原始外层结果锚点。
4. **有界鲁棒性（Bounded Modulation）**：无论教师对单点输出多大波动，调制幅度始终受控于 $[\alpha_{\min}, \alpha_{\max}]$，天然免疫离群点引发的梯度爆炸。

---

## 3. 为什么这套不变量对线性状态循环架构（RWKV）尤其重要？

相较于显式保留全部历史 KV 的架构，RWKV 等线性状态循环架构依靠固定维度的递归隐状态在长上下文中持续维护任务记忆。这一结构特点在长程信用分配中放大了两类敏感性：

- **长程梯度累积放大非零均值偏置**：在递归结构中，后段 token 的梯度会沿着时间维度穿过隐状态连续反传到前段上下文。若蒸馏信号本身带有系统性偏移（非零均值）或风格偏置，它会在长程状态更新上不断叠加，导致隐状态记忆动力学漂移。
- **结构/格式 token 污染代价更高**：多步任务高度依赖稳定的输出格式与状态切换边界。若把教师的细粒度波动直接施加到格式分隔符与协议外壳上，极易诱发循环架构的格式失稳或停机异常。

`RWKV-AnchorOPD` 通过**差分去偏 + 轨内零均值守恒 + 结构中性化 + 严格保号**，把外部强教师的知识严格限制在“语义决策点之间的相对权重重分配”子空间内，既弥补了稀疏结果监督的信用分配粗糙度，又最大程度保护了线性循环状态的长期稳定性。

---

## 4. 已开源的底层训练算子（`rwkv_lightning_cuda` PR #101）

为了方便社区直接验证上述数学不变量，我们已将 `RWKV-AnchorOPD` 的核心算子以纯 C++、后端无关的形式合入公开仓库 [Alic-Li/rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda)（[PR #101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101)，已通过 Linux/Windows 多版本 CUDA CI 并合入 `main`）：

- **核心头文件**：`include/rwkv/bf16_training/anchor_opd.hpp`
- **双路径统一接入**：
  - 在线服务端训练接口（`/v1/train` 与 `/health` 状态透出）；
  - 离线数据流训练器（JSONL segment 扩展）。
- **核心公开接口概念**（详见 [PR #101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101) 附带的接口说明）：
  - **输入字段**：样本或轮次级等长数组 `teacher_pmi`（或成对传入 `teacher_priv_logprobs` 与 `teacher_blind_logprobs`，支持 `null` 标记中性位置）、可选 `token_classes`（`0` / `null` 强制中性，正整数区分语义类）、可选 `episode_id`（跨分段轨迹聚合）；
  - **内置自检遥测**：训练响应实时返回 `active_tokens`、`neutral_tokens`、`max_zero_mean_residual`、`sign_violations`、`mean_factor`、`clamp_low_fraction`、`clamp_high_fraction` 与 `pass_minus_fail_pmi`；
  - **自动化单测覆盖**：`test/training/anchor_opd_test.cpp` 及配套 HTTP 端到端测试直接对严重偏态输入下的零符号翻转（`sign_violations == 0`）、机器精度零均值守恒（`max_zero_mean_residual < 1e-12`）、中性位置恒等不变、跨分段聚合以及 $\lambda = 0$ 精确退化做硬断言。

### 机制验证状态（截至 2026-12-28）

在当前阶段的机制核验与受控诊断中，我们已经确认以下底层性质全部稳定成立：

- **数学不变量严格成立**：在极端偏态压力测试与真实训练流水线中，符号翻转数恒为 `0`，重中心化后的轨内零均值残差稳定在机器浮点精度量级（$< 10^{-12}$），$\lambda = 0$ 与基线逐位一致；
- **去偏信号具备真实方向辨识力**：与盲态教师直接蒸馏相比，特权差分 PMI 显著降低了步间梯度噪声，且在同题配对诊断中稳定呈现“成功轨迹平均 PMI 高于失败轨迹”的正向分离；
- **工程稳定性就绪**：底层算子与诊断闭环已在跨平台 CI 与长程多步运行中验证稳定。

---

## 5. 持续迭代方向（Ongoing Iteration）

围绕 **RWKV** 在长程可验证任务上的后训练稳定性与上限提升，我们正持续推进以下方向的系统迭代：

- [ ] **全维度公开基准验证**：在统一透明协议下持续优化并验证任务通过率、综合得分与长程执行稳定性；
- [ ] **通用能力留存验证**：确保面向长程任务的后训练不以牺牲 RWKV 的基础语言、代码与长上下文通用能力为代价；
- [ ] **系统对照与敏感性消融**：在同口径条件下完善“纯结果基线 vs 盲态蒸馏 vs `RWKV-AnchorOPD`”的对照曲线与超参边界分析；
- [ ] **长程状态动力学深化**：进一步研究细粒度信用重分配与 RWKV 线性递归状态记忆之间的耦合规律。

---

## 引用（Citation）

如果你在研究或工程中参考了 `RWKV-AnchorOPD` 的设计思想或开源算子，欢迎引用：

```bibtex
@misc{rwkv_anchor_opd_2026,
  title  = {RWKV-AnchorOPD: Outcome-Anchored, Sign-Preserving Privileged On-Policy Distillation for Long-Horizon Verifiable Tasks},
  author = {w1c2j3},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/w1c2j3/rwkv-anchor-opd-notes}
}
```

## 参考与链接

- 开源底层训练算子（已合入主线）：[Alic-Li/rwkv_lightning_cuda#101](https://github.com/Alic-Li/rwkv_lightning_cuda/pull/101)
- 本文 GitHub 仓库：[w1c2j3/rwkv-anchor-opd-notes](https://github.com/w1c2j3/rwkv-anchor-opd-notes)

> 欢迎通过 GitHub Issue 交流关于特权蒸馏、长程信用分配与线性状态模型后训练的想法与批评。
