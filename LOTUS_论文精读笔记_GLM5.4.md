# LOTUS: Continual Imitation Learning for Robot Manipulation Through Unsupervised Skill Discovery — 论文精读笔记

  

> **论文全称**：LOTUS: Continual Imitation Learning for Robot Manipulation Through Unsupervised Skill Discovery  

> **作者**：Weikang Wan\*, Yifeng Zhu\*, Rutav Shah\*, Yuke Zhu（UT Austin Robot Perception and Learning Lab / 北京大学）  

> **发表会议**：ICRA 2024（arXiv:2311.02058）  

> **相关链接**：[arXiv](https://arxiv.org/abs/2311.02058) | [Project Website](https://ut-austin-rpl.github.io/Lotus) | [GitHub](https://github.com/UT-Austin-RPL/Lotus)

  

---

  

## 一、研究背景与核心动机

  

### 1.1 问题背景

在开放世界中部署机器人需要具备**终身学习（Lifelong Learning / Continual Learning）**能力：机器人必须能够从不断到来的新任务序列中持续学习新的操作技能，同时不遗忘已经学过的旧任务。

  

在**持续模仿学习（Continual Imitation Learning, CIL）**设定下，每个新任务仅提供少量人类遥操作演示（Demos）和语言描述，且在学习新任务时无法完整访问所有历史任务的原始演示数据。

  

### 1.2 现有方法的局限性

1. **单体策略（Monolithic Policy）**：如直接使用 ResNet-Transformer 做微调或经验回放（ER）。模型容量固定，随着任务数量不断增长，难以有效实现知识正向迁移（Forward Transfer），在复杂视觉操作任务中容易发生灾难性遗忘。

2. **基于强化学习的技能发现（HRL）**：样本复杂度极高，通常依赖低维真实物理状态（ground-truth states），难以直接扩展到基于原始视觉输入的真实机器人操作。

3. **多任务分层模仿学习（如 BUDS）**：虽然能从演示中无监督发现技能，但假设所有任务的数据分布是**静态且预先已知的**（固定技能库），无法应对持续学习中数据分布不断变化、技能数量需要动态增长的场景。

  

### 1.3 核心思想

**LOTUS**（**L**ifel**O**ng knowledge **T**ransfer **U**sing **S**kills）的核心思想是：

> **通过无监督持续技能发现（Continual Skill Discovery），从不断到来的任务演示中构建一个动态增长的感知运动技能库（Ever-growing Skill Library），并用一个高层元控制器（Meta-Controller）灵活组合这些技能来完成新任务，同时利用经验回放（ER）避免灾难性遗忘。**

  

- **正向迁移（Forward Transfer）**：将已学技能或新发现的技能组合起来，加速新任务学习。

- **反向迁移（Backward Transfer）**：新任务中发现的技能不仅能解决新任务，还可以反过来迁移提升旧任务的表现，同时更新旧技能时借助 ER 防止遗忘。

  

---

  

## 二、问题定义与评价指标

  

### 2.1 持续模仿学习设定

- 每个视觉操作任务建模为有限时域 MDP：$\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{T}, H, \mu_0, R)$，稀疏奖励由目标谓词 $g: \mathcal{S} \mapsto \{0, 1\}$ 定义，任务 $T^m \equiv (\mu_0^m, g^m)$。

- 机器人按顺序学习 $M$ 个任务 $\{T^m\}_{m=1}^M$，分为两个阶段：

  1. **基础任务阶段（Base Task Stage）**：在初始任务集 $T^{1:m_1}$ 上学习多任务策略并构建初始技能库。

  2. **终身任务阶段（Lifelong Task Stage）**：按步骤 $c$ 依次学习后续任务 $T^{m_1:M}$。

- 每个任务 $T^m$ 提供少量专家演示 $D^m = \{\tau_i^m\}_{i=1}^N$ 和语言指令 $l^m$，使用行为克隆（BC）训练策略 $\pi(\cdot | s; l^m)$。

  

### 2.2 核心评价指标

令 $r_{i,j}$ 表示学完前 $i$ 个任务后在任务 $j$ 上的成功率：

1. **FWT（Forward Transfer，前向迁移，越高越好）**：

   $$\text{FWT} = \frac{1}{M} \sum_{m=1}^{M} r_{m,m}$$

   衡量策略刚学完新任务时的平均成功率（适应新任务的速度）。

2. **NBT（Negative Backward Transfer，负向后向迁移，越低越好）**：

   $$\text{NBT}_m = \frac{1}{M-m} \sum_{q=m+1}^{M} (r_{m,m} - r_{q,m}), \quad \text{NBT} = \frac{1}{M} \sum_{m=1}^{M} \text{NBT}_m$$

   衡量学习后续任务后，旧任务成功率的平均下降幅度（遗忘程度）。

3. **AUC（Area Under the Success Rate Curve，越高越好）**：

   $$\text{AUC}_m = \frac{1}{M-m+1} \left(r_{m,m} + \sum_{q=m+1}^{M} r_{q,m}\right), \quad \text{AUC} = \frac{1}{M} \sum_{m=1}^{M} \text{AUC}_m$$

   综合衡量 FWT 和 NBT 的整体终身学习性能。

  

---

  

## 三、核心方法详解

  

LOTUS 将策略分解为两层分层结构：

$$\pi(a_t | s_t, l) = \pi^H(\omega_t, k_t | s_t, l) \cdot \pi^L_{k_t}(a_t | s_t, \omega_t)$$

其中：

- **底层技能库** $\{\pi^L_k\}_{k=1}^{K_c}$：截至阶段 $c$ 发现的 $K_c$ 个目标条件视觉运动技能策略。

- **高层元控制器** $\pi^H$：根据当前观测历史和语言指令 $l$，选择调用第 $k_t$ 个技能并输出子目标潜变量 $\omega_t$。

  

整个框架由两大核心模块组成：**持续技能发现** 和 **带经验回放的分层模仿学习**。

  

### 3.1 基于开放世界视觉模型的持续技能发现（Continual Skill Discovery）

  

目标：将非平稳数据流中的新任务演示 $D^m$ 切分并聚类为技能分区 $\{\tilde{D}_k\}_{k=1}^{K_c}$，决定是**更新已有技能**（$k \le K_{c-1}$）还是**创建新技能**（$K_{c-1} < k \le K_c$）。

  

1. **基于 DINOv2 的时序分割（Temporal Segmentation）**

   - 沿用 BUDS 的自底向上层次聚类（凝聚聚类 Agglomerative Clustering）思想，合并语义最相似的相邻时间段。

   - **关键改进**：在终身学习的非平稳分布下，普通视觉编码器特征容易漂移。LOTUS 引入开放世界视觉大模型 **DINOv2** 提取每帧图像的语义特征，对时间段内所有帧做全局池化（Global Pooling），用余弦相似度衡量相邻片段的语义一致性。

  

2. **增量式技能聚类（Incremental Clustering）**

   - **Base 阶段**：对所有演示片段使用谱聚类（Spectral Clustering），通过遍历轮廓系数（Silhouette Score，范围 $[-1, 1]$）自动确定初始技能数量 $K_1$。

   - **Lifelong 阶段（第 $c$ 步）**：计算新时间片段与已有 $K_{c-1}$ 个技能分区的 Silhouette 值：

     - 若最高 Silhouette 值**高于阈值**：归入对应已有技能分区 $\tilde{D}_k$，用于微调更新旧技能。

     - 若**低于阈值**：说明出现了新物体交互或新动作模式，创建新的技能分区用于训练新技能。

   - 串行处理所有新片段，最终得到更新后的分区集合 $\{\tilde{D}_k\}_{k=1}^{K_c}$。

  

### 3.2 带经验回放的分层模仿学习（Hierarchical IL with ER）

  

1. **经验回放缓冲区（Memory Buffer $B_c$）**

   - 缓冲区不仅保存历史任务的演示子集，还**保留每条数据所属的技能分区标签** $B_{k,c}$。

   - **已有技能更新**：使用 $\tilde{D}_k \cup B_{k,c}$ 进行微调，保留旧知识。

   - **新技能学习**：直接使用 $\tilde{D}_k$ 从头训练。

   - 训练完成后更新缓冲区：$B_{k,c+1} = B_{k,c} \cup \tilde{D}'_k$。

  

2. **底层技能策略 $\pi^L_k$（Goal-Conditioned Visuomotor Policy）**

   - **输入**：工作空间相机 + 腕部相机图像历史（ResNet-18 编码）+ 子目标潜变量 $\omega_t$ + 正弦位置编码（Sinusoidal Positional Encoding，为 Transformer 注入时序顺序）。

   - **子目标编码器**：将时间片段中的前瞻图像（look-ahead image）编码为 $\omega_t$，与技能策略联合训练。

   - **架构与输出**：Transformer Encoder 处理 token 序列，取 $\omega_t$ 对应的输出 token 输入 **GMM（高斯混合模型）** 网络头，以建模人类演示中的多模态动作分布。

  

3. **高层元控制器 $\pi^H$（Meta-Controller）**

   - **输入**：工作空间图像历史（ResNet-18 编码）+ 机器人本体感知（Proprioception）+ 语言指令 $l^m$（BERT 编码）+ 正弦位置编码。

   - **架构与输出**：Transformer Encoder + **cVAE（条件变分自编码器）**，通过最小化 ELBO 损失，预测多模态的技能索引 $k_t$ 和子目标潜变量 $\omega_t$。

   - **监督信号**：$k_t$ 的标签来自聚类分区结果，$\omega_t$ 的监督来自联合训练的子目标编码器。

   - **动态技能数掩码（Logit Masking）**：

     - 预设一个足够大的最大技能输出维度 $K_{\max}$。

     - 在阶段 $c$，对输出 logits $z \in \mathbb{R}^{K_{\max}}$ 施加二值掩码：若 $k \le K_c$ 则 $z'_k = z_k$，否则 $z'_k = -\infty$，再做 Softmax。

     - **优点**：相比直接对概率重加权，避免了数值不稳定；且在评估旧任务时不回退掩码，允许新技能**反向迁移**到旧任务中。

  

---

  

## 四、实验设置与核心结果

  

### 4.1 实验基准

- **仿真环境（LIBERO）**：

  - `LIBERO-OBJECT`（10 任务，测物体概念迁移）

  - `LIBERO-GOAL`（10 任务，测动作/目标迁移）

  - `LIBERO-50`（50 个厨房任务，综合评测）

  - 设定：Base 阶段每任务 50 条演示，Lifelong 阶段每任务 10 条演示，ER 缓冲每任务保存 5 条演示。

- **真机环境（MUTEX）**：

  - 50 个真实世界操作任务（如“打开空气炸锅并把装热狗的碗放进去”）。

  - 设定：Base 阶段 25 任务（每任务 30 条演示），Lifelong 阶段 5 步 × 5 任务（每任务 10 条演示），ER 缓冲每任务 5 条。

  

### 4.2 对比基线

- `Sequential`：ResNet-Transformer 顺序微调（无 ER）。

- `ER`：带经验回放的单体 ResNet-Transformer（无技能结构）。

- `BUDS`：多任务分层技能发现方法，每步用相同架构重训练。

- `LOTUS-ft`：LOTUS 去掉 ER，仅在新任务数据上微调。

  

### 4.3 核心实验结论

1. **仿真主实验**：LOTUS 在三个 LIBERO 套件上全面超越所有 SOTA 基线，终身学习阶段平均成功率比最强基线（ER）**高出 11% 以上**。

   - 有趣现象：单体策略中，`ER` 的 FWT 往往不如 `Sequential`；但分层策略中，`LOTUS` 的 FWT 显著优于 `LOTUS-ft`，证明**技能的归纳偏置（Inductive Bias）与经验回放结合**对正向迁移至关重要。

2. **真机实验（MUTEX 50 任务）**：对比最强基线 ER，LOTUS 取得：

   - **FWT**：50（**+11%**，新任务学得更快）

   - **NBT**：21（**+2%**，旧任务保持有竞争力的低遗忘）

   - **AUC**：56（**+9%**，综合性能大幅领先）

   - 定性可视化表明，LOTUS 不仅将旧技能（如“拉抽屉”）迁移到新任务（如“推烤箱托盘”），还能将新技能（如“放碗”）反向迁移到旧任务（如“放面包”）。

3. **消融实验（在 LIBERO-GOAL 上进行）**：

   - **是否动态增加新技能**：若固定技能库不新增技能，FWT 下降 13.0%，NBT 恶化 3.0%，AUC 下降 7.0%，证明持续扩展技能库的必要性。

   - **样本效率**：逐步增加 ER 的演示数量（10 → 15 → 20 → 25 条），AUC 分别为 0.47 → 0.53 → 0.53 → 0.57。ER 需要 **25 条演示**才能超过 LOTUS，说明 LOTUS 具有显著更高的数据效率。

   - **视觉骨干网络选择**：对比 **DINOv2**、**R3M**、**CLIP** 用于技能发现，效果排序为 **DINOv2 > R3M >> CLIP**（DINOv2 的开放世界密集语义特征最适合跨任务时序分割与聚类）。

  

---

  

## 五、局限性与未来方向

  

论文明确指出了两点局限性：

1. **依赖遥操作专家演示**：目前仍需人类通过遥操作收集每个新任务的演示数据，未来可探索从**人类视频（Human Videos）**中无监督发现技能。

2. **经验回放的存储开销**：虽然每任务仅存 5 条演示，但当任务规模扩展到数千个时，仍会带来较大的内存负担，未来需要研究对历史任务数据的压缩方法。

  

---

  

## 六、个人思考与科研启发（结合持续模仿学习方向）

  

1. **核心范式价值**：LOTUS 证明了在持续模仿学习中，**“动态模块化/技能发现 + 经验回放”**是打破稳定性-可塑性困境（Stability-Plasticity Dilemma）的非常有效的路径——技能库提供了天然的结构化归纳偏置，而 ER 保证了底层策略和高层路由不崩溃。

2. **可迁移到其他具身场景（如四足机器人持续模仿导航）**：

   - **视觉特征与分割**：DINOv2 对场景语义变化的鲁棒性同样适用于四足导航中的地形/行为片段切分（如“爬坡”、“转弯”、“越障”等运动原语发现）。

   - **动态技能库与掩码路由**：通过预设 $K_{\max}$ + Logit Masking 解决策略输出维度随任务增长的问题，工程上非常简洁且可直接复用。

   - **潜在改进点**：LOTUS 的技能聚类完全基于视觉特征相似度（DINOv2），在四足 locomotion 中，不同地形下视觉差异大但本体动力学（Proprioception）可能相似，或视觉相似但接触动力学不同——因此若迁移到导航任务，可考虑**视觉-本体多模态特征融合**进行技能发现与聚类。

  

---

  

## Sources

- [arXiv:2311.02058](https://arxiv.org/abs/2311.02058)

- [LOTUS Project Website](https://ut-austin-rpl.github.io/Lotus)

- [LOTUS GitHub Repository](https://github.com/UT-Austin-RPL/Lotus)

- [IEEE Xplore (ICRA 2024)](https://ieeexplore.ieee.org/iel8/10609961/10609862/10611129.pdf)

- [Video Presentation (YouTube)](https://www.youtube.com/watch?v=8ay70F8rCQo)