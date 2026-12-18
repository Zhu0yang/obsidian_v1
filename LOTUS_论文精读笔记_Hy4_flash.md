# LOTUS 论文精读笔记

> **论文**：LOTUS: Continual Imitation Learning for Robot Manipulation Through Unsupervised Skill Discovery
> **作者**：Weikang Wan¹², Yifeng Zhu¹*, Rutav Shah¹*, Yuke Zhu¹（¹ UT Austin，² 北京大学；* 共同一作）
> **发表**：ICRA 2024, pp. 537–544｜arXiv:2311.02058v4（2024-11-23）
> **项目主页**：https://ut-austin-rpl.github.io/Lotus/ ｜**代码**：https://github.com/UT-Austin-RPL/Lotus
> **关键词**：持续模仿学习、无监督技能发现、终身机器人学习、分层策略、经验回放、DINOv2

**一句话概括**：LOTUS 在"任务一个接一个到来、旧任务数据不能完整保留"的设定下，用 **DINOv2 特征做无监督时序切分 + 增量聚类**，把演示数据组织成**不断长大的技能库**，再用一个带**动态掩码**的元控制器组合技能；配合经验回放，同时做到学新任务快（forward transfer）和忘旧任务少（backward transfer）。

---

## 1. 研究背景与动机

### 1.1 目标场景
家庭机器人会遇到从未见过的新电器、新任务，必须**边用边学**。这要求策略在持续变化的分布下不断适应，同时不能把已学会的行为忘掉。

### 1.2 现有两条路线的问题

| 路线 | 代表 | 致命缺陷 |
|---|---|---|
| 单体网络（monolithic policy）持续学习 | Sequential 微调、ER 等 | 容量固定，任务无限增长时计算与存储负担不可持续；对视觉操作这种复杂域知识迁移效率低 |
| 分层技能方法 | BUDS、基于 HRL 的技能发现 | 技能集**固定**，无法表达新行为；HRL 类方法样本复杂度高，且常依赖真值物理状态，难上真机 |
| 分层模仿学习 | Relay、BC 分解类 | 只处理单任务或先验已知的固定任务集，假设状态-动作分布不变，无法应对非平稳数据流 |

### 1.3 本文思路
利用任务轨迹中的**重复时序片段**作为可复用技能，把策略分解为「高层选技能 + 低层执行技能」。技能库既**更新旧技能**（抗遗忘）又**新增技能**（表达新行为）。监督信号来自少量人类遥操作演示，因此是模仿学习而非 RL，样本效率高。

**三项贡献**（原文自述）：
1. 提出从带演示的新任务流中持续发现感觉运动技能的分层学习算法；
2. 证明技能结构比基线更有效地迁移知识到新操作任务；
3. 系统分析性能并成功部署到真实机器人硬件。

---

## 2. 问题形式化

### 2.1 视觉操作 MDP
有限时域 MDP：$\mathcal{M}=(\mathcal{S},\mathcal{A},\mathcal{T},H,\mu_0,R)$

- $\mathcal{S}$：原始感知（RGB 图像 + 本体感受）；$\mathcal{A}$：电机指令；$\mathcal{T}:\mathcal{S}\times\mathcal{A}\mapsto\mathcal{S}$；$H$：回合最大长度；$\mu_0$：初始状态分布。
- 稀疏奖励：目标谓词 $g:\mathcal{S}\mapsto\{0,1\}$，任务 $T^m\equiv(\mu_0^m,g^m)$。
- 目标：$\max_{\pi}J(\pi)=\mathbb{E}_{s_t,a_t\sim\pi,\mu_0}\left[\sum_{t=1}^{H}g(s_t)\right]$（**仅用于定义目标，训练不用奖励**）。

### 2.2 持续模仿学习设定
机器人顺序学习 $M$ 个任务，形成任务流 $T^{1:m_1},T^{m_1:m_2},\dots,T^{m_{C-1}:m_C}$：

- **Base task stage**：在前 $m_1$ 个任务上学一个多任务策略，建立初始技能库；
- **Lifelong task stage**：之后按顺序学习剩余任务（方法描述中假设每步学 1 个任务）。

每个任务给 $N$ 条专家遥操作演示 $D^m=\{\tau_i^m\}_{i=1}^N$，$\tau_i^m=\{(s_t,a_t)\}_{t=1}^{t_m}$（$t_m<H$），外加语言描述 $l^m$。策略条件于观测与任务描述：$\pi(\cdot|s;l^m)$，用行为克隆（BC）训练。

**核心约束**：学 $T^m$ 时已无法完整访问 $\{D^p:p<m\}$，直接多任务训练会因记忆瓶颈产生灾难性遗忘。

### 2.3 三个评价指标（均基于成功率）
记 $r_{i,j}$ = "刚学完前 $i$ 个任务后，在任务 $j$ 上的成功率"：

$$
\text{FWT}=\sum_{m\in[M]}\frac{r_{m,m}}{M}
\quad\text{（越高：学新任务越快）}
$$

$$
\text{NBT}=\sum_{m\in[M]}\frac{\text{NBT}_m}{M},\qquad
\text{NBT}_m=\frac{1}{M-m}\sum_{q=m+1}^{M}\bigl(r_{m,m}-r_{q,m}\bigr)
\quad\text{（越低：旧任务保持越好、遗忘越少）}
$$

$$
\text{AUC}=\sum_{m\in[M]}\frac{\text{AUC}_m}{M},\qquad
\text{AUC}_m=\frac{1}{M-m+1}\left(r_{m,m}+\sum_{q=m+1}^{M}r_{q,m}\right)
\quad\text{（越高：全程平均成功率越高）}
$$

> ⚠️ 阅读表格时注意 **NBT 越低越好**，与 FWT/AUC 方向相反。

---

## 3. 方法：LOTUS

### 3.1 总体框架
两级策略分解（在 lifelong 第 $c$ 步）：

$$
\pi(a_t|s_t,l)=\underbrace{\pi^{H}(\omega_t,k_t|s_t,l)}_{\text{元控制器}}\;\underbrace{\pi^{L}_{k_t}(a_t|s_t,\omega_t)}_{\text{第 }k_t\text{ 个技能}}
$$

- $k_t\in[K_c]$：当前已发现的技能索引；$\omega_t$：子目标（subgoal）参数；$K_c$：到第 $c$ 步为止的最大技能数。
- 两个过程：
  1. **持续技能发现（open-world perception）**：DINOv2 特征 → 时序切分 → 增量聚类 → 更新/新增技能；
  2. **分层策略学习（with ER）**：训练技能库 + 元控制器，用经验回放抗遗忘。

新任务演示被切成最多 $K_c$ 个分区 $\{\tilde{D}_k\}_{k=1}^{K_c}$：
- $k\le K_{c-1}$：用该分区**微调已有技能** $\pi^L_k$；
- $K_{c-1}<k\le K_c$：用该分区**训练新技能**；
- 分区为空则不更新。
- Base stage 等价于"多任务设定下的持续技能发现"。

### 3.2 持续技能发现

#### （1）基于开放世界视觉模型的时序切分
- 沿用 BUDS 的 **bottom-up 层次聚类（agglomerative clustering）**：把每条演示自底向上合并"时间相邻且语义最相似"的片段，形成任务层级，再从中确定时序片段。
- **难点**：lifelong 下数据分布非平稳，"语义相似度"必须稳定。
- **解法**：用 **DINOv2**（开放世界图像特征）作为固定的语义度量。对每个时序片段内所有帧的 DINOv2 特征做 **global pooling**，再用相邻片段 pooling 特征间的 **cosine similarity** 衡量相似度。
  - 片段 $s_i$ 与已有分区 $P_k$ 的相似度可写作：$\mathrm{sim}(s_i,P_k)=\frac{1}{|P_k|}\sum_{s_j\in P_k}\frac{f(s_i)\cdot f(s_j)}{\|f(s_i)\|\|f(s_j)\|}$，$f(\cdot)$ 为 DINOv2 特征。

#### （2）增量技能聚类
- **Base stage**：用 **spectral clustering** 把演示划成 $K_1$ 个技能；$K_1$ 由 **Silhouette 方法**在 $[-1,1]$ 上遍历整数取最高值确定。
- **Lifelong stage 第 $c$ 步**：计算新时序片段与前 $K_{c-1}$ 个分区的 Silhouette 值：
  - 高于阈值 → 分入 Silhouette 值最高的已有分区（**支撑 backward transfer**）；
  - 低于阈值 → 新建分区（**支撑 forward transfer**）。
  - 所有片段**串行**处理。原文称初步实验表明对阈值在一定范围内鲁棒。
- 最终得到 $\{\tilde D_k\}_{k=1}^{K_c}$，每个分区对应一个已有技能或新技能。

### 3.3 分层模仿学习 + 经验回放

#### （1）记忆机制
- 训练数据 = 新任务演示 $D^m$ ∪ 记忆缓冲区 $B_c$ 中的样例，用 BC 训练。
- 学完任务后存一部分演示：$B_{c+1}=B_c\cup D'^{m}$，$D'^m\subset D^m$。
- 缓冲区**保留技能分区信息**：技能 $k$ 在第 $c$ 步的样例记为 $B_{k,c}$。
  - 旧技能：$\tilde D_k\cup B_{k,c}$ 微调；新技能：直接在 $\tilde D_k$ 上训练。
  - 更新：$B_{k,c+1}=B_{k,c}\cup\tilde D'^{}_k$，$\tilde D'_k\subset\tilde D_k$。

#### （2）技能策略 $\pi^L_k$（goal-conditioned visuomotor policy）
- **子目标编码**：时序片段中的 look-ahead images → subgoal encoder → 子目标 embedding $\omega_t$；该编码器与技能策略**联合训练**。用潜在空间表示子目标，使元控制器在推理时预测 $\omega_t$ 计算可行。
- **观测编码**：workspace camera + wrist camera 的历史图像 → ResNet-18 → token。
- **Transformer encoder**：图像 token 与 $\omega_t$ 一起输入；因 transformer 对输入置换不变，额外加 **sinusoidal positional encoding**（图 2 中为简洁省略）。
- **动作头**：取 transformer 输出中对应 $\omega_t$ 的 token → **GMM（高斯混合模型）**，建模演示动作的多模态分布。

#### （3）元控制器 $\pi^H$
- 职责：① 选技能索引 $k$；② 为所选技能指定子目标 $\omega_t$。
- 输入：workspace image、本体感受、历史观测（任务状态部分可观测，需时序建模）、语言描述 $l^m$。
- 编码：图像 → ResNet-18 token；语言 → 预训练 **BERT** token；一起送 transformer encoder。
- 分布建模：用 **cVAE**，最小化 **ELBO loss**，捕捉人类演示中技能索引与子目标的多模态分布。
- 监督来源：① 聚类得到的技能索引标签 $k_t$；② subgoal encoder 从 look-ahead images 得到的 $\omega_t$。

#### （4）动态掩码（支持技能库增长的关键工程细节）
- 输出头预设一个足够大的规模 $K_{max}$，先预测 logits $z\in\mathbb{R}^{K_{max}}$。
- 第 $c$ 步用 binary mask：前 $K_c$ 个置 1，其余屏蔽：

$$
z'_k=\begin{cases}z_k,& k\le K_c\\ -\infty,& k>K_c\end{cases},
\qquad
\mathrm{Softmax}(z'_k)=\frac{e^{z'_k}}{\sum_{j=1}^{K_{max}}e^{z'_j}}
$$

- 新技能加入时 mask **扩展**；**评估旧任务时 mask 不回退** → 新技能可被用于旧任务，实现 **backward transfer**。
- 为什么在 logits 上 mask：若直接对概率 mask，需要重新加权，会带来数值不稳定。

---

## 4. 实验

### 4.1 实验设置

**仿真（LIBERO lifelong benchmark）**

| Suite | 任务数 | 考察能力 | Base 任务数 $m_1$ | Lifelong 步数 | 每步任务数 | Base 演示数 | 新任务演示数 |
|---|---:|---|---:|---:|---:|---:|---:|
| LIBERO-OBJECT | 10 | 物体概念 | 6 | 4 | 1 | 50 | 10 |
| LIBERO-GOAL | 10 | 运动/目标行为 | 6 | 4 | 1 | 50 | 10 |
| LIBERO-50 | 50（来自 LIBERO-100 的厨房任务） | 物体+运动组合 | 25 | 5 | 5 | 50 | 10 |

- LOTUS 每个任务在 buffer 中保留 **5 条**演示；每任务 20 trials；3 个随机种子；报告 mean ± standard error。

**真机（MUTEX，50 个厨房操作任务）**
- 示例任务："open the air fryer and put the bowl with hot dogs in it"。
- $m_1=25$；lifelong $C=5$ 步 × 每步 5 任务；base 每任务 30 条演示，新任务 10 条；每任务保留 5 条。

**Baselines**
1. **SEQUENTIAL**：LIBERO 的 ResNet-Transformer 直接顺序微调，无技能结构；
2. **ER**：经验回放基线，ResNet-Transformer，无技能归纳偏置；
3. **BUDS**：自底向上技能发现的分层基线，每个 lifelong step 重新训练，策略架构与 LOTUS 相同；
4. **LOTUS-ft**：LOTUS 变体，只在**新任务演示**上微调，**无 ER**。

### 4.2 主实验结果（Table I，成功率 %，mean ± SE）

| Benchmark | 指标 | Sequential | ER | BUDS | LOTUS-ft | **LOTUS** |
|---|---|---:|---:|---:|---:|---:|
| LIBERO-OBJECT | FWT ↑ | 62±0 | 56±1 | 52±2 | 68±4 | **74±3** |
| | NBT ↓ | 63±2 | 24±0 | 21±1 | 60±1 | **11±1** |
| | AUC ↑ | 30±0 | 49±1 | 47±1 | 34±2 | **65±3** |
| LIBERO-GOAL | FWT ↑ | 55±0 | 53±1 | 50±1 | 56±0 | **61±3** |
| | NBT ↓ | 70±1 | 36±1 | 39±1 | 73±1 | **30±1** |
| | AUC ↑ | 23±0 | 47±2 | 42±1 | 26±1 | **56±1** |
| LIBERO-50 | FWT ↑ | 32±1 | 35±3 | 29±3 | 32±2 | **39±2** |
| | NBT ↓ | 90±2 | 49±1 | 50±4 | 87±2 | **43±1** |
| | AUC ↑ | 14±2 | 36±3 | 33±3 | 16±1 | **45±2** |

**读表要点**
- LOTUS 在 3 个 suite × 3 个指标上**全面优于最强基线 ER**（摘要称平均成功率高出 11%+）。
- 有趣的对照组：**ER 的 FWT 反而低于纯微调的 Sequential**（与 LIBERO 原文一致），但 **LOTUS 的 FWT 高于无 ER 的 LOTUS-ft** → 技能结构的归纳偏置是"记忆式持续学习能有效前向迁移"的关键。
- LOTUS-ft 的 NBT 与 Sequential 一样高（遗忘严重），说明单靠技能结构不够，**ER 是抗遗忘主力**，二者结合才最优。

### 4.3 消融实验（均在 LIBERO-GOAL 上）

**（a）不新增技能**（完整 LOTUS：FWT 61 / NBT 30 / AUC 56）
- FWT −13.0，AUC −7.0，NBT "decreases by −3.0" → 按 NBT 越低越好的定义，即 NBT 上升到约 **33（变差 3.0）**。
- 结论：持续扩展技能库对 forward/backward transfer 都重要。

**（b）样本效率**（增加 ER 每任务演示数，比较 AUC）

| 每任务演示数 | 10 | 15 | 20 | 25 |
|---|---:|---:|---:|---:|
| ER AUC | 0.47 | 0.53 | 0.53 | 0.57 |

LOTUS 在 10 条演示下 AUC=0.56，ER 要到 25 条才反超 → 约 **2.5×** 数据效率。

**（c）不同大视觉模型**（Table II）

| 视觉模型 | FWT ↑ | NBT ↓ | AUC ↑ |
|---|---:|---:|---:|
| CLIP | 12±1 | 43±2 | 29±2 |
| R3M | 57±4 | 33±2 | 52±3 |
| **DINOv2** | **61±3** | **30±1** | **56±1** |

DINOv2 最优；R3M 显著优于 CLIP 但弱于 DINOv2。作者强调不局限于 DINOv2，未来可换更强模型。

### 4.4 真实机器人结果（MUTEX，对比最强基线 ER）

| 指标 | LOTUS | 相对 ER |
|---|---:|---:|
| FWT ↑ | 50 | +11% |
| NBT ↓ | 21 | +2%（原文口径，即比 ER 略好） |
| AUC ↑ | 56 | +9% |

（由增量可反推 ER 约为 FWT 39 / NBT 23 / AUC 47；"+"号在原文中统一表示改进方向，注意 NBT 更低更好。）

**定性迁移（图 3）**：
- **Forward transfer**：用于 "reaching the bottom drawer" 的蓝色技能，因动作空间相似被复用于 "pushing the oven tray inside"；
- **Backward transfer**：第 3 步在 "putting the yellow bowl on the oven tray" 中发现的紫色技能，被回用于旧任务 "putting the bread on the oven tray"。

---

## 5. 局限与未来工作（作者自述）

1. **依赖专家遥操作演示**，采集成本高 → 未来研究**从人类视频中发现技能**；
2. **ER 仍需存储旧任务演示**，任务数增长到数千级时内存负担大 → 未来研究**压缩旧任务数据**以提升记忆效率。

---

## 6. 精读思考（个人解读，非论文原结论）

1. **LOTUS 的本质**：给经验回放加了一层"结构化归纳偏置"。ER 存的是原始轨迹，LOTUS 存的是"按技能分区组织好的轨迹"；元控制器 + 动态 mask 则提供了组合这些记忆的可控接口。这解释了为什么 LOTUS-ft（有技能无 ER）遗忘严重、ER（有 ER 无技能）前向迁移弱，而两者结合最强。
2. **DINOv2 的真正作用**是提供跨任务、非平稳下**稳定的语义相似度尺子**，使"哪些片段是同一个技能"的判断不会因为场景变化而漂移。CLIP 表现极差（FWT 12）说明关键不在"开放词汇"标签，而在特征对操作场景时序结构的表征质量。
3. **动态 mask 在 logits 上做 + 评估旧任务不回退**，是实现 backward transfer 的两个小而关键的工程决策；若直接 mask 概率会有数值问题，若回退 mask 则旧任务无法享受到新技能。
4. **指标口径陷阱**：NBT 越低越好。原文消融写"NBT decreases by −3.0"属于双重否定式表述，容易误读成变好；结合完整方法 NBT=30 与"性能下降"的语境，应理解为恶化 3.0。
5. **实验规模边界**：LIBERO-50 每步打包 5 个任务、真机共 50 任务，离作者自己说的"数千任务"场景仍很远；3 个 seed 报告标准误，统计显著性有限。
6. **训练信号上限**：全程 BC，没有用奖励做改进，策略天花板受演示质量约束；技能发现也是无监督聚类，错误分割会直接污染技能策略与元控制器标签。
7. **可调超参**：$K_{max}$ 需要预设，Silhouette 阈值虽称鲁棒但只给了 "preliminary results"，在更开放的任务流上仍是隐患。
8. **可延伸方向**：换更强视觉表征（作者明说可行）、从人类视频/互联网视频发现技能、记忆压缩（如原型/生成式回放）以支撑长生命周期；也可以把 GMM 动作头换成 diffusion policy 等更强策略。

---

## 7. 复现资源

- 代码：https://github.com/UT-Austin-RPL/Lotus
- 项目主页（含视频、额外细节）：https://ut-austin-rpl.github.io/Lotus/
- 论文：https://arxiv.org/abs/2311.02058 ｜ DOI: 10.1109/ICRA57147.2024.10611129
- 依赖的关键前置工作：LIBERO [26]、BUDS [63]、ER [5]、DINOv2 [37]、cVAE [20]

---

*笔记依据 arXiv:2311.02058v4 全文（8 页）整理；表格数值与公式均对照原文核对。*
