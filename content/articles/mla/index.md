---
date: 2026-12-26
featured: true
math: true
glossary: mla-d
references: mla-references
tags: [注意力机制, MLA, 推理系统, KV cache]
summary: 从一个历史 token 要为未来保留的信息出发，推导联合压缩、矩阵吸收与解耦 RoPE，分析 MLA 的计算代价和表达边界。
cover: ./latent-reading.svg
coverAlt: 一份共享的内容表示和一条旋转位置分支，供不同的注意力头读取。
---

# MLA 的设计原理与数学推导

## 引言 {#mla-intro}

写下「他把书放到桌上」时，我们还不知道后面会写「它很厚」，还是「它有四条腿」。等后半句出现，前文中「书」和「桌」的重要性才逐渐分明。自回归模型面临一个相似的时间约束。一个位置完成计算时，未来用来读取它的 Query 还没有产生，这一层却要决定给未来留下什么。

标准多头注意力（Multi-Head Attention，MHA）给出了一个直接的办法。每个头为这个位置计算一对 Key 和 Value。以后每来一个 Query，就用 Key 算出匹配分数，再按相应的权重把 Value 加入输出。把这些向量保存在 KV Cache 里，可以省掉反复生成它们的计算。与此同时，在一次长对话里，写入一次的数据可能要读几千次。在有几十层的模型中，同一段前文会在每一层各留下一份记录。若同时服务多个请求，除去能够共享的前缀，每个请求还要为自己的历史留出空间。

**为了让未来的 Query 完成匹配与聚合，一个历史 token 究竟需要保存哪些信息？** 这里有两个可以分开考察的选择。首先，所有头的 Key、Value 都由同一个隐藏状态产生，如果它们反复使用其中的某些方向，这些方向需要保存多少份？其次，假如找到了一个足够紧凑的表示，下一次查询到来时，能否直接在这份表示上计算？

DeepSeek-V2 提出的多头潜在注意力（Multi-Head Latent Attention，MLA）把这两个选择联系了起来。它通过联合下投影为多个注意力头保留一份共享的内容表示，利用矩阵乘法的结合律改变读取顺序，再把显式的旋转位置依赖安排在一条单独的分支上。三步中的每一步都会改变下一步可以采用的计算方式。[1](#ref-1)

下面从标准注意力的定义开始。前三章研究精确重建需要保留的方向，第四至六章推导等价的读取方式和位置编码的约束，第七、八章把两者放回一次真实的推理调用中，逐项计算存储与运算代价。最后，我们用相同的计量方式比较四种注意力结构，考察允许改变参数以后，为了在所有输入上实现同一个注意力函数，究竟还有哪些信息必须保留。

## 符号约定 {#mla-notation}

标量用斜体，向量和矩阵通常用粗体小写和大写字母。向量一律写成列向量，线性映射写成 $\mathbf y=\mathbf W\mathbf x$，矩阵的行数是输出维度。$[\mathbf x;\mathbf y]$ 表示纵向拼接，$[\mathbf X,\mathbf Y]$ 表示横向拼接。一个序列的各个 token 按列排放，所以一个 Query 对应分数矩阵的一列，Softmax 沿这一列的 Key 位置计算。

| 符号 | 约定 |
|---|---|
| $t,j,i$ | Query 位置、被读取的位置、注意力头编号。位置从 1 起算 |
| $d,n_h$ | 隐藏维度、Query 头数 |
| $d_k,d_v$ | 一般注意力每头的打分宽度与 Value 宽度 |
| $d_h,d_R$ | MLA 的内容打分宽度与旋转宽度，$d_R$ 对应原论文的 $d_h^R$ |
| $d_c,d_c'$ | KV 与 Query 的潜在维度，撇号只用于区分两侧 |
| $s_{t,j,i},a_{t,j,i}$ | 缩放后、加掩码前的分数，以及归一化后的权重 |
| $p,m,n$ | 一次调用已有 $p$ 个历史位置，输入 $m$ 个新位置，$n=p+m$ |

矩阵上标 $D,U$ 分别表示下投影和上投影，$C,R$ 分别表示内容和旋转分支。共享量省去头索引 $i$。$\bar{\mathbf c}$ 表示刚完成下投影的向量，$\mathbf c$ 表示实际参与计算的向量。两者在省略归一化时相同。全文不预设 $d=n_hd_h$。

默认讨论一个请求的一层因果自注意力。$\mathbf h_t$ 是进入本层注意力投影的向量，$\mathbf u_t$ 是输出投影后的结果。残差连接、前馈网络和其他层不计在内。投影无偏置，推理时关闭 dropout，严格的等价关系均在实数算术下讨论。需要核对形状、代码字段或理论符号时，可以查阅[附录 D](#mla-d)。

## 1. 标准注意力机制的数学定义 {#mla-1}

### 1.1 缩放点积注意力 {#mla-1-1}

给定一个查询向量 $\mathbf q_t\in\mathbb R^{d_k}$，以及它可以访问的键值对 $(\mathbf k_j,\mathbf v_j)$，其中 $\mathbf k_j\in\mathbb R^{d_k}$、$\mathbf v_j\in\mathbb R^{d_v}$。在包含当前位置的因果自注意力中，可见位置集合为 $\mathcal J_t=\{1,\ldots,t\}$。单个头的输出定义为 [2](#ref-2)

$$
\begin{aligned}
s_{t,j}&=\frac{\mathbf q_t^\top\mathbf k_j}{\sqrt{d_k}},\\
a_{t,j}&=\frac{\exp s_{t,j}}{\sum_{r\in\mathcal J_t}\exp s_{t,r}},\\
\mathbf o_t&=\sum_{j\in\mathcal J_t}a_{t,j}\mathbf v_j .
\end{aligned}
\tag{1.1}
$$

这三个式子依次完成打分、归一化与聚合。固定一个 Query，所有可见位置的权重都为正，且和为 1。因此，单头输出位于这些 Value 的凸包内。只改变某个 Key，可以移动凸包内的加权点。只改变某个 Value，则会移动参与聚合的向量本身。

为了理解缩放，暂时假设 $\mathbf q_t,\mathbf k_j$ 的各个分量相互独立、均值为 0、方差为 1。单个乘积 $q_{t,r}k_{j,r}$ 的方差是 1，$d_k$ 个乘积之和的方差是 $d_k$。除以 $\sqrt{d_k}$ 后，分数的方差回到 1 的量级。这个假设只用来解释缩放的动机。后面的推导对给定的向量逐项成立。

有一个量比单个权重更容易分析。取任意两个可见位置 $j,r$，分母相消后有

$$
\log\frac{a_{t,j}}{a_{t,r}}=s_{t,j}-s_{t,r}.
\tag{1.2}
$$

例如，两个位置的分数相差 $\ln 4$，它们的权重之比就是 $4:1$。后面会反复用这条关系检验打分变换是否真的改变了注意力分布。

### 1.2 从隐藏状态到 Query、Key 和 Value {#mla-1-2}

在自注意力中，查询和被读取的键值对来自同一条输入序列。暂时把显式位置变换留到第五章。对每个位置应用三组权重，

$$
\begin{aligned}
\mathbf q_t&=\mathbf W^Q\mathbf h_t,&\mathbf W^Q&\in\mathbb R^{d_k\times d},\\
\mathbf k_j&=\mathbf W^K\mathbf h_j,&\mathbf W^K&\in\mathbb R^{d_k\times d},\\
\mathbf v_j&=\mathbf W^V\mathbf h_j,&\mathbf W^V&\in\mathbb R^{d_v\times d}.
\end{aligned}
$$

Query 和 Key 需要在同一个空间中做内积。Value 只参与加权求和，因而可以有不同的宽度。将它们代回[式 (1.1)](#eq-1-1)，就会看到历史向量 $\mathbf h_j$ 以两种形式出现。

$$
\begin{aligned}
s_{t,j}&=\frac{\mathbf h_t^\top(\mathbf W^Q)^\top
\mathbf W^K\mathbf h_j}{\sqrt{d_k}},\\
a_{t,j}\mathbf v_j&=a_{t,j}\mathbf W^V\mathbf h_j .
\end{aligned}
$$

第一项决定从这个位置读多少，第二项决定读到什么。要压缩历史信息，就要同时考虑这两个用途。只保留容易用于匹配的方向，有可能丢失输出所需的内容。

### 1.3 序列矩阵与因果可见性 {#mla-1-3}

将前 $t$ 个位置的 Key、Value 按列拼接，

$$
\mathbf K_{1:t}=[\mathbf k_1,\ldots,\mathbf k_t],\qquad
\mathbf V_{1:t}=[\mathbf v_1,\ldots,\mathbf v_t].
$$

令 $\gamma=1/\sqrt{d_k}$，则整个单头计算可以写成

$$
\begin{aligned}
\mathbf s_t&=\gamma\mathbf K_{1:t}^\top\mathbf q_t,\\
\mathbf a_t&=\operatorname{softmax}(\mathbf s_t),\\
\mathbf o_t&=\mathbf V_{1:t}\mathbf a_t .
\end{aligned}
\tag{1.3}
$$

$\mathbf K_{1:t}^\top$ 有 $t$ 行，产生 $t$ 个分数。$\mathbf V_{1:t}$ 有 $t$ 列，接收相同数量的权重。这样写已经实现了因果约束，因为构造 $\mathbf K_{1:t}$ 与 $\mathbf V_{1:t}$ 时只收集了位置 $1,\ldots,t$。一次同时处理多个 Query 时，可见范围随 Query 变化，届时再用掩码表达这个限制。

### 1.4 多头注意力与输出投影 {#mla-1-4}

对 $i=1,\ldots,n_h$ 分别使用 $\mathbf W_i^Q,\mathbf W_i^K,\mathbf W_i^V$。每个头单独计算一组归一化权重，得到 $\mathbf o_{t,i}\in\mathbb R^{d_v}$。拼接后还有一次输出投影，

$$
\mathbf u_t=\mathbf W^O[\mathbf o_{t,1};\ldots;\mathbf o_{t,n_h}],
\qquad
\mathbf W^O\in\mathbb R^{d\times n_hd_v}.
$$

按每个头的 $d_v$ 列把 $\mathbf W^O$ 分为 $[\mathbf W_1^O,\ldots,\mathbf W_{n_h}^O]$。由分块矩阵乘法，

$$
\begin{aligned}
\mathbf u_t^{\mathrm{MHA}}
&=\sum_{i=1}^{n_h}\mathbf W_i^O\mathbf o_{t,i}\\
&=\sum_{i=1}^{n_h}\mathbf W_i^O
  \sum_{j\le t}a_{t,j,i}^{\mathrm{MHA}}\mathbf v_{j,i}.
\end{aligned}
\tag{1.4}
$$

这里有两次求和。内层沿历史位置聚合，用的是依赖输入的注意力权重。外层沿注意力头叠加，用的是固定的输出矩阵分块。两个求和所用的系数性质不同，这一点决定了后面哪些矩阵可以移动。

### 1.5 自回归解码中的依赖关系 {#mla-1-5}

设这一层已经处理完位置 $t$。给它再输入一个位置，第一步需要计算 $\mathbf q_{t+1,i}$，接着用它与 $\mathbf k_{1,i},\ldots,\mathbf k_{t+1,i}$ 打分。新的分母也包含第 $t+1$ 项，因此上一轮的权重和聚合结果通常都不能直接沿用。

旧位置的 Key、Value 却没有变化。在因果模型中，追加一个后缀不会改变已有位置可以访问的输入。只要参数与位置规则固定，重复投影这些输入就会得到同样的 K、V。在同一层的这条依赖链上，旧 Query 已经没有新的使用者。

![位置 t 的 Query 在本步使用结束，Key 和 Value 写入缓存后，在下一步仍被新 Query 读取。](./lifetime.svg "图 1　沿两个时间步追踪一个注意力头。箭头表示数据依赖，旧位置的 K、V 可以跨步复用。")

这也解释了一个常见现象。缓存消除了反复生成旧键值对的工作，每个新 Query 却仍然需要和历史位置建立一轮新的匹配关系。

### 1.6 KV Cache 的增长与问题边界 {#mla-1-6}

每增加一个位置，每层需要为 $n_h$ 个头各保留一个 $d_k$ 维 Key 和一个 $d_v$ 维 Value。保存 $t$ 个位置后，逻辑缓存元素数为

$$
t\,n_h(d_k+d_v).
\tag{1.5}
$$

假设一段输入已经在缓存中，此后再执行 $T$ 次单 token 解码。只看最开始的那个位置，它被写入一次，却会在这 $T$ 次调用中反复参与匹配和聚合。缓存宽度同时影响能容纳多少历史信息，以及逐步生成要访问多少数据。实际字节流量还取决于数据是否复用，我们在[第 8 章](#mla-8) 单独计算。

现在做一个简单的替换。把每个位置所有头的 K、V 都换成生成它们的 $\mathbf h_j$。下一次读取时，利用已知的投影矩阵就能重新生成键值对，输出完全相同。这样每个位置只需 $d$ 个元素。原先的 $n_h(d_k+d_v)$ 来自我们选择保存的向量形状。要找到精确表示的下界，还要检查这些向量中有多少独立的信息。

## 2. 历史信息的表示与压缩 {#mla-2}

### 2.1 直接保存隐藏状态 {#mla-2-1}

先把问题限定得足够精确。给定一层已经训练好的 MHA，冻结其投影矩阵。现在可以为它重新选择缓存格式，要求从这个格式中精确恢复原来每个头的所有 Key 和 Value，且对任意 $\mathbf h\in\mathbb R^d$ 都成立。

保存 $\mathbf h$ 给出了一个上界。若 $n_h(d_k+d_v)>d$，这种方法节省元素，但每次读取要重新计算各头的投影。反过来，若一个模型的 KV 总宽度小于 $d$，那么保存整个隐藏状态反而更贵。仅比较两个宽度还看不出是否有第三种表示比它们都小。

下面先把计算成本放在一边，限制编码器为线性映射，计量每个位置需要保存的实数坐标个数。这里不改变历史位置的数量，也不借助量化。

### 2.2 多头 KV 的联合线性映射 {#mla-2-2}

把所有头的 Key 投影纵向拼接成 $\mathbf W^K=[\mathbf W_1^K;\ldots;\mathbf W_{n_h}^K]$，Value 投影同理。记

$$
\begin{aligned}
\mathbf W^{KV}&=
\begin{bmatrix}\mathbf W^K\\\mathbf W^V\end{bmatrix}
\in\mathbb R^{n_h(d_k+d_v)\times d},\\
\mathbf y_j&=\mathbf W^{KV}\mathbf h_j .
\end{aligned}
\tag{2.1}
$$

$\mathbf y_j$ 保存所有头的 Key，随后是所有头的 Value。矩阵的每一行都表示对输入的一次线性观测。如果两行相同，保存一次就足够了。如果某一行等于其他三行的线性组合，读取时也能用那三行的结果恢复它。完全重复只是线性相关的一种特殊情形。

例如，一个位置要返回 $x_1,x_2,x_1+x_2$ 三个数。第三个数虽然通常既不等于第一个也不等于第二个，却没有增加新的独立方向。只保存 $x_1,x_2$ 已足够。

### 2.3 共享编码与精确重建 {#mla-2-3}

引入一个有 $r$ 行的编码矩阵 $\mathbf D$。写入时计算 $\mathbf c_j=\mathbf D\mathbf h_j$，读取时用 $\mathbf U$ 恢复所有输出。要求

$$
\mathbf U\mathbf D\mathbf h=\mathbf W^{KV}\mathbf h
\quad\text{对所有 }\mathbf h\in\mathbb R^d\text{ 成立}.
$$

依次让 $\mathbf h$ 取标准基向量，可以逐列读出两边的矩阵，故上述条件等价于

$$
\mathbf W^{KV}=\mathbf U\mathbf D,\qquad
\mathbf U\in\mathbb R^{n_h(d_k+d_v)\times r}.
\tag{2.2}
$$

分解后，位置 $j$ 只决定本次写入的 $\mathbf c_j$，所有位置共用读写矩阵。矩阵作为模型参数保存一次，缓存则随序列增长。两种存储的增长规律已经分开。

### 2.4 零空间条件与行空间条件 {#mla-2-4}

先给定 $\mathbf D$，考察哪些输入会在写入时变得无法区分。两个输入 $\mathbf h$ 和 $\mathbf h+\mathbf z$ 的编码相同，当且仅当 $\mathbf D\mathbf z=\mathbf0$。所有这样的 $\mathbf z$ 构成 $\mathbf D$ 的零空间 $\ker\mathbf D$。

**从丢失的方向看。** 如果存在某个 $\mathbf z\in\ker\mathbf D$，却有 $\mathbf W^{KV}\mathbf z\ne\mathbf0$，那么两个输入拥有完全相同的缓存，却需要返回不同的 K、V。任何只接收这份缓存的读取器都无法完成任务。因而必须有

$$
\ker\mathbf D\subseteq\ker\mathbf W^{KV}.
$$

包含方向很重要。编码器可以额外保留一些最终用不到的信息，但不能提前丢掉 K、V 需要的方向。

**从保留的方向看。** 对实矩阵 $\mathbf A$，$\ker\mathbf A$ 是所有行向量共同的正交补。对上式两边取正交补，包含关系反向，得到

$$
\operatorname{Row}(\mathbf W^{KV})
\subseteq\operatorname{Row}(\mathbf D).
$$

于是 $\mathbf W^{KV}$ 的每一行都可以用 $\mathbf D$ 的行线性表示。把每行的组合系数写成 $\mathbf U$ 的相应一行，就构造出了[式 (2.2)](#eq-2-2) 的读取器。这也证明了充分性。

$$
\begin{aligned}
&\exists\,\mathbf U:\ \mathbf W^{KV}=\mathbf U\mathbf D\\
&\iff \ker\mathbf D\subseteq\ker\mathbf W^{KV}\\
&\iff \operatorname{Row}(\mathbf W^{KV})\subseteq
\operatorname{Row}(\mathbf D).
\end{aligned}
\tag{2.3}
$$

前一个视角方便构造反例，后一个视角便于找到实际的编码矩阵。我们还会在[第 10 章](#mla-10) 用到这两种方法。

### 2.5 最小共享维度与可达构造 {#mla-2-5}

> **命题 2.1　精确重建的最小维度**
>
> 对固定的联合线性映射 $\mathbf W^{KV}$，在全部实输入上精确重建所有 K、V 所需的最小线性编码维度等于 $\operatorname{rank}(\mathbf W^{KV})$。

**证明。** 对任意可行分解，由[式 (2.3)](#eq-2-3) 有

$$
\operatorname{rank}(\mathbf W^{KV})
\le\operatorname{rank}(\mathbf D)\le r .
$$

设 $\mathbf W^{KV}$ 的行空间维度为 $r_0$。从中选择一组基 $\mathbf b_1^\top,\ldots,\mathbf b_{r_0}^\top$，按行组成 $\mathbf D$。读取矩阵的每一行取对应原始行在这组基下的坐标，即可精确重建。下界可达，因此

$$
\boxed{r_{\min}=\operatorname{rank}(\mathbf W^{KV})}.
\tag{2.4}
$$

当 $r_0>0$ 时，这组基有无穷多种选法。任取可逆矩阵 $\mathbf T\in\mathbb R^{r_0\times r_0}$，有 $(\mathbf U\mathbf T^{-1})(\mathbf T\mathbf D)=\mathbf U\mathbf D$。所以单个潜在坐标的数值依赖选取的基。在线性重建问题中，决定信息是否完备的是它们张成的空间。

### 2.6 独立压缩与联合压缩 {#mla-2-6}

假如分别为 Key 与 Value 选取最小编码，记它们的行空间为 $\mathcal K,\mathcal V$，则两份缓存共需

$$
r_{\rm sep}=\dim\mathcal K+\dim\mathcal V
$$

个坐标。联合矩阵的行空间是子空间之和 $\mathcal K+\mathcal V$。先取交集的一组基，分别扩充为 $\mathcal K$ 和 $\mathcal V$ 的基。合在一起时，交集的基只需要出现一次。因此

$$
\begin{aligned}
r_{KV}
&=\dim(\mathcal K+\mathcal V)\\
&=\dim\mathcal K+\dim\mathcal V-\dim(\mathcal K\cap\mathcal V),\\
r_{\rm sep}-r_{KV}&=\dim(\mathcal K\cap\mathcal V).
\end{aligned}
\tag{2.5}
$$

若 $\mathcal V\subseteq\mathcal K$，一份最小 Key 编码足以读出所有 Value。若两者部分重叠，就只需为重叠方向保留一份坐标。若两者只有零向量相交，联合编码就无法比分别编码再省一个维度。还有一种容易漏掉的情况。即使展开后的向量极宽，只要联合矩阵满列秩，精确编码的维度下界仍为 $d$。

举个反例。令 $\mathbf W^K=[\mathbf I_2,\mathbf0]$、$\mathbf W^V=[\mathbf0,\mathbf I_2]$，输入为四维。Key 和 Value 共享同一输入来源，但二者分别保存前两维和后两维，堆叠后就是 $\mathbf I_4$。同源本身不保证可以无损压缩。

### 2.7 贯穿算例的建立 {#mla-2-7}

接下来用一个四维输入、两个标量头的例子。设 $\mathbf h=(x_1,x_2,x_3,x_4)^\top$，各头的读取要求为

| 注意力头 | Key | Value |
|---|---|---|
| 1 | $x_1$ | $x_1+x_2$ |
| 2 | $x_2$ | $x_3$ |

按[式 (2.1)](#eq-2-1) 的顺序写出矩阵，并给出一组分解。

$$
\underbrace{\begin{bmatrix}
1&0&0&0\\0&1&0&0\\1&1&0&0\\0&0&1&0
\end{bmatrix}}_{\mathbf W^{KV}}
=
\underbrace{\begin{bmatrix}
1&0&0\\0&1&0\\1&1&0\\0&0&1
\end{bmatrix}}_{\mathbf U}
\underbrace{\begin{bmatrix}
1&0&0&0\\0&1&0&0\\0&0&1&0
\end{bmatrix}}_{\mathbf D}.
\tag{2.6}
$$

两组投影各有两个独立方向。它们的交集由 $(1,1,0,0)$ 张成，因此联合秩为 $2+2-1=3$。缓存可以取成

$$
\mathbf c^{KV}=(x_1,x_2,x_3)^\top.
$$

同一个秩为 3 的事实，可以从两端看。第一个头的 Value 可以从两头的 Key 相加得到，消除了输出间的线性冗余。输入的第四个方向则对全部 K、V 不可见，可以直接丢弃。留意最后这个方向，它对当前 token 发起的查询仍可能很重要。

### 2.8 精确分解、截断 SVD 与训练得到的瓶颈 {#mla-2-8}

假设模型已经给定，而缓存预算只能容纳 $r<r_{\min}$ 个元素。此时必须放宽重建要求。若用权重矩阵的 Frobenius 范数衡量近似误差，把 $\mathbf W^{KV}$ 的奇异值按降序记为 $\sigma_1,\sigma_2,\ldots$，截断奇异值分解（SVD）满足 [3](#ref-3)

$$
\min_{\operatorname{rank}(\widehat{\mathbf W})\le r}
\|\mathbf W^{KV}-\widehat{\mathbf W}\|_F^2
=\sum_{k>r}\sigma_k^2.
$$

取前 $r$ 个左右奇异向量，把奇异值分配给任意一侧，即可从截断矩阵得到所需的两个因子。已有模型向 MLA 迁移时，联合 SVD 可以用来初始化这些权重。MHA2MLA 还需要处理位置编码并进行后续训练。[4](#ref-4)

这个最优性依赖误差的定义。令 $\mathbf E=\mathbf W^{KV}-\widehat{\mathbf W}$，输入二阶矩为 $\boldsymbol\Sigma=\mathbb E[\mathbf h\mathbf h^\top]$，则实际输入上的均方重建误差为

$$
\mathbb E\|\mathbf E\mathbf h\|_2^2
=\operatorname{tr}(\mathbf E\boldsymbol\Sigma\mathbf E^\top).
$$

当 $\boldsymbol\Sigma=\mathbf I$ 时，这就等于上面的 Frobenius 目标。若二阶矩是单位矩阵的正倍数，最优解也不变。一般情况下，同样大小的投影误差落在输入二阶矩较大的方向上，贡献也更大。进一步经过 Softmax 和输出投影，最终注意力误差还会再次变化。

从头训练时可以换一种提法。预先限定 $r$，把两个因子都当作可学习参数，直接针对训练目标优化。模型可以在这个瓶颈下共同调整 Query、Key、Value 及输出投影。此时没有一组事先指定、必须逐项恢复的原始 K、V。

### 2.9 从表示等价到计算等价 {#mla-2-9}

精确恢复 K、V 足以保证在 Query、缩放、掩码及输出投影都不变时得到相同输出。但沿[式 (1.1)](#eq-1-1) 的计算链往回看，反向推论在多处都会失效。

如果所有可达 Query 均位于子空间 $\mathcal Q$，给一个 Key 加上 $\mathcal Q^\perp$ 中的向量，所有打分都保持不变。即使分数发生了变化，只要对同一 Query 的每个可见分数都加上同一常数，[式 (1.2)](#eq-1-2) 又保证权重不变。

再看 Value。固定权重，将第 $i$ 个头各位置的 Value 改变 $\delta\mathbf v_{j,i}$，这一头对最终输出的影响为

$$
\delta\mathbf u_{t,i}
=\sum_{j\le t}a_{t,j,i}\mathbf W_i^O\delta\mathbf v_{j,i}.
$$

只要每个扰动都属于 $\ker\mathbf W_i^O$，最终输出就不变。甚至还可能有不同头之间的抵消。

因此，[式 (2.4)](#eq-2-4) 回答的是重建某组给定向量需要多少维。要回答保留整个注意力函数需要多少维，必须把打分、归一化和多个头的输出一起纳入分析。在[第 10.4 节](#mla-10-4) 之前，我们先研究一个更直接的构造问题。既然可以自己决定缓存宽度，怎样用它定义一层能够训练和推理的注意力？

## 3. 基于低维潜在表示的多头注意力 {#mla-3}

### 3.1 从矩阵分解到可训练参数化 {#mla-3-1}

把[式 (2.2)](#eq-2-2) 的编码矩阵记为 $\mathbf W^{DKV}\in\mathbb R^{d_c\times d}$，写入时只计算一次

$$
\mathbf c_j^{KV}=\mathbf W^{DKV}\mathbf h_j .
\tag{3.1}
$$

再把 $\mathbf U$ 拆成各头的读取矩阵。训练时可以同时更新 $\mathbf W^{DKV}$ 和所有读取矩阵，但宽度 $d_c$ 由模型设计者提前确定。这就是 DeepSeek-V2 第 2.1.2 节式 (9)～(11) 的联合压缩。[1](#ref-1)

一条直接的约束随之出现。无论有多少个注意力头，它们读出的所有内容 Key 和 Value 都只能利用 $\mathbf W^{DKV}$ 的行空间。我们可以让每个头从中抽取不同方向，也可以让它们重用同一个方向。读出向量的总维度可以很大，独立的线性信息仍然受到 $d_c$ 限制。这里的低秩指联合投影的秩。Softmax 之后的权重矩阵可能具有更高的秩，[第 10.3 节](#mla-10-3) 会给出一个具体例子。

本章和接下来的计算变换先取恒等归一化，因此 $\mathbf c_j^{KV}=\bar{\mathbf c}_j^{KV}$。第七章会补上实际配置中的归一化。为给显式位置分支留出记号，暂时把普通的查询、键和值标为内容分支 $C$。

### 3.2 使用标准 Query 构造最小结构 {#mla-3-2}

先不改变 Query。固定头 $i$，令

$$
\begin{aligned}
\mathbf q^C_{t,i}&=\mathbf W_i^Q\mathbf h_t,\\
\mathbf k^C_{j,i}&=\mathbf W_i^{UK}\mathbf c_j^{KV},\\
\mathbf v^C_{j,i}&=\mathbf W_i^{UV}\mathbf c_j^{KV}.
\end{aligned}
\tag{3.2}
$$

此处 $\mathbf W_i^Q$ 为 $d_h\times d$，$\mathbf W_i^{UK}$ 为 $d_h\times d_c$，$\mathbf W_i^{UV}$ 为 $d_v\times d_c$。用 $\gamma=1/\sqrt{d_h}$，直接代入标准注意力定义，

$$
\begin{aligned}
s_{t,j,i}&=\gamma(\mathbf W_i^Q\mathbf h_t)^\top
                   \mathbf W_i^{UK}\mathbf c_j^{KV},\\
a_{t,j,i}&=\operatorname{softmax}_{j\le t}(s_{t,j,i}),\\
\mathbf o_{t,i}&=\sum_{j\le t}a_{t,j,i}\mathbf W_i^{UV}\mathbf c_j^{KV},\\
\mathbf u_t&=\sum_i\mathbf W_i^O\mathbf o_{t,i}.
\end{aligned}
\tag{3.3}
$$

$\operatorname{softmax}_{j\le t}$ 表示在所有可见的 $j$ 上做一次归一化，再取相应位置的分量。以上四行已经定义了一层完整的注意力。缓存只写一份 $\mathbf c_j^{KV}$，各头通过各自的 $\mathbf W_i^{UK}$ 和 $\mathbf W_i^{UV}$ 读取。因此共享缓存、共享键值对、共享注意力权重是三件不同的事。

### 3.3 最小结构的数值验证 {#mla-3-3}

继续使用[式 (2.6)](#eq-2-6)。输入两个位置，

$$
\mathbf h_1=(2,0,1,0)^\top,\qquad
\mathbf h_2=(0,1,4,0)^\top .
$$

缓存依次写入 $(2,0,1)^\top$ 和 $(0,1,4)^\top$。设查询来自 $\mathbf h_t=(x_1,x_2,x_3,x_4)^\top$，两头分别取

$$
q^C_{t,1}=(x_2+x_4)\ln 2,\qquad
q^C_{t,2}=x_2\ln 2.
$$

在 $t=2$ 时，两头得到相同的 $\ln 2$。此时 $d_h=1$，缩放系数为 1。第一头读取 $x_1$ 作 Key，两个分数为 $(2\ln 2,0)$，取指数得到 $(4,1)$。第二头读取 $x_2$ 作 Key，分数为 $(0,\ln 2)$，取指数得到 $(1,2)$。

| 头 | 两个 Key | 两个 Value | 注意力权重 | 单头输出 |
|---|---|---|---|---|
| 1 | $(2,0)$ | $(2,1)$ | $(4/5,1/5)$ | $2\times4/5+1\times1/5=9/5$ |
| 2 | $(0,1)$ | $(1,4)$ | $(1/3,2/3)$ | $1\times1/3+4\times2/3=3$ |

两头读取的是同两列缓存，连查询的数值都恰好相同，第一头却更关注位置 1，第二头更关注位置 2。差异来自各头读 Key 时选择的方向。

### 3.4 Query 与历史状态的不同需求 {#mla-3-4}

既然有一份 $\mathbf c_t^{KV}$，能否用它直接生成当前 Query，从而省去另一条投影路径？

仍看上例。固定前三个分量，把 $\mathbf h_2$ 的第四个分量从 0 改成 1。两个位置的缓存完全不变，第一头的查询却从 $\ln 2$ 变为 $2\ln 2$。第一个位置的权重随之从 $4/5$ 变为 $16/17$。任何仅以 $\mathbf c_2^{KV}$ 为输入的函数都无法区分这两次查询。

用[第 2.4 节](#mla-2-4) 的语言说，若要求 $\mathbf W_i^Q=\mathbf A\mathbf W^{DKV}$ 对某个读取矩阵 $\mathbf A$ 成立，就必须有 $\ker\mathbf W^{DKV}\subseteq\ker\mathbf W_i^Q$。在例子中，第四个标准基向量违反了这个条件。

同一位置有两项职责。它现在要根据自己的输入选择过去的信息，以后又要成为其他位置读取的对象。这两项职责所需的方向可以不同。为 Query 另选一组编码方向，便不必把仅供当前查询使用的信息长期写入缓存。

### 3.5 独立的 Query 低秩压缩 {#mla-3-5}

沿用 DeepSeek-V2 式 (12)～(13) 的构造，将所有头的 Query 投影也参数化为一个公共下投影和逐头上投影。[1](#ref-1)

$$
\begin{aligned}
\mathbf c_t^Q&=\mathbf W^{DQ}\mathbf h_t,
&\mathbf W^{DQ}&\in\mathbb R^{d_c'\times d},\\
\mathbf q_{t,i}^C&=\mathbf W_i^{UQ}\mathbf c_t^Q,
&\mathbf W_i^{UQ}&\in\mathbb R^{d_h\times d_c'} .
\end{aligned}
\tag{3.4}
$$

例子中取 $\mathbf c^Q=(x_2,x_4)^\top$，第一头用 $\ln 2\,[1,1]$，第二头用 $\ln 2\,[1,0]$，便精确恢复原来的查询。在这个小例子里 $d_c'=2=n_hd_h$，它展示了两侧可以选择不同方向，并没有缩小 Query 总宽度。

实际模型可以取 $d_c'\ll n_hd_h$。例如需要保存中间激活并在反向传播时重算上投影的场景，可以保留较窄的 $\mathbf c^Q$。这也是原论文引入 Query 压缩的动机之一。[1](#ref-1) 查询在本次计算结束后即可释放，所以这一步不会再减少已经写下的历史 KV。

### 3.6 打分函数的双线性结构 {#mla-3-6}

将分数写成两侧输入的函数，可以看出每次分解具体约束了什么。

**标准投影。** 合并两个已知的权重矩阵，

$$
\begin{aligned}
s_{t,j,i}&=\mathbf h_t^\top\mathbf M_i^{\rm std}\mathbf h_j,\\
\mathbf M_i^{\rm std}&=\gamma(\mathbf W_i^Q)^\top\mathbf W_i^K .
\end{aligned}
$$

若固定 $\mathbf h_j$，这是关于 $\mathbf h_t$ 的线性函数，反之亦然。中间通过 $d_h$ 维的头空间，所以 $\mathbf M_i^{\rm std}$ 的秩至多为 $d_h$。

**只压缩 KV。** 历史一侧换成共同的潜在坐标，得到

$$
\begin{aligned}
\mathbf G_i&=(\mathbf W_i^Q)^\top\mathbf W_i^{UK}\in\mathbb R^{d\times d_c},\\
s_{t,j,i}&=\gamma\mathbf h_t^\top\mathbf G_i\mathbf c_j^{KV}.
\end{aligned}
$$

**两侧都压缩。** 再代入[式 (3.4)](#eq-3-4)，得到

$$
\begin{aligned}
\mathbf B_i&=(\mathbf W_i^{UQ})^\top\mathbf W_i^{UK}
\in\mathbb R^{d_c'\times d_c},\\
s_{t,j,i}&=\gamma(\mathbf c_t^Q)^\top\mathbf B_i\mathbf c_j^{KV}.
\end{aligned}
\tag{3.5}
$$

按列向量的作用顺序，$\mathbf B_i$ 依次经过 $d_c\to d_h\to d_c'$ 三个宽度，故 $\operatorname{rank}(\mathbf B_i)\le\min(d_c',d_h,d_c)$。代回原始输入，在本章线性设定下有

$$
\begin{aligned}
\mathbf M_i&=\gamma(\mathbf W^{DQ})^\top\mathbf B_i\mathbf W^{DKV},\\
s_{t,j,i}&=\mathbf h_t^\top\mathbf M_i\mathbf h_j .
\end{aligned}
\tag{3.6}
$$

全文用 $\mathbf M_i$ 表示已经包含缩放的有效打分矩阵。$\mathbf G_i$ 和 $\mathbf B_i$ 只组合投影权重。即使在两侧加上归一化，[式 (3.5)](#eq-3-5) 依然是关于给定潜在向量的双线性式。此时通常无法再把整个过程写成[式 (3.6)](#eq-3-6) 中作用于原始输入的固定矩阵。

单看一个头的秩可能看不出共享造成的约束。即使 $d_c,d_c'$ 都远大于 $d_h$，所有头的有效矩阵仍然共用左右两个外因子。我们在[第 10.3 节](#mla-10-3) 和[第 10.5 节](#mla-10-5) 计算这两个因子共同限制了哪些方向。

### 3.7 显式读取的计算代价 {#mla-3-7}

回到一次 Decode。假如长期只保存 $\mathbf c_j^{KV}$，收到新 Query 以后再为每个位置展开 K、V，每头每个位置需要两个矩阵向量乘法，分别为 $d_hd_c$ 和 $d_vd_c$ 次乘加（MAC）。包括当前位置在内，共有

$$
t\,n_hd_c(d_h+d_v)
$$

次乘加花在这两组投影上。当 $d_v=d_h$ 时就是 $2tn_hd_hd_c$。其中 $t-1$ 个历史位置在上一步已经展开过，下次为节省缓存空间还要重新展开。

再看[式 (3.3)](#eq-3-3)。一个 Key 刚刚被展开，接下来就只用于和当前查询做一次内积。一个 Value 刚被展开，最后又和其他位置的 Value 加权求和。这两个使用方式恰好都允许交换计算顺序。

## 4. 潜在空间中的注意力计算与矩阵吸收 {#mla-4}

### 4.1 显式展开路径的依赖关系 {#mla-4-1}

在一次解码调用中固定当前位置 $t$ 和头 $i$。把内容 Query 简记为 $\mathbf q$，历史内容向量记为 $\mathbf c_j$，上投影为 $\mathbf U_K=\mathbf W_i^{UK}$、$\mathbf U_V=\mathbf W_i^{UV}$。展开路径可以压缩到一个式子里，

$$
\mathbf o=\sum_{j\le t}
\frac{\exp(\gamma\mathbf q^\top\mathbf U_K\mathbf c_j)}
     {\sum_{r\le t}\exp(\gamma\mathbf q^\top\mathbf U_K\mathbf c_r)}
\,\mathbf U_V\mathbf c_j .
$$

让 $j$ 在历史序列上移动。$\mathbf c_j$ 不断变化，$\mathbf U_K$、$\mathbf U_V$ 和 $\mathbf q$ 保持固定。这意味着可以把其中一部分工作移到遍历历史之前，另一部分移到遍历之后。原论文把这样的变换称为矩阵吸收。[1](#ref-1)

### 4.2 Key 上投影向 Query 侧转移 {#mla-4-2}

对单个分数使用矩阵乘法的结合律，再使用转置规则，

$$
\begin{aligned}
\mathbf q^\top(\mathbf U_K\mathbf c_j)
&=(\mathbf q^\top\mathbf U_K)\mathbf c_j\\
&=(\mathbf U_K^\top\mathbf q)^\top\mathbf c_j .
\end{aligned}
$$

于是可以先计算

$$
\tilde{\mathbf q}_{t,i}
=(\mathbf W_i^{UK})^\top\mathbf q_{t,i}^C
\in\mathbb R^{d_c},
\qquad
s_{t,j,i}=\gamma\tilde{\mathbf q}_{t,i}^\top\mathbf c_j^{KV}.
\tag{4.1}
$$

原来对 $t$ 个历史向量各做一次 $d_c\to d_h$ 的映射，现在对一个查询做一次 $d_h\to d_c$ 的映射。$\mathbf U_K^\top$ 在这里的作用可以从内积理解。它把「怎样给展开后的 Key 打分」换成了「怎样直接给潜在坐标打分」，没有要求 $\mathbf U_K$ 可逆，也没有试图从 Query 恢复出某个 Key。

代价也同时改变了。原来每次内积使用 $d_h$ 对元素，现在使用 $d_c$ 对元素。当 $d_c>d_h$ 时，每对位置的打分反而更贵。

### 4.3 低秩 Query 下的两种执行顺序 {#mla-4-3}

由[式 (3.4)](#eq-3-4) 和[式 (3.5)](#eq-3-5)，

$$
\begin{aligned}
\tilde{\mathbf q}_{t,i}
&=(\mathbf W_i^{UK})^\top
  (\mathbf W_i^{UQ}\mathbf c_t^Q)\\
&=\big[(\mathbf W_i^{UK})^\top\mathbf W_i^{UQ}\big]\mathbf c_t^Q\\
&=\mathbf B_i^\top\mathbf c_t^Q.
\end{aligned}
\tag{4.2}
$$

第一行保留两组权重，运行时先得到一个 $d_h$ 维中间向量。第二行可以把方括号里的乘积提前算好，运行时只乘一个 $d_c\times d_c'$ 的矩阵。两种执行方式都已经把历史位置上的 Key 投影移到了查询侧。

注意第二种方式还做了一次额外的选择。原本两个瘦矩阵的乘积秩至多为 $d_h$，预合并后若按普通稠密矩阵存储，乘法就不再直接利用这个低秩分解。减少矩阵调用次数是否值得，要把维度代进去算。

### 4.4 缩放、掩码与 Softmax 等价 {#mla-4-4}

先固定相同的非空可见集合。设两组有限分数为 $\mathbf s$ 和 $\mathbf s'$。如果它们相差 $b\mathbf1$，指数中的公共因子 $e^b$ 会在归一化时约去。反过来，若 Softmax 输出相同，对任意参考位置 $r$ 使用[式 (1.2)](#eq-1-2)，得到

$$
s'_j-s'_r=s_j-s_r
\quad\Longrightarrow\quad
s'_j-s_j=s'_r-s_r .
$$

所以两组权重相同，当且仅当分数的差在所有可见位置上是常数。该常数可以依赖 Query 和头。掩码外的位置不参与这个判据。

[式 (4.1)](#eq-4-1) 实际上满足更强的条件，两个内积逐项相等。只要保持原缩放，分数差就是零。反之，若因为新向量长 $d_c$ 就改用 $1/\sqrt{d_c}$，两个位置的对数权重比会被乘上 $\sqrt{d_h/d_c}$。除非所有分数相同或两个宽度相等，否则权重就会变化。

### 4.5 Value 上投影移到聚合之后 {#mla-4-5}

有了相同的权重，再看输出。固定头 $i$，$\mathbf W_i^{UV}$ 与位置 $j$ 无关，由线性性，

$$
\begin{aligned}
\mathbf o_{t,i}
&=\sum_{j\le t}a_{t,j,i}\mathbf W_i^{UV}\mathbf c_j^{KV}\\
&=\mathbf W_i^{UV}
  \underbrace{\sum_{j\le t}a_{t,j,i}\mathbf c_j^{KV}}_{\mathbf z_{t,i}} .
\end{aligned}
\tag{4.3}
$$

$\mathbf z_{t,i}\in\mathbb R^{d_c}$ 是第 $i$ 个头在潜在空间中的加权平均。现在只对这个平均向量执行一次 $d_c\to d_v$ 的读取。与 Key 侧相似，每个位置的聚合宽度也从 $d_v$ 改成了 $d_c$。

所有头可以读取同一份 $\mathbf c_j^{KV}$，却通常得不到相同的 $\mathbf z_{t,i}$。如果把聚合也只做一次再分给所有头，就等于额外要求多个头共用权重或恰好得到相同的加权和。MLA 没有施加这个要求。

### 4.6 输出投影的分块与预合并 {#mla-4-6}

将[式 (4.3)](#eq-4-3) 代回[式 (1.4)](#eq-1-4) 的分块形式，得到

$$
\mathbf u_t=\sum_{i=1}^{n_h}
\mathbf W_i^O\mathbf W_i^{UV}\mathbf z_{t,i}.
\tag{4.4}
$$

可以先分别生成每个 $d_v$ 维头输出，再拼接起来做一次完整的 $\mathbf W^O$ 投影。也可以预先形成每个头的 $\mathbf W_i^O\mathbf W_i^{UV}\in\mathbb R^{d\times d_c}$，直接从各头的潜在聚合向量读到输出空间。后一种方案会把原本经过 $d_v$ 维中间向量的计算合成一个更宽的稠密映射。

这里移动的是一个已经确定的线性读取器。权重本身依赖 Query 和历史内容，仍要在相应位置的分数上计算。

### 4.7 两条计算路径的完整等价性 {#mla-4-7}

把所有历史潜在向量按列放进 $\mathbf C$。固定一头，省略缩放下标，两条路径可并排写成

| 计算 | 显式展开 | 矩阵吸收 |
|---|---|---|
| 分数 | $\gamma(\mathbf U_K\mathbf C)^\top\mathbf q$ | $\gamma\mathbf C^\top(\mathbf U_K^\top\mathbf q)$ |
| 权重 | $\operatorname{softmax}(\mathbf s)$ | $\operatorname{softmax}(\mathbf s)$ |
| 头输出 | $(\mathbf U_V\mathbf C)\mathbf a$ | $\mathbf U_V(\mathbf C\mathbf a)$ |

左、右两列分数逐项相等。可见集合相同，故归一化权重相同。给定相同权重，最后一行由结合律相等。再应用相同的输出投影，层输出也相同。这个证明比较同一组已训练参数的两种执行顺序。

![上路径先为每个历史位置生成 K、V，下路径先变换当前 Query，再在潜在空间聚合，最后只读取一次 Value。](./absorption.svg "图 2　一次查询、一个头。两条路径读取相同的历史内容，虚线框标出随历史长度重复的工作。")

以上证明没有用到 $\mathbf C$ 必须由某个线性投影生成。只要两条路径收到同一份 $\mathbf C$，即使缓存写入前做过归一化，等价性仍成立。若在每个展开后的 Value 上施加一个非线性函数 $f$，通常就不能把 $\sum_j a_j f(\mathbf U_V\mathbf c_j)$ 写成 $f(\mathbf U_V\sum_j a_j\mathbf c_j)$。非线性放在哪里会影响结论。

实际浮点计算还会因乘法顺序、舍入与累加精度产生微小差异。这里的等价保证数学结果相同，不要求两条路径输出逐位一致。

### 4.8 贯穿算例的潜在空间复算 {#mla-4-8}

在[第 3.3 节](#mla-3-3) 中，两头的内容查询都为 $\ln2$。按[式 (4.1)](#eq-4-1) 变换后分别得到 $(\ln2,0,0)^\top$ 和 $(0,\ln2,0)^\top$。它们直接和下面两列做内积，

$$
\mathbf C=\begin{bmatrix}2&0\\0&1\\1&4\end{bmatrix}.
$$

第一头得到 $(2\ln2,0)$，第二头得到 $(0,\ln2)$，所以仍使用原来的两组权重。分别聚合，

$$
\begin{aligned}
\mathbf z_{2,1}&=\mathbf C[4/5,1/5]^\top=(8/5,1/5,8/5)^\top,\\
\mathbf z_{2,2}&=\mathbf C[1/3,2/3]^\top=(2/3,2/3,3)^\top.
\end{aligned}
$$

第一头的 $\mathbf W_1^{UV}=[1,1,0]$，读取 $8/5+1/5=9/5$。第二头的 $\mathbf W_2^{UV}=[0,0,1]$，读取 $3$。从这两列缓存到最后两个数，整个过程中都没有为历史位置单独构造 Value 向量。

### 4.9 分步计算与预合并的实际数字 {#mla-4-9}

以 DeepSeek-V2 的局部配置为例。每个头 $d_h=d_v=128$，$d_c=512$，$d_c'=1536$，隐藏维度 $d=5120$。以下只算单个新位置、单头的两组内容变换，忽略离线合并权重的代价。[1](#ref-1)

| 位置 | 保留因子 | 预合并成稠密矩阵 |
|---|---:|---:|
| Query 侧的形状 | $1536\to128\to512$ | $1536\to512$ |
| Query 侧 MAC | $128(1536+512)=262\,144$ | $1536\times512=786\,432$ |
| 输出侧的形状 | $512\to128\to5120$ | $512\to5120$ |
| 输出侧 MAC | $128(512+5120)=720\,896$ | $512\times5120=2\,621\,440$ |

即使两个乘积可以提前算好，预合并后的 Query 侧仍需原来的 3 倍乘加，输出侧约需 3.64 倍。宽度为 128 的内部因子承担了实实在在的计算节省。真正的执行时间还受到访存、并行度和矩阵形状影响，单凭这个表不能决定硬件上哪一种实现更快。

### 4.10 单次潜在查询的成立条件 {#mla-4-10}

截至目前，所有位置的 Key 都通过同一个矩阵读取。现在让读取器随位置变化，写成 $\mathbf k_j=\mathbf U_{K,j}\mathbf c_j$。我们仍希望对给定的头和当前查询 $\mathbf q$ 只计算一次 $\tilde{\mathbf q}$，随后与任意历史位置存下的原始潜在向量做内积。

在一批给定样本上，这相当于求解一组线性方程。若样本很少，或者恰好落在特定子空间，可能碰巧有解。模型结构要保证的性质更强。换一批历史向量，查询变换仍应成立，且无需先遍历历史来求解。

> **命题 4.1　统一潜在查询的充要条件**
>
> 对固定的 $\mathbf q$ 和一组位置，存在与 $j$ 无关的 $\tilde{\mathbf q}$，使 $\mathbf q^\top\mathbf U_{K,j}\mathbf c=\tilde{\mathbf q}^{\top}\mathbf c$ 对每个 $j$ 和所有 $\mathbf c\in\mathbb R^{d_c}$ 成立，当且仅当 $\mathbf U_{K,j}^\top\mathbf q$ 对所有位置取相同的值。

**证明。** 若这些向量相同，取其公共值即可。反过来，若统一查询存在，对每个 $j$ 都有

$$
(\mathbf U_{K,j}^\top\mathbf q-\tilde{\mathbf q})^\top\mathbf c=0
\qquad\forall\mathbf c .
$$

取 $\mathbf c=\mathbf U_{K,j}^\top\mathbf q-\tilde{\mathbf q}$，左边成为该向量的平方范数。它只能是零，因而每个 $\mathbf U_{K,j}^\top\mathbf q$ 都等于 $\tilde{\mathbf q}$。

若每个位置的可达历史表示都张成同一个真子空间，证明中的条件会放宽为各个向量在该子空间上的正交投影相同。命题本身要求逐项复现分数。允许引入额外的缓存坐标，也会改变问题。

旋转位置编码恰好给出了一组最常见的位置相关读取器。把它代进这个判据，就能定位矩阵吸收遇到的具体障碍。

## 5. 旋转位置编码与矩阵吸收的冲突 {#mla-5}

### 5.1 旋转位置编码的实矩阵形式 {#mla-5-1}

前四章的匹配公式没有显式使用两个 token 的距离。固定 Query，若将其可见范围内的几对 Key、Value 一起调换次序，分数和权重随之重排，加权和保持不变。要让匹配本身区分「就在前一个位置」和「隔了十个位置」，可以让点积同时依赖两个位置的相对偏移。

旋转位置编码（Rotary Position Embedding，RoPE）给每对坐标指定一个角频率 $\theta$。在位置 $t$，用一个二维矩阵作用于这对坐标。[5](#ref-5)

$$
\mathbf R(t\theta)=
\begin{bmatrix}
\cos(t\theta)&-\sin(t\theta)\\
\sin(t\theta)&\cos(t\theta)
\end{bmatrix}.
\tag{5.1}
$$

当选中 $2r$ 个坐标时，可以把它们分成 $r$ 对，分别转过不同的角度，

$$
\mathbf R_t=\operatorname{diag}\big(
\mathbf R(t\theta_1),\ldots,\mathbf R(t\theta_r)
\big).
$$

选中的维数必须为偶数。若还有坐标保留原值，就在对应的对角块补上恒等矩阵。这里约定 Query 和 Key 采用相同的坐标配对和频率，在整段上下文中使用固定的位置规则。[附录 A](#mla-a) 给出复数写法以及坐标配对的讨论。

### 5.2 旋转点积中的相对位置 {#mla-5-2}

二维旋转保持向量长度，转置等于逆。先转过 $j\theta$，再转过 $-t\theta$，总角度为 $(j-t)\theta$。逐块应用这个关系，就有

$$
\mathbf R_t^\top\mathbf R_j
=\mathbf R_{-t}\mathbf R_j
=\mathbf R_{j-t}
=\mathbf R_\Delta,\quad \Delta=j-t.
\tag{5.2}
$$

这样做有一个很实用的性质。Query 和 Key 可以在各自生成时独立完成旋转，到点积时才组合出相对位置，

$$
(\mathbf R_t\mathbf q)^\top(\mathbf R_j\mathbf k)
=\mathbf q^\top\mathbf R_\Delta\mathbf k .
$$

将两个位置一起向后平移，旋转带来的因子保持不变。在因果注意力中，当前位置对应 $\Delta=0$，前一个位置对应 $\Delta=-1$。下文都按这个方向计算。

### 5.3 对完整内容 Key 施加 RoPE {#mla-5-3}

先尝试最直接的接法。对[第 4 章](#mla-4) 的内容 Query 和展开后的内容 Key 做全维旋转。暂时省略头索引和缩放，$\mathbf q$ 指旋转前的查询。用 $\mathbf k_j^C=\mathbf U_K\mathbf c_j$ 代入，得到

$$
\begin{aligned}
(\mathbf R_t\mathbf q)^\top\mathbf R_j\mathbf U_K\mathbf c_j
&=\mathbf q^\top\mathbf R_\Delta\mathbf U_K\mathbf c_j\\
&=(\mathbf U_K^\top\mathbf R_{-\Delta}\mathbf q)^\top\mathbf c_j .
\end{aligned}
\tag{5.3}
$$

最后一行仍然是一个潜在空间的内积。困难在于，读取 $\mathbf c_j$ 之前需要的向量是 $\mathbf U_K^\top\mathbf R_{t-j}\mathbf q$。当查询从历史的第一列扫到第二列，$t$ 不变，$j$ 却变了。[第 4.2 节](#mla-4-2) 把查询变换移到整个循环之外所依赖的条件，正好在这里失效。

还可以从矩阵的尺寸看出，直接把 $\mathbf R_j$ 和 $\mathbf U_K$ 交换位置通常连乘法都没法定义。前者作用在 $d_h$ 维头空间，后者从 $d_c$ 维映到 $d_h$ 维。即使两个维度相同，任意两个方阵也未必可交换。

### 5.4 代入单次查询命题 {#mla-5-4}

把[式 (5.3)](#eq-5-3) 中的 $\mathbf R_\Delta\mathbf U_K$ 看作依赖位置的读取器。按照[第 4.10 节](#mla-4-10) 的命题 4.1，如果当前位置也参与计算，就可以取 $\Delta=0$ 为参照。统一的潜在查询只能是 $\mathbf U_K^\top\mathbf q$，它存在的充要条件为

$$
\mathbf U_K^\top(\mathbf R_{-\Delta}-\mathbf I)\mathbf q
=\mathbf0
\qquad\text{对所有可见的 }\Delta .
\tag{5.4}
$$

若当前位置不可见，取任意可见的 $\Delta_0$，用 $\mathbf R_{-\Delta_0}$ 取代括号里的 $\mathbf I$ 即可。只有一个可见位置时，条件自然满足。

对一个给定的 Query，旋转产生的差可能碰巧落入 $\ker(\mathbf U_K^\top)$。例如零向量总能通过检验，完全位于未旋转坐标上的查询也可以。若要求对所有 $\mathbf q\in\mathbb R^{d_h}$ 成立，就必须有

$$
\mathbf U_K^\top(\mathbf R_{-\Delta}-\mathbf I)=\mathbf0
\quad\Longleftrightarrow\quad
\mathbf R_\Delta\mathbf U_K=\mathbf U_K .
$$

这要求读取器的每个输出都在所有相关旋转下保持原值。在一个转角不为 $2\pi$ 整数倍的二维平面上，唯一保持原值的向量是零。只要 Key 还要在这对坐标上携带信息，这个要求就太强了。

### 5.5 最小反例与结论边界 {#mla-5-5}

[第 3.3 节](#mla-3-3) 的例子每头只有一个内容坐标。这里单独取一个二维头和一个标量潜在状态，让 $\mathbf U_K=\mathbf e_1=(1,0)^\top$，查询同样取 $\mathbf q=\mathbf e_1$。当前与前一个位置存下的标量都是 $1$，每一步转过 $\pi/2$。

| 读取位置 | $\Delta$ | $\mathbf R_\Delta\mathbf U_K\mathbf c_j$ | 未缩放分数 |
|---|---:|---|---:|
| 当前 | $0$ | $(1,0)^\top$ | $1$ |
| 前一个 | $-1$ | $(0,-1)^\top$ | $0$ |

如果只算一次标量查询 $\tilde q$，两次都只能得到 $\tilde q\cdot1$。它无法同时等于 $1$ 和 $0$。连两个位置的分数差也对不上，所以公共平移救不了这组权重。

这个反例的结论到权重为止。如果 Value 也从同一个标量读取，那么两处 Value 完全相同。不管权重怎样分配，输出都等于那个公共向量。要讨论整个注意力函数是否相同，还得把 Value 路径和多个头的求和一同考虑，这个区分会在[第 10 章](#mla-10) 再次出现。

### 5.6 冲突所在的计算路径 {#mla-5-6}

标准 RoPE 只旋转 Query 和 Key。即使权重来自[式 (5.3)](#eq-5-3)，Value 仍然可以用[式 (4.3)](#eq-4-3) 在聚合之后读取。真正需要选择的是怎样计算分数。

| 保留完整旋转打分的做法 | 需要付出的代价或满足的条件 |
|---|---|
| 先展开各头的 Key，再旋转 | 缓存展开结果，或在读取时重新生成 |
| 只保存 $\mathbf c_j$，按[式 (5.3)](#eq-5-3) 逐位置变换查询 | 同一个 Query 要使用一系列不同的潜在读取向量 |
| 写入时先把共享状态变换为 $\mathbf T_j\mathbf c_j$ | 每个头都要能从同一份变换后的状态读出所需的 Key 和 Value |

第三种做法值得单独考察。位置 $j$ 在写入时已经知道，如果能把它的作用全部留在缓存里，未来每个 Query 只需旋转自己一次。

### 5.7 共享潜在旋转的存在条件 {#mla-5-7}

设第 $i$ 个头的内容 Key 读取器为 $\mathbf U_i$。要求先变换共享状态、再读取，和先读取、再旋转得到相同的 Key。对所有潜在输入成立，等价于

$$
\mathbf R_j\mathbf U_i=\mathbf U_i\mathbf T_j
\qquad (i=1,\ldots,n_h).
\tag{5.5}
$$

一个头有解，另一个头也有解，两者选中的 $\mathbf T_j$ 仍可能不同。例如两个头都读二维状态，第一头的读取器是 $\mathbf I$，第二头的是反射 $\mathbf J=\operatorname{diag}(1,-1)$。第一头要求 $\mathbf T_j=\mathbf R_j$，第二头要求 $\mathbf T_j=\mathbf J\mathbf R_j\mathbf J=\mathbf R_{-j}$。转过四分之一圈时，这两个要求互相冲突。

要检验共享性，将所有头纵向堆起来。设

$$
\begin{aligned}
\mathbf U&=[\mathbf U_1;\ldots;\mathbf U_{n_h}],\\
\mathcal R_j&=\operatorname{diag}(\mathbf R_j,\ldots,\mathbf R_j).
\end{aligned}
$$

此时 $\operatorname{Im}(\mathbf U)$ 是所有头能够同时读出的 Key 组合。把每个头旋转以后，新组合还应当能从同一套读取器中生成。

> **命题 5.1　共享位置变换的存在条件**
>
> 对给定位置 $j$，存在一个线性变换 $\mathbf T_j$ 使 $\mathcal R_j\mathbf U=\mathbf U\mathbf T_j$，当且仅当
> $\mathcal R_j\operatorname{Im}(\mathbf U)\subseteq\operatorname{Im}(\mathbf U)$。

**证明。** 若等式成立，那么任取 $\mathbf U\mathbf x$，旋转后为 $\mathbf U(\mathbf T_j\mathbf x)$，仍在像空间中。反过来，若像空间在该旋转下不变，则 $\mathcal R_j\mathbf U$ 的第 $a$ 列属于 $\operatorname{Im}(\mathbf U)$。选取一个原像 $\mathbf t_a$，使 $\mathbf U\mathbf t_a=\mathcal R_j\mathbf U\mathbf e_a$。将各个 $\mathbf t_a$ 按列拼成 $\mathbf T_j$，即得所需等式。

这个证明对每个位置单独选原像。它没有要求解在现有坐标下正交，也没有证明所选的解唯一或满足 $\mathbf T_j\mathbf T_k=\mathbf T_{j+k}$。还有一项约束来自 Value。若把各头的 Value 读取器堆成 $\mathbf U_V$，只保留变换后的状态并沿用静态读取器，就必须同时满足

$$
\mathbf U_V\mathbf T_j=\mathbf U_V .
\tag{5.6}
$$

想象一个足以被 Value 完整读出的状态，即 $\mathbf U_V$ 满列秩。对[式 (5.6)](#eq-5-6) 左乘它的左逆，立刻得到 $\mathbf T_j=\mathbf I$。所有坐标都被静态读取占用，就没有空间留给非平凡的旋转。这个观察提示了一种直接的设计。让静态读取只用一部分坐标，另外留出一组可以随位置转动的坐标。

## 6. 内容与位置的解耦 {#mla-6}

### 6.1 从读取约束到直和结构 {#mla-6-1}

沿着[式 (5.6)](#eq-5-6) 再走一步。把它改写成 $\mathbf U_V(\mathbf T_j-\mathbf I)=\mathbf0$，便能看出所有因位置而改变的分量都要落在 Value 读取器的零空间里。最简单的办法是事先留出一组 Value 根本不读取的坐标。

在每个头的打分空间中，取两个相互正交的坐标块，

$$
\mathbb R^{d_h+d_R}
=\underbrace{\mathbb R^{d_h}}_{\text{内容}}
\oplus\underbrace{\mathbb R^{d_R}}_{\text{位置}},
\qquad
\widehat{\mathbf R}_j=\operatorname{diag}(\mathbf I_{d_h},\mathbf R_j).
$$

第一块沿用[第 3 章](#mla-3) 的内容读取，第二块用偶数个坐标表示旋转。DeepSeek-V2 第 2.1.3 节式 (14)～(19) 采用了这种构造，称为解耦旋转位置编码（Decoupled RoPE）。[1](#ref-1)

这里的「解耦」只限定本层显式位置变换的作用范围。内容向量来自上游隐藏状态，可能已经含有位置线索。位置分支同样读取输入，因此同一距离上的两个词也可能给出很不一样的位置分数。

### 6.2 内容分支与位置分支的输入 {#mla-6-2}

先保留 $\mathbf q^C_{t,i}$、$\mathbf k^C_{j,i}$ 和 $\mathbf v^C_{j,i}$ 的定义。在 Query 的潜在表示上增加一个逐头读取器，从历史隐藏状态上另取一个各头共用的投影，

$$
\begin{aligned}
\mathbf p^Q_{t,i}&=\mathbf W_i^{QR}\mathbf c_t^Q,
&\mathbf W_i^{QR}&\in\mathbb R^{d_R\times d_c'},\\
\mathbf p^K_j&=\mathbf W^{KR}\mathbf h_j,
&\mathbf W^{KR}&\in\mathbb R^{d_R\times d}.
\end{aligned}
\tag{6.1}
$$

注意第二行的输入。位置 Key 可以读取 $\mathbf W^{DKV}$ 没有保留的方向。它需要在写缓存时单独生成。随后分别旋转，

$$
\mathbf q^R_{t,i}=\mathbf R_t\mathbf p^Q_{t,i},
\qquad
\mathbf k^R_j=\mathbf R_j\mathbf p^K_j .
\tag{6.2}
$$

历史位置只写一份 $\mathbf k^R_j$。不同头可以在同一平面上选择不同的查询方向。即使两个头面对完全相同的位置 Key，一个头也可以对它给出正分，另一个头给出负分。

### 6.3 拼接、无交叉项与统一缩放 {#mla-6-3}

按列拼接两块，得 $\mathbf q_{t,i}=[\mathbf q^C_{t,i};\mathbf q^R_{t,i}]$ 和 $\mathbf k_{j,i}=[\mathbf k^C_{j,i};\mathbf k^R_j]$。分块矩阵乘法给出

$$
\begin{aligned}
\mathbf q_{t,i}^\top\mathbf k_{j,i}
&=\begin{bmatrix}(\mathbf q^C_{t,i})^\top&(\mathbf q^R_{t,i})^\top\end{bmatrix}
\begin{bmatrix}\mathbf k^C_{j,i}\\\mathbf k^R_j\end{bmatrix}\\
&=(\mathbf q^C_{t,i})^\top\mathbf k^C_{j,i}
+(\mathbf q^R_{t,i})^\top\mathbf k^R_j .
\end{aligned}
\tag{6.3}
$$

每个坐标只和另一侧对应的坐标相乘，所以不会出现内容 Query 与位置 Key 的交叉项。如果把两个等宽分支直接相加再点积，就会多出两个交叉项，得到另一种打分函数。

按展开后点积的总宽度，基础缩放取

$$
\gamma_0=\frac{1}{\sqrt{d_h+d_R}} .
$$

在各坐标乘积独立且方差为 1 的近似下，这个选择让总分数的方差回到 1。分别除以 $\sqrt{d_h}$ 和 $\sqrt{d_R}$ 再相加，会额外改变两个分支的相对权重。下面使用 $\gamma=\gamma_0$，[第 7.2 节](#mla-7-2) 再给出具体实现的修正。

### 6.4 两个打分项与一次归一化 {#mla-6-4}

把[式 (6.3)](#eq-6-3) 两项分别乘上同一个 $\gamma$，记作 $s^C_{t,j,i}$ 和 $s^R_{t,j,i}$。固定 $t,i$，令 $j$ 在同一组可见位置内变化，完整权重为

$$
a_j=\frac{\exp(s_j^C+s_j^R)}{\sum_k\exp(s_k^C+s_k^R)} .
$$

为了理解两项怎样相互影响，暂时分别对它们做 Softmax，得到 $a_j^C$ 和 $a_j^R$。因为 $e^{s_j^C+s_j^R}=e^{s_j^C}e^{s_j^R}$，把两个分母同时约去，就有

$$
a_j=\frac{a_j^Ca_j^R}{\sum_k a_k^Ca_k^R}.
\tag{6.4}
$$

例如，内容让第一个位置对第二个位置的权重比为 $4:1$，位置分支让这个比为 $1:2$，联合结果就为 $2:1$。用对数权重比来看，两项贡献直接相加。实际计算只需把两个分数相加，施加掩码后做一次 Softmax。分别求出的两组权重只用于分析。

### 6.5 解耦之后的吸收与缓存 {#mla-6-5}

内容部分已经不含显式旋转，可以原样使用[式 (4.1)](#eq-4-1)。位置部分直接与已旋转的共享 Key 做内积。于是

$$
s_{t,j,i}=\gamma\left[
\tilde{\mathbf q}_{t,i}^{\top}\mathbf c_j^{KV}
+(\mathbf q^R_{t,i})^\top\mathbf k_j^R
\right].
\tag{6.5}
$$

如果把两个内积再写成一次点积，历史端恰好需要下面这列向量，

$$
\boldsymbol\xi_j=[\mathbf c_j^{KV};\mathbf k_j^R]
\in\mathbb R^{d_c+d_R}.
\tag{6.6}
$$

它对所有头都一样。每层每个位置只需长期保留 $d_c+d_R$ 个元素。点积虽然变宽了，缩放仍取自展开路径。归一化后按[式 (4.3)](#eq-4-3) 聚合 $\mathbf c_j^{KV}$，再用 $\mathbf W_i^{UV}$ 读取。$\mathbf k_j^R$ 影响每个位置分到多少权重，最后被平均的向量中却没有它。

### 6.6 对第五章相容条件的构造性回答 {#mla-6-6}

现在可以直接检验，这样写入的缓存同时满足 Key 旋转和 Value 静态读取的要求。令未旋转状态为 $[\mathbf c_j^{KV};\mathbf p_j^K]$，选取

$$
\begin{aligned}
\mathbf T_j&=\operatorname{diag}(\mathbf I_{d_c},\mathbf R_j),\\
\widehat{\mathbf U}_{K,i}
&=\begin{bmatrix}\mathbf W_i^{UK}&\mathbf0\\\mathbf0&\mathbf I_{d_R}\end{bmatrix},
&\widehat{\mathbf U}_{V,i}&=[\mathbf W_i^{UV},\mathbf0].
\end{aligned}
$$

$\widehat{\mathbf U}_{K,i}$ 的左上块为 $d_h\times d_c$，允许是矩形。分别从左边和右边乘上对应空间的旋转矩阵，

$$
\begin{aligned}
\widehat{\mathbf R}_j\widehat{\mathbf U}_{K,i}
&=\begin{bmatrix}\mathbf W_i^{UK}&\mathbf0\\\mathbf0&\mathbf R_j\end{bmatrix}
=\widehat{\mathbf U}_{K,i}\mathbf T_j,\\
\widehat{\mathbf U}_{V,i}\mathbf T_j
&=[\mathbf W_i^{UV},\mathbf0]=\widehat{\mathbf U}_{V,i}.
\end{aligned}
\tag{6.7}
$$

同一个 $\mathbf T_j$ 对每个头都成立。这里改变了特征空间和旋转范围，因而得到一个满足相容条件的新结构。任意一套在全部内容维度上使用 RoPE 的权重，未必能无损地改写成它。至于静态与旋转两部分各自至少需要多少空间，会在[第 10.7 节](#mla-10-7) 讨论。

### 6.7 位置相关映射变化的秩约束 {#mla-6-7}

把显式旋转集中到 $d_R$ 个坐标上，也会限制分数能随距离发生怎样的变化。为单独考察这项限制，先让 KV 下投影后的归一化为恒等映射，Query 侧仍以 $\mathbf c_t^Q$ 为坐标。记两者之间未缩放的映射为 $\mathbf F_i(\Delta)\in\mathbb R^{d_c'\times d}$。代入[式 (3.5)](#eq-3-5)、[式 (5.2)](#eq-5-2) 和[式 (6.1)](#eq-6-1)，

$$
\begin{aligned}
s_{t,j,i}
&=\gamma(\mathbf c_t^Q)^\top\mathbf F_i(\Delta)\mathbf h_j,\\
\mathbf F_i(\Delta)
&=\mathbf B_i\mathbf W^{DKV}
+(\mathbf W_i^{QR})^\top\mathbf R_\Delta\mathbf W^{KR}.
\end{aligned}
\tag{6.8}
$$

固定两侧输入，只改变相对位置。静态项相减为零，

$$
\begin{aligned}
&\mathbf F_i(\Delta_1)-\mathbf F_i(\Delta_2)\\
&\quad=(\mathbf W_i^{QR})^\top
(\mathbf R_{\Delta_1}-\mathbf R_{\Delta_2})\mathbf W^{KR}.
\end{aligned}
\tag{6.9}
$$

右边的乘积经过一个 $d_R$ 维空间，所以差分的秩至多为 $d_R$。更强的一点是，乘积的每一行都是 $\mathbf W^{KR}$ 各行的线性组合。无论选哪两个距离、哪一个头，差分的行空间都包含在同一个 $\operatorname{Row}(\mathbf W^{KR})$ 中。

若 Query 侧也使用线性下投影，则原始隐藏状态上的打分矩阵为 $\mathbf M_i(\Delta)=\gamma(\mathbf W^{DQ})^\top\mathbf F_i(\Delta)$。左乘不会扩大上述行空间。这个结论只约束随位置变化的部分，完整矩阵还有内容项。实际序列中换一个位置通常也换了输入，因此不能直接把观测到的两个分数之差全归给旋转。

### 6.8 两头算例加入位置分支 {#mla-6-8}

回到[第 3.3 节](#mla-3-3)，保留一维内容，再增加二维位置块。取 $\mathbf p_j^K=(x_1/2+x_2,x_4)^\top$，两个位置都得到 $\mathbf e_1$。两头的位置查询取 $\pm x_2(\ln2)\mathbf e_1$，正负号分别对应头 1 和头 2。令每步旋转 $\pi/2$。

在 $t=2$ 时，位置 1 相对旋转了负四分之一圈，位置 2 没有相对旋转。两头的位置查询与前者正交，与后者分别同向和反向。取 $\ln2$ 为单位，暂不乘缩放系数，

| 头 | 内容项 | 位置项 | 总和 |
|---|---|---|---|
| 1 | $(2,0)$ | $(0,1)$ | $(2,1)$ |
| 2 | $(0,1)$ | $(0,-1)$ | $(0,0)$ |

现在 $\gamma=1/\sqrt3$。第一头两个分数之差为 $\ln2/\sqrt3$，第一个位置的权重为 $\alpha=1/(1+2^{-1/\sqrt3})$。第二头给两个位置各一半权重。显式读取 Value 得到

$$
\begin{aligned}
o_{2,1}&=2\alpha+1(1-\alpha)=1+\alpha\approx1.598733,\\
o_{2,2}&=(1+4)/2=2.5 .
\end{aligned}
$$

若直接读取潜在缓存，第一头聚合出 $(2\alpha,1-\alpha,4-3\alpha)^\top$，前两项相加仍为 $1+\alpha$。第二头聚合出 $(1,1/2,5/2)^\top$，取最后一项仍为 $2.5$。与[第 4.8 节](#mla-4-8) 相比，打分函数和缩放都变了。保持相等的是新结构内部的两次计算。

这一次我们只更新了一个位置。输入换成一整段提示词时，缓存要一次追加多列，每个 Query 能读到的列数也不同。接下来把这两件事写进同一次前向调用。

## 7. MLA 的完整结构与计算过程 {#mla-7}

### 7.1 完整结构图与计算边界 {#mla-7-1}

一次前向调用接收两份输入。第一份是这一层已经为前缀保留的缓存，第二份是本次新来的隐藏状态。调用结束时，每个新位置得到一列输出，缓存里也多出相同数量的列。把时间边界画在两次调用之间，就能看出哪些中间量必须留下来。

![新输入同时产生 Query、归一化的 KV 内容和旋转后的位置 Key。后两者追加到共享缓存。下方分开展示临时展开和矩阵吸收两条读取路径，各自对两个打分项的和做一次 Softmax。](./architecture.svg "图 3　MLA 的一次前向调用。上半部生成查询并追加缓存，下半部任选一条路径读取，图中宽度采用 DeepSeek-V3 的配置。")

沿图中的 Query 路径走，所有向量都在本次调用内使用。沿两条缓存写入路径走，同一列既参与这次计算，又会出现在下一次调用的历史里。下半部两条路径共享这个起点，最终都接到同一个输出投影。

### 7.2 实际配置、投影维度与归一化 {#mla-7-2}

把 DeepSeek-V2 的附录 C、DeepSeek-V3 的结构与训练配置，以及官方 671B 配置文件放在一起，可以对齐下面两组维度。$L$ 计主干 Transformer 层数。[1](#ref-1) [6](#ref-6) [7](#ref-7)

| 配置 | $d$ | $L$ | $n_h$ | $d_h$ | $d_v$ | $d_c$ | $d_c'$ | $d_R$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V2 | 5120 | 60 | 128 | 128 | 128 | 512 | 1536 | 64 |
| DeepSeek-V3 | 7168 | 61 | 128 | 128 | 128 | 512 | 1536 | 64 |

下面将[附录 D.2](#mla-d-2) 中的投影按执行顺序列出。带 $i$ 的行只列一个头在完整权重中占用的分块，忽略张量并行的切分。[8](#ref-8)

| 投影 | 官方实现对应部分 | 数学形状 | V3 形状 |
|---|---|---|---|
| $\mathbf W^{DQ}$ | Query 下投影 `wq_a` | $d_c'\times d$ | $1536\times7168$ |
| $\mathbf W_i^{UQ}$ | 逐头内容 Query 上投影 `wq_b` | $d_h\times d_c'$ | $128\times1536$ |
| $\mathbf W_i^{QR}$ | 逐头位置 Query 投影 `wq_b` 的旋转部分 | $d_R\times d_c'$ | $64\times1536$ |
| $\mathbf W^{DKV}$ | KV 内容下投影 `wkv_a` 的内容部分 | $d_c\times d$ | $512\times7168$ |
| $\mathbf W^{KR}$ | 共享位置 Key 投影 `wkv_a` 的旋转部分 | $d_R\times d$ | $64\times7168$ |
| $\mathbf W_i^{UK}$ | 逐头内容 Key 上投影 `wkv_b` | $d_h\times d_c$ | $128\times512$ |
| $\mathbf W_i^{UV}$ | 逐头 Value 上投影 `wkv_b` | $d_v\times d_c$ | $128\times512$ |
| $\mathbf W^O$ | 输出投影 `wo` | $d\times(n_hd_v)$ | $7168\times16\,384$ |

在真实模型里，两侧下投影和上投影之间各有一次 RMSNorm。用 $\bar{\mathbf c}$ 表示归一化之前的结果，则

$$
\begin{aligned}
\bar{\mathbf c}_t^Q&=\mathbf W^{DQ}\mathbf h_t,
&\mathbf c_t^Q&=\mathcal N_Q(\bar{\mathbf c}_t^Q),\\
\bar{\mathbf c}_j^{KV}&=\mathbf W^{DKV}\mathbf h_j,
&\mathbf c_j^{KV}&=\mathcal N_{KV}(\bar{\mathbf c}_j^{KV}).
\end{aligned}
\tag{7.1}
$$

对一列 $r$ 维向量，$\mathcal N(\mathbf x)=\mathbf g\odot\mathbf x/\sqrt{\|\mathbf x\|_2^2/r+\varepsilon}$，其中 $\mathbf g$ 是可学习的逐坐标增益。两侧分别使用自己的宽度和增益。这个分母随输入变化，不能直接并进固定权重。[第 4 章](#mla-4) 所需的线性运算都发生在归一化之后，因而仍然有效。[6](#ref-6) [8](#ref-8) [9](#ref-9)

官方实现的 `wkv_a` 一次产生 $512+64$ 个数。先拆开，前 512 个经 `kv_norm` 得到共享内容，后 64 个直接做 RoPE 得到位置 Key。Query 侧则由 `wq_a` 产生 1536 个数，经 `q_norm` 后交给 `wq_b`，再按头拆成 128 维内容和 64 维位置块。[8](#ref-8)

还有一个影响数值复现的细节。代码先设置 $\gamma_0=1/\sqrt{192}$。当配置满足 `max_seq_len > original_seq_len` 时，设 $\rho$ 为 `rope_factor`，$\alpha$ 为配置中的 `mscale`，实际缩放改为

$$
\gamma=\gamma_0(1+0.1\,\alpha\log\rho)^2 .
$$

这里比较的是配置中的长度。两条执行路径都用同一个实际 $\gamma$。[8](#ref-8)

### 7.3 新输入投影与缓存追加 {#mla-7-3}

设旧前缀长 $p$，本次输入 $m$ 个位置，追加后 $n=p+m$。把新输入按列排列为 $\mathbf H=[\mathbf h_{p+1},\ldots,\mathbf h_n]\in\mathbb R^{d\times m}$。记 $\operatorname{Rot}_{p+1:n}$ 为将第 $\ell$ 列左乘 $\mathbf R_{p+\ell}$ 的操作。以下所有归一化逐列进行。

先生成这批位置全部需要的新向量，

$$
\begin{aligned}
\mathbf C^Q&=\mathcal N_Q(\mathbf W^{DQ}\mathbf H),\\
\mathbf C_{\rm new}&=\mathcal N_{KV}(\mathbf W^{DKV}\mathbf H),\\
\mathbf Q_i^C&=\mathbf W_i^{UQ}\mathbf C^Q,\\
\mathbf Q_i^R&=\operatorname{Rot}_{p+1:n}(\mathbf W_i^{QR}\mathbf C^Q),\\
\mathbf K_{\rm new}^R&=\operatorname{Rot}_{p+1:n}(\mathbf W^{KR}\mathbf H).
\end{aligned}
\tag{7.2}
$$

再把共享的两项接到旧缓存后面，

$$
\begin{aligned}
\mathbf C&=[\mathbf C_{\rm past},\mathbf C_{\rm new}]
\in\mathbb R^{d_c\times n},\\
\mathbf K^R&=[\mathbf K^R_{\rm past},\mathbf K^R_{\rm new}]
\in\mathbb R^{d_R\times n},\\
\mathscr C_n&=(\mathbf C,\mathbf K^R).
\end{aligned}
\tag{7.3}
$$

这个拼接描述的是逻辑上的列顺序，实现可以直接写入预留空间。正文的绝对位置从 1 计数。官方示例的 `start_pos` 从 0 计数，所以本次写入的下标为 $p,\ldots,n-1$。Query 和 Key 的下标一起减去 1，在固定频率下不会改变相对偏移 $j-t$。若要逐元素核对旋转后的缓存，就要使用代码实际的下标。[8](#ref-8)

旧内容已经归一化，旧位置 Key 也已经按各自的位置旋转。对整个缓存再做一次这些操作会改变原始结果。$\mathbf C^Q$ 只有 $m$ 列，用它生成本批次的查询后就可以释放。

### 7.4 显式展开路径 {#mla-7-4}

第一条路径将更新后的潜在缓存临时展开。每个头分别读出 $n$ 列内容 Key 和 Value，并用全部 $m$ 列新 Query 计算

$$
\begin{aligned}
\mathbf S_i&=\gamma\left[
(\mathbf W_i^{UK}\mathbf C)^\top\mathbf Q_i^C
+(\mathbf K^R)^\top\mathbf Q_i^R\right],\\
\mathbf A_i&=\operatorname{softmax}_{j}(\mathbf S_i+\mathbf M_{\rm mask}),\\
\mathbf O_i&=(\mathbf W_i^{UV}\mathbf C)\mathbf A_i .
\end{aligned}
\tag{7.4}
$$

两个打分项的中间宽度分别为 $d_h$ 和 $d_R$，乘出来的矩阵同为 $n\times m$。$\mathbf M_{\rm mask}$ 负责从每列中去掉不可见的位置。$\mathbf A_i$ 的一列给出对 $n$ 列 Value 的一组权重。

这里的「临时」很重要。官方示例的 `naive` 分支会把位置 Key 扩展到各头，和内容 Key 拼接后写入 `k_cache`，另将 Value 写入 `v_cache`。后续调用可以直接读取这些展开好的历史。[式 (7.4)](#eq-7-4) 选择只长期保留潜在缓存，借此与下一节在相同存储预算下比较。两者使用相同的注意力公式，跨调用的保存策略不同。[8](#ref-8)

### 7.5 矩阵吸收路径 {#mla-7-5}

第二条路径将[式 (6.5)](#eq-6-5) 同时用于 $m$ 个新位置，

$$
\begin{aligned}
\tilde{\mathbf Q}_i&=(\mathbf W_i^{UK})^\top\mathbf Q_i^C,\\
\mathbf S_i&=\gamma\left[\mathbf C^\top\tilde{\mathbf Q}_i+
(\mathbf K^R)^\top\mathbf Q_i^R\right],\\
\mathbf Z_i&=\mathbf C\mathbf A_i,\qquad
\mathbf O_i=\mathbf W_i^{UV}\mathbf Z_i .
\end{aligned}
\tag{7.5}
$$

$\mathbf A_i$ 仍按[式 (7.4)](#eq-7-4) 的第二行计算。$\tilde{\mathbf Q}_i$ 和 $\mathbf Z_i$ 均为 $d_c\times m$，只有打分与聚合要沿历史长度 $n$ 扫描。两条路径的头输出都是 $d_v\times m$，最后统一得到

$$
\mathbf U_{\rm out}=\sum_{i=1}^{n_h}\mathbf W_i^O\mathbf O_i
\in\mathbb R^{d\times m}.
\tag{7.6}
$$

[第 4.7 节](#mla-4-7) 已证明每列内容分数和聚合的等价性，位置项又完全相同，故两条路径的输出相同。官方 `absorb` 分支把 $\mathbf C$ 和 $\mathbf K^R$ 分别写在 `kv_cache` 和 `pe_cache` 中，运行时分两处使用 `wkv_b` 的权重，正好对应[式 (7.5)](#eq-7-5) 的首行和末行。[8](#ref-8)

### 7.6 Prefill、Decode 与 Chunked Prefill 的统一形式 {#mla-7-6}

按本文的列向量约定，$\mathbf S_i$ 的行编号为 Key 位置 $j$，列编号为新 Query 的局部位置 $\ell$。有

$$
\begin{aligned}
[\mathbf S_i]_{j,\ell}&=s_{p+\ell,j,i},\\
{}[\mathbf M_{\rm mask}]_{j,\ell}&=
\begin{cases}
0,&j\le p+\ell,\\
-\infty,&j>p+\ell.
\end{cases}
\end{aligned}
\tag{7.7}
$$

例如，已经缓存两个位置，再输入三个位置。此时 $p=2,m=3$，掩码是一个 $5\times3$ 的矩形，

$$
\mathbf M_{\rm mask}=
\begin{bmatrix}
0&0&0\\
0&0&0\\
0&0&0\\
-\infty&0&0\\
-\infty&-\infty&0
\end{bmatrix}.
$$

第一列查询位于全局位置 3，可以看见前两个旧位置和自己。最后一列位于位置 5，可以看见全部五个位置。三列一共使用 $3+4+5=12$ 对分数。若误用左上角对齐的下三角掩码，第一列就只能读到位置 1。

| 调用 | 取值 | 可见范围 |
|---|---|---|
| 初始预填充（Prefill） | $p=0$ | 每列看到块内截至自身的前缀 |
| 单步解码（Decode） | $m=1$ | 唯一的一列看到全部 $p+1$ 个位置 |
| 分块预填充的后续块（Chunked Prefill） | $p>0,m>1$ | 每列看到旧前缀和本块内截至自身的部分 |

代码若用序列行布局，Softmax 往往沿最后一维计算。这里则沿每列的 Key 位置归一化。上面的矩形表达涵盖一般的分块续算，框架可以把旧前缀和块内注意力分开计算后合并。[10](#ref-10)

### 7.7 状态转移与输入分块等价 {#mla-7-7}

把整次调用记作

$$
(\mathscr C_p,\mathbf H)\longmapsto
(\mathscr C_n,\mathbf U_{\rm out}).
$$

如果先输入第 3 个位置，再一起输入第 4、5 个位置，第一块写出的状态会成为第二块的前缀。两次调用里全局位置 4 对应的局部列号发生了变化，但它应当仍能看到位置 1 至 4。

> **命题 7.1　顺序分块下的前向等价性**
>
> 固定层输入、参数、起始状态及推理模式。逐位置变换、绝对位置规则、可见集合与缩放保持一致，不截断历史。在精确算术下，任何保持输入顺序的连续分块都得到相同的逐位置输出与最终潜在缓存。

**证明。** 对已经处理的块数归纳。第一块开始前，两种执行方式拥有相同的前缀。假定某一块开始前的缓存与整段执行中对应的前缀相同。由[式 (7.2)](#eq-7-2)，新列只依赖各自的输入和绝对位置，所以两边追加的列完全相同。对块中任意位置 $t$，整段执行即使已经写入了后续列，因果掩码也会把它们排除。两边实际参与计算的列都是 $1,\ldots,t$，对应分数、归一化分母及加权和逐项一致。于是本块输出相同，缓存相同的假设也传递到下一块。

若某种实现随调用长度重选频率或改变缩放，就要先固定这些规则才能使用该命题。另有一种分块是沿 KV 方向把同一个 Query 要读的历史拆成几段。这样切开的是同一列的归一化范围，局部结果不能直接相加。[第 8.6 节](#mla-8-6) 和[第 8.7 节](#mla-8-7) 会分别推导顺序更新与并行合并的做法。

### 7.8 DeepSeek-V3 单步维度核对 {#mla-7-8}

取 $p=4095,m=1$，用吸收路径走一遍。下表省略了批次维度，缓存形状包括刚写入的新位置。

| 阶段 | 形状或宽度 | 核对 |
|---|---|---|
| 输入与 Query 下投影 | $7168\to1536$ | 仅处理新位置 |
| 每头展开的 Query | $128+64=192$ | 由此确定基础缩放 |
| 两份共享缓存 | $512\times4096$，$64\times4096$ | 每列合计 576 个元素 |
| 每头吸收后的打分 | $(512+64)\to4096\times1$ | 512 维内容与 64 维位置分别做内积 |
| 每头聚合 | $(512\times4096)(4096\times1)$ | 只聚合内容，得到 512 维 |
| 每头 Value 读取 | $512\to128$ | 每个头执行一次 |
| 拼接与输出 | $128\times128=16\,384\to7168$ | 恢复隐藏宽度 |

192 和 576 都出现在打分路径上。前者描述展开后的头，后者描述吸收后的读取。512 是加权和的宽度，128 才是交给输出投影的单头宽度。把这四个数分开，后面计算参数和乘加时就不容易误计。

### 7.9 从等价执行到代价比较 {#mla-7-9}

固定长期缓存为[式 (7.3)](#eq-7-3)，把两条路径的工作按发生次数列出来。

| 工作 | 显式展开 | 矩阵吸收 |
|---|---|---|
| 对 $m$ 个新位置共同执行 | 两侧下投影、Query 上投影、位置投影和输出投影 | 相同 |
| 使用内容 K、V 上投影 | 为 $m$ 个新位置和 $p$ 个旧位置分别展开 | 变换 $m$ 个查询，读取 $m$ 个聚合结果 |
| 每个可见位置对 | 打分宽 $d_h+d_R$，聚合宽 $d_v$ | 打分宽 $d_c+d_R$，聚合宽 $d_c$ |

展开历史要花一次固定成本，块内许多 Query 却可以一起复用这次展开。吸收省掉这笔成本，每多一对位置又得在较宽的空间里算一次。究竟哪一项占上风，取决于一批新查询能把历史读取的工作分摊到什么程度。

## 8. MLA 的计算与存储复杂度分析 {#mla-8}

### 8.1 计量口径与有效位置对 {#mla-8-1}

在[第 7.6 节](#mla-7-6) 的小例子里，分数矩阵有 15 个元素，真正参与因果注意力的只有 12 个。要比较两条执行路径，先得决定按哪个数计算。

以下以**单请求、单层、一次调用**为单位，$m\ge1$，$p\ge0$，$n=p+m$。一次乘加记为 1 MAC，按乘法和加法各一次的约定折合 2 FLOPs。一个 $a\times b'$ 的矩阵与一个 $b'\times c$ 的矩阵相乘，计 $ab'c$ MAC。小写 $b$ 专指缓存中每个元素所占的字节数。

第 $\ell$ 个新 Query 能看到 $p+\ell$ 个位置。把每列的有效项相加，

$$
N_{\rm pair}=\sum_{\ell=1}^{m}(p+\ell)
=mp+\frac{m(m+1)}2 .
\tag{8.1}
$$

其中 $mp$ 对来自旧前缀，后半项来自新块内的因果三角形。下文按这个理想有效位置对数核算矩阵乘法主项。若实现确实计算了整个矩形再加掩码，应该把两条路径里的 $N_{\rm pair}$ 同时改为 $mn$。按块跳过上三角的实现，实际执行量可能介于二者之间。

归一化、旋转、缩放、掩码和 Softmax 另算。例如对每个头、每对有效位置还要计算指数及相应的归约。它们没有体现在下列 MAC 数中，通信、访存和调度开销也不在其中。

### 8.2 参数量与常驻缓存 {#mla-8-2}

每个线性投影的参数量等于权重矩阵的行数乘列数。沿[第 7.2 节](#mla-7-2) 的表数一遍，先把跨头共享的下投影与位置 Key 记在一起，再把逐头读取和输出投影的列分块相加。

| 权重 | 参数量 |
|---|---:|
| Query 下投影、KV 内容下投影、位置 Key | $d(d_c'+d_c+d_R)$ |
| 各头内容与位置 Query | $n_hd_c'(d_h+d_R)$ |
| 各头内容 Key 与 Value | $n_hd_c(d_h+d_v)$ |
| 输出投影 | $n_hd\,d_v$ |

所以单层的线性投影参数总数为

$$
\begin{aligned}
P_{\rm lin}={}&d(d_c'+d_c+d_R)\\
&+n_h\left[d_c'(d_h+d_R)+d_c(d_h+d_v)+d\,d_v\right].
\end{aligned}
\tag{8.2}
$$

代入两组维度，DeepSeek-V2 得到 149,225,472，DeepSeek-V3 得到 187,105,280。若计入两套潜在 RMSNorm 的可学习增益，再加 $d_c'+d_c=2048$。这些参数在请求之间共享。

历史缓存则跟着各个请求增长。在没有共享前缀的等长批次中，设批大小为 $B$，采用相同缓存宽度的层数为 $L$，潜在缓存有效载荷占用

$$
B L n b(d_c+d_R)\quad\text{字节}.
\tag{8.3}
$$

例如 V3 使用 BF16，每个位置每层写下 $2(512+64)=1152$ 字节。单请求 4096 个位置一层占 $4\,718\,592$ 字节，即 $4.5$ MiB，61 层共 $274.5$ MiB。这里 $1\ \mathrm{MiB}=2^{20}$ 字节。对不等长批次，用各请求长度之和代替 $Bn$。分页元数据、分配粒度带来的空位和并行设备上的副本都要另计。

### 8.3 展开与吸收两条路径的 MAC {#mla-8-3}

继续让两条路径都只长期保留 $(\mathbf C,\mathbf K^R)$。展开时，每个旧位置在本次调用中只重建一次，供 $m$ 个新 Query 复用。吸收时保留两侧的矩阵因子。

**新位置的投影。** 展开路径对每个新位置使用一次[式 (8.2)](#eq-8-2) 中的全部投影。吸收路径省去了在新位置展开内容 Key 的 $d_cd_h$ 次乘加，却要对相应的 Query 做一次宽度反过来的变换，仍为 $d_hd_c$ 次。Value 上投影也从写入端移到每个新 Query 的聚合结果上，仍为 $d_cd_v$ 次。因而两条路径都有 $mP_{\rm lin}$ 这一项。

**旧位置的重建。** 展开路径还要为 $p$ 个旧位置恢复每头的内容 Key、Value，每个位置每头花费 $d_c(d_h+d_v)$ MAC。缓存中的位置 Key 可以直接使用。新位置的展开已经算过，不能再把这里的 $p$ 写成 $n$。

**逐对计算。** 展开路径在 $d_h+d_R$ 维上打分，在 $d_v$ 维上聚合。吸收路径在 $d_c+d_R$ 维上打分，在 $d_c$ 维上聚合。每个有效位置对、每个头都各做一次。

将三项相加，以 $\mathrm E$ 表示展开，以 $\mathrm A$ 表示吸收，

$$
\begin{aligned}
C_{\rm E}={}&mP_{\rm lin}+p n_hd_c(d_h+d_v)\\
&+n_hN_{\rm pair}(d_h+d_R+d_v),\\
C_{\rm A}={}&mP_{\rm lin}+n_hN_{\rm pair}(2d_c+d_R).
\end{aligned}
\tag{8.4}
$$

若跨调用一直保存每头展开的 K、V，就可以删去 $C_{\rm E}$ 中的历史重建项。按[第 7.4 节](#mla-7-4) 的 `naive` 布局，缓存也随之改成每层每位置 $n_h(d_h+d_R+d_v)$ 个元素。这个选择将重建成本换成了长期占用。

> **预合并的影响。** 按[第 4.9 节](#mla-4-9) 的方式预合并，两侧每头每个新位置分别要把 $d_h(d_c'+d_c)$ 换成 $d_c'd_c$，把 $d_v(d_c+d)$ 换成 $d_cd$。一旦替换，投影项便不再相同，下面的临界条件要重新求解。

### 8.4 计算代价的临界条件 {#mla-8-4}

取差值 $C_{\rm E}-C_{\rm A}$。正值表示吸收需要的乘加更少。共同投影和位置点积相消，余下两项正好是省下的历史重建与多付的逐对成本，

$$
\begin{aligned}
C_{\rm E}-C_{\rm A}
&=n_h\big[pd_c(d_h+d_v)\\
&\qquad-N_{\rm pair}(2d_c-d_h-d_v)\big]\\
&\overset{d_v=d_h}{=}2n_h\big[pd_hd_c\\
&\qquad-N_{\rm pair}(d_c-d_h)\big].
\end{aligned}
\tag{8.5}
$$

现在取 V2 和 V3 都满足的 $d_v=d_h$。先讨论最常见的 $p>0$ 且 $d_c>d_h$。把不等式 $C_{\rm E}-C_{\rm A}>0$ 两边除以正数 $2n_hp(d_c-d_h)$，得到

$$
\frac{N_{\rm pair}}p
=m+\frac{m(m+1)}{2p}
<\underbrace{\frac{d_hd_c}{d_c-d_h}}_{\kappa}.
\tag{8.6}
$$

左边衡量每重建一个旧位置，能分摊到多少对注意力计算上。它还包含新块的内部三角形。只有在 $m$ 固定而 $p$ 足够大时，它才接近块长 $m$。

**固定新块长度。** 将 $m$ 移到右边，得到 $m(m+1)/(2p)<\kappa-m$。左边严格为正，所以必须先有 $m<\kappa$。这时再交叉相乘，得到两个必须同时满足的条件，

$$
m<\kappa,\qquad
p>\frac{m(m+1)}{2(\kappa-m)} .
\tag{8.7}
$$

例如在 V3 中，$\kappa=128\times512/(512-128)=512/3\approx170.67$。取 $m=128$，需要 $p>193.5$，即至少已有 194 个旧位置。只知道 $128<170.67$ 还不足以下结论。

**固定前缀长度。** 将[式 (8.6)](#eq-8-6) 乘以 $2p$ 并整理，得到

$$
m^2+(2p+1)m-2p\kappa<0 .
$$

常数项为负，两个实根异号。因为 $m>0$，只需让它小于正根，

$$
m<\frac{\sqrt{(2p+1)^2+8p\kappa}-(2p+1)}{2}.
\tag{8.8}
$$

若正根恰为整数，取到该整数时两边计数相同。比较整数块长时应保留这个严格不等号。

**固定追加后的总长度。** 这时 $p$ 也随 $m$ 变化。例如固定 V3 的 $n=4096$，把 $p=4096-m$ 代入[式 (8.5)](#eq-8-5) 和[式 (8.6)](#eq-8-6)，可以在相邻两个整数间看到符号翻转。

| $m$ | $p$ | $N_{\rm pair}/p$ | $C_{\rm E}-C_{\rm A}$（百万 MAC） |
|---:|---:|---:|---:|
| 167 | 3929 | 170.570 | $+37.192$ |
| 168 | 3928 | 171.614 | $-365.822$ |

**边界情形。** 若 $p=0$，直接看[式 (8.5)](#eq-8-5)，历史重建项消失，$d_c>d_h$ 时展开更省。若 $d_c=d_h$，两条路径的逐对成本相同，只差旧位置的重建。若 $d_c<d_h$，吸收连逐对工作也更少。这些判断均以 $d_v=d_h$ 为前提，宽度不同则应使用[式 (8.5)](#eq-8-5) 的第一个等式。

推到这里得到的是矩阵乘加次数的分界。不同尺寸矩阵的吞吐、缓存复用和并行方式可能差别很大，不能把 167 和 168 当作所有硬件上都适用的调度规则。

### 8.5 完整请求与分块预填充 {#mla-8-5}

**整段 Prefill。** 从空缓存一次输入 $N$ 个位置，取 $p=0,m=N$。两条路径都有 $NP_{\rm lin}$ 次投影乘加，逐对部分分别将 $N(N+1)/2$ 乘以 $n_h(d_h+d_R+d_v)$ 和 $n_h(2d_c+d_R)$。在 V3 中，逐对部分的比为 $320:1088$。展开没有历史需要重建。

**单步 Decode。** 取 $m=1$，有 $N_{\rm pair}=p+1=n$。沿用[第 7.8 节](#mla-7-8) 的 $n=4096$，若每次从潜在缓存重建全部历史，展开需约 $69.058$ GMAC，吸收约 $0.758$ GMAC。前者的大部分工作都用在重新生成 4095 个旧位置的 K、V 上。

**连续生成。** 设已有 $p_0$ 个位置，再做 $T$ 次单 token 调用。第 $k$ 次有 $p_0+k$ 个可见位置，其中旧位置比它少一个。因此

$$
\begin{aligned}
\sum_{k=1}^T N_{{\rm pair},k}&=Tp_0+\frac{T(T+1)}2,\\
\sum_{k=1}^T p_k&=Tp_0+\frac{T(T-1)}2 .
\end{aligned}
\tag{8.9}
$$

把[式 (8.4)](#eq-8-4) 中的 $m$ 换成 $T$，把对应的两项分别换成上面的总数，便得到生成阶段的总 MAC。一次完整请求还需加上实际采用的预填充方案。这里按送入模型的调用次数计数，提示词的最后一个输出已经能给出首个待采样 token 的分布。

**分块 Prefill。** 从空缓存开始，将 $N$ 个位置等分为 $K$ 个连续块，每块 $m=N/K$ 个位置。第 $k$ 块有 $(k-1)m$ 个旧位置。所有 Query 在全局位置上的可见范围保持不变，所以

$$
\begin{aligned}
\sum_{k=1}^K N_{{\rm pair},k}
&=\sum_{t=1}^N t=\frac{N(N+1)}2,\\
\sum_{k=1}^K p_k
&=m\sum_{k=1}^K(k-1)=\frac{N(K-1)}2 .
\end{aligned}
\tag{8.10}
$$

当 $d_v=d_h$ 时，分块给展开路径增加了 $n_hd_hd_cN(K-1)$ MAC。这个代价来自同一列潜在缓存被重复展开。吸收路径在此计数下没有相应的附加项。

取 V3 单层、$N=4096$，仅改变输入块长。以下单位为 GMAC，即 $10^9$ MAC，两条路径的公共投影均为 766.383，展开与吸收的逐对计算分别为 343.681 和 1168.516。

| 块长 $m$ | 块数 $K$ | 旧位置重建次数 | 展开额外重建 | 展开合计 | 吸收合计 |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 129,024 | 2164.664 | 3274.728 | 1934.900 |
| 128 | 32 | 63,488 | 1065.152 | 2175.216 | 1934.900 |
| 256 | 16 | 30,720 | 515.396 | 1625.461 | 1934.900 |
| 4096 | 1 | 0 | 0 | 1110.064 | 1934.900 |

将输入从 256 一块切到 128 一块，展开路径从占优变成了落后。每个 Query 看到的历史都没变，变的是每次展开能服务的 Query 数。接下来换一个切分方向，固定同一个 Query，把它需要的历史分批送进来。

### 8.6 沿 KV 分块的 Online Softmax {#mla-8-6}

固定一个头和一列 Query。设可见位置的分数为 $s_j$，被聚合的向量为 $\mathbf x_j$。在展开路径中取 $\mathbf x_j=\mathbf v^C_{j,i}$，在吸收路径中取 $\mathbf x_j=\mathbf c_j^{KV}$。目标是求出

$$
\mathbf y=\frac{\sum_j e^{s_j}\mathbf x_j}{\sum_j e^{s_j}} .
$$

直接累加指数可能上溢。一次读完所有分数时，可以先减去全局最大值。但若第一批分数已经离开片上存储，后一批才出现更大的值，该怎样修正先前的结果？

对已经处理的非空集合 $\mathcal J$，只保留三个量，[11](#ref-11) [12](#ref-12)

$$
\begin{aligned}
\mu&=\max_{j\in\mathcal J}s_j,\\
\eta&=\sum_{j\in\mathcal J} e^{s_j-\mu},\\
\mathbf r&=\sum_{j\in\mathcal J}e^{s_j-\mu}\mathbf x_j .
\end{aligned}
\tag{8.11}
$$

下一块 $\mathcal B$ 到达时，先剔除掩码位置。若仍有有效项，令 $\mu'=\max(\mu,\max_{j\in\mathcal B}s_j)$。对于每个旧位置都有

$$
e^{s_j-\mu'}=e^{\mu-\mu'}e^{s_j-\mu}.
$$

所有旧项只差同一个比例，因此不必重新访问旧分数。把这个因子应用到旧分母和旧分子，再加入新块，

$$
\begin{aligned}
\eta'&=e^{\mu-\mu'}\eta+\sum_{j\in\mathcal B}e^{s_j-\mu'},\\
\mathbf r'&=e^{\mu-\mu'}\mathbf r+
\sum_{j\in\mathcal B}e^{s_j-\mu'}\mathbf x_j .
\end{aligned}
\tag{8.12}
$$

首个有效块直接按[式 (8.11)](#eq-8-11) 初始化。如果旧状态满足定义，那么上面的因子分解保证新状态正是 $\mathcal J\cup\mathcal B$ 上按新最大值计算的三个量。由归纳法，最后的 $\mathbf r/\eta$ 和一次性计算完全相同。空块与全掩码块直接跳过，以免在空状态计算 $-\infty-(-\infty)$。若整列都为空，通常的 Softmax 没有定义，需要调用方另定规则。

取第一头最早的两个位置为例。假设先读到分数为 0、Value 为 1 的位置，再读到分数为 $\ln4$、Value 为 2 的位置。第一块的 $(\mu,\eta,r)=(0,1,1)$，新最大值为 $\ln4$，旧项缩为 $1/4$。于是新分母为 $1/4+1$，新分子为 $1/4+2$，相除正好是 $9/5$。

### 8.7 LogSumExp 与注意力状态合并 {#mla-8-7}

如果两块由不同计算单元并行处理，各自已经做完归一化，交回来的是局部平均值 $\mathbf y_A$ 和 $\mathbf y_B$。只看这两个向量，无法知道哪一块在全局权重中占比更大。上例的两个单元素块若直接取平均，只得到 $1.5$。

设两块 $A,B$ 互不重叠，采用相同的打分尺度。让每一块随输出多交回一个标量，即归一化分母的自然对数（LogSumExp），[13](#ref-13)

$$
\begin{aligned}
\lambda_A&=\log\sum_{j\in A}e^{s_j}=\mu_A+\log\eta_A,\\
\mathbf y_A&=\mathbf r_A/\eta_A .
\end{aligned}
$$

对 $B$ 也如此。由于全局分母等于两个局部分母之和，令 $u=\max(\lambda_A,\lambda_B)$，则

$$
\begin{aligned}
\lambda&=u+\log(e^{\lambda_A-u}+e^{\lambda_B-u})\\
&=\operatorname{logaddexp}(\lambda_A,\lambda_B),\\
\mathbf y&=e^{\lambda_A-\lambda}\mathbf y_A
+e^{\lambda_B-\lambda}\mathbf y_B .
\end{aligned}
\tag{8.13}
$$

两个合并系数非负且相加为 1。接着上例，两块的 $\lambda$ 分别为 $0$ 和 $\ln4$，合并后为 $\ln5$，对应的权重就是 $1/5$ 和 $4/5$。

**合并顺序。** 在精确算术下，把一个状态 $(\mathbf y,\lambda)$ 映到 $(e^\lambda\mathbf y,e^\lambda)$，就还原了未平移的分子和分母。互不重叠的块合并对应于这两个量分别相加，所以满足交换律和结合律。这个变换用于证明，实际计算应留在[式 (8.13)](#eq-8-13) 的稳定形式中。空块可视为零分子、零分母的单位元。若只有一块非空，直接返回它。若全为空，就继续保留空状态。

**合并宽度。** 对吸收路径，既可以先合并各块的 $d_c$ 维潜在平均，最后乘一次 $\mathbf W_i^{UV}$，也可以每块先投影到 $d_v$ 维再合并。因为合并系数是标量，线性投影与这个加权和可交换。若一列分到 $K$ 个非空块，后一种做法要多执行 $(K-1)d_cd_v$ MAC，却把每块交出的向量从 512 维缩到 128 维，另有同一个标量 $\lambda$。是否值得，要看这些中间结果经过哪一级存储或通信。

### 8.8 峰值工作空间与数据移动 {#mla-8-8}

到这里，单次调用已经出现了几种生命周期不同的量。用 V3 的一次 $m=n=4096$ 预填充作量级参考。表中按每元素 2 字节估算单个完整张量，实际累加器可以使用更高精度。

| 对象 | 元素数 | 若完整存放 |
|---|---:|---:|
| 跨调用的潜在缓存 | $n(d_c+d_R)$ | 4.5 MiB |
| 各头的矩形分数 | $n_hnm$ | 4096 MiB |
| 临时展开的内容 K、V | $n_hn(d_h+d_v)$ | 256 MiB |
| 各头潜在聚合 $\mathbf Z_i$ | $n_hmd_c$ | 512 MiB |
| 各头输出 $\mathbf O_i$ | $n_hmd_v$ | 128 MiB |

完整分数矩阵一项就有 4 GiB。如果还单独写出权重矩阵，会有另一个同形状的对象。按[第 8.6 节](#mla-8-6) 分块时，只需为正在处理的查询保留局部得分，以及每列两个标量和一个向量的在线状态。例如同时处理 $m_b$ 个查询和 $n_b$ 个历史位置，一头的分数块有 $m_bn_b$ 个元素，吸收路径的累计状态有 $m_b(d_c+2)$ 个元素。局部值可以在块内消费，未必写回显存。这也是 FlashAttention 一类算法能显著改变数据移动量的原因。[12](#ref-12) [14](#ref-14)

峰值取决于同一时刻仍然存活的对象。临时展开和潜在聚合来自不同执行路径，不能把上表各行简单相加。实现是否复制位置 Key、是否原地覆盖分数、同时处理多少个头，也会影响峰值。

容量和流量还要进一步区分。一个 4.5 MiB 的缓存如果被多组头分别从显存读取，实际读出的字节数可能是容量的许多倍。反过来，一个逻辑上很大的中间矩阵若按块即时消费，显存中可以没有这个完整矩阵。

### 8.9 算术强度、跨头数据复用与 Roofline {#mla-8-9}

考察单步 Decode 的注意力核心，先只统计某一级存储上的 KV 读取。假定从外层取出一份 $(\mathbf c_j^{KV},\mathbf k_j^R)$ 后，内层可以让 $g$ 个头使用它，并且每个头在打分和聚合时都复用这份内容。

一次读取搬运 $b(d_c+d_R)$ 字节，服务 $g(2d_c+d_R)$ 次乘加。由此得到仅计这部分读取的理想算术强度，单位是 FLOP/byte。

$$
I_{\rm KV}=\frac{2g(2d_c+d_R)}{b(d_c+d_R)}
,\qquad 1\le g\le n_h .
\tag{8.14}
$$

在 V3、BF16 下，同一列的 1152 字节若只服务一个头，得到 $2176/1152\approx1.89$ FLOP/byte。若能一次服务 128 个头，就变成约 $241.78$ FLOP/byte。若打分读过的内容在聚合时又从同一级存储取了一次，分母就得改为 $b(2d_c+d_R)$。数学上共享一份缓存，硬件上能复用多少次，还要看分块和调度。

用基本的 Roofline 模型可以把这件事与时间联系起来。设某项工作有 $F$ 次浮点运算，在关注的存储层级上移动 $D$ 字节。峰值算力为 $P_{\rm peak}$，对应带宽为 $\beta$。即使搬运与计算完全重叠，时间也至少为 $\max(F/P_{\rm peak},D/\beta)$。两边取倒数并乘以 $F$，得到吞吐上界，[15](#ref-15)

$$
P_{\rm attained}\le\min(P_{\rm peak},\beta I),
\qquad I=F/D .
\tag{8.15}
$$

当 $I<P_{\rm peak}/\beta$ 时，带宽给出的上界更低。提高复用率能够抬高这个上界。要估计整个算子，$D$ 中还得计入权重、查询、输出、缓存写入和中间量的实际流量，分子也要与这批流量对应。仅凭[式 (8.14)](#eq-8-14) 无法推断整层的速度。具体 CUDA Kernel 怎样在片上容量与并行度之间分配工作，留待实现层面单独讨论。

### 8.10 本章结论 {#mla-8-10}

| 已经固定的条件 | 还可以改变的量 | 具体原因 |
|---|---|---|
| 逐位置输出相同 | MAC | 变换发生在历史端或查询端 |
| MAC 相同 | 实际流量 | 同一份内容可能被跨头复用，也可能多次搬运 |
| 常驻缓存相同 | 峰值工作空间 | 展开、聚合和分块状态的存活时间不同 |
| 每个 Query 的可见集合相同 | 分块产生的额外工作 | 切输入会改变旧位置的重建次数，切 KV 需要合并归一化状态 |

以上始终在比较同一层 MLA 的执行方式。现在保留相同的计量单位和请求条件，把历史状态的组织方式也放开。若每个位置都只给 576 个缓存元素，把它们分给几个 KV 组，和让所有头从这 576 个元素中学习读取，有什么区别？

## 9. MHA、MQA、GQA 与 MLA 的对照分析 {#mla-9}

### 9.1 历史状态与逐头读取的统一表示 {#mla-9-1}

先把问题拆成写入和读取两步。位置 $j$ 根据本层输入生成一列状态 $\boldsymbol\xi_j$。等某个头需要它时，再从中取出对应的 Key 和 Value。把所有头的读出堆成一列 $\mathbf y_j$，就有

$$
\boldsymbol\xi_j=E_j(\mathbf h_j),\qquad
\mathbf y_j=\mathbf U\boldsymbol\xi_j .
\tag{9.1}
$$

写入函数 $E_j$ 可以做线性投影、归一化和位置变换。读取器 $\mathbf U$ 可以只选择某几个坐标，也可以对它们做线性组合。虽然吸收路径并不实际生成整列 $\mathbf y_j$，借助[第 4 章](#mla-4) 的等价性，我们仍可以考察它隐含的读取器。

四种结构的差别集中在两处。一列 $\boldsymbol\xi_j$ 有多宽，以及各个头能从这列信息中选择什么。先只看线性、没有显式位置分支的内容映射，[第 9.4 节](#mla-9-4) 再把完整 MLA 的两部分缓存放回来。

### 9.2 从逐头独立到分组共享 {#mla-9-2}

在标准 MHA 中，每个 Query 头都有相应的 K、V 投影。若所有头各自保存这对向量，一列缓存就有 $n_h(d_k+d_v)$ 个元素。Multi-Query Attention（MQA）让所有 Query 头读取同一对 K、V。Grouped-Query Attention（GQA）在这两个端点之间引入 $n_g$ 个组。[2](#ref-2) [16](#ref-16) [17](#ref-17)

用 $\pi(i)$ 表示第 $i$ 个头所属的组。对任意一列输入，

$$
\mathbf k_{j,i}=\mathbf W_{\pi(i)}^K\mathbf h_j,\qquad
\mathbf v_{j,i}=\mathbf W_{\pi(i)}^V\mathbf h_j .
$$

取 $n_g=n_h$，每组恰有一个头，就回到 MHA。取 $n_g=1$ 就得到 MQA。对于一般的 $n_g$，组内所有头在同一位置得到相同的 K、V，但各个头仍有自己的 Query。例如，同一对 Key 分别等于 $1,-1$，两头分别以 $1,-1$ 查询，就会偏向相反的位置。

### 9.3 Kronecker 积表示与 KV 映射的包含关系 {#mla-9-3}

令每组宽度 $w=d_k+d_v$，把同一组的 Key 和 Value 放在一起。将各组投影按组号纵向堆叠，

$$
\mathbf D_G=
\begin{bmatrix}
\mathbf W_1^K\\\mathbf W_1^V\\
\vdots\\
\mathbf W_{n_g}^K\\\mathbf W_{n_g}^V
\end{bmatrix}\in\mathbb R^{n_gw\times d}.
$$

[第 2.2 节](#mla-2-2) 的联合投影先排列所有头的 Key，再排列所有头的 Value。这里用置换矩阵 $\boldsymbol\Pi$ 把行改成按头交错的顺序。置换可逆，不改变秩和行空间。

接着定义一个选择矩阵 $\mathbf P\in\{0,1\}^{n_h\times n_g}$，当且仅当 $a=\pi(i)$ 时 $P_{ia}=1$。它的每一行恰有一个 1，每一列至少有一个 1。将每个 1 换成 $\mathbf I_w$，每个 0 换成同样大小的零矩阵，得到 Kronecker 积 $\mathbf P\otimes\mathbf I_w$。例如四头两组时，

$$
\mathbf P=
\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix},
\qquad
\mathbf P\otimes\mathbf I_w=
\begin{bmatrix}
\mathbf I_w&\mathbf0\\
\mathbf I_w&\mathbf0\\
\mathbf0&\mathbf I_w\\
\mathbf0&\mathbf I_w
\end{bmatrix}.
$$

左乘这个分块矩阵，就是把各组的整对 K、V 复制给对应的头。于是

$$
\boldsymbol\Pi\mathbf W_{\rm GQA}^{KV}
=(\mathbf P\otimes\mathbf I_w)\mathbf D_G .
\tag{9.2}
$$

对照[第 2.3 节](#mla-2-3) 的 $\mathbf U\mathbf D$。只要取 $d_h=d_k$，内容缓存宽度 $r=n_gw$，下投影取 $\mathbf D_G$，一般潜在读取器在交错顺序下取 $\mathbf P\otimes\mathbf I_w$，就能逐头复现 GQA 的 K、V。TransMLA 的附录也使用了这种选择矩阵构造。这里先把结论限定在 KV 生成上，Query 的压缩另有条件。[18](#ref-18)

让四个头各读取一个标量 Key 和一个标量 Value。相同的四个数 $(x_1,x_2,x_3,x_4)^\top$ 可以有下面两种用法，

| 头 | GQA-2 的 $(K,V)$ | 一组潜在读取器的 $(K,V)$ |
|---|---|---|
| 1 | $(x_1,x_2)$ | $(x_1,x_2)$ |
| 2 | $(x_1,x_2)$ | $(x_1+x_3,x_2+x_4)$ |
| 3 | $(x_3,x_4)$ | $(x_3,x_4)$ |
| 4 | $(x_3,x_4)$ | $(x_2-x_4,x_1-x_3)$ |

若只把 $x_1$ 增加 1，左边恰有两头的 Key 各增加 1。右边除了头 1 和头 2 的 Key，还会改变头 4 的 Value。这种跨组、跨用途的读取方式在固定分组复制中没有对应操作。

> **命题 9.1　线性 KV 生成映射的严格包含**
>
> 固定正的输入和头维度，$1\le n_g<n_h$。在同为 $n_gw$ 维的线性内容缓存上，分组复制能够生成的全部逐头 KV 映射，构成一般线性潜在读取器所能生成映射的真子集。

**证明。** 包含关系由[式 (9.2)](#eq-9-2) 直接给出。为证严格性，只让下投影第一行读取输入的某个非零线性函数 $f$。令头 $i$ 的 Key 第一个坐标为 $i\,f(\mathbf h)$，其他 Key 和 Value 坐标均为零。这个构造只用到一个缓存坐标，已经给出 $n_h$ 种不同的头映射。任意 $n_g$ 组的方案至多有 $n_g$ 种不同的头映射。即使重新分组也无法逐头复制。

证明中的 Value 特意取零。所有头最终都输出零，恰好说明这个严格包含本身对最终函数的区分力有多有限。要得到函数层面的反例，必须让额外的读取能力在输出中可见。

### 9.4 MLA 的两种计算视角 {#mla-9-4}

现在恢复完整的旋转分支。按[式 (7.4)](#eq-7-4) 展开时，每个头有自己的内容 Key 和 Value，又附上一个跨头共享的位置 Key。交给注意力计算的张量形状接近 MHA，各头之间仍受共同下投影的约束。

换到吸收路径，定义

$$
\begin{aligned}
\mathbf q^\star_{t,i}&=[\tilde{\mathbf q}_{t,i};\mathbf q^R_{t,i}],\\
\mathbf k^\star_j&=[\mathbf c_j^{KV};\mathbf k_j^R],\\
\mathbf v^\star_j&=\mathbf c_j^{KV}.
\end{aligned}
\tag{9.3}
$$

此时所有头共用同一对 $\mathbf k^\star_j,\mathbf v^\star_j$，核心计算具有 MQA 的形式。它还有几条特殊约束。Value 正好是 Key 的内容前缀，查询的内容部分经过 $\mathbf W_i^{UK}$ 的转置，缩放仍由原展开头决定，聚合以后还要执行各头的 $\mathbf W_i^{UV}$ 和输出投影。

以 V3 为例，一次点积读取 576 个坐标，聚合读取 512 个坐标，每头每对位置合计 1088 MAC。后 512 次乘加再次使用了前一次点积所需的内容，所以长期保存 576 个元素就够了。这里的 1088 描述计算，576 描述状态。

### 9.5 缓存规模与比较基准 {#mla-9-5}

按逻辑上实际需要保存的不同向量计数，忽略复制、分页和量化元数据，

| 机制 | 每层每位置的缓存元素数 | 共享方式 |
|---|---:|---|
| MHA | $n_h(d_k+d_v)$ | 头间独立 |
| MQA | $d_k+d_v$ | 所有头共用一对 K、V |
| GQA | $n_g(d_k+d_v)$ | 每组共用一对 K、V |
| MLA | $d_c+d_R$ | 共享一列状态，逐头学习读取器 |

**固定一层的假设基准。** 取 128 个头、$d_k=d_v=128$ 的 MHA，一列有 $128\times256=32\,768$ 个元素。换成 V3 的 576 个元素，减少 $1-576/32\,768\approx98.24\%$。按每组 $128+128$ 计算，576 相当于 2.25 组的宽度。若让 Key 宽度与 MLA 展开后的 192 对齐，则相当于 $576/(192+128)=1.8$ 组。这只是宽度折算，实际分组数必须取整数。

**比较两套真实配置。** DeepSeek 67B 有 95 层、每层 8 个 KV 组，每组 $128+128$ 个元素。DeepSeek-V2 有 60 层，每层 576 个元素。按整个模型每位置的逻辑缓存计算，减少比例为 [19](#ref-19) [1](#ref-1)

$$
1-\frac{60\times576}{95\times8\times256}\approx82.24\%.
$$

DeepSeek-V2 报告中还出现了 93.3% 的缓存节省，并在部署部分说明 KV Cache 平均使用 6 bit。若以 16 bit 的 67B 缓存为复算基准，按位数估计会得到 [1](#ref-1)

$$
1-\frac{60\times576\times6}{95\times8\times256\times16}
\approx93.34\%.
$$

这里的 16 bit 是复算假设。层数、原模型使用的分组方式和存储精度都参与了比较，所以这个比例和前面的单层 98.24% 回答的是不同问题。

### 9.6 计算与访存口径的统一 {#mla-9-6}

对标准 GQA 使用全宽 Query，长期保存已经分组的 K、V。Query 与输出投影合计 $dn_h(d_k+d_v)$ 个参数，各组 K、V 投影再用 $dn_g(d_k+d_v)$ 个。每个新位置只做一次这些投影，每个 Query 头仍要独立计算点积和加权和。故

$$
\begin{aligned}
P_G&=d(n_h+n_g)w,\\
C_G&=mP_G+n_hN_{\rm pair}w .
\end{aligned}
\tag{9.4}
$$

固定头宽时，减少组数只改变第一项。每对位置要处理的 Query 头数并没有减少。令 $n_g=n_h$ 或 $1$，这两个式子也分别覆盖标准 MHA 和 MQA。

沿用[第 8.9 节](#mla-8-9) 只计历史缓存读取的口径。在均匀分组且每组充分复用的理想情况下，GQA 读取 $bn_gw$ 字节，为所有头完成 $2n_hw$ FLOPs，故

$$
I_{\rm KV}^{G}=\frac{2n_h}{bn_g}.
$$

对 MLA，相应表达式为[式 (8.14)](#eq-8-14)。GQA 需要同组的多个头复用，MLA 还要让同一份内容同时服务于打分与聚合。比较两个理想值时，不能让一边充分复用，另一边却假设每个头都从外层重读。

### 9.7 等缓存预算下的定量对照 {#mla-9-7}

要用整数分组精确对齐 576 个元素，可以构造一个 GQA-2，取 $d_k=160,d_v=128$，使 $2(160+128)=576$。两边都取 $d=7168,n_h=128$，其余 MLA 维度沿用 V3。这里的 160 专为等缓存比较而选取。

代入[式 (9.4)](#eq-9-4)，$P_G=7168(128+2)\times288=268\,369\,920$，比 MLA 的 $187\,105\,280$ 多出 $81\,264\,640$ 个线性参数。按[第 8 章](#mla-8) 的因果有效位置对计数，

| 单层调用 | GQA-2 | MLA | MLA 路径 |
|---|---:|---:|---|
| 空前缀，输入 4096 个位置 | 1.409 TMAC | 1.110 TMAC | 临时展开 |
| 已有 4095 个位置，输入 1 个 | 419.36 MMAC | 757.53 MMAC | 分步吸收 |

预填充时，展开 MLA 每对位置每头花 320 MAC，GQA 花 288 MAC。前者虽多花 32 MAC，4096 次新位置投影省下的工作仍足以抵消这部分差额。单步解码时，投影只做一次，吸收路径每对位置每头却要花 1088 MAC，随着前缀增长，这部分很快占据主导。

> **单步交叉长度。** 将 $P_G+n_hw n$ 与 $P_{\rm lin}+n_h(2d_c+d_R)n$ 相等时的长度记为 $n_*$，则 $n_*=(P_G-P_{\rm lin})/[n_h(2d_c+d_R-w)]=793.6$。从整数长度 794 开始，这个 GQA-2 的乘加更少。这里改变的是注意力结构，[第 8.4 节](#mla-8-4) 改变的是同一层 MLA 的执行顺序。

两边均充分复用且使用 BF16 时，按上一节的理想口径，GQA-2 为 64 FLOP/byte，吸收 MLA 约为 241.78 FLOP/byte。后者在相同的缓存读取字节上做了更多运算。这个比值和表中的乘加数都无法单独给出延迟排名。等缓存也没有对齐参数量、训练效果或打分宽度。

### 9.8 消融实验的解释范围 {#mla-9-8}

数学构造说明一种结构允许哪些映射。实际训练能找到怎样的解，需要看实验的训练起点、参数规模和评测条件。

**从已有检查点转换。** GQA 论文表 1 比较了原始 MHA 的 T5-XXL 与经过原预训练计算量 5% 继续训练的 MQA、GQA-8。三者平均评测分数依次为 47.2、46.6、47.1。按该文 TPUv4 每芯片每样本的计时口径，对应时间为 1.51、0.24、0.28 秒。这个实验说明在其转换和推理设置下，GQA-8 保留了接近原模型的平均分数，同时接近 MQA 的推理时间。[17](#ref-17)

**从头训练的稠密模型。** DeepSeek-V2 附录 D 表 8 让三种约 7B 的稠密模型各训练 1.33T 个 token，并通过调整层数尽量对齐参数量。MQA、GQA-8、MHA 在五样本 MMLU 上分别为 37.9、41.2、45.2。这一组里 MHA 在所列四项上都更高。[1](#ref-1)

**MoE 中的 MHA 与 MLA。** 同一附录表 9 换了模型类型和规模。下表沿用原文的全模型每个 token 缓存元素数，箭头两侧依次为 MHA 和 MLA。[1](#ref-1)

| 总参数规模 | 训练 token 数 | 缓存元素 | MMLU | C-Eval |
|---|---:|---:|---:|---:|
| 约 16B | 1.33T | 110.6K → 15.6K | 48.7 → 50.0 | 51.6 → 50.9 |
| 约 250B | 420B | 860.2K → 34.6K | 57.5 → 59.0 | 57.9 → 59.2 |

两组都大幅减少了缓存元素，MMLU 都有提升，小模型的 C-Eval 却下降了 0.7 分。两对模型的总参数量和激活参数量也有差异。表 8 和表 9 可以分别说明各自设置下的取舍，不能把两张表中的 MHA 当作同一个基准，进而拼出四种机制的统一排名。

### 9.9 从 KV 映射到最终函数 {#mla-9-9}

回看[第 9.3 节](#mla-9-3) 的四头表。我们已经知道，右列的四对 K、V 无法由两组复制逐项生成。但如果允许左边换一套 Query，把 Key 的变化转移到 Query 上，再让输出投影抵消 Value 的变化，依然有可能得到相同的层输出。

这正是[第 2.9 节](#mla-2-9) 留下的问题。重建一个给定矩阵要保留它的行空间。重建一个函数，首先要找出在所有等价参数化中都无法消去的部分。下一章从一个只需保留一半输入坐标的例子开始。

## 10. MLA 的表达能力与设计边界 {#mla-10}

### 10.1 比较对象与假设 {#mla-10-1}

给定同一段输入，「两个注意力层相同」至少有四种含义。可以要求它们产生相同的 K、V，可以比较每对位置的分数，可以只比较归一化权重，也可以允许中间量都不同，只要求最终的层输出相同。

这几种比较之间要加上条件。K、V 相同时，Query 不同仍会改变分数。分数不同，若只差每列的公共平移，权重仍然相同。权重不同，又可能因 Value 相同或不同头的贡献抵消而得到相同输出。我们要找的是最后一种意义下究竟有哪些量必须保留。

[第 10.2 节](#mla-10-2) 至[第 10.6 节](#mla-10-6) 采用一个具体的函数类。只看单层纯内容注意力，所有投影线性、无偏置，去掉 RoPE 和 RMSNorm，保留因果掩码以及完整的 Softmax。输入为任意正整数长度的任意实向量序列。两个层在每个这样的序列上给出相同输出，就称它们函数等价。只比较末位置已经足够，因为每个可见前缀本身也是允许的输入。

其中「任意长度」和「任意实向量」在证明中都有用。限制最大长度、只看词表中有限的嵌入，或只比较训练分布上的误差，都会改变可用的论证。位置结构和归一化分别从[第 10.7 节](#mla-10-7) 和[第 10.8 节](#mla-10-8) 开始恢复。

### 10.2 有效打分映射与有效输出映射 {#mla-10-2}

将每一头的参数组合成两个矩阵，[20](#ref-20)

$$
\mathbf M_i=\gamma(\mathbf W_i^Q)^\top\mathbf W_i^K,
\qquad
\mathbf N_i=\mathbf W_i^O\mathbf W_i^V .
\tag{10.1}
$$

这里的 $\mathbf W_i^Q,\mathbf W_i^K,\mathbf W_i^V$ 都表示从原始输入到头空间的完整线性映射。例如采用双侧低秩投影时，$\mathbf W_i^Q=\mathbf W_i^{UQ}\mathbf W^{DQ}$。$\mathbf M_i$ 已含缩放，$\mathbf N_i$ 已把这一头的 Value 映回 $d$ 维输出空间。于是分数为 $\mathbf h_t^\top\mathbf M_i\mathbf h_j$，位置 $j$ 对输出的贡献为 $a_{t,j,i}\mathbf N_i\mathbf h_j$。

这两个乘积揭示了头内的自由度。任取可逆的 $\mathbf T,\mathbf S$，同时作如下变换，

$$
\begin{aligned}
(\mathbf W_i^Q,\mathbf W_i^K)&\longmapsto
(\mathbf T\mathbf W_i^Q,\mathbf T^{-\top}\mathbf W_i^K),\\
(\mathbf W_i^V,\mathbf W_i^O)&\longmapsto
(\mathbf S\mathbf W_i^V,\mathbf W_i^O\mathbf S^{-1}).
\end{aligned}
$$

第一个乘积中 $\mathbf T^\top\mathbf T^{-\top}=\mathbf I$，第二个乘积中 $\mathbf S^{-1}\mathbf S=\mathbf I$。因此换掉头内的坐标系，两个有效矩阵都不变。

**跨头还会发生抵消。** 令输入为 $\mathbf h=(x,y)^\top$，两个标量头的 $q=k=x$，Value 分别为 $x+y$ 和 $x-y$，输出投影的两列都取 $\mathbf e_1/2$。两头的分数相同，因而共用同一组权重 $a_j$。最终输出为

$$
\begin{aligned}
\mathbf u_t
&=\frac{\mathbf e_1}{2}\sum_{j\le t}a_j
\big[(x_j+y_j)+(x_j-y_j)\big]\\
&=\mathbf e_1\sum_{j\le t}a_jx_j .
\end{aligned}
\tag{10.2}
$$

要精确恢复两种 Value，必须同时保存 $x,y$ 的信息，联合行空间是二维的。要复现这个函数，只需用 $x$ 算出分数并把 $x$ 本身作为 Value。[第 2.4 节](#mla-2-4) 得出的最小重建宽度和最小函数实现宽度，在这个例子里分别为 2 和 1。

### 10.3 Softmax 后的秩与多头共享约束 {#mla-10-3}

看见低秩投影，很容易想到注意力权重矩阵也应当低秩。先在所有条目都可见的一个矩形上做个检验。取三列 Query 都能看见的三个历史位置，分数子矩阵为

$$
\mathbf S=
\begin{bmatrix}0\\1\\2\end{bmatrix}
\begin{bmatrix}0&\log 2&\log 3\end{bmatrix}.
$$

它的秩为 1。逐元素取指数却得到

$$
\begin{aligned}
\exp_{\rm elem}(\mathbf S)&=
\begin{bmatrix}
1&1&1\\
1&2&3\\
1&4&9
\end{bmatrix},\\
\det\exp_{\rm elem}(\mathbf S)&=2 .
\end{aligned}
$$

每一列再除以它自己的正分母，只相当于右乘可逆对角矩阵。即使分母还计入矩形外的可见位置，秩也保持为 3。非线性把分数的秩与概率的秩分开了。低秩瓶颈与头宽的关系，可以和有关对数概率及注意力表达能力的研究对读。[21](#ref-21) [22](#ref-22) [23](#ref-23)

要找到 Softmax 后仍然保留的结构，可以沿[式 (1.2)](#eq-1-2) 的方向走。选一个对所有这些 Query 都可见的参考位置 $j_0$，令 $\mathbf C_{\rm diff}$ 的各列为 $\mathbf c_j^{KV}-\mathbf c_{j_0}^{KV}$，$\mathbf C^Q$ 的各列为 $\mathbf c_{t_\ell}^Q$。对每个头取对数权重比，

$$
\begin{aligned}
[\boldsymbol\Lambda_i]_{j,\ell}
&=\log\frac{a_{t_\ell,j,i}}{a_{t_\ell,j_0,i}}
=s_{t_\ell,j,i}-s_{t_\ell,j_0,i},\\
\boldsymbol\Lambda_i
&=\gamma\mathbf C_{\rm diff}^{\top}\mathbf B_i^\top\mathbf C^Q .
\end{aligned}
\tag{10.3}
$$

每列的对数分母相消，双线性结构重新出现。因果掩码给出的零概率不能取对数，这正是选用共同可见矩形的原因。对[式 (10.3)](#eq-10-3) 有三种不同的秩约束。

1. **单头。** $\mathbf B_i$ 经过 $d_h$ 维头空间，故 $\operatorname{rank}\boldsymbol\Lambda_i\le\min(d_h,d_c,d_c')$。
2. **横向拼接。** $[\boldsymbol\Lambda_1,\ldots,\boldsymbol\Lambda_{n_h}]$ 的左侧可统一提出 $\mathbf C_{\rm diff}^\top$，秩至多为 $d_c$。增加头数不会自动增加可独立区分的历史方向。
3. **纵向堆叠。** $[\boldsymbol\Lambda_1;\ldots;\boldsymbol\Lambda_{n_h}]$ 的右侧可统一提出 $\mathbf C^Q$，秩至多为 $d_c'$。多个头的查询都经过这组公共坐标。

所有界还要与矩阵自身的行、列数取最小值。若恢复[第 6 章](#mla-6) 的显式旋转，位置项可写成共享的旋转 Key 差分与逐头旋转 Query 的乘积。单头和横向拼接的上界相应变为 $d_h+d_R$ 和 $d_c+d_R$。各列位置 Query 却乘了不同的旋转矩阵，通常无法将同一份 $\mathbf C^Q$ 从右边整体提出，原来的纵向上界就不能直接沿用。

### 10.4 多头注意力函数的独立性与等价判据 {#mla-10-4}

[式 (10.2)](#eq-10-2) 通过合并同一打分下的 Value 消去了一个方向。现在需要排除另一种可能性。若打分矩阵完全不同，若干个头能否在所有输入上仍然精确抵消？下面给出适用于因果末位置的证明。相关的多头独立性结果见 Tran 等人的定理 3.1，更一般的等价问题可参阅其后续研究。[24](#ref-24) [25](#ref-25)

**第一步，合并相同的打分。** 本节令 $\mathbf H=[\mathbf h_1,\ldots,\mathbf h_t]$ 为完整前缀。定义直接在原输入上取加权平均的函数

$$
\mathcal A_{\mathbf M}(\mathbf H)=
\sum_{j=1}^t
\frac{\exp(\mathbf h_t^\top\mathbf M\mathbf h_j)}
{\sum_{r=1}^t\exp(\mathbf h_t^\top\mathbf M\mathbf h_r)}
\mathbf h_j .
\tag{10.4}
$$

将 $\mathbf N_i$ 移到求和之外，层输出就是 $F(\mathbf H)=\sum_i\mathbf N_i\mathcal A_{\mathbf M_i}(\mathbf H)$。对具有同一个 $\mathbf M$ 的所有头，先将输出矩阵求和为 $\mathbf N(\mathbf M)$。若和为零，就删除这一组。$\mathbf M=\mathbf0$ 对应均匀权重，只要 $\mathbf N(\mathbf0)$ 非零，也应当保留。

**第二步，提出独立性问题。** 设 $\mathbf M_1,\ldots,\mathbf M_s$ 两两不同，且对任意长度、任意前缀都有

$$
\sum_{i=1}^s \mathbf N_i\mathcal A_{\mathbf M_i}(\mathbf H)=\mathbf0 .
\tag{10.5}
$$

要证每个 $\mathbf N_i$ 都为零。先令所有位置的输入都为 $\mathbf x$，加权平均必为 $\mathbf x$。于是 $(\sum_i\mathbf N_i)\mathbf x=\mathbf0$ 对任意 $\mathbf x$ 成立，得到 $\sum_i\mathbf N_i=\mathbf0$。单靠这一步还分不开各项。

**第三步，用序列长度改变权重。** 在序列里放 $k$ 份 $\mathbf x$ 和一份 $\mathbf x+\mathbf z$，其中末位置固定为 $\mathbf x$，特殊位置在它之前。任意整数 $k\ge1$ 都给出一个合法前缀。对第 $i$ 个头，特殊位置与普通位置的分数差为 $\mathbf x^\top\mathbf M_i\mathbf z$。记 $\rho_i=\exp(\mathbf x^\top\mathbf M_i\mathbf z)>0$。同时约去普通位置的指数因子，

$$
\mathcal A_{\mathbf M_i}(\mathbf H)
=\frac{k\mathbf x+\rho_i(\mathbf x+\mathbf z)}{k+\rho_i}
=\mathbf x+\frac{\rho_i}{k+\rho_i}\mathbf z .
$$

代入[式 (10.5)](#eq-10-5)，公共的 $\mathbf x$ 项已经被上一步消去，只剩

$$
\sum_{i=1}^s\frac{\rho_i}{k+\rho_i}\mathbf N_i\mathbf z=\mathbf0
\qquad(k=1,2,\ldots).
\tag{10.6}
$$

现在所有与长度有关的变化都集中在分母里。只要把 $\rho_i$ 选得两两不同，就有机会把各头分离开。

**第四步，分离各个系数。** 对每一对 $i\ne a$，矩阵 $\mathbf M_i-\mathbf M_a$ 非零，它的零空间是真子空间。选取 $\mathbf z$ 避开所有这些零空间的并集，则 $\mathbf M_i\mathbf z$ 两两不同。再选 $\mathbf x$ 避开有限个超平面

$$
\mathbf x^\top(\mathbf M_i-\mathbf M_a)\mathbf z=0 .
$$

实向量空间的有限个真线性子空间的并集测度为零，其补集稠密。故这样的选择存在，且实指数函数严格单调，所有 $\rho_i$ 两两不同。

将[式 (10.6)](#eq-10-6) 乘以 $\prod_a(k+\rho_a)$。向量的每个分量现在都是关于 $k$ 的多项式，

$$
\sum_{i=1}^s\rho_i
\left(\prod_{a\ne i}(k+\rho_a)\right)\mathbf N_i\mathbf z=\mathbf0 .
\tag{10.7}
$$

它在无限多个正整数处为零，因此恒为零。向这个**已经消去分母的多项式**代入 $k=-\rho_i$，其余项都消失，留下

$$
\rho_i\left(\prod_{a\ne i}(\rho_a-\rho_i)\right)
\mathbf N_i\mathbf z=\mathbf0 .
$$

前面的标量非零，故 $\mathbf N_i\mathbf z=\mathbf0$。这里没有使用负长度序列，负数只用于求多项式的值。对稠密集合中的每个 $\mathbf z$，都能重新选择合适的 $\mathbf x$ 完成论证。线性映射连续，于是 $\mathbf N_i$ 在整个空间上都为零。独立性得证。

**第五步，比较两个层。** 将两个模型的输出相减，对打分矩阵的并集进行分组。不存在于某一侧的组视为该侧输出矩阵为零。由刚刚证明的独立性，每一组的差都必须为零。反过来，若每一组都相同，代回[式 (10.4)](#eq-10-4) 就得到相同的函数。

> **命题 10.1　纯内容注意力的函数等价判据**
>
> 在[第 10.1 节](#mla-10-1) 的假设下，两个注意力层函数等价，当且仅当合并具有相同有效打分矩阵的头、删除总输出矩阵为零的组后，两边保留的每个 $\mathbf M$ 及其对应的 $\mathbf N(\mathbf M)$ 完全相同。

这个判据允许头的顺序变化，也允许把一个打分组的输出分拆给多个头。它同时说明，想以一批完全不同的打分矩阵代替一个有非零贡献的组，无法在全部输入与长度上保持函数相同。

### 10.5 多头联合表达的最小共享维度 {#mla-10-5}

现在可以把[第 2 章](#mla-2) 的行空间方法用回来了。区别只在于，那里给定的是必须重建的原始 K、V 投影。这里必须保留的是命题 10.1 合并后剩下的矩阵对。为简洁起见，以下用 $i=1,\ldots,s$ 编号这些**打分组**，$\mathbf N_i$ 已经是组内输出矩阵之和。一个组可能需要多个物理头实现。

在纯内容 MLA 中，设内容下投影为 $\mathbf D$，Query 下投影为 $\mathbf D_Q$。暂时把这两侧的宽度当作可以自由选择的量。

**必要性。** 每个物理头的有效打分都能写成 $\gamma\mathbf D_Q^\top\mathbf B_i^\star\mathbf D$，有效输出都能写成 $\mathbf J\mathbf D$。对同打分的头求和，只需要让 $\mathbf J$ 相加。由命题 10.1，任何复现目标函数的模型都得含有每个保留组，因而存在矩阵使

$$
\mathbf M_i=\gamma\mathbf D_Q^\top\mathbf B_i^\star\mathbf D,\qquad
\mathbf N_i=\mathbf J_i\mathbf D .
\tag{10.8}
$$

于是 $\mathbf D$ 的行空间必须同时包含所有 $\mathbf M_i$ 和 $\mathbf N_i$ 的行空间。对第一个乘积取转置可知，$\mathbf D_Q$ 的行空间必须包含所有 $\mathbf M_i^\top$ 的行空间。两侧的宽度下界分别为

$$
r_{KV}^*=\operatorname{rank}
\begin{bmatrix}\mathbf M_1\\\mathbf N_1\\\vdots\\\mathbf M_s\\\mathbf N_s\end{bmatrix},
\qquad
r_Q^*=\operatorname{rank}
\begin{bmatrix}\mathbf M_1^\top\\\vdots\\\mathbf M_s^\top\end{bmatrix}.
\tag{10.9}
$$

这里先堆叠再求秩。若多个头恰好反复使用同一个方向，它只占一个维度。若它们读的是彼此独立的方向，单头的秩都很小也不能保证公共宽度小。

**充分性。** 分别取两个堆叠矩阵行空间的标准正交基，把基向量按行排列成 $\mathbf D$ 和 $\mathbf D_Q$。于是 $\mathbf D^\top\mathbf D$ 与 $\mathbf D_Q^\top\mathbf D_Q$ 是投向这两个子空间的正交投影。由行空间的选取，

$$
\begin{aligned}
\mathbf M_i\mathbf D^\top\mathbf D&=\mathbf M_i,\\
\mathbf N_i\mathbf D^\top\mathbf D&=\mathbf N_i,\\
\mathbf D_Q^\top\mathbf D_Q\mathbf M_i&=\mathbf M_i.
\end{aligned}
$$

只要 $\gamma\ne0$，就可以取

$$
\mathbf B_i^\star=\frac{\mathbf D_Q\mathbf M_i\mathbf D^\top}{\gamma},
\qquad
\mathbf J_i=\mathbf N_i\mathbf D^\top .
\tag{10.10}
$$

代入[式 (10.8)](#eq-10-8)，三个正交投影分别消去，恰好恢复目标矩阵。除以 $\gamma$ 是因为 $\mathbf M_i$ 已经包含缩放，而[第 3.6 节](#mla-3-6) 中 $\mathbf B_i$ 的定义还没有乘它。到此为止，两边的公共编码都只用了下界给出的宽度。

还剩一个实际限制。$\mathbf B_i^\star$ 和 $\mathbf J_i$ 必须能够被头内的投影实现。由[式 (10.10)](#eq-10-10) 的乘积秩上界，再用[式 (10.8)](#eq-10-8) 反向比较，可以得到

$$
\begin{aligned}
\operatorname{rank}(\mathbf B_i^\star)&=\operatorname{rank}(\mathbf M_i),\\
\operatorname{rank}(\mathbf J_i)&=\operatorname{rank}(\mathbf N_i).
\end{aligned}
$$

**打分宽度。** 物理头的内容打分经过 $d_h$ 维内积。因此每个保留组都必须满足 $\operatorname{rank}(\mathbf M_i)\le d_h$。满足时，对 $\mathbf B_i^\star$ 做秩分解并在中间维补零，就能写成 $(\mathbf W^{UQ})^\top\mathbf W^{UK}$。若某个组的秩超过 $d_h$，将它拆成几个不同的低秩打分再分别做 Softmax，不能绕过命题 10.1。

**Value 宽度与头数。** 每个物理头的输出矩阵至多为秩 $d_v$。若一个组用了 $k_i$ 个头，秩的次可加性给出 $\operatorname{rank}(\mathbf N_i)\le k_i d_v$。反过来，把 $\mathbf J_i$ 的秩分解展开成若干秩一外积，每 $d_v$ 项分成一块，最后一块不足时补零。每块都可写成一个 $\mathbf W^O_{\rm head}\mathbf W^{UV}_{\rm head}$。让这些头复用同一打分矩阵，它们的权重完全相同，求和后就恢复 $\mathbf J_i$。所以所需最少头数恰为

$$
n_{h,\min}=\sum_{i=1}^{s}
\left\lceil\frac{\operatorname{rank}(\mathbf N_i)}{d_v}\right\rceil .
\tag{10.11}
$$

> **命题 10.2　两侧最小共享宽度**
>
> 在命题 10.1 的模型中，若各保留组的打分秩不超过 $d_h$，且可用头数不少于[式 (10.11)](#eq-10-11)，那么[式 (10.9)](#eq-10-9) 给出的 KV 和 Query 最小共享维度可以同时达到。若任一可行性条件不满足，仅增加共享宽度也无法实现目标函数。

多余的头可令输出为零。若保留组只有均匀注意力，Query 的数学下界可以为零。若目标函数恒为零，两个空堆叠矩阵的秩都取零。实现要求正的张量宽度时，用零坐标填充即可。

### 10.6 固定预算下的函数包含与反向构造 {#mla-10-6}

下面把最小宽度用于[第 9.3 节](#mla-9-3) 的四头表。固定输入输出维度 $d=8$，头数 $n_h=4$，每个头的 $d_h=d_k=d_v=1$，缩放为 1。令 $x_a$ 表示输入的第 $a$ 个坐标，$\mathcal F_{\rm MLA}(r,q)$ 表示 KV 和 Query 共享宽度分别为 $r,q$ 的纯内容函数族。以下构造的每个头都用 $\mathbf e_1$ 作为输出列。

**一个 GQA-2 无法实现的函数。** 取表中右列的 K、V，四头的 Query 都取 $x_1$。为方便核对，把方向写全，

| 头 | Query | Key | Value |
|---|---|---|---|
| 1 | $x_1$ | $x_1$ | $x_2$ |
| 2 | $x_1$ | $x_1+x_3$ | $x_2+x_4$ |
| 3 | $x_1$ | $x_3$ | $x_4$ |
| 4 | $x_1$ | $x_2-x_4$ | $x_1-x_3$ |

若 $\mathbf k_i^\top,\mathbf v_i^\top$ 是对应两列的系数行，则 $\mathbf M_i=\mathbf e_1\mathbf k_i^\top$，$\mathbf N_i=\mathbf e_1\mathbf v_i^\top$。四个打分矩阵互异，每个输出矩阵都非零，合并后四组全部保留。所有 Key 方向共同张成 $\mathbf e_1,\mathbf e_3,\mathbf e_2-\mathbf e_4$ 的三维空间，加入 Value 后恰好张成前四个坐标。所有 Query 则只用第一维。所以 $(r_{KV}^*,r_Q^*)=(4,1)$。

对任何 GQA-2，两个标量 Key 最多提供两条独立方向。所有打分矩阵的行空间都必须落在它们的张成空间里。目标需要三条，命题 10.1 又保证这四个打分组无法替换，故该函数属于 $\mathcal F_{\rm MLA}(4,1)$，不属于 GQA-2。

**反方向也有反例。** 改用[第 9.3 节](#mla-9-3) 左列。头 1、2 共享 $(x_1,x_2)$，头 3、4 共享 $(x_3,x_4)$，四个 Query 依次取 $x_1,x_2,x_3,x_4$。对应打分矩阵为

$$
\mathbf e_1\mathbf e_1^\top,\quad
\mathbf e_2\mathbf e_1^\top,\quad
\mathbf e_3\mathbf e_3^\top,\quad
\mathbf e_4\mathbf e_3^\top .
$$

四组仍然全部保留。右侧历史方向合上 Value 共需四维，转置后的四个打分矩阵则分别需要四个独立的 Query 方向，故 $(r_{KV}^*,r_Q^*)=(4,4)$。GQA-2 可以直接实现它，$\mathcal F_{\rm MLA}(4,1)$ 却做不到。两条独立的 Key 方向也排除了只有一个标量 Key 的 MQA。

因此在同样的四维 KV 预算下，**GQA-2 和 $\mathcal F_{\rm MLA}(4,1)$ 互不包含**。区别来自 Query 一侧。这正是只研究 KV 复制矩阵时看不到的约束。

**放宽 Query 预算。** 任意四个标量 Query 投影堆起来，秩至多为 4。取它们的行空间基作下投影，逐头读回原始查询，再用[式 (9.2)](#eq-9-2) 复现分组 K、V，就可以用 $\mathcal F_{\rm MLA}(4,4)$ 实现任意上述 GQA-2。第一个例子在放宽后依然可用，故包含是严格的。TransMLA 附录的相关构造使用未做低秩分解的 Query，这里额外检查了它能通过多宽的公共编码。[18](#ref-18)

**MHA 仍然可以要求更宽的历史。** 取 $q_i=x_1,k_i=x_i,v_i=x_{i+4}$。四个打分矩阵不同，四条 Key 和四条 Value 方向互相独立，命题 10.2 给出 $r_{KV}^*=8$。这个函数由普通四头 MHA 直接实现，四维 KV 的 MLA 无法实现。反过来，任意这里的纯线性 MLA 都能把上下投影相乘，展开成普通 MHA。再注意让 GQA-2 的两组投影相同就得到 MQA，于是

$$
\mathcal F_{\rm MQA}
\subsetneq\mathcal F_{\rm GQA\text{-}2}
\subsetneq\mathcal F_{\rm MLA}(4,4)
\subsetneq\mathcal F_{\rm MHA}.
\tag{10.12}
$$

这条链只针对上述四个标量头。沿链各项的 KV 宽度依次为 2、4、4、8，只有中间两项对齐了缓存预算。[第 9.4 节](#mla-9-4) 中吸收路径的共享 Key 和 Value 是宽向量，不能把那种计算视角直接换成这里的标量 MQA。

### 10.7 位置变化的公共子空间与联合维度下界 {#mla-10-7}

恢复解耦 RoPE 后，先固定上一层给出的向量，单独考察显式旋转能造成的变化。沿用[第 6.7 节](#mla-6-7) 的线性 KV 设定。对任意一批头和偏移，令

$$
\mathbf L_{i,a,b}=\mathbf F_i(\Delta_a)-\mathbf F_i(\Delta_b).
$$

由[式 (6.9)](#eq-6-9)，无论对多少个三元组 $(i,a,b)$ 纵向堆叠，矩阵最右边都有同一因子 $\mathbf W^{KR}$。因此整个堆叠矩阵的秩至多为 $\operatorname{rank}\mathbf W^{KR}\le d_R$。各头可以选择不同的频率组合，但所有显式位置变化都只能从同一组历史方向中读取信息。

把 $\mathbf W_i^{QR}$ 与 $\mathbf W^{KR}$ 中第 $k$ 个平面的两行分别记作 $\mathbf A_{ik}$ 和 $\mathbf D_k$。令 $\mathbf J=\left[\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right]$。该平面对位置项的贡献可以展开为

$$
\begin{aligned}
\mathbf A_{ik}^\top\mathbf R(\Delta\theta_k)\mathbf D_k
={}&\cos(\Delta\theta_k)\,\mathbf A_{ik}^\top\mathbf D_k\\
&+\sin(\Delta\theta_k)\,\mathbf A_{ik}^\top\mathbf J\mathbf D_k .
\end{aligned}
\tag{10.13}
$$

一个平面给出一对随距离变化的标量系数，各自乘一个固定矩阵。$d_R=64$ 提供 32 个平面。若频率重复，若干平面的系数可以合并。若投影消去某些方向，相应的矩阵秩还会降低。因此平面数、独立频率数与实际可见的矩阵秩是三个不同的量。

再回到[第 5.7 节](#mla-5-7) 的设计问题。假如一个缓存既要让静态分支一直读到原值，又要承载旋转，我们能否让两者复用完全相同的坐标，从而少占一些空间？

> **命题 10.3　旋转表示与静态读取的联合维度下界**
>
> 在同一个 $d_s$ 维线性状态上，令 $\mathbf U_C$ 堆叠所有静态读取器，含内容 Key 和 Value，$\mathbf U_R$ 堆叠需要旋转的读取器。设存在同一状态变换 $\mathbf T$，使 $\mathbf U_C\mathbf T=\mathbf U_C$ 且 $\mathbf U_R\mathbf T=\mathcal R\mathbf U_R$。若 $\mathcal R-\mathbf I$ 在考虑的旋转输出空间上可逆，则 $d_s\ge\operatorname{rank}\mathbf U_C+\operatorname{rank}\mathbf U_R$。

**证明。** 因为 $\mathbf U_C(\mathbf T-\mathbf I)=\mathbf0$，故 $\operatorname{Im}(\mathbf T-\mathbf I)\subseteq\ker\mathbf U_C$。另一方面，$\mathbf U_R(\mathbf T-\mathbf I)=(\mathcal R-\mathbf I)\mathbf U_R$，可逆左乘不改变秩。把两侧连在一起，

$$
\begin{aligned}
\operatorname{rank}\mathbf U_R
&=\operatorname{rank}\big(\mathbf U_R(\mathbf T-\mathbf I)\big)\\
&\le\operatorname{rank}(\mathbf T-\mathbf I)\\
&\le\dim\ker\mathbf U_C=d_s-\operatorname{rank}\mathbf U_C .
\end{aligned}
\tag{10.14}
$$

移项即得结论。若某些平面的旋转恰好是恒等变换，仍然可以用 $\operatorname{rank}((\mathcal R-\mathbf I)\mathbf U_R)$ 代替第一行左端，得到针对实际变化部分的下界。

[第 6.6 节](#mla-6-6) 的直和构造让两组读取器分别使用两块坐标。当静态读取在内容块上满列秩，旋转读取在位置块上满列秩，且选定的旋转没有非零固定方向时，它正好达到这个界。结论限定在上述线性相容要求内。改变读取方式、允许近似或重新选择需要保留的方向，都可能改变下界，因而不能由此断言 576 是普适的最优宽度。

### 10.8 RMSNorm 下的信息保留与不可见方向 {#mla-10-8}

[第 10.2 节](#mla-10-2) 的两个头借助 $x+y$ 和 $x-y$ 抵消了第二个坐标。如果先让它们从同一份归一化后的 $(x,y)^\top$ 中读取，情况会怎样？

令增益为 1，$r(x,y)=\sqrt{(x^2+y^2)/2+\varepsilon}$。两头仍共享权重。先在单个位置上考察两种 Value 的平均，

$$
\frac12\left(\frac{x+y}{r(x,y)}+\frac{x-y}{r(x,y)}\right)
=\frac{x}{r(x,y)} .
$$

$y$ 在分子中消失了，分母却仍能感知它。只用一个位置，权重必为 1，连打分都不会干扰这个判断。取 $x=1$，将 $y$ 从 0 改成 1，输出标量就从 $1/\sqrt{1/2+\varepsilon}$ 变成 $1/\sqrt{1+\varepsilon}$。[附录 B](#mla-b) 进一步证明，对于一个固定的非零归一化读取器，即使允许编码之后做任意计算，最小线性编码维度也由归一化之前的下投影秩决定。

真实 MLA 仍有一个很直接的不可见方向判据。固定一个已经进入历史的位置 $j$，若

$$
\mathbf z\in\ker
\begin{bmatrix}\mathbf W^{DKV}\\\mathbf W^{KR}\end{bmatrix},
\tag{10.15}
$$

就可以把 $\mathbf h_j$ 替换成 $\mathbf h_j+\mathbf z$。两条分支在归一化与旋转之前的输入已经完全相同，后续写下的状态自然也相同。V3 的这两个矩阵一共 576 行，所以零空间维度至少为 $7168-512-64=6592$。

这个数字描述固定层、固定位置上，后续 Query 经由此处缓存无法区分的输入方向。原位置自己的 Query 可能已经发生变化，残差连接与其他层也能传递信息。脱离这个读取范围，就不能说模型丢掉了 6592 维信息。

### 10.9 固定缓存预算下的维度分配 {#mla-10-9}

先分清几种宽度分别约束了什么。

| 维度 | 直接作用 | 增大时涉及的工作 |
|---|---|---|
| $d_c$ | 各头共同读取的内容方向 | 内容写入、吸收打分、聚合及两侧读取 |
| $d_c'$ | 各头共同使用的 Query 方向 | 新位置的查询投影 |
| $d_h$ | 每头的内容匹配空间 | 内容 Query、Key 及展开打分 |
| $d_R$ | 显式旋转平面与共享位置 Key | 位置投影、缓存和两条路径的打分 |
| $n_h$ | 可分别归一化的头数 | 逐头投影、分数与聚合 |

另有 $d_v$ 决定单头输出映射的秩上限。改变 $d_h$ 时，是否让 $d_v$ 一起变化必须另行规定。下面固定 $d_v=d_h=128$，固定头数、隐藏宽度和 Query 瓶颈，只在内容和位置之间分配每位置的 576 个缓存元素。

将 $\delta$ 个坐标从内容移给位置，令 $d_c$ 变为 $d_c-\delta$，$d_R$ 变为 $d_R+\delta$，保持内容宽度为正、旋转宽度为非负偶数。以下差值统一取新配置减旧配置。由[式 (8.2)](#eq-8-2)，共享写入总宽度没变，逐头位置 Query 多用 $d_c'\delta$ 个参数，内容 K、V 少用 $(d_h+d_v)\delta$ 个参数。因此

$$
\Delta P_{\rm lin}=n_h\delta(d_c'-2d_h).
$$

单步打分宽度 $d_c+d_R$ 不变，聚合宽度少了 $\delta$。每头对每个位置省去 $\delta$ 次乘加。把这项与投影变化合并，第二行再代入 V3 的其余维度，

$$
\begin{aligned}
\Delta C_{\rm A}^{\rm decode}
&=n_h\delta(d_c'-2d_h-n)\\
&=n_h\delta(1280-n).
\end{aligned}
\tag{10.16}
$$

例如把 $(512,64)$ 调整为 $(480,96)$。多出 16 个旋转平面，线性参数增加 5,242,880。每层三个长度的变化如下。

| 当前总长 $n$ | 原单步 MAC | 新单步 MAC | 差值 |
|---:|---:|---:|---:|
| 512 | 258,408,448 | 261,554,176 | $+3\,145\,728$ |
| 1280 | 365,363,200 | 365,363,200 | $0$ |
| 4096 | 757,530,624 | 745,996,288 | $-11\,534\,336$ |

1280 是这次维度调配中，投影增量和聚合节省恰好抵消的长度。在长上下文里即使乘加变少，模型也少了 32 个公共内容坐标，打分的基础缩放与可用频率都会受到设计选择的影响。哪些距离更需要分辨、哪些语义方向可以共享，仍需用训练和评测回答。

### 10.10 低秩近似与注意力误差的一阶传播 {#mla-10-10}

[第 2.8 节](#mla-2-8) 的截断 SVD 最小化了权重矩阵的一种误差。若关心的是最终注意力，误差至少有两条传播路径。一条改变用于聚合的 Value，另一条改变分配给各位置的权重。

固定一个头、同一非空可见集合和缩放 $\gamma$。用 $\mathrm d$ 表示微分，$\delta$ 表示实际变化。分数 $s_j=\gamma\mathbf q^\top\mathbf k_j$ 的全微分为

$$
\mathrm d s_j=\gamma\big[
(\mathrm d\mathbf q)^\top\mathbf k_j+
\mathbf q^\top\mathrm d\mathbf k_j\big].
$$

若两侧同时有有限变化，实际分数差还包含 $\gamma(\delta\mathbf q)^\top\delta\mathbf k_j$。取 $Z=\sum_k e^{s_k}$，对 $\log a_j=s_j-\log Z$ 求微分，

$$
\begin{aligned}
\mathrm d\log Z&=\frac{\sum_k e^{s_k}\mathrm d s_k}{Z}
=\sum_k a_k\mathrm d s_k,\\
\mathrm d a_j&=a_j\left(\mathrm d s_j-\sum_k a_k\mathrm d s_k\right).
\end{aligned}
$$

等价地，Softmax 的雅可比矩阵是 $\operatorname{diag}(\mathbf a)-\mathbf a\mathbf a^\top$。再对 $\mathbf o=\sum_j a_j\mathbf v_j$ 用乘积法则，

$$
\begin{aligned}
\mathrm d\mathbf o
&=\sum_j a_j\mathrm d\mathbf v_j+\sum_j\mathbf v_j\mathrm d a_j\\
&=\sum_j a_j\mathrm d\mathbf v_j+
\sum_j a_j\mathbf v_j\mathrm d s_j-\mathbf o\sum_j a_j\mathrm d s_j .
\end{aligned}
$$

因此在扰动较小时，保留一阶项得到

$$
\delta\mathbf o\approx
\sum_j a_j\delta\mathbf v_j+
\sum_j a_j(\mathbf v_j-\mathbf o)\delta s_j .
\tag{10.17}
$$

第一项直接平均 Value 的误差。第二项中，同样的分数误差落在权重很小的位置，或落在 Value 本来就接近当前输出的位置，影响都可能很小。如果所有分数同增一个量，$\sum_j a_j(\mathbf v_j-\mathbf o)=\mathbf0$，这项完全抵消。

这也解释了为什么相同的矩阵近似误差可以产生很不同的注意力误差。输入分布决定投影误差，查询方向决定它怎样变成分数差，权重和 Value 的几何关系又决定它怎样影响输出。对有限幅度的扰动，[附录 C](#mla-c) 给出无需忽略高阶项的界。

### 10.11 设计边界的归纳 {#mla-10-11}

| 假设 | 可以证明的结论 | 仍需验证的部分 |
|---|---|---|
| 纯内容、线性、任意长度与实输入 | 合并后有效矩阵对决定函数，联合行空间给出最小共享宽度 | 有限数据上的近似误差与训练能否找到该表示 |
| 四个标量头、指定的两侧宽度 | 函数包含关系随 Query 预算改变 | 其他头宽、位置编码和多层模型下的关系 |
| 同一状态上的线性旋转相容 | 静态读取秩和旋转读取秩共同给出下界 | 具体任务需要多少个独立频率与内容方向 |
| 单个带 RMSNorm 的非零读取器 | 分母能保留分子已经消去的方向 | 多头非线性组合中的完整函数等价 |
| 固定缓存宽度和吸收执行顺序 | 可以算出调整坐标分配引起的乘加变化 | 最优维度分配、模型质量与真实延迟 |

从这里回到一次生成过程，最有用的区分是，一个位置在这一层能够留下什么，未来的查询通过哪条路径读它，以及为了保留这些读取能力要支付多少存储和计算。

## 11. 总结 {#mla-11}

### 11.1 自回归注意力中的历史信息 {#mla-11-1}

让时间回到第 4096 个位置。此时它刚刚收到上一层传来的向量。作为当前 token，它要决定从前文取回哪些信息。它生成自己的 Query，逐头计算内容匹配与相对位置分数，把包括自己在内的可见位置加权聚合，得到交给后续计算的输出。

在完成这次读取的同时，它还做了一件对未来有用的事。它把一份内容表示和一个按当前位置旋转过的 Key 写入了这一层的缓存。写下它们时，第 4097 个位置的 Query 还不存在。它无法预先决定自己在下一次注意力中应该得到多少权重。

等到第 4097 个位置到来，刚才的 Query 已经完成任务。上一轮的归一化分母和加权平均也都可以释放。第 4096 个位置留下的两段向量却会再被读一次。新 Query 从自己的方向出发，计算它在这一轮的分数。即使再往后走许多步，缓存里这一列也可以保持原样，变化的是每次读取它的方式。

**做一个思想实验。** 给定两个长度相同的前缀。它们经历了不同的计算，在某一固定层却为每一个位置留下了完全相同的内容缓存和位置缓存。现在从这里开始，给这一层送入一模一样的后续隐藏状态，并保持参数、绝对位置、掩码和缩放相同。这一层后续的注意力还能分辨两个前缀吗？

第一次读取时，新 Query 相同，可以访问的缓存列逐项相同，所以每一个分数、每一组权重和每一个聚合结果都相同。新写入的列也相同。下一次调用又从两份相同的缓存出发。按这个过程一直推下去，单凭这一层的后续注意力，已经无法辨认前缀的差别。

这个实验刻意固定了送到该层的后续输入。完整网络中的其他层可能保留了不同的信息，进而送来不同的向量。反过来，即使两份缓存有差别，后续实际出现的查询也未必能读出它。将范围限定在这一层，才能准确地说清一个位置留给未来的是什么。

### 11.2 MLA 的整体设计逻辑 {#mla-11-2}

沿着一次写入和多次读取的时间顺序，可以把 MLA 画成下面这条路径。

![一个历史位置写入共享内容和旋转位置 Key。各头对同一状态分别打分，在位置维度归一化后，只聚合内容，最后做各头的输出读取。](./readout.svg "图 4　一份历史状态可以参与许多次打分。位置分支参与决定权重，内容分支还提供被聚合的向量。")

联合压缩先决定写什么。各头的 Key 和 Value 来自同一份输入，其中有些方向可以共同使用。把这些方向放进公共内容坐标，各头所需的差异就可以留在读取矩阵中。Query 还有一套单独的坐标，供当前位置表达它想寻找的内容。

矩阵吸收接着决定什么时候读。打分是内积，原本作用在每个历史 Key 上的线性映射可以转到当前 Query 上，只算一次。聚合又是加权和，原本作用在每个历史 Value 上的线性映射可以等到求和之后再做。两次变换分别落在遍历历史的两端，中间直接使用共享内容。

位置编码给这个顺序加了一项限制。如果每个历史 Key 在展开后都要按自己的位置旋转，转到查询一侧的变换也会随历史位置变化。解耦结构专门留出一组旋转坐标，在写入时完成历史侧的旋转。未来每个头把这部分分数与静态内容分数相加，在所有可见位置上做一次归一化。由此，距离可以影响读取的轻重，内容仍然可以按原来的顺序聚合。

### 11.3 MLA 的计算与存储特征 {#mla-11-3}

对 DeepSeek-V3 的潜在缓存路径，可以把两件事并排记住。**每层每个历史位置由所有头共享保存 576 个元素。吸收路径中，每个头处理一对有效位置需要 1088 次乘加。**

前一个数跟着历史长度和请求数增长，后一个数还要乘上参与计算的头数与有效位置对数。同一段内容既被用于匹配，又被用于加权求和，它只需占一份缓存，却会参与两部分计算。

因此，在显存中放得下更长的前缀，并不能直接回答生成下一个 token 要等多久。一次读出的内容能供多少个头使用，聚合时是否要重新读取，当前有多少个 Query 可以共同分摊一次展开，这些都会改变实际代价。预填充和解码可以使用相同的状态格式，选择不同的执行顺序。

### 11.4 MLA 的表达能力与设计权衡 {#mla-11-4}

回头看模型配置中的几个宽度，每个数字都对应一个可以单独讨论的选择。

| 维度 | 它为模型保留什么 | 需要支付的代价 |
|---|---|---|
| $d_c$ | 未来各头共同使用的内容方向 | 每个历史位置的空间和潜在聚合的宽度 |
| $d_c'$ | 当前位置能够提出的不同查询方向 | 新输入的投影与中间激活 |
| $d_h$ | 单头内容匹配可经过的维度 | 逐头投影和展开路径的点积 |
| $d_R$ | 随相对位置变化的旋转坐标 | 独立的位置缓存与打分计算 |
| $n_h$ | 可以分别形成的注意力分布 | 更多次打分、归一化和聚合 |

Value 的宽度 $d_v$ 还单独约束一个头能向输出空间传递多少个独立方向。本文对照的两组实际配置都取 $d_v=d_h$，但两者在公式里承担的职责不同。

这些选择有时可以相互补充，有时却有明确的边界。增加头数能让同一列历史得到更多种权重，却无法凭空找回写入时已经消去的方向。增加旋转坐标能提供更多位置变化的空间，在固定预算下又会挤占内容坐标。数学推导能指出这些限制来自哪里，至于哪种分配最适合一批语料和一套推理设备，需要把训练结果和运行测量放在一起看。

### 11.5 结语 {#mla-11-5}

最后，把[第 1.4 节](#mla-1-4) 的起点和[第 7.5 节](#mla-7-5) 的结果写在一起。对同一个位置 $t$，用各自的权重和投影，

$$
\begin{aligned}
\mathbf u_t^{\mathrm{MHA}}
&=\sum_i\mathbf W_i^{O,\mathrm{MHA}}
\sum_{j\le t}a_{t,j,i}^{\mathrm{MHA}}\mathbf v_{j,i},\\
\mathbf u_t^{\mathrm{MLA}}
&=\sum_i\mathbf W_i^{O,\mathrm{MLA}}\mathbf W_i^{UV}
\sum_{j\le t}a_{t,j,i}^{\mathrm{MLA}}\mathbf c_j^{KV}.
\end{aligned}
\tag{11.1}
$$

第一行中，每个头沿历史位置平均属于自己的 Value。第二行中，各头面对相同的一组内容向量，用各自的权重得到不同的平均，再从中读出所需的 Value。位置分支已经进入第二行的权重。两行保留了相似的求和结构，允许模型在写入时做出的选择却不同。

回到开头那句话。写到「桌上」为止，后面会出现「很厚」还是「有四条腿」，仍然没有答案。历史位置能够做的，是在有限的空间里保留一组将来可以被不同方式使用的线索。等后文到来，新的查询才决定每条线索在此刻有多重要。

**一个历史位置需要留下多少信息，取决于未来允许怎样读取它。** MLA 把内容的共享表示、位置的旋转规律和各头的读取方式放在同一个设计中，也因此让存储、计算与表达能力可以分别分析。

## 附录 A　RoPE 的复数表示 {#mla-a}

### A.1 二维实向量与复数 {#mla-a-1}

[第 5 章](#mla-5) 一直在实坐标里计算。把一对坐标写成一个复数，可以用乘法表示同样的旋转，也便于看出哪些线性映射能与旋转交换。下文用正体 $\mathrm i$ 表示虚数单位，斜体 $i$ 仍表示头索引。[5](#ref-5)

令 $\mathbf x=(x_1,x_2)^\top$ 对应 $z_x=x_1+\mathrm i x_2$。对两个向量展开共轭乘积，

$$
\overline{z_q}z_k
=(q_1k_1+q_2k_2)+\mathrm i(q_1k_2-q_2k_1).
$$

实部恰好是原来的欧氏内积，即 $\mathbf q^\top\mathbf k=\operatorname{Re}(\overline{z_q}z_k)$。直接相乘而漏掉共轭，实部中的第二个乘积就会带负号。

### A.2 旋转与复数乘法 {#mla-a-2}

根据欧拉公式，将 $z_x$ 乘以 $e^{\mathrm i t\theta}$，

$$
\begin{aligned}
e^{\mathrm i t\theta}z_x
&=(\cos(t\theta)+\mathrm i\sin(t\theta))(x_1+\mathrm i x_2)\\
&=x_1\cos(t\theta)-x_2\sin(t\theta)\\
&\quad+\mathrm i\big[x_1\sin(t\theta)+x_2\cos(t\theta)\big].
\end{aligned}
$$

分别取实部和虚部作为第一、第二个坐标，就得到[式 (5.1)](#eq-5-1) 左乘 $\mathbf x$ 的结果。正角度对应逆时针旋转，模长保持不变。

### A.3 相对位置与共轭方向 {#mla-a-3}

对 Query 取共轭，旋转的相位也随之变号。由此直接得到

$$
\begin{aligned}
\operatorname{Re}\!\left(\overline{e^{\mathrm i t\theta}z_q}\,
e^{\mathrm i j\theta}z_k\right)
&=\operatorname{Re}\!\left(\overline{z_q}z_k
e^{\mathrm i(j-t)\theta}\right)\\
&=\operatorname{Re}\!\left(\overline{z_q}z_k e^{\mathrm i\Delta\theta}\right).
\end{aligned}
\tag{A.1}
$$

若想把全部旋转都移到 Query 侧，则要将最后一行改写为 $\operatorname{Re}(\overline{e^{-\mathrm i\Delta\theta}z_q}\,z_k)$。负号出现在共轭之内，对应[式 (5.3)](#eq-5-3) 中的 $\mathbf R_{-\Delta}$。两种写法都采用 $\Delta=j-t$。

### A.4 高维 RoPE 的分块表达 {#mla-a-4}

将 $d_R=2r$ 个实坐标按约定的配对写成 $\mathbf z\in\mathbb C^r$。位置 $t$ 的变换为

$$
\mathbf D_t=\operatorname{diag}(e^{\mathrm i t\theta_1},\ldots,
e^{\mathrm i t\theta_r}).
$$

用 $*$ 表示共轭转置。旋转点积等于相应厄米内积的实部。记 $\overline{z_{q,a}}z_{k,a}=u_a+\mathrm i v_a$，则

$$
\begin{aligned}
&\operatorname{Re}\big[(\mathbf D_t\mathbf z_q)^*
(\mathbf D_j\mathbf z_k)\big]\\
&\quad=\sum_{a=1}^r\operatorname{Re}\big[(u_a+\mathrm i v_a)e^{\mathrm i\Delta\theta_a}\big]\\
&\quad=\sum_{a=1}^r\big[u_a\cos(\Delta\theta_a)-v_a\sin(\Delta\theta_a)\big].
\end{aligned}
\tag{A.2}
$$

每个平面都贡献一对正弦和余弦系数，与[式 (10.13)](#eq-10-13) 一致。若实现将相邻坐标配对，或将前半段与后半段一一配对，二者之间可以用固定置换转换。对应的投影权重和频率顺序也要一起置换。

### A.5 二维旋转的相容映射 {#mla-a-5}

先问一个比[第 5.7 节](#mla-5-7) 更具体的问题。输入输出都是同一个二维平面，旋转角也相同。哪些实线性映射 $\mathbf A$ 满足 $\mathbf A\mathbf R(\theta)=\mathbf R(\theta)\mathbf A$？

令

$$
\mathbf J=\begin{bmatrix}0&-1\\1&0\end{bmatrix},\qquad
\mathbf R(\theta)=\cos\theta\,\mathbf I+\sin\theta\,\mathbf J .
$$

将后一式代入交换条件，两侧的 $\cos\theta\,\mathbf A$ 相消，得到 $\sin\theta(\mathbf A\mathbf J-\mathbf J\mathbf A)=\mathbf0$。当 $\sin\theta\ne0$ 时，可以除去这个因子。逐项计算，

$$
\begin{aligned}
\mathbf A&=\begin{bmatrix}a&b\\c&d\end{bmatrix},\\
\mathbf A\mathbf J&=\begin{bmatrix}b&-a\\d&-c\end{bmatrix},\\
\mathbf J\mathbf A&=\begin{bmatrix}-c&-d\\a&b\end{bmatrix}.
\end{aligned}
$$

比较四个元素，得到 $a=d$ 和 $c=-b$。取 $\alpha=a,\beta=c$，全部可行矩阵恰为

$$
\mathbf A=\begin{bmatrix}\alpha&-\beta\\\beta&\alpha\end{bmatrix}
=\alpha\mathbf I+\beta\mathbf J .
\tag{A.3}
$$

将它作用于 $(x_1,x_2)^\top$，对应的复数就是 $(\alpha+\mathrm i\beta)z_x$。反过来，复数乘法可交换，所以这样的矩阵与任意角度的二维旋转都交换。若 $\sin\theta=0$，给定旋转为 $\pm\mathbf I$，任意二维实线性映射都与它交换。

高维时可以按平面检查跨块映射。一般的二维实线性映射写成 $z\mapsto u z+v\overline z$，其中 $u,v$ 为复数。若源频率为 $\theta_a$、目标频率为 $\theta_b$，相容条件要求

$$
u(e^{\mathrm i\theta_a}-e^{\mathrm i\theta_b})=0,\qquad
v(e^{-\mathrm i\theta_a}-e^{\mathrm i\theta_b})=0 .
$$

因此相同频率之间允许复线性混合，相反频率之间还要考虑共轭。对整数位置，频率按模 $2\pi$ 比较。两个非退化频率若既不相同也不互为相反数，这个跨块映射只能为零。此处比较的是给定旋转表示之间的相容性，[第 5.7 节](#mla-5-7) 还允许不同维数以及未知的状态变换。

## 附录 B　RMSNorm 与潜在空间的信息保留 {#mla-b}

### B.1 归一化读取的数学形式 {#mla-b-1}

设 $\mathbf D\in\mathbb R^{d_c\times d}$ 是下投影。对 $\mathbf D\mathbf h$ 施加 RMSNorm 后，再用固定线性映射读取。将归一化的逐维增益并入读取矩阵 $\mathbf B$，记 $\mathbf N=\mathbf B\mathbf D$，得到 [9](#ref-9)

$$
f(\mathbf h)=
\frac{\mathbf N\mathbf h}
{\sqrt{\|\mathbf D\mathbf h\|_2^2/d_c+\varepsilon}},
\qquad \varepsilon>0,\quad \mathbf N\ne\mathbf0 .
\tag{B.1}
$$

正的 $\varepsilon$ 保证分母处处为正，尤其在原点也有定义。这里的 $\mathbf N$ 表示这个读取器的分子矩阵。下面只分析这一个函数。

### B.2 分子与分母的可见方向 {#mla-b-2}

若 $\mathbf z\in\ker\mathbf N$，则沿着 $\mathbf z$ 移动不会改变分子。分母平方中的二次型却为

$$
\|\mathbf D\mathbf h\|_2^2
=\mathbf h^\top\mathbf D^\top\mathbf D\mathbf h .
$$

它含有 $\mathbf D$ 读取的全部方向，哪怕这些方向后来被 $\mathbf B$ 消去了。更具体地说，$\ker\mathbf D\subseteq\ker\mathbf N$，包含可能是严格的。[第 10.8 节](#mla-10-8) 的例子正落在两个零空间的差集里。

考察某个输入点的输出还不够。若该点的分子恰为零，分母怎样变化都无从观察。要判断一个方向是否可以从编码中永久删除，需要对所有输入检查。

### B.3 平移不变方向 {#mla-b-3}

定义函数的全局平移不变方向集合

$$
\begin{aligned}
\mathcal I(f)=\{\mathbf z\in\mathbb R^d:\ 
&f(\mathbf h+\lambda\mathbf z)=f(\mathbf h),\\
&\forall\mathbf h\in\mathbb R^d,\ \forall\lambda\in\mathbb R\}.
\end{aligned}
$$

> **命题 B.1　非零归一化读取的平移不变方向**
>
> 对[式 (B.1)](#eq-b-1) 中的函数，$\mathcal I(f)=\ker\mathbf D$。

**证明。** 若 $\mathbf D\mathbf z=\mathbf0$，则分子与分母都保持不变，故 $\mathbf z\in\mathcal I(f)$。

反过来，取 $\mathbf z\in\mathcal I(f)$。先令 $\mathbf h=\mathbf0,\lambda=1$，得到 $f(\mathbf z)=f(\mathbf0)=\mathbf0$。分母为正，所以 $\mathbf N\mathbf z=\mathbf0$。再选一个满足 $\mathbf N\mathbf h\ne\mathbf0$ 的输入，这样的输入存在，因为 $\mathbf N\ne\mathbf0$。

沿着这条直线移动时，分子是同一个非零向量。要让函数值相同，两个正分母必须相同。平方并消去相同项，得到

$$
2\lambda\langle\mathbf D\mathbf h,\mathbf D\mathbf z\rangle
+\lambda^2\|\mathbf D\mathbf z\|_2^2=0
\qquad\forall\lambda\in\mathbb R.
\tag{B.2}
$$

左侧是恒为零的多项式。比较二次项，得到 $\|\mathbf D\mathbf z\|_2^2=0$，即 $\mathbf z\in\ker\mathbf D$。两个方向均已证明。

若去掉 $\mathbf N\ne\mathbf0$ 的假设，函数可能恒为零，此时所有方向都不可见，上述选取非零分子的步骤便无法进行。

### B.4 最小线性编码维度 {#mla-b-4}

现在允许在编码之后使用任意函数 $g$。设存在 $r$ 行的线性编码矩阵 $\mathbf E$，使 $f(\mathbf h)=g(\mathbf E\mathbf h)$ 对所有输入成立。对任意 $\mathbf z\in\ker\mathbf E$，编码无法区分 $\mathbf h$ 和 $\mathbf h+\lambda\mathbf z$。因此

$$
\begin{aligned}
&\ker\mathbf E\subseteq\mathcal I(f)=\ker\mathbf D\\
&\Longrightarrow\quad r\ge\operatorname{rank}\mathbf E\ge\operatorname{rank}\mathbf D .
\end{aligned}
$$

这个下界可以达到。取 $\mathbf D$ 的一组行空间基为 $\mathbf E$ 的各行，则 $\mathbf D=\mathbf T\mathbf E$。对编码结果 $\mathbf u$ 定义

$$
g(\mathbf u)=
\frac{\mathbf B\mathbf T\mathbf u}
{\sqrt{\|\mathbf T\mathbf u\|_2^2/d_c+\varepsilon}} .
$$

直接代入便有 $g(\mathbf E\mathbf h)=f(\mathbf h)$。故最小线性编码宽度恰为 $\operatorname{rank}\mathbf D$。对照[第 2 章](#mla-2) 的纯线性读取，若只需要分子 $\mathbf N\mathbf h$，相应宽度为 $\operatorname{rank}\mathbf N$。

注意构造中的分母仍然使用原来的 $d_c$，并且先恢复了 $\mathbf D\mathbf h$。这个证明允许任意后续读取，不能直接把 RMSNorm 改成更窄的标准层并沿用原权重。它也没有证明整个多头注意力函数都需要保留每一个归一化读取器。

## 附录 C　注意力输出的有限扰动误差上界 {#mla-c}

### C.1 扰动与比较对象 {#mla-c-1}

固定一个头、一列 Query 和同一个非空可见集合。只取集合上的有限分数，记扰动前后两组量为

$$
\begin{aligned}
\hat{\mathbf s}&=\mathbf s+\delta\mathbf s,\\
\hat{\mathbf v}_j&=\mathbf v_j+\delta\mathbf v_j,\\
\mathbf a&=\operatorname{softmax}(\mathbf s),\\
\hat{\mathbf a}&=\operatorname{softmax}(\hat{\mathbf s}).
\end{aligned}
$$

$\delta\mathbf s$ 取实际分数之差，包含 Query 与 Key 同时变化产生的交叉项。以下不要求扰动很小，也不要求分数误差和 Value 误差独立。讨论范围到单头输出为止，尚未乘输出投影。

### C.2 输出差的精确分解 {#mla-c-2}

沿着先改变分数、再改变 Value 的顺序，在两个输出之间插入同一个中间量 $\sum_j\hat a_j\mathbf v_j$。加上它再减去它，得到

$$
\begin{aligned}
\hat{\mathbf o}-\mathbf o
&=\sum_j\hat a_j\hat{\mathbf v}_j-\sum_j a_j\mathbf v_j\\
&=\sum_j\hat a_j\delta\mathbf v_j+
\sum_j(\hat a_j-a_j)\mathbf v_j .
\end{aligned}
\tag{C.1}
$$

第一项使用扰动后的权重，已经包括权重变化与 Value 变化相乘的部分。第二项只需处理固定 Value 下的权重变化。

### C.3 Value 扰动的上界 {#mla-c-3}

由三角不等式、权重的非负性和归一化，

$$
\left\|\sum_j\hat a_j\delta\mathbf v_j\right\|_2
\le\sum_j\hat a_j\|\delta\mathbf v_j\|_2
\le\max_j\|\delta\mathbf v_j\|_2 .
\tag{C.2}
$$

如果所有 Value 都平移同一个向量，这一项的变化就恰好等于那个向量，所以上界前的系数 1 已经不能普遍减小。

### C.4 分数路径与精确导数 {#mla-c-4}

在两组有限分数之间连一条线段。对 $0\le\tau\le1$，令

$$
\begin{aligned}
\mathbf a(\tau)&=\operatorname{softmax}(\mathbf s+\tau\delta\mathbf s),\\
\mathbf o(\tau)&=\sum_j a_j(\tau)\mathbf v_j .
\end{aligned}
$$

此处保持原始 Value。起点 $\mathbf o(0)=\mathbf o$，终点 $\mathbf o(1)=\sum_j\hat a_j\mathbf v_j$，后者只改了分数。沿路径使用[第 10.10 节](#mla-10-10) 的微分公式，得到每一点的精确导数

$$
\mathbf o'(\tau)=
\sum_j a_j(\tau)(\mathbf v_j-\mathbf o(\tau))\delta s_j .
\tag{C.3}
$$

由微积分基本定理，[式 (C.1)](#eq-c-1) 第二项正好是 $\int_0^1\mathbf o'(\tau)\,\mathrm d\tau$。只要在整条路径上找到统一界，就能控制有限变化，无须在起点截断泰勒展开。

### C.5 协方差的范围上界 {#mla-c-5}

固定 $\tau$ 和任意二范数为 1 的向量 $\mathbf u$。以概率 $a_j(\tau)$ 取位置 $j$，定义两个标量随机变量 $X_j=\mathbf u^\top\mathbf v_j$ 与 $Y_j=\delta s_j$。将[式 (C.3)](#eq-c-3) 投影到这个方向，

$$
\mathbf u^\top\mathbf o'(\tau)
=\mathbb E[XY]-\mathbb E[X]\mathbb E[Y]
=\operatorname{Cov}(X,Y).
$$

若一个随机变量的取值在 $[a,b]$ 内，则常数中心取均值时均方偏差最小。改用区间中点只会放宽上界，

$$
\operatorname{Var}(X)\le
\mathbb E\left[\left(X-\frac{a+b}{2}\right)^2\right]
\le\frac{(b-a)^2}{4}.
$$

对 $X,Y$ 分别使用这个界，再对中心化变量使用 Cauchy–Schwarz 不等式，

$$
\begin{aligned}
&|\operatorname{Cov}(X,Y)|\le\sqrt{\operatorname{Var}(X)\operatorname{Var}(Y)}\\
&\qquad\le\frac{(\max X-\min X)(\max Y-\min Y)}{4}.
\end{aligned}
$$

$X$ 的极差不超过 $\max_{j,k}\|\mathbf v_j-\mathbf v_k\|_2$，因为单位方向上的投影不会拉长向量。$Y$ 的极差恰好是最大分数扰动与最小分数扰动之差。两者都与路径上的概率分配无关。最后对全部单位向量 $\mathbf u$ 取上确界，便得到 $\|\mathbf o'(\tau)\|_2$ 的统一上界。

### C.6 有限扰动命题 {#mla-c-6}

把原始 Value 集合的直径和分数扰动的极差分别记为

$$
\begin{aligned}
\operatorname{diam}(V)&=\max_{j,k}\|\mathbf v_j-\mathbf v_k\|_2,\\
\operatorname{osc}(\delta\mathbf s)&=\max_j\delta s_j-\min_j\delta s_j .
\end{aligned}
$$

> **命题 C.1　单头注意力输出的有限扰动界**
>
> 在[附录 C.1](#mla-c-1) 的条件下，输出之差至多为最大 Value 扰动，加上原始 Value 直径与分数扰动极差之积的四分之一。

具体地，

$$
\|\hat{\mathbf o}-\mathbf o\|_2
\le\max_j\|\delta\mathbf v_j\|_2+
\frac14\operatorname{diam}(V)\operatorname{osc}(\delta\mathbf s).
\tag{C.4}
$$

**证明。** 按[式 (C.1)](#eq-c-1) 分解。第一项使用[式 (C.2)](#eq-c-2)。第二项的范数至多为 $\int_0^1\|\mathbf o'(\tau)\|_2\,\mathrm d\tau$。代入[附录 C.5](#mla-c-5) 的上界，积分区间长度为 1，得到[式 (C.4)](#eq-c-4)。

所有分数共同平移时，极差为零。所有原始 Value 相同时，直径为零。这两种情况下，单纯改变权重都不会引入输出误差。式中没有显式的序列长度因子，随着序列增长，Value 的直径和实际分数扰动范围仍有可能变大。

### C.7 常数的紧性 {#mla-c-7}

只取两个位置和标量 Value，令 $v_1=0,v_2=1$，原分数 $(0,0)$。现在保持 Value 不变，将分数改为 $(0,\varepsilon)$，其中 $\varepsilon>0$。此时直径为 1，分数扰动极差为 $\varepsilon$，输出增加量为

$$
\hat o-o=\frac{e^\varepsilon}{1+e^\varepsilon}-\frac12 .
$$

设 $f(x)=e^x/(1+e^x)$。因为 $f'(x)=e^x/(1+e^x)^2$，所以

$$
\lim_{\varepsilon\to0^+}
\frac{\hat o-o}{\operatorname{diam}(V)\operatorname{osc}(\delta\mathbf s)}
=f'(0)=\frac14.
$$

若将[式 (C.4)](#eq-c-4) 中的 $1/4$ 换成任何更小的常数，足够小的正扰动就会违反上界。这说明在这种统一的线性上界中，常数已经最优。对某一次幅度较大的扰动，上界仍可能留有余量。

## 附录 D　符号与维度索引 {#mla-d}

下面四张表同时供文中的符号查询使用。每行最后一列可以跳回相应推导。形状按列向量约定书写，代码字段对应 DeepSeek-V3 的 671B 配置和官方示例。缓存字段均指[第 7.5 节](#mla-7-5) 的吸收路径，省略批次、并行分片和设备布局。[7](#ref-7) [8](#ref-8)

### D.1 维度、索引与计量单位 {#mla-d-1}

| 符号 | 含义与名称 | 形状或约束 | 位置 |
|---|---|---|---|
| $d$ | 隐藏维度 `dim` | V3 为 7168 | [1.2](#mla-1-2) |
| $d_k$ | 一般注意力中用于点积的头宽 | MLA 展开后为 $d_h+d_R$ | [1.1](#mla-1-1) |
| $d_v$ | 每头 Value 宽度 `v_head_dim` | 本文 V2、V3 取 128 | [1.2](#mla-1-2) |
| $n_h$ | Query 头数量 `n_heads` | 不假设 $n_hd_h=d$ | [1.4](#mla-1-4) |
| $d_h$ | MLA 每头的内容打分宽度 `qk_nope_head_dim` | V3 为 128 | [3.2](#mla-3-2) |
| $d_c$ | 共享 KV 内容潜在维度 `kv_lora_rank` | V3 为 512 | [3.1](#mla-3-1) |
| $d_c'$ | Query 潜在维度 `q_lora_rank` | V3 为 1536 | [3.5](#mla-3-5) |
| $d_R$ | 解耦旋转宽度 `qk_rope_head_dim` | 论文 $d_h^R$，偶数，V3 为 64 | [6.1](#mla-6-1) |
| $n_g$ | KV 分组数 | $1\le n_g\le n_h$ | [9.2](#mla-9-2) |
| $w$ | 一个 KV 组的宽度 | $d_k+d_v$ | [9.3](#mla-9-3) |
| $t,j,i$ | Query 位置、被读取的位置、头索引 | 因果全前缀 $1\le j\le t$ | [1.1](#mla-1-1) |
| $\Delta$ | 相对位置 | $j-t$ | [5.2](#mla-5-2) |
| $p,m,n$ | 旧位置数、新位置数、总位置数 | $n=p+m$ | [7.3](#mla-7-3) |
| $\ell$ | 块内 Query 的局部索引 | $1\le\ell\le m$，$t=p+\ell$ | [7.6](#mla-7-6) |
| $B,L$ | 批大小、层数 | V3 主干 $L=61$ | [8.2](#mla-8-2) |
| $b$ | 缓存单个元素所占字节 | BF16 取 2 | [8.1](#mla-8-1) |
| $N_{\rm pair}$ | 一次调用的有效因果位置对 | $mp+m(m+1)/2$ | [8.1](#mla-8-1) |
| $T$ | 连续单 token 调用次数 | 正整数 | [8.5](#mla-8-5) |
| $g$ | 一次缓存读取有效服务的头数 | $1\le g\le n_h$ | [8.9](#mla-8-9) |

### D.2 投影、归一化与旋转 {#mla-d-2}

| 符号 | 含义与名称 | 形状或约束 | 位置 |
|---|---|---|---|
| $\mathbf W_i^Q,\mathbf W_i^K$ | 标准 Query 与 Key 投影 | 各为 $d_k\times d$ | [1.2](#mla-1-2) |
| $\mathbf W_i^V$ | 标准 Value 投影 | $d_v\times d$ | [1.2](#mla-1-2) |
| $\mathbf W^O$ | 输出投影 `wo` | $d\times(n_hd_v)$ | [1.4](#mla-1-4) |
| $\mathbf W_i^O$ | 输出投影第 $i$ 个列分块 | $d\times d_v$ | [1.4](#mla-1-4) |
| $\mathbf W^{KV}$ | 全部 K 再全部 V 的联合投影 | $n_h(d_k+d_v)\times d$ | [2.2](#mla-2-2) |
| $\mathbf D,\mathbf U$ | 线性编码器与联合读取器 | $r\times d$ 与 $n_h(d_k+d_v)\times r$ | [2.3](#mla-2-3) |
| $\mathbf W^{DKV}$ | KV 内容下投影 `wkv_a` 的内容部分 | $d_c\times d$ | [3.1](#mla-3-1) |
| $\mathbf W_i^{UK}$ | 逐头内容 Key 上投影 `wkv_b` | $d_h\times d_c$ | [3.2](#mla-3-2) |
| $\mathbf W_i^{UV}$ | 逐头 Value 上投影 `wkv_b` | $d_v\times d_c$ | [3.2](#mla-3-2) |
| $\mathbf W^{DQ}$ | Query 下投影 `wq_a` | $d_c'\times d$ | [3.5](#mla-3-5) |
| $\mathbf W_i^{UQ}$ | 逐头内容 Query 上投影 `wq_b` | $d_h\times d_c'$ | [3.5](#mla-3-5) |
| $\mathbf R_t$ | 位置 $t$ 的分块旋转 | 只作用于被选的偶数维度 | [5.1](#mla-5-1) |
| $\mathbf T_j$ | 共享状态上的线性位置变换 | 6.6 中为 $\operatorname{diag}(\mathbf I_{d_c},\mathbf R_j)$ | [5.7](#mla-5-7) |
| $\mathbf W_i^{QR}$ | 逐头位置 Query 投影 `wq_b` 的旋转部分 | $d_R\times d_c'$ | [6.2](#mla-6-2) |
| $\mathbf W^{KR}$ | 共享位置 Key 投影 `wkv_a` 的旋转部分 | $d_R\times d$ | [6.2](#mla-6-2) |
| $\mathcal N_Q,\mathcal N_{KV}$ | 两套潜在归一化 `q_norm`、`kv_norm` | 分别沿 $d_c'$、$d_c$ 归一化 | [7.2](#mla-7-2) |
| $\gamma_0,\gamma$ | 完整 MLA 的基础缩放与实际缩放 `softmax_scale` | $\gamma_0=(d_h+d_R)^{-1/2}$ | [6.3](#mla-6-3) |

### D.3 中间量、矩阵方向与缓存 {#mla-d-3}

| 符号 | 含义与名称 | 形状或约束 | 位置 |
|---|---|---|---|
| $\mathbf h_t$ | 当前层输入向量 | $d$ | [1.2](#mla-1-2) |
| $\mathbf q_{t,i},\mathbf k_{j,i},\mathbf v_{j,i}$ | 通用逐头 Query、Key、Value | $d_k,d_k,d_v$ | [1.4](#mla-1-4) |
| $s_{t,j,i},a_{t,j,i}$ | 缩放后的分数、归一化后的注意力权重 | 标量，分数未加掩码 | [1.1](#mla-1-1) |
| $\mathbf o_{t,i},\mathbf u_t$ | 头输出、层内注意力输出 | $d_v,d$ | [1.4](#mla-1-4) |
| $\bar{\mathbf c}_j^{KV},\bar{\mathbf c}_t^Q$ | 刚下投影的两侧向量 | $d_c,d_c'$ | [7.2](#mla-7-2) |
| $\mathbf c_j^{KV}$ | 参与读取的共享内容，长期缓存 `kv_cache` | $d_c$ | [7.3](#mla-7-3) |
| $\mathbf c_t^Q$ | 参与查询的表示，不长期缓存 | $d_c'$ | [3.5](#mla-3-5) |
| $\mathbf q^C_{t,i},\mathbf k^C_{j,i}$ | 内容 Query 与 Key | 各 $d_h$ | [3.2](#mla-3-2) |
| $\mathbf v^C_{j,i}$ | 内容 Value，可延迟读取 | $d_v$ | [4.5](#mla-4-5) |
| $\tilde{\mathbf q}_{t,i}$ | 吸收后的内容查询 | $d_c$ | [4.2](#mla-4-2) |
| $\mathbf z_{t,i}$ | 逐头的潜在聚合向量 | $d_c$ | [4.5](#mla-4-5) |
| $\mathbf p^Q_{t,i},\mathbf p_j^K$ | 旋转前的 Query 位置块与共享 Key 位置块 | 各 $d_R$ | [6.2](#mla-6-2) |
| $\mathbf q^R_{t,i}$ | 已旋转的位置 Query | $d_R$ | [6.2](#mla-6-2) |
| $\mathbf k_j^R$ | 已旋转的位置 Key，长期缓存 `pe_cache` | $d_R$ | [6.2](#mla-6-2) |
| $\boldsymbol\xi_j$ | 一个历史位置留下的共享状态 | MLA 中为 $d_c+d_R$ | [6.5](#mla-6-5) |
| $\mathbf H,\mathbf C^Q$ | 本次输入和 Query 潜在矩阵 | $d\times m,\ d_c'\times m$ | [7.3](#mla-7-3) |
| $\mathbf C,\mathbf K^R$ | 追加后的内容缓存与位置缓存 | $d_c\times n,\ d_R\times n$ | [7.3](#mla-7-3) |
| $\mathscr C_n$ | 单层全部缓存状态 | $(\mathbf C,\mathbf K^R)$ | [7.3](#mla-7-3) |
| $\mathbf Q_i^C,\mathbf Q_i^R$ | 新输入的内容与位置查询 | $d_h\times m,\ d_R\times m$ | [7.3](#mla-7-3) |
| $\mathbf S_i,\mathbf M_{\rm mask},\mathbf A_i$ | 分数、因果掩码、权重矩阵 | 各 $n\times m$，按列归一化 | [7.4](#mla-7-4) |
| $\tilde{\mathbf Q}_i,\mathbf Z_i$ | 吸收后的查询和潜在聚合 | 各 $d_c\times m$ | [7.5](#mla-7-5) |
| $\mathbf O_i,\mathbf U_{\rm out}$ | 整块的头输出与注意力层输出 | $d_v\times m,\ d\times m$ | [7.5](#mla-7-5) |

### D.4 代价与理论分析 {#mla-d-4}

| 符号 | 含义与名称 | 形状或约束 | 位置 |
|---|---|---|---|
| $\mathbf G_i$ | 只压缩 KV 时的中间映射 | $d\times d_c$，未缩放 | [3.6](#mla-3-6) |
| $\mathbf B_i$ | 双侧潜在坐标的内容映射 | $d_c'\times d_c$，未缩放 | [3.6](#mla-3-6) |
| $\mathbf F_i(\Delta)$ | Query 潜在坐标对原隐藏状态的位置相关映射 | $d_c'\times d$，未缩放 | [6.7](#mla-6-7) |
| $\mathbf M_i$ | 原始隐藏状态间的有效打分映射 | $d\times d$，含缩放 $\gamma$ | [3.6](#mla-3-6) |
| $P_{\rm lin}$ | MLA 单层线性投影参数量 | 不含 RMSNorm | [8.2](#mla-8-2) |
| $C_{\rm E},C_{\rm A}$ | 展开、吸收的单层主项计数 | MAC | [8.3](#mla-8-3) |
| $\kappa$ | 两条 MLA 路径的临界比值 | $d_hd_c/(d_c-d_h)$，限 8.4 条件 | [8.4](#mla-8-4) |
| $\mu,\eta,\mathbf r$ | Online Softmax 的最大值、分母、分子 | 未归一化状态 | [8.6](#mla-8-6) |
| $\lambda,\mathbf y$ | LogSumExp 与局部归一化输出 | 合并互不重叠的块 | [8.7](#mla-8-7) |
| $I_{\rm KV},\beta$ | 理想读取强度和相应层级的带宽 | FLOP/byte 与 byte/s | [8.9](#mla-8-9) |
| $\mathbf P,\boldsymbol\Pi$ | 头到组的选择矩阵、KV 行排列的置换矩阵 | $n_h\times n_g$ 与 $n_hw\times n_hw$ | [9.3](#mla-9-3) |
| $\mathbf D_G$ | GQA 所有组的联合投影 | $n_gw\times d$ | [9.3](#mla-9-3) |
| $P_G,C_G$ | GQA 线性参数量与算术主项 | 参数个数与 MAC | [9.6](#mla-9-6) |
| $\mathbf N_i$ | 有效输出映射，含输出投影 | $d\times d$ | [10.2](#mla-10-2) |
| $\boldsymbol\Lambda_i$ | 相对参照位置的对数权重比 | 仅取共同可见区域 | [10.3](#mla-10-3) |
| $\mathcal A_{\mathbf M}$ | 按有效打分矩阵对原始输入加权 | 输出为 $d$ 维向量 | [10.4](#mla-10-4) |
| $r_{KV}^*,r_Q^*$ | 函数等价设定下的两侧最小共享宽度 | 先合并同打分组 | [10.5](#mla-10-5) |
| $\mathcal F_{\rm MLA}(r,q)$ | 固定其他条件时的纯内容函数族 | $r$ 为 KV 宽度，$q$ 为 Query 宽度 | [10.6](#mla-10-6) |
| $d_s$ | 旋转与静态读取共享的状态宽度 | 线性相容设定 | [10.7](#mla-10-7) |
| $\delta\mathbf s,\delta\mathbf v_j$ | 可见分数与 Value 的扰动 | 有限差分与一阶近似分开 | [10.10](#mla-10-10) |
| $\mathcal I(f)$ | 函数的全局平移不变方向 | 对所有输入与实数倍成立 | [B.3](#mla-b-3) |
| $\operatorname{diam}(V),\operatorname{osc}(\delta\mathbf s)$ | Value 直径和分数扰动极差 | 非负标量 | [C.6](#mla-c-6) |

## 参考文献 {#mla-references}

1. DeepSeek-AI，2024。[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/html/2405.04434v5#S2.SS1)。第 2.1 节式 (9)～(19) 和表 1 给出 MLA 定义与缓存比较。[第 3.1.2 节](https://arxiv.org/html/2405.04434v5#S3.SS1.SSS2) 和[第 3.2.3 节](https://arxiv.org/html/2405.04434v5#S3.SS2.SSS3) 给出模型与部署配置。[附录 C](https://arxiv.org/html/2405.04434v5#A3) 补全前向公式，[附录 D 表 8、9](https://arxiv.org/html/2405.04434v5#A4) 给出消融结果。
2. Vaswani 等，2017。[Attention Is All You Need](https://arxiv.org/html/1706.03762v7#S3.SS2)。第 3.2 节定义缩放点积与多头注意力。正文统一改用列向量。
3. Eckart 与 Young，1936。[The Approximation of One Matrix by Another of Lower Rank](https://www.cambridge.org/core/journals/psychometrika/article/abs/approximation-of-one-matrix-by-another-of-lower-rank/B29672E1EDD0FA1B7611D4DFAFC321B3)。截断奇异值分解在 Frobenius 范数下的最优性。
4. Ji 等，2025。[Towards Economical Inference: Enabling DeepSeek’s Multi-Head Latent Attention in Any Transformer-based LLMs](https://arxiv.org/abs/2502.14837v2)。从已有模型转换到 MLA 的联合 SVD 与位置编码处理。
5. Su 等，2021。[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/html/2104.09864v5#S3.SS2)。第 3.2 节给出旋转位置编码的二维推导和高维推广。
6. DeepSeek-AI，2024。[DeepSeek-V3 Technical Report](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS1)。第 2.1.1 节式 (1)～(11) 给出结构，[第 4.2 节](https://arxiv.org/html/2412.19437v2#S4.SS2) 补充潜在归一化与实际维度。
7. DeepSeek-AI。[DeepSeek-V3 · config_671B.json](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/configs/config_671B.json)。官方 671B 配置，固定于提交 `9b4e978`。
8. DeepSeek-AI。[DeepSeek-V3 · inference/model.py · MLA](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L396-L497)。同一提交的第 424～444 行定义投影、缩放与缓存，第 461～497 行给出两条前向路径。
9. Zhang 与 Sennrich，2019。[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)。RMSNorm 的定义。附录 B 讨论本文限定的单个归一化读取器。
10. vLLM，v0.15.0。[MLA Attention](https://docs.vllm.ai/en/v0.15.0/api/vllm/model_executor/layers/attention/mla_attention/)。MLA 执行路径、分块预填充与注意力状态合并的框架实现。
11. Milakov 与 Gimelshein，2018。[Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867v2)。稳定计算 Softmax 分母的在线递推。
12. Dao 等，2022。[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)。精确注意力的分块计算与存储层级间的数据移动。
13. FlashInfer。[Attention States and Recursive Attention](https://docs.flashinfer.ai/tutorials/recursive_attention.html)。局部归一化输出和 LogSumExp 的合并。
14. Dao，2023。[FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)。注意力计算的并行度与工作划分。
15. Berkeley Lab。[The Roofline Model: Visualizing and Optimizing Performance](https://amcr.lbl.gov/departments/computer-science-department/ppan/roofline-performance-model/)。算术强度、存储带宽和峰值算力之间的关系。
16. Shazeer，2019。[Fast Transformer Decoding: One Write-Head Is All You Need](https://arxiv.org/abs/1911.02150)。解码时跨头共享一对 Key、Value 的 MQA 结构。
17. Ainslie 等，2023。[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/)。分组共享、从已有检查点继续训练，以及表 1 的质量和计时数据。
18. Meng 等，2025。[TransMLA: Multi-Head Latent Attention Is All You Need](https://arxiv.org/pdf/2502.07864v5#page=16)。附录 A.2～A.3 从选择矩阵分析 GQA 与 MLA 的关系。正文第 10.6 节单独考察 Query 宽度受限的情形。
19. DeepSeek-AI，2024。[DeepSeek LLM: Scaling Open-Source Language Models with Longtermism](https://arxiv.org/html/2401.02954v1#S2.SS2)。第 2.2 节表 2 中 DeepSeek 67B 的层数、隐藏维度与 KV 组数。
20. Elhage 等，2021。[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)。用 QK 与 OV 两个有效映射分析注意力头。
21. Yang 等，2017。[Breaking the Softmax Bottleneck: A High-Rank RNN Language Model](https://arxiv.org/abs/1711.03953)。对数概率矩阵的秩分析。正文第 10.3 节考察共同可见位置上的对数权重比。
22. Bhojanapalli 等，2020。[Low-Rank Bottleneck in Multi-head Attention Models](https://arxiv.org/abs/2002.07028)。多头注意力的头宽与低秩瓶颈。
23. Amsel 等，2024。[On the Benefits of Rank in Attention Layers](https://arxiv.org/abs/2407.16153)。注意力头数、秩和表达能力的关系。
24. Tran 等，ICLR 2025。[Equivariant Neural Functional Networks for Transformers](https://arxiv.org/pdf/2410.04209v2#page=4)。定理 3.1 讨论多头注意力函数的独立性。正文第 10.4 节给出因果末位置的证明。
25. Tran 等，2026。[Functional Equivalence in Attention: A Comprehensive Study with Applications to Linear Mode Connectivity](https://arxiv.org/abs/2606.17830v1)。进一步讨论多种注意力结构的函数等价性。
