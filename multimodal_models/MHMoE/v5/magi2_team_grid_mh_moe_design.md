# MHMoE 团队网格并行设计((G,P) 通用布局)

> 状态:提案(Proposal)。配套现状调研见
> [magi2_parallel_research_report.md](magi2_parallel_research_report.md)。
> 目标平台:Ascend A5 / 新一代 HCCS(主);CUDA NVSwitch / NV18(对照)。
> 单位约定:bf16=2 B,fp32=4 B,1 MiB=2^20 B,1 GiB=1024 MiB。

## 0. 已锁定决策快照

| # | 决策点 | 结论 |
|---|---|---|
| 1 | 通用框架 | (G,P) 团队网格:G 头组 × P 团队卡,W=G×P;行=交换组(dispatch),列=团队(权重 allgather) |
| 2 | 选型策略 | 自动 G=gcd(H,W) + 手动覆盖(`mh_moe_team_size`);硬过滤链见 §2 |
| 3 | 实施分级 | **a**:通用引擎仅 P≥2 启用;**P=1(=现有原生头并行)保留旧 ep_dispatch 路径**,现有合格证据零扰动;二期 parity 全绿再评估合并 |
| 4 | MAGI-2 8×A5 实例 | (G,P)=(4,2):attention SP8;头组 g=heads[3g..3g+2];团队=(rank g, rank g+4);交换组={0..3}/{4..7} |
| 5 | 专家切分 | 乙式(扁平连续):按团队位置 p 切 h·E 行;gather 直写 bank 零重排 |
| 6 | 权重生命周期 | 「团队级 mini-FSDP」;**R1 自研轻量调度器主线**,R2(FSDP2 over team)备选(§5.7) |
| 7 | 执行上下文 | 新布局启用时 forward 使用 `torch.no_grad()`(版本计数器约束,调研附录 B.2) |
| 8 | 边界 | 一期与 DLO/HSDP 互斥(§8 仅分析);16 卡为正式定量决策章节(§2.4) |
| 9 | 交付 | 调研报告 + 本设计文档;代码实施(Phase C)另行批准 |

## 1. 通用 (G,P) 网格形式化

### 1.1 参数与约束

```
W = 卡数   H = MoE 头数   E = 每头专家数   S = 序列长   d = 头维(MoE)
G = 头组数(每组 h = H/G 个头)   P = 每头组的团队卡数
约束: G | H,  G | W,  W = G×P,  h·E ≡ 0 (mod P)(否则 pad,§2.2)
     (不要求 H | W —— 本框架的存在意义)
```

### 1.2 卡的二维网格与 rank 映射

**把卡号 0..W−1 顺序填进 P 行 × G 列的表格(每行 G 个)**:

```
rank r ↔ (g = r mod G, p = r div G)     列 g = 团队(持头组 g),行 p = 交换组

MAGI-2 (W=8, G=4, P=2):
              列g=0    列g=1    列g=2    列g=3
  行p=0 →   │ rank0  │ rank1  │ rank2  │ rank3  │   ← 组A(交换组)
  行p=1 →   │ rank4  │ rank5  │ rank6  │ rank7  │   ← 组B
              ↑ 团队0={0,4}  团队1={1,5}  ...    (rank g ↔ rank g+G)
```

### 1.3 放置与计算规则

```
① 头放置:  头组 g ← 头 [g·h, (g+1)·h)
② 专家放置: 头组 g 的 h·E 个「专家行」按位置 p 连续均分:
            卡 (g,p) 常驻行 [p·hE/P, (p+1)·hE/P)     ← 乙式切分
③ token 放置: attention(SP)后 rank r 持第 r 段序列(S/W);
            行内 all2all 后卡 (g,p) 持 [S/P, h个头]   ← 行内 token,团队内无重复
④ 权重组装: 列内 allgather 按 p=0,1,... 顺序拼出正确行序的完整 bank(h·E 行)
⑤ 计算:    每卡用完整 bank 算 h 头 × S/P token → 行内 undispatch 还原 → 本地 merge
```

### 1.4 单层计算流(t0-t6)

```
t0  attention(SP)开始 [本卡 S/W × 24 头]
     └─ comm_stream 同时发起:本层 MoE 团队权重 allgather(取回 (P−1)/P 份)
t1  mHC 分支 + split_linear(本地, 全12头) → routed [S/W, 12, 256]
t2  行内 dispatch all2all(G卡, 序列×头): 发/收各 ~18.4 MB(自切片留本地)
     → [S/P, h, 256]
t3  compute_stream wait [gather 完成事件]; bank = ring slot 就绪(P·R 行)
t4  本地专家计算: 路由(router gate 常驻复制, 全 E top-k)+ h 头 × S/P × 选中 experts
     → [S/P, h, 256]     (本地 bank = [h·E] 完整布局, 各平台 kernel 零改动)
t5  行内 undispatch all2all: 发/收各 ~18.4 MB → [S/W, 12, 256]
t6  merge_linear + shared experts + mHC(本地, 与现状逐行相同)
     └─ expert GEMM 结束 → 释放本层 slot
```

### 1.5 四不变量(与 (G,P) 选取无关;各一行证明)

| 不变量 | 公式 | MAGI-2 (4,2) 核对 |
|---|---|---|
| 每卡常驻 routed | **H·E/W** experts(=h·E/P) | 12·256/8=384 ✓ |
| 每卡 MoE 计算 | **H·S/W** 头·token(团队间按头组、团队内按 token 二维剖分,恒 1×,零重复) | 3·S/2 ✓ |
| 每卡每层 gather 单向发送 | **(P−1)·R**(R=常驻字节;发=收,双向合计 2(P−1)·R) | 1×720 MiB ✓ |
| 每卡每层激活双向 wire | **4·(G−1)/G·(S/W)·H·d·2B**(dispatch+undispatch 双向;单向发送=其一半) | 4×(3/4)×24.6≈74 MB ✓ |

附加量:bank 瞬态 = **P·R**(=h·E 行);团队列内 gather 输出行序 = 位置序 → 正确 bank 序。
**通信量口径约定**(与建模工具一致):统计报「单向发送(=接收)」与「双向合计」两列;
**耗时按全双工物理模型 = 单向发送量 ÷ 每方向带宽**(若输入带宽为双向聚合实测,则耗时 = 双向 ÷ 带宽,
工具提供口径开关)。
**推论**:内存与计算任何分解下自动均衡;唯一随 (G,P) 变化的是 gather (P−1)·R、
瞬态 P·R、行内消息粒度 (G−1)/G、本地 kernel 组数 h·E → 选型是沿 G 的一维扫描(§2)。

### 1.6 与现有机制的退化关系

- **P=1(G=W,需 H%W==0)**:零 gather、零瞬态、dispatch 退化为全体 all2all
  [S/W,H]→[S,H/W] —— **数学上逐位等于现有原生头并行**(ep_dispatch/ep_slice)。
  例:MAGI-2 SP4=(4,1)、SP12=(12,1)、假设 H=16/W=8=(8,1)。
- **G=1(P=W)**:纯权重 gather、零 token 交换;仅 H 与 W 互质时兜底(§2.3)。
- 现有代码在不整除时的补零(12→16)与复制(CFG2×SP4)被本框架取代。

## 2. 自动选型、约束矩阵与实例表

### 2.1 硬约束过滤器(一票否决)

| # | 约束 | 公式/规则 |
|---|---|---|
| F0 | 整除 | G | gcd(H,W);P=W/G;h·E % P == 0(否则 pad 或改 G) |
| F1 | **kernel 组数上限** | h·E ≤ K_max(**NPU grouped-matmul = 1024**,layers/npu/mh_moe.py:39-44;CUDA 无硬限,取效率区间) |
| F2 | 物理组网 | **G ≤ 每域卡数:行(交换组 all2all)必须落 4 卡 fullmesh 域内**(950PR 实测:all2all 跨域带宽急速下降);**团队(allgather)允许跨域**(跨域 allgather 带宽下降很少)。规范 rank 映射(行=连续段)即天然满足 |
| F3 | HBM 峰值 | 常驻(H·E/W + 非MoE)+ d·P·R + 激活 ≤ 卡容量×(1−余量) |
| F4 | **掩盖带宽门** | B_need = (P−1)·R / T_window ≤ η·B_team(η≈0.5 保守) |

字节代价模型(何时偏离「最大 G」):
`C(G) = a·(G−1)/G + b·(W/G−1)`,a=激活饱和字节(4·(S/W)·H·d·2B),b=R;
`dC/dG ∝ (a − b·W)/G²` → **a < b·W(专家字节占优,如 MAGI-2,60×)→ 最大 G;
a > b·W(未来激活超长/专家极小的模型)→ 字节最优 G*<gcd,需折中**。

### 2.2 选型器伪代码

```
输入: H, E, W, 卡容量M, 每域卡数N(fullmesh 域;行 all2all 须域内), B_team, T_attn(实测), K_max, 权重 α≫β≫γ
1. 若 H % W == 0: 返回 (G=W, P=1) → 走现有原生路径(零新机制)
2. cands = { G | G|gcd(H,W), hE%P==0, h·E ≤ K_max, G ≤ N }
   (空集 → 诊断输出:「该 (H,W) 在本平台不兼容」,附建议 W 列表)
3. 逐候选过 F3(HBM) 与 F4(带宽门)
4. score(G) = α·(P−1)·R/T_attn + β·d·P·R + γ·(G−1)/G·a  → 可行集内取最小 P
5. 输出 (G,P) + ring 深度 d 建议 + 掩盖余量报告
```

### 2.3 实例演算表

| 场景 | 候选(NPU) | 过滤结果 | 结论 |
|---|---|---|---|
| MAGI-2 W=8 | G∈{1,2,4} | F1 淘汰 G=1(hE=3072>1024)、G=2(1536>1024);CUDA 侧 G=2 被 F4(gather 3R≈72 GB/s)淘汰 | **(4,2) 两平台独立推理收敛,唯一且最优** |
| MAGI-2 W=4 | G=4→P=1 | 退化规则 | 现有合格 SP4,零成本 |
| MAGI-2 W=12 | G=12→P=1 | 退化规则 | 每卡 1 头,数字最优雅 |
| MAGI-2 W=16 | G∈{1,2,4}→F1 仅存 G=4(P=4,gather 3R=1080 MiB,B_need≈36 GB/s 待实测) | §2.4 决策表 | (4,4) vs 2×8 副本 |
| 假设 H=16,W=8 | G=8→P=1 | 退化 | 现有路径 |
| 假设 H=6,W=8(NPU) | G∈{1,2}→hE 均 >1024 | 空集 | 诊断:建议 W=4(G=2,P=2,hE=768 ✓)或 W=6/12 |
| 假设 H=7,W=8 | G=1,P=8 | 兜底告警:gather 7R;建议换 W | G=1 仅兜底 |

### 2.4 16 卡正式决策章节(MAGI-2,H=12,E=256,S≈31k)

| 维度 | A:统一 16 卡 (G=4,P=4) | B:2×8 副本 DP2(每副本 (4,2)) | C:CFG2×8(每分支 (4,2)) |
|---|---|---|---|
| 每卡常驻 routed | 12·256/16=192E=12.66 GiB | 384E=25.31 GiB | 25.31 GiB |
| 每卡 bank/ring | P·R=1440 MiB=1.41 GiB | 720 MiB(d=1) | 720 MiB |
| gather/层/卡 | **3R=1080 MiB**,B_need≈36 GB/s | 1R=720 MiB,≈24 GB/s | 720 MiB |
| 每卡 FLOPs | H·S/W=12·S/16=0.75 h·S(单请求) | 1.5 h·S ×2 请求并发 | 1.5 h·S ×2 CFG 分支 |
| 单请求延迟 | 最优(计算最薄) | 计算不减少(每副本仍 8 卡) | 同左 |
| 吞吐 | 1 请求/步 | **2 请求/步** | 2 CFG 分支并行(1 请求) |
| 前置条件 | F4:36 GB/s 须实测通过(A5 HCCS 待标定) | DP 波须整批同步数(现约束) | CFG 分支同步 |

**决策规则**:单请求延迟优先 → A(前提 F4 实测通过);吞吐优先 → B;
A 的 F4 不通过(无法掩盖 3R)→ 退 B/C。B_need 标定脚本见 §6.3。

> 注:上表 routed/shared 为 **bf16 字节口径**(与 §4.1 实例口径一致)。
> HTML 建模工具(`mh_moe_team_grid_modeler.html`)默认场景为 routed=MXFP4、shared=MXFP8:
> 字节按 0.53125/1.03125 B 换算 → W=8 每卡 routed 6.72 GiB(工具实测输出),
> W=16 每卡 routed 3.29 GiB、静态合计 12.06 GiB;工具可切换任意量化复算。

## 3. MHMoE 通用契约、配置面与实施分级

### 3.1 模型契约(仓库内以 MAGI-2 为首个实现;当前无其它 MHMoE 模型)

任何 MHMoE 模型实现以下契约即可接入通用引擎:

1. **声明**:H、E、d;per-head 全专家路由(top-k 于每头完整 E 上打分);
   router gate/expert_bias 为小张量(h·E·d·4B 级)→ **团队内复制常驻**。
2. **注入**:MoE forward 接受团队组(列,allgather)、交换组(行,all2all)、
   定址 bank slot provider(§5)。
3. **原语**:统一使用共享模块 `vllm_omni/diffusion/distributed/mh_moe_team_grid.py`:
   `dispatch_row / undispatch_row / team_allgather / resolve_layout / validate`。
4. **kernel 零改动契约**:计算时本地 bank 恒为「本头组完整 [h·E] 行布局」;
   native/CUDA triton/NPU grouped-matmul/MUSA 均不感知 (G,P)。
   平台差异仅是**传输布局=kernel 布局**(CUDA W13 交织格式,§5.5;NPU 朴素三元组)。
5. **校验归属**:共享校验器(§2)+ 模型侧补充(如 NPU 组上限)。

### 3.2 配置面

```
DiffusionParallelConfig:
  mh_moe_team_size: int = 0        # 0=auto → P=W/gcd(H,W);>0 手动覆盖(P=W/G)
校验(共享):G=W/P 整除 H;h·E%P(或 pad);h·E ≤ K_max;G ≤ 每域卡数(行 all2all 落 fullmesh 域内;团队 allgather 允许跨域);
  HBM 峰值;带宽门告警;attention 约束不变(H_attn % (TP×SP)==0);
  P>1 时:与 DLO/HSDP/量化互斥(一期),forward 上下文强制 no_grad(§5.6)
```

### 3.3 实施分级(已选 a)

- **P=1**:继续走现有 `ep_dispatch/ep_slice` 路径(合格证据零扰动),校验器直接放行;
- **P≥2**:新通用引擎;`mh_moe_team_size>1` 为分界,校验器强制二选一;
- 二期:parity 全绿后评估把 P=1 也并入引擎(统一实现)。

## 4. MAGI-2 (4,2) 实例化与代码落点

### 4.1 实例参数

```
W=8  H=12  E=256  h=3  G=4  P=2  d=256  S≈31k(540p)
团队 g = {rank g, rank g+4};交换组 = {0,1,2,3} / {4,5,6,7}
头组 g = heads[3g..3g+2];团队 0 的 768 行:rank0 持行 0..383(head0 全部+head1 前半),
rank4 持行 384..767(head1 后半+head2 全部) ← 乙式
每卡:常驻 384E=720 MiB/层×36=25.31 GiB;ring(d=1)=1.41 GiB;非MoE 9.82;router 0.03
  → 静态 ≈36.6 GiB,峰值 ≈40 GiB(A5 112 GiB 余量 ~72 GiB)
```

### 4.2 与现有实现的对照(为何是「同构改造」而非重写)

| 现有(native/mh_moe.py:292-303) | 新布局 P=2 分支 |
|---|---|
| ep_group = SP 组(8 卡),head→rank 连续切+补零 | 行组 = {0..3}/{4..5..7}(4 卡),head→rank 按 (g,p) 映射,无补零 |
| dispatch 后 [S_full, 2 头(或补零)] | dispatch 后 [S/2, 3 头](团队内 token 半分) |
| 本地 bank = rank 常驻(整头) | 本地 bank = ring slot(列内 allgather 拼装 768 行) |
| undispatch 还原 | 不变(行组内) |

`split_linear`(全 12 头投影)、`merge_linear`(undispatch 后本地全 12 头)、
shared experts、mHC、attention 全部不动。

### 4.3 代码落点清单

| 文件 | 改动 |
|---|---|
| `diffusion/distributed/mh_moe_team_grid.py`(新) | 网格代数(rank↔(g,p)、行/列组创建与所有权声明)、dispatch_row/undispatch_row、team_allgather、resolve_layout(选型器+校验)、bank slot provider |
| `magi2/parallel.py` | 保留 ep_dispatch(P=1 路径);新增行交换变体(head→(g,p) 映射、含留本地自切片) |
| `magi2/layers/native/mh_moe.py` | forward 新增 P≥2 分支(行 dispatch → 本地 forward(组装 bank) → 行 undispatch);新增「按位置扁平行切」weight/mmap transform(与 ep_slice 并存);router gate/bias 团队内复制加载 |
| `magi2/layers/cuda/mh_moe.py` | W13 owned-bank 直接构建于定址 ring slot(§5.5),防 copy-pack 物化第二份 |
| `magi2/layers/npu/mh_moe.py` | 无需改动(h·E=768 ≤ 1024);确认朴素三元组布局作为传输布局 |
| `diffusion/models/magi2/pipeline_magi2.py` | `_validate_native_topology` 新分支(mh_moe_team_size>1:新约束集、与 DLO/HSDP/量化互斥、`MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY` 沿用);grad 上下文并入 no_grad 条件(diffusion_model_runner.py:952-961) |
| `diffusion/model_loader/*` | mmap plan:团队 rank 只载自己位置段(半份),无「两卡全量物化再丢半」的加载瞬态 |
| `diffusion/worker/diffusion_model_runner.py` | :960 的 no_grad 条件增加「或 mh_moe_team_size>1」 |
| 调度器(新,如 `mh_moe_team_grid.py` 内) | §5 的 gather ring + 流/事件编排 |

## 5. R1 权重 Gather 调度器设计(参数化)

### 5.1 语义定位

「团队级 mini-FSDP」:分片常驻 + 计算前按需重组 + 计算语义不变;与 FSDP2 的区别是
**需求驱动**(每卡只取本头组缺失半份,从唯一 peer;流量 (P−1)·R vs 全局重组 ~7×)。

### 5.2 内存与 slot

```
slot = 完整 bank(P·R 行;MAGI-2 = 768 行 = 1.41 GiB),定址分配、内容跨 step 静态
baseline(t0 模式): 1 个 slot —— gather(k) 在 attention_k 入口发起,
                    GEMM_k 结束后才可能被 gather(k+1) 复用 → 独占
lookahead-1:        2 个 slot 交替(gather(k+1) 在 moe_k 开始时发起)
ring 深度 d 每加深 1 层:+P·R HBM(§1.5);dense 层(0,1,38,39)边界天然 slack,
首个 MoE 层(层2)的 gather 在层 0/1 期间预取
```

### 5.3 时序与事件链

```
t0(attention_k 入口):
  comm_stream.wait_stream(compute_stream)           # 序依赖
  for chunk in 64MiB 分块:                           # 与 Ulysses 交换分时交织
      allgather_into_tensor(slot[i] 第 c 块, 本卡常驻第 c 块, team_group)
  record event E_k on comm_stream
t3(moe 输入前):  compute_stream.wait_event(E_k)
t4 结束:         record release event → slot[i] 下一层复用
跨 step:权重静态 → 同一 ring 无限复用,无需重调度
```

- 分块大小默认 64 MiB(对齐 DLO `--dlo-chunk-size-mb`);
- 固定地址 slot → NCCL/HCCL 复用内部通信缓冲(DLO 先例,backend:2350-2388);
- 首选 `all_gather_into_tensor`(2 卡团队输出行序=位置序=正确 bank 序,零重排)。

### 5.4 通信实现路径

| 平台 | 实现 | 依据/先例 |
|---|---|---|
| NPU(A5,主) | HCCL allgather + 独立 stream + 事件链;eager 执行(NPU 合格路径本为 eager) | ulysses_overlap_npu.py(async 集合通信+事件);HCCL 走 SDMA,可与计算重叠 |
| CUDA | NCCL allgather;可选 CE/symmetric-memory 旁路(SM-free,不与 MoE kernel 抢算力) | ulysses_ce_overlap.py |
| 固定形状 | 每层 gather 形状静态 → CUDA graph 可捕获(graph-safe 事件编排单独验证) | cuda_graph.py:333 stream/event 先例 |

### 5.5 传输布局 = kernel 布局(W13 契约)

- CUDA fused 路径把 W_gate/W_up 重绑进 owned bank [hE, 2I, D]
  (cuda/mh_moe.py:493-523;否则 copy-pack fallback 会每层物化 ~2/3 份副本,调研 §7):
  **让 ring slot 本身就是 owned bank**,常驻半份与取回半份都以 W13 交织格式传输/驻留,
  slot 地址固定 → owned-bank 一次构建、永久有效;expert_bias/router 独立小张量复制。
- NPU/MUSA/native 路径:朴素 W_gate/W_up/W_down 三元组即传输布局(无打包)。

### 5.6 执行上下文

新布局启用时 forward 必须在 `torch.no_grad()` 下(不能 inference_mode):
调度器写 slot、且实现可能重绑参数存储,同 DLO/HSDP 的版本计数器约束
(diffusion_model_runner.py:952-961 条件扩展,调研附录 B.2)。

### 5.7 备选路线 R2:FSDP2 over team(仅记录,不实现)

`fully_shard(moe_mlp, mesh=team_mesh)` 语义上与 R1 同构(分片常驻+算前重组+算后
reshard+prefetch)。四处摩擦决定其仅为备选:①仓库 HSDP wiring(连续段分片组,
parallel_state.py:1108-1132)表达不了跨段团队,且 moe_mlp 现在 ignore 列表;
②加载语义(FSDP2 要求分片前团队内 replicated 同内容,本布局是互补半份);
③FSDP2/DTensor 栈在 NPU 未验证;④缓冲非定址、不可换 CE 传输、CUDA W13 冲突。
公共抽象(§3.1 契约、网格代数、bank 组装)路线无关,R1/R2 可切换。

## 6. 通算掩盖定量模型与实测标定计划

### 6.1 窗口预算模型

```
需求:B_need = (P−1)·R / T_window ≤ η·B_team     (η=0.5 保守系数)
MAGI-2 (4,2):R=720 MiB;T_window ≈ 每层 attention 时长(待 A5 实测)
  A5 新一代 HCCS(参数化 100–200 GB/s):t_gather ≈ 3.6–7.5 ms
  NVSwitch(≥400 GB/s):≈1.8 ms;L20X NV18 对间(~50–75 GB/s):≈9.6–14.4 ms
每层每卡 fabric 总需求(attention 窗口):Ulysses 交换 ~196 MB(动态,t0 突发)
  + gather 720 MiB(静态,分块铺开)→ 时分复用模型,gather 块间让出链路
950PR 域感知口径(工具内置实测表,按 W 自动查表):4 卡 fullmesh 域内 all2all=221 / allgather=200 GB/s;
  **跨域(实测):8卡 all2all 219 / allgather 181;16卡 170/200;32卡 21/149**(GB/s)——
  跨域 all2all 随域数急剧劣化(8卡几乎无损→32卡崩塌),跨域 allgather 全程温和(200→200→149),
  故 **行(交换组)必须落域内(G≤每域卡数);团队(权重 gather)允许跨域**;
  8 卡部署取规范映射:行 {0..3}/{4..7} 域内,团队 {g,g+4} 跨域;
  Ulysses(全体 all2all)跨域对端按实测表 → 对端混合带宽模型 max(同域流量份/221, 跨域流量份/跨域带宽)
```

### 6.2 诚实结论

**掩盖不是被「保证」的,是被「设计+验证」的**:FSDP2/任何异步机制都只提供机会
(异步+预取+大窗口),掩盖是「窗口内流量预算」的经验性质;R1 的价值是把发起点、
分块、缓冲、传输后端全部变成可调度变量,使掩盖从经验变成设计指标。

### 6.3 标定计划(A5)

1. **对间/团队带宽微基准**:2 卡与 4 卡 HCCL allgather,64 MiB 分块,扫 [1..N] 并发流 →
   B_team 实测曲线;
2. **每层 attention 时长 profiling**:540p/272p 各一,SP8 eager,
   逐层记录(现有 profiler mixin);
3. **链路占用时间线**:QKV 突发(~147 MB)与 gather 分块的时分叠加仿真 → 确定
   chunk 间隔参数;
4. **端到端**:8×A5 (4,2) vs 4×A5 (4,1) resident vs 8×A5 CFG2×SP4,
   记录 step 时长、TTFT、峰值 HBM(`_PeakReservedMonitor`)与 gather 暴露占比
   (comm_stream 事件时间差)。

## 7. Determinism / Parity

- 每卡本地计算 = 「本头组完整 bank × 本行 token」,与「每团队 = 1 个虚拟 rank 的
  纯头并行」**逐位同构** → parity 口径:**与 resident SP4(同头组划分)逐层 bit-exact**
  (现仓库已有 SP4 参照与 DLO-vs-resident bit-exact 先例,recipe:281);
- `MAGI2_DETERMINISTIC=1` 兼容(无新增归约,无 atomic 顺序变化);
- token 半分与行交换为精确数据搬运(无算术),不影响数值。

## 8. 与 DLO / HSDP 的组合可行性(仅分析,一期互斥)

| 组合 | 潜在收益 | 冲突点 | 结论 |
|---|---|---|---|
| + DLO | 非 MoE(~9.8 GiB)不常驻,每卡再省 ~8 GiB | DLO 的 mmap plan/hook 假设整层生命周期托管+host 为真源+层用完即弃;与新布局「MoE 半份常驻+自定义 ring」双生命周期叠加;DLO-AG 的 ep_slice transform 语义需重定义 | 一期拒绝(校验显式互斥);二期若做,形态为「非MoE 走 DLO rank-local + MoE 半常驻」,需重构 plan/transform |
| + HSDP | 非 MoE 分片,每卡再省 ~7 GiB | moe_mlp 已在 `_hsdp_ignored_modules`(共存基础好);但 ring slot 在 FSDP2 生命周期外,两套流水叠加;FSDP2-on-NPU 未验证 | 一期拒绝;二期形态「FSDP2 管非 MoE + 自研 ring 管 MoE」,省 ~7 GiB,验证成本高 |

**互斥声明**:`mh_moe_team_size>1` 与 `use_hsdp`、DLO、量化同时在位时校验直接拒绝;
理由:A5 112 GiB 下峰值 ~40 GiB 无组合必要性;组合收益(7–8 GiB)≪ 两套内存生命周期
叠加的复杂度与验证矩阵翻倍。

## 9. 测试与验证矩阵

| 层级 | 内容 | 判据 |
|---|---|---|
| 单元 | 网格代数(rank↔(g,p)、行/列组、选型器);位置切 transform(乙)与 mmap plan;行交换(留自切片)与 bank 行序 | 与手工构造 oracle 一致;F0-F4 过滤行为 |
| 双卡语义 | 1 个团队(2 卡):gather 拼装 bank = 完整 h·E 行序;半份常驻+半份取回 | bit-exact 等于单卡全 bank |
| 4+4 组态 | 两行一列完整交换组态(可用小 H/E 的合成 MHMoE config) | token 无重复无遗漏;输出与 P=1 参照逐位一致 |
| 8 卡 parity | 8×A5 (4,2) vs resident SP4(同头组划分) | **逐层 bit-exact**;`MAGI2_DETERMINISTIC` 兼容 |
| 带宽/掩盖 | §6.3 标定 1-3 | B_need ≤ η·B_team;暴露占比 < 阈值 |
| 端到端 | §6.3 标定 4 | E2E 对比表;峰值 HBM 符合 §4.1 账目 ±10% |
| NPU 合格 | 沿 NPU recipe 流程扩展(272p→540p、eager) | recipe 增补,不宣称未实测结论 |
| 回归 | P=1 路径零改动:现有 SP4/TP4/TP2SP2/HSDP/DLO 合格布局 | 校验放行 + 既有测试全绿 |

## 10. 风险与开放问题

| # | 风险 | 缓解 |
|---|---|---|
| 1 | **A5 团队带宽未标定**(B_need≈24 GB/s @MAGI-2) | §6.3-1 微基准先行;不达标 → chunk 调参/CE 路径/降 d 或换 W(2×8 副本) |
| 2 | HCCS 链路争用(QKV 突发 × gather 分块) | 分块间隔参数化 + 时间线仿真(§6.3-3);行流量天然小 |
| 3 | CUDA W13 owned-bank 兼容 | 传输布局=kernel 布局(§5.5),slot 定址一次构建;回归测试锁住 |
| 4 | h·E % P ≠ 0 的未来模型 | pad 规则(F0)+ 文档明确 |
| 5 | CUDA graph(在线服务) | 形状全静态可捕获;graph-safe 事件编排单列验证;NPU 合格路径 eager 不受影响 |
| 6 | allocator reserved 高于 allocated | 验证矩阵以 `_PeakReservedMonitor` 取证,峰值账目 ±10% 口径 |
| 7 | 行(交换组)跨域 | 选型 F2 强制 **G ≤ 每域卡数**(行 all2all 落 fullmesh 域内);团队 allgather 跨域可接受(950PR 实测:下降很少);跨域带宽为工具占位值,须实测标定 |
| 8 | G=1 兜底场景(gather 7R) | 选型器告警+建议 W 列表(§2.3) |

## 附:与调研报告的对应

调研 §1-8 提供现状与先例证据;本设计 §1-10 给出通用代数、选型、调度、验证与风险。
两份文档中所有数值口径一致(S≈31k、74 MB 激活、720 MiB gather、36.6 GiB 常驻、
~40 GiB 峰值、20 TFLOPs/step/卡)。
