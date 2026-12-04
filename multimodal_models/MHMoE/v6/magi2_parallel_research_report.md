# MAGI-2 Preview 并行部署现状调研报告

> 状态:提案(Proposal)。本文是「MHMoE 团队网格并行」设计提案
> ([magi2_team_grid_mh_moe_design.md](magi2_team_grid_mh_moe_design.md))的配套现状调研。
> 调研基线:vllm-omni 当前工作区(`sand-ai/MAGI-2-preview`,原生 pipeline `Magi2Pipeline`)。
> 所有结论均标注代码出处(file:line),行号以调研时工作区为准。

## 1. 执行摘要

1. MAGI-2 Preview 原生集成采用两条并行轴:**Ulysses 序列并行**(attention/token 轴)与
   **MoE 头并行**(head 轴,非经典 expert-parallel)。合法 world size 为
   **{1(层内 offload), 4, 8}**,4 卡在 L20X 上运行合格,8 卡仅通过配置校验未实测。
2. 现有部署在「头数不整除卡数」时的处理是**补零**:原生 SP8 将 12 个 MoE 头补零到 16,
   每卡 2 槽,其中 rank6/7 持有 33.8 GiB 全零权重且 MoE 阶段零计算——存在真实的
   HBM 浪费与算力空转。
3. 8 卡要装下完整 12 头,现有唯一途径是**权重复制**(CFG2×SP4 / DP2×SP4),
   每卡 768 experts ≈ 50.6 GiB routed 权重。
4. 全仓核实:**目前没有任何模型在 forward 中做 GPU↔GPU 权重搬运**。最接近的先例是
   DLO AllGather(host 源、整层粒度、目的是省 host 内存),与本提案的
   「设备常驻半份 + 团队内取回」语义不同(附录 A)。团队网格布局是**新的并行布局**,
   但大量基础设施可直接复用(§6)。
5. 单位约定:bf16=2 B,fp32=4 B,1 MiB=2^20 B,1 GiB=1024 MiB。

## 2. 模型架构速览

配置定义于 `vllm_omni/diffusion/models/magi2/configuration_magi2.py`:

| 项 | 值 | 出处 |
|---|---|---|
| 层数 | 40(dense MLP 层 0,1,38,39;MoE 层 2..37 共 36 层) | :52, :60, :39 |
| hidden_size / head_dim | 3072 / 128 → **24 个 Q 头、24 个 KV 头** | :54-55, :68-81 |
| mHC | 4 streams(virtual width 12288),必选 | :21-25, :65 |
| MHMoE | **12 头 × 256 experts**,top-k 6,sigmoid 路由,expert_intermediate 1280 | :29-39 |
| MoE 头维 d_head | 3072/12 = 256 | native/mh_moe.py:182 |
| 单 expert 权重 | (256×1280)×3 矩阵 × 2 B = 1,966,080 B = **1.875 MiB** | native/mh_moe.py:192-201 |
| 全模型 routed 专家 | 12×256=3072 experts/层 = 5.63 GiB;×36 = **202.5 GiB** | — |
| 全模型 transformer | ≈ **212 GiB**(routed 202.5 + 非MoE 9.8) | pipeline_magi2.py:594-607 注释「212-GiB」 |
| 输出契约 | 10 s / 125 帧 / 12.5 fps;272p(448×256)与 540p(896×512) | pipeline_magi2.py:83-86;configuration_magi2.py:104-116 |

序列长度(540p,几何推导,精确值由 pipeline 实测钉死):video latent 56×32=1792 空间位置
× (125−1)/8+1 ≈ 17 latent 帧 ≈ 30,464 token;audio 10 s×25 fps = 250 token;text 数百
→ **S ≈ 31k**,SP8 下每卡 S/8 ≈ 3.9k。

## 3. 并行部署参数全表

校验核心:`_validate_native_topology`(pipeline_magi2.py:249-370)。world 必须等于
DP×CFG×TP×SP(:306-330)且属于 {1, 4, 8}(:362-370,越界需
`MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY=1`)。

| 参数(CLI → 字段) | MAGI-2 允许值 | 证据 |
|---|---|---|
| `--num-gpus` | 1(层内)/ 4(合格)/ 8(仅配置校验) | entrypoints/cli/serve.py:664-670;diffusion/data.py:1080,1584-1590 |
| `--tensor-parallel-size` | 1/2/4(**8 非法**:12 MoE 头 % 8 ≠ 0;须整除 hidden 3072、dense FFN 8192、12 头、1280) | pipeline_magi2.py:292-304;user_guide/diffusion/parallelism/tensor_parallel.md:113-116 |
| `--ulysses-degree`(=`sequence_parallel_size`) | 两者必须相等;**24 Q/KV 头 % (TP×SP) == 0**;SP4 合格 / SP8「兼容」 | pipeline_magi2.py:278-291;recipe L20X:129,219 |
| `--ring-degree` / `--allgather-degree` | 必须为 1(不支持 Ring/AllGather-KV attention) | pipeline_magi2.py:252-259 |
| `--ulysses-mode` / `--ulysses-a2a-backend` / `--ulysses-overlap-chunks` | strict/advanced_uaa;auto/nccl/copy_engine;≥0 | serve.py:848-882;data.py:321-361 |
| `--cfg-parallel-size` | 仅 1/2(恰好两条 CFG 分支);CFG2×SP2@4卡、CFG2×SP4@8卡;**CFG×DP 拒绝** | pipeline_magi2.py:276-277,338-339;recipe:223 |
| `--pipeline-parallel-size` | 必须为 1 | pipeline_magi2.py:252-259 |
| `--data-parallel-size` | >1 必须 DLO 且 TP=1;请求波须整批同步数 | pipeline_magi2.py:342-345;recipe:230-231 |
| `--enable-expert-parallel` | **拒绝**(MAGI-2 切的是 head 轴不是 expert 轴) | pipeline_magi2.py:260-261 |
| `--text-encoder-tp-size` | ≤8(Qwen3.5 4 KV 头) | serve.py:1339-1346;test_pipeline_magi2.py:384-385 |
| `--vae-patch-parallel-size` / `--vae-parallel-mode` | 1 或全 worker;tile | pipeline_magi2.py:332-336;recipe:224 |
| `--use-hsdp` / `--hsdp-shard-size` / `--hsdp-replicate-size` / `--hsdp-data-parallel` | HSDP4+SP4;replicate×shard=world;与 TP/PP/EP/DLO/层内 offload 互斥 | pipeline_magi2.py:324-325,340-341;user_guide/.../hsdp.md:151-156 |
| `--enable-cpu-offload` | 仅与层内 offload 同用;单独拒绝(整模型单卡放不下) | pipeline_magi2.py:311-317 |
| `--enable-layerwise-offload` | 仅单 worker | pipeline_magi2.py:318-323 |
| `--enable-distributed-layerwise-offload` + `--dlo-use-allgather / --dlo-no-use-allgather` | DLO AllGather 需 **DP>1 且 TP=1**;**SP-only DLO 必须关 AllGather**(SP 各卡头切片不同,gather 拼出错位布局) | pipeline_magi2.py:346-353;recipe:221,232 |
| `--dlo-resident-layers` / `--dlo-chunk-size-mb` | ≥0 / 默认 64 MiB | serve.py:1245-1257 |
| `--diffusion-offload-config` / `--enable-submodule-offload` | 现代化 offload JSON / 子模块粒度 | data.py:1100;serve.py:1214-1223 |
| 环境开关 | `MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY`、`MAGI2_DETERMINISTIC`、`MAGI2_FLASH_ATTN_VERSION=2/3/4`、`MAGI2_ROUTER_BIAS_SOURCE` | pipeline_magi2.py:355-370,563-575;layers/cuda/attention_ops.py:26-33 |

## 4. 合格拓扑清单与各 rank 持有物

### 4.1 现有布局的权重语义(parallel.py:11-19 模块注释)

- **Ulysses SP**:attention 前后做 token×head all2all;每卡持 1/8(或 1/4)序列 × 全部 24 头。
- **MoE 头并行**:`ep_dispatch/ep_undispatch`(parallel.py:294-368)把
  [S_local, 12头] 换成 [S_full, local_heads];TP>1 时 MoE 头走 TP 轴且无 token 交换
  (native/mh_moe.py:274-285)。
- 头切片:`ep_slice`(native/mh_moe.py:227-250)按 (head,expert) 扁平**连续行切**,
  `local_flatten_num_experts = local_num_heads × num_experts`(:185-190)——
  **只支持整头持有,不支持 expert 维切分**。
- 不整除时补零:`padded_num_heads = ceil(12/world)×world`(:185-186);
  `has_real_moe_heads`(:190)为假的 rank 走零输出(:284, :298)。

### 4.2 1 卡

普通层内 offload + 辅助组件 CPU staging(recipe L20X:154-177;pipeline_magi2.py:450-492、
521-530)。

### 4.3 4 卡(L20X 实测合格,recipe:41-47, 217-232, 277-284)

| 布局 | 每 rank 持有 | 备注 |
|---|---|---|
| **resident SP4(推荐默认)** | 1/4 序列 × 24 头;**3 个 MoE 头(768 experts)** | 与参考实现对齐的默认 |
| TP4 / TP2SP2 | 权重按列/行切;MoE 头走 TP 轴(3 头/rank) | 4 rank 正确性覆盖 |
| CFG2×SP2 | 每 CFG 分支一组 SP2 | |
| HSDP4+SP4 | 非 MoE 参数 FSDP2 分片;moe_mlp 保持 rank-local | 见附录 B |
| **rank-local DLO SP4** | 常驻仅 ~2 个层槽(≈11.5 GiB)+激活 | **唯一 100 步 540p 全质量合格 profile**;输出与 resident SP4 逐位一致 |
| DLO DP4 / DP2SP2(AllGather) | host 分片 1/N;并发吞吐 | 有限步数覆盖 |
| TurboVAE PP4 / Cache-DiT | VAE tile / 近似缓存 | PP4 与常驻解码逐位一致 |

### 4.4 8 卡(仅配置校验,recipe:85-88)

- **SP8**:attention 均衡(每卡 3 头);MoE 补零到 16 → 前 6 卡各持 2 头(512 slots),
  **rank6/7 持 512 slots 全零且 MoE 零计算**。
- **CFG2×SP4**(权重复制,每卡 768 experts)。
- DP 变体需 DLO。

## 5. 硬件平台矩阵

| 平台 | 证据 | 状态 |
|---|---|---|
| NVIDIA CUDA | recipes/SandAI/MAGI-2-preview-L20X.md:4×L20X 140 GiB,NV18 全互联;FA3(Hopper 默认)/FA4(Blackwell)/FA2(早期) | **唯一运行合格平台**;8 卡拓扑未实测;无 H100/H200/B200 声明 |
| Ascend NPU | recipes/SandAI/MAGI-2-preview-NPU.md:4×112 GiB,A5 SKU,CANN 9.1.0,torch_npu 2.10.0.post4;合格仅 TP1/SP4 eager 272p,`--stage-overrides '{"0":{"pin_cpu_memory":false}}'`;HSDP/DLO/其他并行/540p/graph 均「not qualified」 | 支持,限制多;`layers/npu/`、tests/.../test_npu_*.py |
| MUSA(摩尔线程) | `layers/musa/`、MTT S5000 安装文档、test_musa_* | kernel 级支持 |
| Intel XPU / ROCm | test_mh_moe_routing.py:148,304 组件级硬件测试 | 组件级 |

NPU MoE kernel 约束:`npu_moe_init_routing_v2 + npu_grouped_matmul`,
**本地扁平专家组数 ≤ 1024**(layers/npu/mh_moe.py:39-44)——
本地 h·E ≤ 1024 是 NPU 上的硬约束(对头组划分 G 有下界要求,见设计文档 §2)。

## 6. 内存 / 通信 / FLOPs 账目(S ≈ 31k @540p,bf16)

### 6.1 每 40 层权重分解(自下而上,与 212 GiB 交叉验证)

| 子模块 | 单层大小 | 层数 | 小计 |
|---|---|---|---|
| Attention 普通层(linear_g 24 + linear_qkv 9216 + linear_proj 3072)×3072(modeling_magi2.py:72-96) | 72.1 MiB | 36 | 2,598 MiB |
| Attention 多模态层(nm=3) | 216.4 MiB | 4 | 866 MiB |
| Dense MLP(4,1,38,39,nm=3;intermediate 8192,:215) | 431.5 MiB | 4 | 1,726 MiB |
| MoE 层非 routed 部分(split 17.9 + merge 17.9 + shared fc1 15.0 + fc2 7.5 + modality-shared fc1 44.9 + fc2 22.5;modeling_magi2.py:252-308) | 125.8 MiB | 36 | 4,527 MiB |
| mHC(phi_fused fp32 ×2 + norm 等,:455-497) | ~2.5 MiB | 40 | ~97 MiB |
| Pre/Post adapter(fp32;text_embedder 5120×12288×4B 为大头,:344-437) | ~258 MB | 1 | ~246 MiB |
| Norms/sinks/bias | <15 KB/层 | 40 | <1 MiB |
| **非 MoE 合计** | | | **≈ 9.82 GiB** |
| Router gate fp32([12,256,256])+ expert_bias | 3.0 MiB | 36 | 0.11 GiB |
| **验证**:202.5 + 9.82 + 0.11 ≈ 212.4 GiB ≈ 代码注释 212 GiB ✓ | | | |

### 6.2 各布局每卡占用(常驻口径;非 MoE 在 SP 模式全量复制)

| 布局 | routed | 非 MoE | router | ring | 合计 | 备注 |
|---|---|---|---|---|---|---|
| resident SP4(合格默认) | 50.63 GiB(768E/层) | 9.82 | 0.03 | — | **60.5 GiB** | |
| 原生 SP8 loaded(rank0-5) | 33.75 GiB(512 slots/层) | 9.82 | 0.02 | — | **43.6 GiB** | rank6/7 同额但 routed 全零(33.75 GiB 纯浪费)+ MoE 空转 |
| 复制方案(CFG2×SP4) | 50.63 GiB | 9.82 | 0.03 | — | **60.5 GiB** | 权重复制 |
| **团队网格 (G=4,P=2)【设计提案】** | **25.31 GiB(384E/层)** | 9.82 | 0.03 | 1.41(d=1) | **≈36.6 GiB**(峰值 ~40,含激活) | 8 卡均衡参与,详见设计文档 |

### 6.3 每层每卡通信(wire 口径)

| 项 | 量 | 性质 |
|---|---|---|
| Ulysses QKV 交换(scatter_heads_gather_seqlen/逆;attention.py:77-103) | 发 73.7 + 收 73.7 MB(QKV)+ 输出 24.6+24.6 → **≈196 MB** | 动态,继承自 SP8,不随新布局变化 |
| MoE 行内 dispatch/undispatch(新布局) | 发/收各 18.4 MB ×2 次 → **≈74 MB** | 动态 |
| MoE 团队内权重 gather(新布局) | **720 MiB/层/卡**(=384 experts 份) | **静态**(跨 denoise step 不变)→ 可预取 |
| FLOPs(新布局) | 3 头 × S/2 × top6 × 1.966 MFLOP ≈ 549 GFLOP/层 → **≈20 TFLOPs/step/卡** | 恒 1× 总量,8 卡均衡 |

掩盖窗口:`t_gather = 720 MiB / B_team`;按带宽分档:
NVSwitch(≥400 GB/s)≈1.8 ms;A5 新一代 HCCS(参数化 100–200 GB/s)≈3.6–7.5 ms;
L20X NV18 对间(~50–75 GB/s)≈9.6–14.4 ms。窗口预算与实测标定计划见设计文档 §6。

## 7. 可复用基础设施清单

| 设施 | 位置 | 对新布局的用途 |
|---|---|---|
| token×head all2all 原语 | magi2/parallel.py:294-368(`ep_dispatch/ep_undispatch`)、:204-291(Ulysses) | 行交换的形态模板(改 head→rank 映射) |
| 权重切片框架 | native/mh_moe.py:227-250(`ep_slice`)+ `_EP_SHARDED_SUFFIXES`(modeling_magi2.py:683-690) | 扩展出「按团队位置的扁平行切」transform |
| DLO 双缓冲/流/事件编排 | offloader/distributed_layerwise_backend.py:656-744(copy/comm stream + 64 MiB chunk 流水)、:2267-2310(双 slot)、:2350-2388(**固定地址输入缓冲使 NCCL/HCCL 复用内部通信缓冲**) | 团队 gather 调度器的直接模板 |
| 无 SM 的 CE 传输 | diffusion/attention/parallel/ulysses_ce_overlap.py(对称内存 + `cudaMemcpy2DAsync` + cuStreamWrite/WaitValue) | CUDA 上 gather 的旁路传输选项 |
| NPU 异步集合通信 | diffusion/distributed/.../ulysses_overlap_npu.py(async all2all + 事件重叠) | A5 上 HCCL gather + 事件链先例 |
| 集合通信工具 | diffusion/distributed/group_coordinator.py:201-223(all_gather)、:406-510(async broadcast/isend-irecv dict)、comm.py:279-327(RingComm/batch_isend_irecv) | 团队/交换组进程组与传输实现 |
| 已初始化的组 | diffusion/distributed/parallel_state.py(TP/SP/DP/FS 组创建;注意 HSDP 分片组按**连续 rank 段**构造,:1108-1132) | 新布局需新建「行组/列组」并声明所有权 |
| 内存监控 | pipeline_magi2.py:125-149(`_PeakReservedMonitor`) | 验证矩阵的峰值取证 |

## 8. 8/16 卡的整除约束(结论)

- attention 侧:**24 Q/KV 头 % (TP×SP) == 0** → SP16、TP2×SP8(均 16)非法;
  合法 Ulysses 度数 ∈ {1,2,3,4,6,8,12,24} 的因子组合。
- MoE 侧:12 头 → 原生仅 {1,2,3,4,6,12} 卡整除;8 卡需补零、16 卡需复制——
  这正是团队网格框架要消除的限制(G|H、G|W 即可,见设计文档 §1-2)。
- 16 卡定量决策表((4,4) 统一 vs 2×8 副本 vs CFG2×8)见设计文档 §2.4。

## 9. 结论

1. 现状在 8 卡上有明确的改进空间:原生 SP8 的补零(2/8 卡空转 + 72 GiB 零权重)与
   复制方案的权重复制(每卡多 ~25 GiB)。
2. 新布局不与任何现有机制重复:运行时 GPU↔GPU 权重搬运全仓不存在;DLO AllGather
   (附录 A)与 HSDP(附录 B)是最近的两条先例,均可在实现上参考、语义上区分。
3. 复用面广:交换原语、切片框架、DLO 流水线模板、CE/NPU 传输先例、组协调器。

## 附录 A:DLO(Distributed Layerwise Offload)机制

**一句话**:transformer 不常驻 GPU;以层为单位从 host 流式搬运,算完即弃,双缓冲流水。

- 模式 1 **rank-local**(无 AllGather):每卡 host 持自己完整的一份权重(MAGI-2 SP 下
  = 本卡 head 切片),纯 H2D 流入 2 个共享 slot。mmap 时同节点多进程共享 checkpoint 物理页。
- 模式 2 **AllGather**:每卡 host 只存该层权重的 1/N(N=DP 组;DP=1 时用 SP 组);
  计算层 N 时各卡 H2D 自己的分片 → comm stream 上 `all_gather_into_tensor` 重组完整层
  (backend:703-744);64 MiB chunk 流水(H2D 块 c+1 与 AllGather 块 c 重叠)。
  全组 host 总占用 ≈ 1 份模型。
- MAGI-2 特殊:`ep_slice` 作为 mmap transform 在 DP 分片**之前**应用
  (test_native_dlo_allgather.py:196-204);**SP-only DLO 禁用 AllGather**
  (SP 各卡 head 切片不同,gather 会拼出错位布局,pipeline_magi2.py:346-353)。
- 实测:DLO SP4 rank-local 是唯一 100 步 540p 全质量合格 profile
  (540p T2VA 100 步 563.9 s,输出与 resident SP4 逐位一致)。
- 与本提案的区别:DLO 每层经 **PCIe** 搬整层(host 为真源、层用完即弃);
  本提案 routed 权重**常驻 GPU 一半**,只经卡间高速互联取回缺失半份(静态可预取)。
  DLO 的 chunk 化集合通信、固定地址缓冲、流/事件链是本提案调度器的直接实现模板。

## 附录 B:HSDP / FSDP2 机制与 hook 调用链

**FSDP2**(Fully Sharded Data Parallel v2):PyTorch 函数式 API
`fully_shard(module, mesh, ...)`,逐模块安装 forward 前后 hook,按模块粒度管理
参数分片/allgather/释放(源码 `torch/distributed/fsdp/_fully_shard/`)。
**HSDP** = FSDP2 的「分片+复制」混合组网(mesh=(replicate, shard)),
不是另一个引擎(docs/design/feature/hsdp.md:20;本仓直接调用 fully_shard,
diffusion/distributed/hsdp.py:12-16、:291、:301)。

### B.1 注册链(加载期)

```
diffusion_worker.py:629(fully_shard_degree=hsdp_shard_size)
 → parallel_state.py:1108-1132(建 _FS 分片组=连续 rank 段 + _HSDP_REPLICATE 组)
 → diffusers_loader.py:722 load_model → :2117-2120 对每个最外层 DiT 调 apply_hsdp_to_model
    (或 meta 路径 _load_model_with_pre_sharded_hsdp :1534,边流式加载边逐模块 shard)
 → hsdp.py:101-141 apply_hsdp_to_model
    ├─ prepare_hsdp_shard_context(:144):_create_hsdp_mesh(:58-98, init_device_mesh
    │   (replicate, shard));收集模型 _hsdp_ignored_modules → ignored_params
    └─ shard_model(:309-350):reversed 遍历(子先父后)
        ├─ shard_hsdp_module(:284)→ fully_shard(module)  ★ hook 在此安装
        └─ finalize_hsdp_root(:296)→ fully_shard(根) + register_fsdp_forward_method
           (模型声明的 _hsdp_forward_methods,如 cosmos3:191 "encode_und_kv")
```

MAGI-2 的声明(modeling_magi2.py:675-706):`_hsdp_shard_conditions=[_is_magi2_transformer_layer]`
(40 层单元)、`_hsdp_ignored_modules=[36 个 moe_mlp]`——**MoE expert 权重不参与 FSDP 分片**
(各 SP rank head 切片内容不同,违反 FSDP2「分片前组内 replicated」假设,
gather 会拼出乱序混合体),保持 rank-local 常驻。因此 MAGI-2 的 HSDP 每层只聚合
非 MoE 参数(~0.25 GiB/层),只省 ~7 GiB/卡(95% 权重 FSDP2 管不到)。

### B.2 触发链(运行期)

```
execute_model(diffusion_model_runner.py:1117) → _execute_request_list(:925)
 → :952-961 选 grad 上下文:use_hsdp/DLO → torch.no_grad();否则 inference_mode()
 → pipeline → layers[k](...) → nn.Module hook 分发
    ├─ FSDP2 PreForwardHook:wait/发起本单元 allgather(专用通信流)→ 参数存储重绑
    ├─ layer.forward(moe_mlp 参数在 ignored 列表,不经此通道)
    └─ FSDP2 PostForwardHook:释放 unshard 存储(reshard_after_forward=True,hsdp.py:47/276)
```

`no_grad vs inference_mode` 的原因(diffusion_model_runner.py:952-954、1133-1136):
FSDP2 在首次 forward 懒分配 unshard flat 缓冲——在 `inference_mode` 作用域内创建的
是 inference tensor,**不跟踪版本计数器**,而 FSDP2 的 pre-forward hook 需要访问
`._version`(兼顾训练场景的正确性检查)→ 冲突;`no_grad` 下普通张量版本计数保留。
**通用规律:任何在 forward 中改参数存储的机制(DLO 的 set_tensor_storage、本提案的
ring bank)都不能与 inference_mode 共存**,故新布局启用时必须并入 :960 的 no_grad 条件。

### B.3 与本提案的关系(要点)

HSDP = 「全局重组」:N 卡全组 allgather 出**相同**完整参数集,拓扑无关、不知道谁需要什么;
本提案 = 「需求驱动最小重组」:团队互补内容、只从唯一 peer 取缺失半份,流量 (P−1)·R
vs HSDP 硬套 MoE 的 ~7×。`fully_shard` over team 语义上与本提案同构(备选实现路线 R2,
见设计文档 §5.7),但存在四处摩擦:仓库 wiring(连续段分片组表达不了跨段 pair)、
加载语义(replica 假设)、NPU FSDP2 未验证、CUDA W13 owned-bank 冲突。
