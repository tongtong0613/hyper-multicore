# Ulysses 上下文并行注意力

`UlyssesAttention` 实现 FSDPTurbo 普通 `full_attention` 路径的等长分片。每个 rank 输入本地序列的 Q/K/V，输出本地序列所有头的注意力结果。组件无训练参数，投影、RoPE 和输出投影由模型完成。

## 两种调用方式

```python
from hyper_multicore import UlyssesAttention

# q/k/v 已完成投影，group 是模型的 Ulysses ProcessGroup。
output = UlyssesAttention()(q, k, v, group=group)
```

默认通过 PyTorch 的 `all_to_all_single` 交换数据，NPU 使用 HCCL 进程组。传入 `group=None` 执行单卡 attention。输入格式为 `[B,H,S_local,D]`，输出格式为 FSDPTurbo 所用的 `[B,S_local,H,Dv]`。

在 NPU 上也可以用 HyperMulticore 的 SHMEM 传输。先设置当前 NPU 并初始化 HCCL 进程组。各 rank 以相同参数进入上下文，复用同一块对称内存完成多轮前向和反向。

```python
# 每卡接收的 head 数和发送的序列长度在交换后互相抵消。
# 同时覆盖 GQA 可能的展开及 Dv 与 D 不同的情况。
capacity = q.shape[0] * q.shape[1] * q.shape[2] * max(q.shape[3], v.shape[3])
with UlyssesAttention.with_shmem(group, max_local_elements=capacity, dtype=q.dtype) as attention:
    output = attention(q, k, v)
    loss = loss_fn(output)
    loss.backward()
```

SHMEM 以 Ulysses 组作为 Root。若同时开启 MegaMoE，已有 Root 的成员和顺序必须与该组一致。上下文须覆盖所有使用该工作区的反向或重算。各 rank 串行、以相同顺序提交调用，输入的形状、dtype 和需要梯度的分支需一致。工作区的容量单位为张量元素个数。

## 通信与计算

1. 本卡将每个输入张量沿头维切成 U 份，按目的 rank 打包。接收时按源 rank 顺序沿序列维拼接，形成全序列、本卡头分片。例如 U=2 时，`[B,8,1024,D]` 变为 `[B,4,2048,D]`。
2. Q/K/V 分别交换一次，然后在完整序列上计算 attention。每个查询头的 softmax 能访问它原本可见的全部 token。默认使用 PyTorch SDPA。自定义 `attention_fn` 须接受同样的 `attn_mask/is_causal/dropout_p/scale` 关键字并返回 BHSD 张量。
3. 输出沿序列维切分，交换一次后按头维拼回。在上例中，每卡最终得到 `[B,1024,8,Dv]`。
4. AllToAll 是数据的重新排列，反向交换时调换切分轴和拼接轴。因此先传回 dO，再在各自的头分片上计算 attention 梯度，最后将 dQ、dK、dV 送回各自的序列分片。GQA 的重复头通过自动微分将梯度累加到原始 KV 头。

默认 `serial` 路径的 SHMEM 后端对每个目标 rank 保留一个发送槽。各卡先发布本地数据并同步，再从各源卡对应的槽执行 GET。本轮读取完成后再次同步，下一次交换才能覆盖这些槽。两端都使用普通 Torch 张量接收结果，attention 的反向保存值不引用重复使用的对称内存。

## 适用范围

- 全序列按组内 rank 顺序等长连续切分，查询头数能被 U 和 KV 头数整除。KV 头可被 U 整除时，先交换紧凑 KV，在目的 rank 展开；否则发送前展开。
- 默认 `is_causal=True`、`dropout_p=0`。显式 mask 应传 `is_causal=False`，使用已按全局位置构造、所有头共享的 `[S,S]` 或可广播的 `[B,1,S,S]`、`[B,1,1,S]`。默认因果路径无需构建完整稠密 mask。
- padding、打包样本边界和局部 mask 到全局 mask 的转换由调用方处理。本接口支持普通自注意力，尚未接入 FSDPTurbo 的模型配置。

## 验证

从 fork 仓根目录运行。示例比较每个 rank 的输出和 dQ/dK/dV，参考值来自完整序列上的 attention 及全局损失。HCCL 和 SHMEM 使用相同 BF16 输入。SHMEM 测试需要先激活与本机 CANN、PyTorch 匹配的 HyperMulticore 原生制品。

```bash
# CPU，两进程
python -m torch.distributed.run --standalone --nproc-per-node=2 -m examples.ulysses_attention_minimal --transport gloo

# Ascend，两卡
export ASCEND_RT_VISIBLE_DEVICES=0,1
torchrun --standalone --nproc-per-node=2 -m examples.ulysses_attention_minimal --transport hccl
torchrun --standalone --nproc-per-node=2 -m examples.ulysses_attention_minimal --transport shmem
```

## 双卡性能基线

用同样的 BF16 输入和 SDPA 后端，分别测 HCCL 和 SHMEM 的普通多头 Ulysses。下面的默认形状是全局序列 4096、16 个头、头维 128、batch 为 1，可用 `--sequence-length`、`--heads`、`--head-dim` 和 `--batch-size` 改成目标模型的形状。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
torchrun --standalone --nproc-per-node=2 -m examples.benchmark_ulysses --transport hccl
torchrun --standalone --nproc-per-node=2 -m examples.benchmark_ulysses --transport shmem
```

每组预热 5 轮、测量 20 轮。每轮从调用 attention 到反向完成计时，包含张量重排、交换、注意力计算和训练梯度。工作区分配、轮间对齐和统计位于计时区外。先取同一轮最慢 rank 的时间，再计算 P50 和 P90。两组均按顺序执行通信和注意力，可作为后续分头流水的性能对照。

## 对比分头执行、双流掩盖和设备融合

同一个组件、正确性示例和 benchmark 均接受 `schedule`。示例通过 `--schedule` 选择。新增模式面向等长分片、因果 MHA、dropout 为 0 的训练。

| schedule | 前向与反向 | 对比目的 |
| --- | --- | --- |
| `serial` | 整组头交换和 SDPA | 普通 HCCL 或 SHMEM 基线 |
| `split` | 每个目的 rank 的头再分成相同数量的块，各块在同一条流上交换并调用 SDPA | 对照同一传输的 `serial`，测分块的净成本 |
| `overlap` | 与 `split` 相同的分块、交换和 SDPA。在独立 NPU 通信流上交换下一块，在调用流上执行已就绪块的前向或梯度 | 对照相同 `--waves` 的 `split`，测双流调度的净收益。实际重叠区间看 NPU 时间线 |
| `megakernel` | 每个 rank 在前向用两个通信 MegaKernel 分别交换 Q/K/V 和输出；反向用两个分别交换 dO 和 dQ/dK/dV。两者之间使用与基线相同的 SDPA | 在相同计算形状下测量端到端收益 |
| `megakernel_pingpong` | 四次交换按轮次交替使用两块对称缓冲区，只等待对端数据发布 | 对照单缓冲 `megakernel` 测量入口握手成本，按同一 HCCL 门槛验收 |
| `aiv_reference` | 旧版单次 launch 用向量核完成通信及注意力数学 | 复现旧结果，只建议用小序列研究数值 |

`split` 和 `overlap` 默认两块，H 须能被 `组大小 × waves` 整除。两种调度均先提交各波的输入交换与计算，再依次回传结果。反向按固定的块顺序交换 dO 并计算局部梯度，再回传 dQ/dK/dV。输入就绪、计算完成和缓冲区复用分别按流依赖及 SHMEM 同步规则处理。以 H=16、两卡、两块为例，第一块包含头 0–3、8–11，第二块包含头 4–7、12–15。每个头均覆盖全长序列。[分块调度和自动微分](../hyper_multicore/modules/ulysses_attention/waves.py)

`megakernel` 用于双卡 ascend950，要求两卡 MTE 可达，输入为相同形状的基础格式 BF16，D 取 16、32、64 或 128。两卡在各自打开工作区的流上按相同顺序提交调用。内核将每个端口的头分为序列块，使用运行时的 `RunWorkerQueue` 在 16 个 AIV block 上分配独立的搬运任务。每个 block 先等对端进入本轮，再发布这轮要发给对端的半份数据。本卡半份直接写入输出。对端发布完成后，block 把对端半份直接读入最终位置。就绪标记分轮次，工作区仅保存通信数据，SDPA 保存的激活拥有独立存储。通信和整组 SDPA 按流顺序执行。[交换内核](../hyper_multicore/ops/hyper_ulysses_attention/op_kernel/layout_exchange.h) · [前向与梯度交换](../hyper_multicore/modules/ulysses_attention/exchange.py)

同步本次源码后，在已激活 CANN 和 PyTorch 的 Linux 环境重编原生内核与 Torch 绑定。下面的命令只运行双卡 4096 验收。

双卡 4096 验收在两个 rank 上共用相同的 Q/K/V 和上游梯度。先按 BF16 的绝对误差 0.002、相对误差 0.016 对比输出及三项梯度，再交替进行三轮 HCCL 和通信 MegaKernel 的完整训练计时。每组预热 5 次并计时 20 次，每次取两卡耗时最大值。三轮 P50 和 P90 均须快过当轮 HCCL，且每轮 P90 小于 1.509 ms。最后更换输入顺序与梯度复核工作区复用。耗时差包含布局搬运、启动和同步，单独归因需要设备时间线。[验收脚本](../examples/accept_ulysses.py)

```bash
bash hyper_multicore/build.sh --soc-list ascend950 --jobs 16 &&
source ./build/native/payload/hyper_multicore/lib/set_env.bash &&
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 -m examples.accept_ulysses
```

单独运行某组时，例如 `torchrun --standalone --nproc-per-node=2 -m examples.benchmark_ulysses --transport shmem --schedule overlap --waves 2`。比较脚本可接受相同的 benchmark 形状和迭代参数，例如 `bash examples/compare_ulysses.sh --sequence-length 512 --warmup 2 --iterations 5`。

验收脚本还会预先交换本卡头分片实际对应的 Q/K/V 和 dO，保留基线传给 SDPA 的布局，仅计时一次完整 SDPA 前反向，报告其 P50。两条端到端路径各自减去这一对照，可估计通信、布局及调度在关键路径上的合计成本。单独估计的中位数相减会受到测量抖动影响。

用 `--schedule megakernel_pingpong` 验收双缓冲版本。工作区按固定容量划分两块，按交换轮次交替使用。上一轮完成前，本卡已经观察到对端发布上一轮数据。同一条流按序执行，因此对端此时已经读完上上轮占用的缓冲区，本卡可以直接复用它。在双卡 4096 的示例中，每卡增加约 12 MiB 的对称内存。验收最后还会让两个不同形状的前向共用工作区，倒序反传，检查输出和三项梯度。加 `--profile-dir ./ulysses-trace` 可在计时结束后采集两卡的 HCCL 与所选 MegaKernel 路径，时间线以 `ulysses/<路径>/forward` 和 `backward` 标记 CPU 提交区间。

### 设备侧通算掩盖的接入边界

`megakernel_pingpong` 可作为保留原生 FlashAttention 的串行通信对照。当前每个交换 kernel 的 worker 队列只包含该次交换的搬运 tile。Python 在整组 Q/K/V 的交换之后提交 SDPA，反向也要等整组 dO 到齐。两块邮箱解决跨轮存储复用，这个调用链仍然要求四次交换分别排在注意力计算之前或之后。[交换的调用顺序](../hyper_multicore/modules/ulysses_attention/exchange.py) · [搬运队列](../hyper_multicore/ops/hyper_ulysses_attention/op_kernel/layout_exchange.h)

设备侧通算掩盖需要给 Ulysses 增加按头组编排的训练后端。以双卡 16 头为例，每卡拥有 8 个头，可先按 4+4 拆分。每组均保留 4096 个 token 的完整因果注意力。两卡发布到同一组的有效数据全部可读后，就可以执行该组计算。前向每组依次收 Q/K/V、算 FlashAttention、回传 O；反向每组依次收 dO、读取该次前向保存的状态、算 FlashAttentionGrad、回传 dQ/dK/dV。不同组之间允许通信 worker 为下一组搬运，同时计算 worker 处理已经就绪的组。邮箱复用还需等待对端读完对应的数据。[框架执行模型](architecture.md) · [设备队列和依赖事件](../hyper_multicore/ops/runtime/worker_kernel.h)

主机端可以生成两组头的前反向 RuntimeConfig，包括每个 worker 的任务队列、各组完成事件和发布计数。计算 worker 按一个 Cube 配两个 Vector 参与同一头组，独立的 Vector worker 负责跨卡搬运。并发配置允许第二组的输入交换在第一组计算期间执行。串行对照为第二组加入第一组回传完成的依赖，保持两组的任务量与核分配一致。当前训练入口仍运行原有后端，上述计划可以在 CPU 上序列化和检查。[头组计划](../hyper_multicore/modules/ulysses_attention/plan.py) · [队列与事件测试](../tests/ut/modules/ulysses_attention/test_head_wave_plan.py)

设备交换原语接受组内头范围和通信 worker 编号，按整张量的步长读写，只把本组发给对端的数据连续装入邮箱。现有串行入口传入全部头。接入设备计划还需绑定不同在途任务的独立邮箱、前反向 FlashAttention 的 MIX worker 适配器及组内同步，并由同一次设备调用执行相应队列。[按头组搬运](../hyper_multicore/ops/hyper_ulysses_attention/op_kernel/layout_exchange.h)

机制验证应在两个 rank 上分别对前向和反向取实际跨卡数据搬运与注意力计算区间的交集，同类区间先取并集。等待信号、CPU 提交、单个融合 kernel 的总时长都无法单独证明有效数据传输与计算并发。端到端验收沿用前述精度与三轮耗时门槛。[设备周期打点](../hyper_multicore/ops/runtime/cycle_trace_recorder.h)
