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
| `megakernel` | 每个方向在每个 rank 上启动一次融合内核，设备端完成头交换、注意力或梯度、结果回传 | 与 HCCL 整头基线比较完整算子耗时，包含外层发布、同步、复制 |

`split` 和 `overlap` 默认两块，H 须能被 `组大小 × waves` 整除。两种调度均先提交各波的输入交换与计算，再依次回传结果。反向按固定的块顺序交换 dO 并计算局部梯度，再回传 dQ/dK/dV。输入就绪、计算完成和缓冲区复用分别按流依赖及 SHMEM 同步规则处理。以 H=16、两卡、两块为例，第一块包含头 0–3、8–11，第二块包含头 4–7、12–15。每个头均覆盖全长序列。[分块调度和自动微分](../hyper_multicore/modules/ulysses_attention/waves.py)

`megakernel` 是双卡 ascend950 的实验实现，要求两卡 MTE 可达、BF16、Q/K/V 相同形状，D 取 16、32、64 或 128。每个 AIV block 负责完整的头，通过 HyperMulticore SHMEM 拉取两卡的对应序列片段。前向用 SIMT 和 FP32 在线 softmax 保存归一化输出与 log-sum-exp。反向按查询行算 dQ、按键行算 dK/dV，均用 FP32 累加。最后写回各序列 rank 的结果。外层 Torch 把输入写入对称槽，入口和出口各有一次 host barrier；计时包括这些工作。该版本采用固定的按头分工和向量核数学，`--waves` 只作用于双流和分块对照。其耗时也会反映它与 SDPA 计算内核的差异。[设备端入口](../hyper_multicore/ops/hyper_ulysses_attention/op_kernel/ulysses_attention.cpp) · [前反向数学](../hyper_multicore/ops/hyper_ulysses_attention/op_kernel/attention_vf.h)

同步本次源码后，在已激活 CANN 和 PyTorch 的 Linux 环境执行。分块和双流使用原有 SHMEM 制品；设备融合需要重编本次修改的内核和 Torch 绑定。脚本会用小形状、头维 128 校验每组输出与三项梯度，再用与双卡基线相同的默认形状计时。

原生入口采用 Ascend C 的 SIMD/SIMT 混合编程方式，Host 启动 vector kernel，核内通过 `asc_vf_call` 执行注意力。编译配置与入口形式可对照 [CANN 官方混合编程示例](https://gitcode.com/cann/asc-devkit/blob/9519c4eb16b8d22bfe71d90ff2210381a359e795/examples/05_simd_simt_hybrid/README_en.md)。

```bash
bash hyper_multicore/build.sh --soc-list ascend950 --jobs 16 &&
source ./build/native/payload/hyper_multicore/lib/set_env.bash &&
ASCEND_RT_VISIBLE_DEVICES=0,1 bash examples/compare_ulysses.sh
```

单独运行某组时，例如 `torchrun --standalone --nproc-per-node=2 -m examples.benchmark_ulysses --transport shmem --schedule overlap --waves 2`。比较脚本可接受相同的 benchmark 形状和迭代参数，例如 `bash examples/compare_ulysses.sh --sequence-length 512 --warmup 2 --iterations 5`。
