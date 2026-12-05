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

SHMEM 后端对每个目标 rank 保留一个发送槽。各卡先发布本地数据并同步，再从各源卡对应的槽执行 GET。本轮读取完成后再次同步，下一次交换才能覆盖这些槽。两端都使用普通 Torch 张量接收结果，attention 的反向保存值不引用重复使用的对称内存。同步点让这版适合作为 SHMEM 正确性基线。两个后端均按“三次输入交换 → attention → 一次输出交换”顺序执行，当前没有设备端 attention 任务图或分头流水调度。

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
