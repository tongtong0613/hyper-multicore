# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Host-side worker plan for two-rank, two-wave causal MHA.

The plan can be serialized and inspected on CPU. Dispatch of these task types
requires an arch35 MIX worker with a group-local FlashAttention adapter.
"""

from graphlib import TopologicalSorter

from hyper_multicore.scheduler.config import (
    ATOMIC_ADD_VALUE_LEN, EVENT_INVALID_ID, INVALID_PROFILE_DESC_ID,
    RuntimeConfigC, TaskAiCoreType, TaskType,
)
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.worker_queues import install_worker_queues


def build_head_wave_runtime(*, heads: int, cube_workers: int, attention_cubes: int,
                            backward: bool, serial: bool = False) -> RuntimeConfigC:
    """Compile physical worker queues and per-wave completion counts for one invocation.

    Each exchange worker owns the same tile stripe on both ranks and must only
    credit its local event after all transfers in that stripe complete. The two
    waves require disjoint peer payloads and readiness words. Every math Cube
    participates with both of its paired Vectors in the same wave order.
    """
    if type(heads) is not int or not 4 <= heads <= 2**32 - 1 or heads % 4:
        raise ValueError("two ranks and two equal head waves require heads divisible by four")
    if (type(attention_cubes) is not int or type(cube_workers) is not int
            or not 1 <= attention_cubes < cube_workers <= 32):
        raise ValueError("ascend950 needs 1 <= attention_cubes < cube_workers <= 32")
    gather, scatter = TaskType.TASK_ULYSSES_GATHER, TaskType.TASK_ULYSSES_SCATTER
    attention = TaskType.TASK_ULYSSES_ATTENTION_GRAD if backward else TaskType.TASK_ULYSSES_ATTENTION
    dependencies = {}
    for wave in range(2):
        dependencies[wave, gather] = (wave - 1, scatter) if serial and wave else None
        dependencies[wave, attention] = (wave, gather)
        dependencies[wave, scatter] = (wave, attention)
    graph = TopologicalSorter()
    for stage, predecessor in dependencies.items():
        graph.add(stage, *((predecessor,) if predecessor is not None else ()))

    # Each vector atomic writes ATOMIC_ADD_VALUE_LEN words.
    events = {stage: (index + 1) * ATOMIC_ADD_VALUE_LEN for index, stage in enumerate(dependencies)}
    cube = TaskAiCoreType.TASK_AICORE_CUBE
    vector = TaskAiCoreType.TASK_AICORE_VECTOR
    compute = [(cube, i) for i in range(attention_cubes)] + [(vector, i) for i in range(2 * attention_cubes)]
    exchange = [(vector, i) for i in range(2 * attention_cubes, 2 * cube_workers)]
    cfg = allocate_runtime_config(2 * (len(compute) + 2 * len(exchange)), num_workers=2 * cube_workers)
    cfg.atomic_add_values[0] = 1
    queues = {cube: [[] for _ in range(cube_workers)], vector: [[] for _ in range(2 * cube_workers)]}
    indices = {cube: cfg.cube_task_indices, vector: cfg.vector_task_indices}

    for stage in graph.static_order():
        wave, op = stage
        workers = compute if op == attention else exchange
        event = events[stage]
        dependency = events.get(dependencies[stage], EVENT_INVALID_ID)
        cfg.all_event_num_triggers[event] = len(workers)
        for kind, worker in workers:
            task_id = cfg.task_num
            task = cfg.all_tasks[task_id]
            task.task_type, task.task_aicore_type = op, kind
            task.dependent_event, task.trigger_event = dependency, event
            task.profile_desc_id, task.profile_owner_id = INVALID_PROFILE_DESC_ID, wave
            # AIC and AIV use separate logical lane numbers for the MIX math adapter.
            task.task_index = worker if op == attention else worker - 2 * attention_cubes
            if op == attention:
                task.task_split_num = attention_cubes if kind == cube else 2 * attention_cubes
            else:
                task.task_split_num = len(exchange)
            task.task_split_value = heads // 4
            task.extra_value_0 = wave * task.task_split_value  # first head within this owner's block
            if op == gather:
                task.extra_value_1 = 1 if backward else 3
            elif op == scatter:
                task.extra_value_1 = 3 if backward else 1
            queue_kind = int(kind) - 1
            indices[kind][cfg.task_index_num[queue_kind]] = task_id
            cfg.task_index_num[queue_kind] += 1
            queues[kind][worker].append(task_id)
            cfg.task_num += 1
    # FIFO within each resource preserves the same PE rendezvous order and the
    # same MIX barrier order. Inter-resource progress is driven by wave events.
    return install_worker_queues(cfg, queues[cube], queues[vector])
