# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check the actual worker queues, event credits and wire image without an NPU."""

from collections import Counter

import pytest

from hyper_multicore.modules.ulysses_attention.plan import build_head_wave_runtime
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, RuntimeConfigC, TaskType
from hyper_multicore.scheduler.runtime import serialize_runtime_config


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("serial", [False, True])
@pytest.mark.parametrize(("cubes", "math_cubes"), [(2, 1), (32, 24)])
def test_two_wave_dependencies_and_placement(backward, serial, cubes, math_cubes):
    cfg = build_head_wave_runtime(heads=16, cube_workers=cubes, attention_cubes=math_cubes,
                                  backward=backward, serial=serial)
    image = serialize_runtime_config(cfg)
    header = RuntimeConfigC.from_buffer_copy(image)
    assert header.worker_queue_offset == len(image) - len(bytes(cfg.worker_queues))
    tasks = cfg.all_tasks[:cfg.task_num]
    gather, scatter = TaskType.TASK_ULYSSES_GATHER, TaskType.TASK_ULYSSES_SCATTER
    math = TaskType.TASK_ULYSSES_ATTENTION_GRAD if backward else TaskType.TASK_ULYSSES_ATTENTION
    events = {(t.profile_owner_id, t.task_type): t.trigger_event for t in tasks}
    assert len(set(events.values())) == 6
    credits = Counter(t.trigger_event for t in tasks)
    assert all(cfg.all_event_num_triggers[e] == n for e, n in credits.items())
    for wave in range(2):
        assert credits[events[wave, math]] == 3 * math_cubes
        assert credits[events[wave, gather]] == credits[events[wave, scatter]] == 2 * (cubes - math_cubes)
    for task in tasks:
        wave = task.profile_owner_id
        assert task.task_split_value == 4 and task.extra_value_0 == 4 * wave
        if task.task_type == math:
            assert task.dependent_event == events[wave, gather]
        elif task.task_type == gather:
            assert task.dependent_event == (events[0, scatter] if serial and wave else EVENT_INVALID_ID)
            assert task.extra_value_1 == (1 if backward else 3)
        else:
            assert task.dependent_event == events[wave, math]
            assert task.extra_value_1 == (3 if backward else 1)

    seen = []
    for physical, queue in enumerate(cfg.worker_queues):
        is_cube = physical < cubes
        worker = physical if is_cube else physical - cubes
        indices = cfg.cube_task_indices if is_cube else cfg.vector_task_indices
        ids = indices[queue.begin:queue.end:queue.stride]
        seen.extend(ids)
        stages = [(tasks[i].profile_owner_id, tasks[i].task_type) for i in ids]
        if worker < (math_cubes if is_cube else 2 * math_cubes):
            assert stages == [(0, math), (1, math)]
            assert all(tasks[i].task_index == worker for i in ids)
        elif is_cube:
            assert stages == []
        else:
            expected = ([(0, gather), (0, scatter), (1, gather), (1, scatter)] if serial else
                        [(0, gather), (1, gather), (0, scatter), (1, scatter)])
            assert stages == expected
            assert all(tasks[i].task_index == worker - 2 * math_cubes for i in ids)
    assert sorted(seen) == list(range(cfg.task_num))


@pytest.mark.parametrize(("heads", "cubes", "attention"), [(6, 32, 24), (16, 32, 32), (16, 32, 0)])
def test_invalid_head_or_worker_partition(heads, cubes, attention):
    with pytest.raises(ValueError):
        build_head_wave_runtime(heads=heads, cube_workers=cubes, attention_cubes=attention, backward=False)
