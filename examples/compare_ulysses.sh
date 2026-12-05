#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# Run each variant in a fresh pair of workers. The correctness oracle uses a
# short sequence so that the full-sequence FP32 reference fits comfortably.
set -euo pipefail
cd "$(dirname "$0")/.."
run=(python -m torch.distributed.run --standalone --nproc-per-node=2 -m)
results=$(mktemp)
trap 'rm -f -- "$results"' EXIT
for variant in "hccl serial" "shmem serial" "shmem split" "shmem overlap" "shmem megakernel"; do
    read -r transport schedule <<< "$variant"
    "${run[@]}" examples.ulysses_attention_minimal --transport "$transport" --schedule "$schedule" \
        --head-dim 128 --local-sequence-length 37
    "${run[@]}" examples.benchmark_ulysses "$@" --transport "$transport" --schedule "$schedule" | tee -a "$results"
done

python - "$results" <<'PY'
import json
from pathlib import Path
import sys

rows = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith("{"):
        row = json.loads(line)
        rows[(row["transport"], row["schedule"])] = (row["rank_max_fwd_bwd_p50_ms"], row["rank_max_fwd_bwd_p90_ms"])
baseline = rows["hccl", "serial"][0]
print("\ntransport  schedule       P50(ms)   P90(ms)   speedup_vs_hccl")
for (transport, schedule), (p50, p90) in rows.items():
    print(f"{transport:10} {schedule:12} {p50:8.3f} {p90:9.3f} {baseline / p50:16.3f}x")
split, overlap = rows["shmem", "split"][0], rows["shmem", "overlap"][0]
print(f"SHMEM split -> overlap: {split / overlap:.3f}x, saved {split - overlap:+.3f} ms (P50)")
PY
