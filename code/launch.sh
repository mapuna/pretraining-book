#!/usr/bin/env bash
# Run once per node inside the allocation, from the book directory.
set -euo pipefail
: "${SLURM_NODEID:?use one srun task per node}"
: "${SLURM_NNODES:?missing node count}"
: "${MASTER_ADDR:?supply the first node name}"
: "${MASTER_PORT:?supply a port reserved for this job}"
: "${GPUS_PER_NODE:?set the visible GPU count per node}"
python3 - "$GPUS_PER_NODE" <<'PY'
import sys, torch
n = int(sys.argv[1])
if not torch.cuda.is_available() or torch.cuda.device_count() != n:
    raise SystemExit(f"expected {n} visible GPUs per launcher")
PY
exec python3 -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" --node-rank="$SLURM_NODEID" \
    --nproc-per-node="$GPUS_PER_NODE" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    code/pretrain.py --device gpu "$@"
