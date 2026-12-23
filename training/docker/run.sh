#!/bin/bash
# Run a command in the training container on the 5090 server, as yourself (not root).
#   GPU=0 ./run.sh python code/pusht_train/train_pusht.py ...      GPU=none for CPU only
# Named container: docker logs -f pusht / docker stop pusht
set -e
GPU=${GPU:?set GPU=0, GPU=1 or GPU=none}
[ "$GPU" = none ] && GPUS=() || GPUS=(--gpus "device=$GPU")
exec docker run --rm ${TTY:--i} ${DETACH:+-d} --name "${NAME:-${USER}_pusht}" "${GPUS[@]}" \
  --user "$(id -u):$(id -g)" --memory 40g --shm-size 8g \
  -v "$HOME/pusht:/work" -w /work \
  -e HOME=/work/cache/home -e OPENPI_DATA_HOME=/work/cache/openpi -e USER="$USER" \
  -e PYTHONPATH=/work/code/openpi/src:/work/code/openpi/packages/openpi-client/src \
  -e XLA_PYTHON_CLIENT_PREALLOCATE="${PREALLOCATE:-true}" -e XLA_PYTHON_CLIENT_MEM_FRACTION="${MEM_FRACTION:-0.75}" \
  -e PYTHONUNBUFFERED=1 pusht:v1 "$@"
