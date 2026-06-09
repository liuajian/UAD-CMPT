#!/bin/bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/Dassl:${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${ROOT_DIR}" || exit 1

GPUS=(0 1 2 3)
SEEDS=(0 1 2 3)
DATASET=c_data

DATA=/mnt/sdd/LAJ_data/Agent_RL/share_data/LLM_FAS/
OUTPUT=/homedata/ajian/LAJ/space/jobs/CMPT_UniAttackData

PROTOCOL=UniAttackData@p1.1
IS_VIDEO=0
TRAINER=CMPT
CFG=vit_b1_l10_n2
PREPROCESS=resize_crop_rotate_flip_ColorJitter
EXP_NAME=default_yaml

for IDX in "${!SEEDS[@]}"
do
    SEED=${SEEDS[$IDX]}
    GPU_ID=${GPUS[$IDX]}
    DIR=${OUTPUT}/${TRAINER}/${CFG}/${PROTOCOL}/${EXP_NAME}/seed${SEED}
    (
    echo "Launching ${PROTOCOL}, seed ${SEED} on GPU ${GPU_ID}"
    python train.py \
    --gpu_ids ${GPU_ID} \
    --root ${DATA} \
    --protocol ${PROTOCOL} \
    --is_video ${IS_VIDEO} \
    --preprocess ${PREPROCESS} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR}
    ) &
done

wait
