#!/usr/bin/env bash

OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-data/navsim}"
mkdir -p "${OPENSCENE_DATA_ROOT}"
cd "${OPENSCENE_DATA_ROOT}"

wget https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/navsim-v2/navsim_v2.2_warmup_two_stage.tar.gz
tar -xzvf navsim_v2.2_warmup_two_stage.tar.gz
rm navsim_v2.2_warmup_two_stage.tar.gz
