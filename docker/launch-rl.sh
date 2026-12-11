#!/usr/bin/env bash
set -eu
fla_vendor="$VIRTUAL_ENV/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer"
export ASCEND_CUSTOM_OPP_PATH="$fla_vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
exec python -m torchtitan_ascend.experiments.rl.train "$@"
