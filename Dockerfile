# syntax=docker/dockerfile:1.7
ARG CANN_IMAGE=quay.io/ascend/cann:9.2.1-950-ubuntu22.04-py3.12@sha256:1fa0e2b6754034d9683c5718dfc12a666fc340dafb15966bdf4641ed1045c1b1
FROM ${CANN_IMAGE} AS base
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:/usr/lib/llvm-15/bin:${PATH}" \
    PIP_NO_CACHE_DIR=1 UV_NO_CACHE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
# Triton JIT-compiles its host launcher at training time.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clang-15 git libibverbs1 libnuma-dev librdmacm1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv "$VIRTUAL_ENV" \
    && python -m pip install uv==0.11.23
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0+cpu torchvision==0.29.2+cpu

# Fetching the precise PR head also works before the PR is merged.
FROM base AS ascend-source
ARG ASCEND_REV=79087806177a15ca92191fb5c813e8ada9939ecd
WORKDIR /opt/torchtitan-ascend
RUN git init -q && git fetch --depth=1 https://atomgit.com/Ascend/torchtitan-ascend.git "$ASCEND_REV" \
    && git checkout -q --detach FETCH_HEAD && rm -rf .git

FROM base AS native-build
ARG MAX_JOBS=3
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl gawk lld-15 libzstd-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*
RUN python -m pip install 'setuptools>=81' wheel 'cmake>=3.26,<4' ninja \
        'pybind11==3.1.0' nanobind auditwheel numpy==1.26.4 pyyaml packaging
WORKDIR /build

FROM native-build AS torch-npu
COPY --from=ascend-source /opt/torchtitan-ascend/fixes/torch_npu/storage.patch /build/
ARG TORCH_NPU_REV=1a25e6bedae48ed57ad2e5c2486d7242d2cea305
RUN <<'BASH'
git init -q torch_npu
cd torch_npu
git remote add origin https://atomgit.com/Ascend/pytorch.git
git fetch --depth=1 origin "$TORCH_NPU_REV"
git checkout -q --detach FETCH_HEAD
git submodule update --init --recursive --depth=1
git apply ../storage.patch
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/aarch64-linux/devlib/linux/aarch64:${LD_LIBRARY_PATH:-}"
mkdir -p build/packages /wheels
TORCH_VERSION=2.15.0 DISABLE_INSTALL_FXRT=TRUE DISABLE_RPC_FRAMEWORK=TRUE \
    python setup.py build bdist_wheel
mv dist/torch_npu-*.whl /wheels/
cd /build && rm -rf torch_npu
BASH

FROM native-build AS triton-ascend
COPY --from=ascend-source /opt/torchtitan-ascend/fixes/triton-ascend/ /build/patches/
ARG TRITON_REV=97e8a2be1e46817c359f55c0e6464e49480d0b1f
RUN <<'BASH'
# Carry the vendor's BishengIR binaries into the patched wheel.
uv pip install --index https://mirrors.huaweicloud.com/ascend/repos/pypi triton-ascend==3.6.0
export TRITON_ASCEND_BISHENGIR_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/triton/backends/ascend/bishengir"
test -x "$TRITON_ASCEND_BISHENGIR_PATH/bin/bishengir-compile"
git init -q triton-ascend
cd triton-ascend
git remote add origin https://github.com/triton-lang/triton-ascend.git
git fetch --depth=1 origin "$TRITON_REV"
git checkout -q --detach FETCH_HEAD
git submodule update --init --depth=1
git apply ../patches/TA-3-cxx20-launcher.patch ../patches/zero-stride-store.patch
TRITON_BUILD_WITH_CLANG_LLD=true TRITON_BUILD_PROTON=OFF TRITON_WHEEL_NAME=triton-ascend \
    TRITON_APPEND_CMAKE_ARGS='-DTRITON_BUILD_UT=OFF' python setup.py bdist_wheel
mkdir -p /wheels && mv dist/triton_ascend-*.whl /wheels/
cd /build && rm -rf triton-ascend
BASH

FROM scratch AS torch-npu-wheel
COPY --from=torch-npu /wheels/ /

FROM scratch AS triton-ascend-wheel
COPY --from=triton-ascend /wheels/ /

FROM base AS inference
RUN --mount=from=torch-npu-wheel,target=/pta \
    --mount=from=triton-ascend-wheel,target=/triton \
    python -m pip install --no-deps /pta/*.whl /triton/*.whl \
    && test -x "$VIRTUAL_ENV/lib/python3.12/site-packages/triton/backends/ascend/bishengir/bin/bishengir-compile"
COPY --from=ascend-source /opt/torchtitan-ascend/constraints.txt /opt/constraints.txt
COPY docker/overrides.txt /opt/overrides.txt
ENV UV_CONSTRAINT=/opt/constraints.txt UV_OVERRIDE=/opt/overrides.txt
RUN uv pip install --index https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/ \
        --no-deps flash-linear-attention-npu-a5
ARG VLLM_VERSION=0.34.0
ARG VLLM_REV=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
RUN <<'BASH'
git init -q /build/vllm
cd /build/vllm
git fetch --depth=1 https://github.com/vllm-project/vllm.git "$VLLM_REV"
git checkout -q --detach FETCH_HEAD
uv pip install -r requirements/common.txt setuptools-scm setuptools-rust wheel packaging \
    transformers==5.19.0 decorator numba scipy expecttest msgpack \
    'ml_dtypes>=0.5.4,<0.7' fastokens==0.3.5 concurrent-log-handler
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE="$VLLM_VERSION" python -m pip install --no-build-isolation --no-deps .
cd / && rm -rf /build/vllm
BASH
# vllm-ascend releases/v0.34.0
ARG VLLM_ASCEND_REV=8ee89da7e8d6ab16da74a69eda70f198c5aa0110
RUN <<'BASH'
git init -q /build/vllm-ascend
cd /build/vllm-ascend
git fetch --depth=1 https://github.com/vllm-project/vllm-ascend.git "$VLLM_ASCEND_REV"
git checkout -q --detach FETCH_HEAD
# The resident A5 engine uses TorchNPU paged attention and FLA for KDA.
# The optional vllm_ascend_C extension targets the Torch 2.13 ABI.
SOC_VERSION=ascend950dt_9582 COMPILE_CUSTOM_KERNELS=0 SETUPTOOLS_SCM_PRETEND_VERSION="$VLLM_VERSION" \
    python -m pip install --no-deps --no-build-isolation .
cd / && rm -rf /build/vllm-ascend
BASH

FROM inference AS titanrl
ARG TORCHTITAN_REV=45e33cd413b64cb37a7840cfd3c9765d3c639ae1
WORKDIR /opt/torchtitan
RUN git init -q && git fetch --depth=1 https://github.com/pytorch/torchtitan.git "$TORCHTITAN_REV" \
    && git checkout -q --detach FETCH_HEAD && rm -rf .git \
    && uv pip install -e '.[rl]' torchmonarch==0.8.1 \
    && uv pip install --no-deps 'https://download.pytorch.org/whl/nightly/cpu/torchao-0.19.0.dev20261116%2Bcpu-py3-none-any.whl#sha256=1e3a183d2ed1a56106e8ea8583a38ad5425ed961941584c143f9ca3250581f7d'
# TorchTitan uses the source routing API for trainer-to-generator transfers.
ARG TORCHSTORE_REV=a219401a9dc5923420de5e4350bc6fb1f50e1f63
RUN uv pip install --no-deps "git+https://github.com/meta-pytorch/torchstore.git@${TORCHSTORE_REV}"
COPY --from=ascend-source /opt/torchtitan-ascend /opt/torchtitan-ascend
# Adapt the pinned RL generator to vLLM 0.34's config name and Ascend's moved GDN backend.
RUN cd /opt/torchtitan-ascend/torchtitan_ascend/experiments/rl/generator/vllm \
    && sed -i 's/PretrainedConfig/PreTrainedConfig/g' engine.py \
    && sed -i 's/vllm_ascend\.ops\.gdn_attn_builder/vllm_ascend.attention.gdn_attn_builder/' kda.py
# Importing vllm_ascend initializes TorchNPU and requires the host driver.
# Check the SoC recorded by the wheel builder directly on the hosted runner.
RUN uv pip install --no-deps -e /opt/torchtitan-ascend \
    && python -c 'from monarch.actor import default_bootstrap_cmd; from torchstore import ClientType; assert ClientType.ROUTING' \
    && grep -Fxq "__device_type__ = 'A5'" "$VIRTUAL_ENV/lib/python3.12/site-packages/vllm_ascend/_build_info.py" \
    && test -d "$VIRTUAL_ENV/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer"
ENV TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    TORCHINDUCTOR_NPU_BACKEND=triton_experimental \
    OMP_NUM_THREADS=1 \
    TITANRL_NPU_DEVICES=0,1 TITANRL_HF_ASSETS=/models/Qwen3-0.6B TITANRL_OUTPUT=/output
# Keep the base image entrypoint, which initializes CANN, NNAL and the host driver environment.
COPY --chmod=755 docker/launch-rl.sh /usr/local/bin/launch-rl
CMD ["launch-rl", "--module", "torchtitan_ascend_recipes.rl.alphabet_sort", "--config", "rl_grpo_qwen3_0_6b_ascend"]
