# TorchTitan RL on Ascend 950

Pushes to `main` build a Linux ARM64 image for the Ascend 950DT and publish it to `quay.io/lxb007981/torchtitan_ascend` with tags `950`, `latest`, and `950-<git-sha>`. The workflow uses the repository secrets `QUAY_ROBOT_ACCOUNT` and `QUAY_ROBOT_PWD`. It caches the patched TorchNPU and Triton wheels independently in Quay, so changing a recipe or the launch script can reuse both builds.

## Qwen4-35B-A3B RL development image

The workflow also publishes `950-qwen4` and `950-qwen4-<git-sha>`. [docker/Dockerfile.qwen4](docker/Dockerfile.qwen4) inherits the same build's RL image by digest, reuses its patched TorchNPU and Triton-Ascend wheels and installs the prebuilt A5 FLA wheel pinned by [PR 425](https://gitcode.com/Ascend/torchtitan-ascend/pull/425) (`26.11.0.dev20261207+db3d36b`). The build checks for the native libraries, BishengIR compiler and Ascend 950 convolution and GDN kernels without loading the host driver.

For development on an Ascend host, open a shell with the NPUs you plan to use.

```bash
docker run --rm -it --runtime=ascend --ipc=host \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  quay.io/lxb007981/torchtitan_ascend:950-qwen4 bash
```

The active editable package in `/opt/torchtitan-ascend` retains PR 326's RL launcher and default Qwen3 recipe. The separate source tree at `/opt/torchtitan-ascend-qwen4` contains PR 425's native pretraining model and recipe at `8a6ccfe`. It stays off the Python import path because it lacks the RL launcher. Qwen4 RL still needs a recipe, generator integration and policy weight transfer validation on NPUs. The optional `vllm_ascend_C` extension remains disabled because its build requires PyTorch 2.13 and this image uses 2.15.

## verl with SpeCo and Uni-Agent

After the Qwen4 step, the same `publish` job builds [the verl A5 image](docker/verl/Dockerfile.ascend_9.3.0_a5) from [verl's CANN 9.3.0 recipe](https://github.com/verl-project/verl/blob/414dbe46c2368fe39a4a17266e327047e10067bd/docker/ascend/Dockerfile.ascend_9.3.0_a5) and its Megatron-Bridge patch. It installs `verl-speco==0.2.2` and an editable checkout of [Uni-Agent](https://github.com/verl-project/uni-agent) in `/opt/uni-agent`. The workflow skips the cache for the final stage to clone the latest Uni-Agent `main` on each build. It publishes `950-verl-uniagent` and `950-verl-uniagent-<git-sha>` to Quay.

To build locally from the repository root, run

```bash
docker buildx build --platform linux/arm64 --load -t verl:950 --no-cache-filter uniagent \
  -f docker/verl/Dockerfile.ascend_9.3.0_a5 docker/verl
```

Automatic sync includes both verl tags when the verl build succeeds. For manual sync of a build that published those tags, select `include_verl_uniagent` or add `-f include_verl_uniagent=true` to the GitHub CLI command.

## Mirror release images to Alibaba Cloud ACR

After a successful Quay publish, the build workflow copies `950-<git-sha>`, `950`, and `latest` to the same tags in ACR. Set the repository secret `ACR_IMAGE` to the full destination repository path (registry hostname, namespace, and repository name, without a URL scheme or tag). Set `ACR_USERNAME` and `ACR_PASSWORD` to registry credentials with push access.

To sync an existing build, select **Actions → Sync Ascend 950 image to ACR → Run workflow** and enter the published build’s full commit SHA. From a checkout of the published commit, run the equivalent command with the GitHub CLI.

```bash
gh workflow run sync-acr.yml --ref main -f build_sha="$(git rev-parse HEAD)"
```

Automatic sync includes the Qwen4 tags when their build succeeds. For manual sync of a build that published those tags, select `include_qwen4` or add `-f include_qwen4=true` to the command. Versioned tags come from the selected build. Rolling tags follow their current values on Quay, including when you sync an older build.

## Launch Qwen3-0.6B

On an ARM64 Ascend 950DT host with the Ascend Docker runtime and a CANN 9.2.1-compatible driver, set `MODEL_DIR` to a local Hugging Face Qwen3-0.6B checkpoint directory containing the weights, tokenizer and config. The default alphabet-sort recipe uses one training NPU and one generation NPU.

```bash
mkdir -p "$PWD/output"
docker run --rm --runtime=ascend --ipc=host \
  -e ASCEND_VISIBLE_DEVICES=0,1 -e TITANRL_NPU_DEVICES=0,1 \
  -v "${MODEL_DIR:?set MODEL_DIR}:/models/Qwen3-0.6B:ro" \
  -v "$PWD/output:/output" \
  quay.io/lxb007981/torchtitan_ascend:950
```

The dense recipe fetches `kalomaze/alphabetic-arxiv-authors-it1` by default. For offline runs, mount a local copy loadable by Hugging Face Datasets and set `TITANRL_DATASET` to its container path.

## Select another recipe

Append `launch-rl --module torchtitan_ascend_recipes.rl.alphabet_sort --config <name>` after the image name. Mount the recipe's model assets and dataset and set `TITANRL_HF_ASSETS` and `TITANRL_DATASET` to their container paths. Set both device variables in the example to expose the required NPUs.

| Config | Assets | NPU assignment |
| --- | --- | --- |
| `rl_grpo_qwen3_moe_ep2_ascend` | Reduced two-layer Qwen3-30B-A3B BF16 checkpoint and tokenizer | `0,1,2,3` (two training, two generation) |
| `rl_grpo_kimi_k3_debug_ascend` | Kimi K3 debug tokenizer and text assets, with random initial weights | `0,1` (one training, one generation) |

The Dockerfile pins the source from [TorchTitan-Ascend PR 326](https://atomgit.com/Ascend/torchtitan-ascend/pull/326/). Its launcher is `python -m torchtitan_ascend.experiments.rl.train`. The image pairs [vLLM v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) with [vLLM-Ascend `releases/v0.34.0` at `8ee89da`](https://github.com/vllm-project/vllm-ascend/commit/8ee89da7e8d6ab16da74a69eda70f198c5aa0110) and retains the PR's PyTorch 2.15 stack and A5 FLA wheel. The CANN base and vLLM build pattern follow the [verl A5 Dockerfile](https://github.com/verl-project/verl/blob/main/docker/ascend/Dockerfile.ascend_9.2.1_a5).
