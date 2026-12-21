# pypto-serving

[简体中文](https://github.com/sjduan/pypto-serving/blob/main/README.md) · **English**

PyPTO Serving is a small local inference stack for running Qwen3-14B and DeepSeek V4 generation with PyPTO kernels on Ascend NPUs. It includes an installable Python package, model executor integrations and CLI entry points.

## Documentation

The external documentation lives under [`docs/`](docs/index.md). Start with:

- [Installation](docs/get-started/installation.md)
- [Quickstart](docs/get-started/quickstart.md)
- [Online Serving](docs/user-guide/online-serving.md)
- [Heterogeneous Prefill/Decode Deployment](#heterogeneous-prefilldecode-deployment)
- [CLI Reference](docs/cli-reference/pypto-serving.md)
- [Models](docs/models/index.md)

## Heterogeneous Prefill/Decode Deployment

[Native HCCS](#native-hccs) · [Mooncake / RoCE](#mooncake-roce)

Choose a single backend and image tag for all three roles. Both use the same service commands.

| Network | Image tag | Default DDR per node |
| --- | --- | --- |
| Fabric V2 / HCCS | `20261221-hccs-fb8a9b75-arm64` | OFF |
| Mooncake / RoCE | `20261211-60a525f-lib8184e6d-arm64` | 800 GB |

Both DeepSeek V4 Flash DSpark K5 images run on two ARM64 Ascend A3 hosts with
16 NPUs each. Use the same W8A8 checkpoint and PD configuration on
both hosts. The image bundles Serving, Lib, PyPTO, Simpler, PTOAS, Mooncake,
CANN, and common tools including Git, Vim, and tmux.

| Role | Host | Attention DP × TP | MoE EP | LM-head TP | Sequences per node | Tokens per step per node |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Prefill | A | 4 × 4 | 16 | 4 | 16 | 32,768 |
| Decode | B | 16 × 1 | 16 | 4 | 128 | 768 |
| Router | B | — | — | — | — | — |

<a name="native-hccs"></a>

## Native HCCS deployment

Use two ARM64 Ascend A3 hosts in the same SuperPoD with 16 NPUs each, a Fabric V2 capable driver, Linux with pidfd support and the same DeepSeek V4 Flash DSpark K5 W8A8 checkpoint. Prefill maps the Decode HBM through Simpler Fabric V2 and issues asynchronous ACL D2D writes. The explicit `hccs` provider has no Mooncake fallback. Model weights, host drivers, private keys and benchmark data are excluded.

```text
Client --> Router (B, 8110) --> Prefill (A, 8000)  DP4 x TP4   EP16
                           +-> Decode  (B, 8000)  DP16 x TP1  EP16
Prefill <====== mutual TLS control, TCP 18000 ======> Decode
Prefill ======== KV over Fabric V2 / HCCS ==========> Decode

/workspace
  pypto-serving/                   Serving fb8a9b75
    pypto-lib/                     Lib c13c8208 + DSpark patch
  sdk/pypto/runtime/               PyPTO d78d9fed + Simpler 10d60254
  sdk/pto-isa/                     PTO-ISA 0beeffdd
  sdk/.venv/                       Python 3.12.13 + PTOAS 0.80
  pd/                              run, bin/, components.env, versions.json
  versions/                        optional component overrides
```


The image includes compiled PyPTO and Simpler, CANN 9.1.0, Git, Vim, curl, top, tmux and OpenSSL. It uses the five-file Lib compatibility patch tested with [Serving #491](https://github.com/hw-native-sys/pypto-serving/pull/491). The patch in `/workspace/pd/compat/dspark.patch` is already applied to the bundled Lib. The JIT cache is enabled by default. The first model start still compiles kernels and loads weights.

### 1. Generate one configuration and one pair of node credentials

Run once on a trusted ARM64 host. Replace both sample IPv4 addresses with the reachable addresses of your P and D nodes. Use a fresh empty directory. The tool generates a private CA, issues separate node certificates valid for 365 days and removes the CA signing key.

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:20261221-hccs-fb8a9b75-arm64
docker pull "$PD_IMAGE"
mkdir -m 700 "$PWD/pd-bootstrap"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/pd-bootstrap:/out" "$PD_IMAGE" pd-init 192.0.2.10 192.0.2.20 /out
```

Securely copy the same `pd.json` into `$HOME/dsv4-hccs/` on each host. Copy only `prefill/` into that directory on A and only `decode/` on B. Each role directory must contain `ca.pem`, `cert.pem` and a private `key.pem` readable only by the deployment user. Router mounts only the JSON. With your own dedicated CA, issue TLS 1.3 client and server certificates with SANs matching the configured addresses. Allow the control port in both directions and restrict HTTP to a trusted network.

### 2. Create long-lived containers

Run this block on each model host. Set the checkpoint path and use `role=prefill` on A and `role=decode` on B. The private shared memory limit is 1 TiB as in the dual-host test. Memory is allocated on demand. Creating the container leaves the model stopped.

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:20261221-hccs-fb8a9b75-arm64
PD_DIR="$HOME/dsv4-hccs"
PD_MODEL_DIR=/absolute/path/to/DeepSeek-V4-Flash-0731-native-w8a8
role=prefill  # A: prefill, B: decode
docker pull "$PD_IMAGE"
devices=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
for i in {0..15}; do devices+=(--device "/dev/davinci$i"); done
mounts=()
for path in /usr/local/Ascend/driver/lib64 /usr/local/Ascend/driver/version.info \
  /etc/ascend_install.info /etc/hccn.conf /usr/local/dcmi \
  /usr/local/Ascend/driver/tools/hccn_tool /usr/local/bin/npu-smi; do
  [[ ! -e "$path" ]] || mounts+=(--mount "type=bind,src=$path,dst=$path,readonly")
done
docker run -d --init --network host --ipc private --shm-size 1t --name "dsv4-$role" \
  --cap-add IPC_LOCK --cap-add SYS_NICE --ulimit memlock=-1:-1 \
  "${devices[@]}" "${mounts[@]}" \
  --mount "type=bind,src=$PD_DIR/pd.json,dst=/config/pd.json,readonly" \
  --mount "type=bind,src=$PD_DIR/$role,dst=/config/tls,readonly" \
  --mount "type=bind,src=$PD_MODEL_DIR,dst=/models/dsv4-flash-dspark-w8a8,readonly" \
  -v "hccs-$role-jit:/var/cache/pypto" -v "hccs-$role-versions:/workspace/versions" \
  "$PD_IMAGE"
```

Create the Router container in the same shell on B.

```bash
docker run -d --init --network host --name dsv4-router \
  --mount "type=bind,src=$PD_DIR/pd.json,dst=/config/pd.json,readonly" \
  -v hccs-router-versions:/workspace/versions "$PD_IMAGE"
```

### 3. Start the services and verify the link

Run each command on the indicated host. Start D and P, then start Router to trigger the link probe. Uvicorn startup alone does not establish link readiness.

```bash
# B
docker exec dsv4-decode tmux new-session -d -s decode '/workspace/pd/run dsv4-pd decode'
# A
docker exec dsv4-prefill tmux new-session -d -s prefill '/workspace/pd/run dsv4-pd prefill'
# B
docker exec dsv4-router tmux new-session -d -s router '/workspace/pd/run dsv4-pd router'
docker exec dsv4-router tmux capture-pane -p -S -100 -t router
curl --noproxy '*' -fsS http://127.0.0.1:8110/health
curl --noproxy '*' -fsSN http://127.0.0.1:8110/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"What is 1+1?"}],"max_tokens":128,"stream":true}'
```

Wait for both endpoints to become ready, a verified Router pair and a complete streamed response. The endpoint `/internal/pd/descriptor` can return 503 during setup. If it persists, check the SuperPoD, certificate SANs, TCP 18000 in both directions and driver versions. Inspect P logs with `docker exec dsv4-prefill tmux capture-pane -p -S -100 -t prefill`. Replace both occurrences of `prefill` with `decode` for D.

Defaults match the C64 run with DDR OFF. Both nodes use a 1,048,576-token context, 131,072 output limit, K5, prefix caching and async scheduling. P uses 32,768 tokens per step, 8,192 per group, 16 sequences, 0.90 HBM utilization and a 131,072-entry dependency pool. D uses 768 tokens per step, 128 sequences and 0.95 HBM utilization.

For 50 GB of DDR per node, add `export PD_DDR_BYTES=50000000000` to `/workspace/pd/components.env` in both model containers before service startup. Check available host memory first. For prepacked weights, set `PYPTO_DSPARK_PREPACKED_WEIGHTS` to the role-specific file inside the container, TP4 for P and TP1 for D. Run `/workspace/pd/run pypto-prepack-deepseek-dspark --help` to inspect the packing options.

### 4. Stop and restart

Stop new traffic and drain outstanding requests. Stop Router, Prefill and Decode in order, waiting for each session to exit before proceeding. P must confirm that it unmapped D. If that confirmation is missing, check both logs. The Mooncake 600-second fallback does not apply. Containers remain running. Repeat step 3 to restart the services.

```bash
# B
docker exec dsv4-router tmux send-keys -t router C-c
# A
docker exec dsv4-prefill tmux send-keys -t prefill C-c
# B
docker exec dsv4-decode tmux send-keys -t decode C-c
```

Stage any upgrades in `/workspace/versions`, then copy and adjust `/workspace/pd/components.env`. Use ARM64 Python 3.12 extensions. Lib lives under `SERVING_CHECKOUT/pypto-lib`. Match PyPTO to a Simpler pin that supports cross-host Fabric exports. Run `/workspace/pd/run cat /workspace/pd/versions.json` for the shipped versions. Keep all three PD protocol versions aligned.

<a name="mooncake-roce"></a>

## Mooncake / RoCE deployment

### Deployment and version layout

```
DeepSeek V4 Flash / Ascend A3 / PD v6

Client --> Router (B) -- HTTP --+--> Prefill (A)  DP4 x TP4
                               +--> Decode  (B)  DP16 x TP1

Prefill (A) ===== KV via Mooncake / RoCE =====> Decode (B)

/workspace
|
+-- pypto-serving/          Serving 60a525f
|   `-- pypto-lib/          Lib 8184e6d  [Serving submodule]
|
+-- run010-ci-sdk-707d1c35-20261201/
|   +-- pypto/              PyPTO 707d1c35
|   |   `-- runtime/        Simpler ec5dd4fc  [PyPTO pin]
|   +-- pto-isa/             ISA 45435c06  [Simpler pin]
|   `-- .venv/              PTOAS 0.78, Mooncake, Torch
|
+-- pd/
|   +-- components.env      Active Serving, SDK and PTOAS paths
|   `-- run                 Load config and run dsv4-pd ROLE
|
`-- versions/               New checkouts and venvs

Upgrade   Prepare in versions/ -> check -> switch paths -> restart service
Rollback  Restore previous paths -> restart service
```

### 1. Start the containers

Save the following as `pd.json` on both hosts and substitute the reachable P
and D addresses. The model HTTP port is 8000 and the Decode control port is
18000. The Router listens on 8110. The PD control and Mooncake endpoints
belong on the RoCE-capable private network.

```json
{
  "replicas": [
    {"host": "192.0.2.10", "port": 8000, "role": "prefill"},
    {"host": "192.0.2.20", "port": 8000, "role": "decode"}
  ],
  "pd": {"capacity": 256}
}
```

Run the setup on both model hosts with the appropriate paths. The containers
stay alive while the individual services are stopped or restarted.

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:20261211-60a525f-lib8184e6d-arm64
PD_CONFIG=/absolute/path/to/pd.json
PD_MODEL_DIR=/absolute/path/to/dsv4-flash-dspark-w8a8
docker pull "$PD_IMAGE"

pd_devices=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
for index in {0..15}; do
  pd_devices+=(--device "/dev/davinci$index")
done
pd_driver_mounts=()
for path in /etc/ascend_install.info /etc/hccn.conf /usr/local/dcmi \
  /usr/local/Ascend/driver/lib64 /usr/local/Ascend/driver/version.info \
  /usr/local/Ascend/driver/tools/hccn_tool /usr/bin/hccn_tool /usr/local/bin/npu-smi; do
  pd_driver_mounts+=(--mount "type=bind,source=$path,target=$path,readonly")
done

start_model_container() {
  local role="$1"
  docker run -d --init --name "dsv4-$role" --network host --ipc host --pid host \
    --privileged --ulimit memlock=-1:-1 "${pd_devices[@]}" "${pd_driver_mounts[@]}" \
    --mount "type=bind,source=$PD_CONFIG,target=/config/pd.json,readonly" \
    --mount "type=bind,source=$PD_MODEL_DIR,target=/models/dsv4-flash-dspark-w8a8,readonly" \
    --mount "type=volume,source=dsv4-$role-versions,target=/workspace/versions" \
    --mount "type=volume,source=dsv4-$role-jit,target=/var/cache/pypto" \
    "$PD_IMAGE"
}
```

Run `start_model_container prefill` on A. Run the following on B.

```bash
start_model_container decode
docker run -d --init --name dsv4-router --network host \
  --mount "type=bind,source=$PD_CONFIG,target=/config/pd.json,readonly" \
  --mount "type=volume,source=dsv4-router-versions,target=/workspace/versions" \
  "$PD_IMAGE"
```

### 2. Start and restart the services

Start Decode on B, Prefill on A, then the Router on B. Run each line on its
respective host. The named tmux sessions keep the services running after
disconnecting from the host.

```bash
docker exec dsv4-decode tmux new-session -d -s decode '/workspace/pd/run dsv4-pd decode'
docker exec dsv4-prefill tmux new-session -d -s prefill '/workspace/pd/run dsv4-pd prefill'
docker exec dsv4-router tmux new-session -d -s router '/workspace/pd/run dsv4-pd router'
```

The model launchers use a 1,048,576-token context, HBM utilization of 0.95,
and an 800 GB DDR pool per model node. Make sure RAM and shared memory can
cover the configured pool plus runtime overhead. Export values for
`PD_DDR_BYTES`, `PD_MAX_MODEL_LEN`, and `PD_MEMORY_UTILIZATION` in
`/workspace/pd/components.env` when needed. For a 256-sequence Decode limit,
export `PD_DECODE_SEQS_PER_DP=16` in that file. This release's CLI limits are
per DP partition.

For example, show the Prefill logs with
`docker exec dsv4-prefill tmux capture-pane -p -S -100 -t prefill`.
After draining traffic, stop the Router, Prefill, and Decode in order using
the commands below and wait for each session to exit. Re-run its start command
to restart a service in the same container.

```bash
docker exec dsv4-router tmux send-keys -t router C-c
docker exec dsv4-prefill tmux send-keys -t prefill C-c
docker exec dsv4-decode tmux send-keys -t decode C-c
```

After startup, verify readiness and try a request via the Router on B.

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8110/health
curl --noproxy '*' -fsSN http://127.0.0.1:8110/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"What is 1+1?"}],"max_tokens":32,"stream":true}'
```

### 3. Upgrade the components inside the container

The baked Serving tree is at `/workspace/pypto-serving` with Lib in
`pypto-lib/`. The version record is `/workspace/pd/versions.json`. Use
`/workspace/versions` for new checkouts and environments. Run the following
commands in a shell inside the relevant container.

```bash
mkdir -p /workspace/versions
cp /workspace/pd/components.env /workspace/versions/components.next.env
```

#### Serving and its Lib submodule

Clone the desired Serving ref and initialize the Lib commit recorded by that
ref. The command below uses the release branch as an example.

```bash
next_serving=/workspace/versions/serving-next
git clone --branch dsv4-a3-ready https://github.com/sjduan/pypto-serving.git "$next_serving"
git -C "$next_serving" submodule update --init pypto-lib
```

To try a different Lib revision with that Serving checkout, fetch the
compatible ref from the Lib remote. `LIB_REF` is the Lib branch, tag, or full
commit to qualify.

```bash
git -C "$next_serving/pypto-lib" fetch origin "$LIB_REF"
git -C "$next_serving/pypto-lib" checkout --detach FETCH_HEAD
```

Set `SERVING_CHECKOUT=/workspace/versions/serving-next` in
`components.next.env`. The launcher resolves Lib within that checkout.

#### PyPTO, Simpler, and PTO-ISA

For PyPTO, check out the desired `PYPTO_REF` and initialize its Simpler
submodule. For a Simpler change, choose a PyPTO ref that pins the desired
Simpler commit. The Simpler A2/A3 build takes PTO-ISA from its `pto_isa.pin`.

```bash
next_sdk=/workspace/versions/sdk-next
mkdir -p "$next_sdk"
git clone https://github.com/hw-native-sys/pypto.git "$next_sdk/pypto"
git -C "$next_sdk/pypto" checkout --detach "$PYPTO_REF"
git -C "$next_sdk/pypto" submodule update --init --recursive runtime
```

Build and install the PyPTO and `build_package_a2a3` Simpler packages in a
new Python 3.11 environment using the [SDK installation guide](https://github.com/sjduan/pypto-serving/blob/60a525f294e6f691d56e75c3cb682ea71fc5befe/docs/get-started/installation.md).
Include Serving's runtime dependencies and the matching native `_task_interface`
in that environment. Set `PYPTO_CHECKOUT`, `SIMPLER_CHECKOUT`,
`PTO_ISA_CHECKOUT`, and `RUNTIME_VENV` in `components.next.env` to the
checkouts and installed environment produced by the build. To keep the
current compiler, set `PTOAS_VENV` to its existing directory.

#### PTOAS

Use a compatible ARM64 Python 3.11 wheel in its own environment. Set
`PTOAS_VENV=/workspace/versions/ptoas-next` in `components.next.env`.

```bash
next_ptoas=/workspace/versions/ptoas-next
/workspace/pd/run python -m venv --without-pip "$next_ptoas"
/workspace/pd/run python -m pip --python "$next_ptoas" install /path/to/ptoas-aarch64.whl
```

#### Activate or roll back

Use the candidate file to check the selected tools and import paths. The
active service keeps its original settings until its next start.

```bash
export PD_COMPONENTS_FILE=/workspace/versions/components.next.env
/workspace/pd/run pypto-serving --help
/workspace/pd/run python -c 'import pypto, _task_interface, ptoas; print(pypto.__file__, _task_interface.__file__, ptoas.__file__)'
/workspace/pd/run ptoas --version
unset PD_COMPONENTS_FILE
```

Drain and stop the affected services, then apply the candidate on their
containers. Use the same service start commands and verify readiness and a
generation request. Run Router, Prefill, and Decode with the same PD protocol.

```bash
cp /workspace/pd/components.env /workspace/versions/components.previous.env
cp /workspace/versions/components.next.env /workspace/pd/components.env
```

For rollback, stop the affected services, restore `components.previous.env`
to `/workspace/pd/components.env`, and restart them. The configuration and
component changes survive service and container restarts. Before replacing
a container, retain its configuration in the versions volume. The JIT
volume retains compiled kernels.

[PD deployment guide](https://github.com/sjduan/pypto-serving/blob/60a525f294e6f691d56e75c3cb682ea71fc5befe/docs/user-guide/pd-disaggregation.md)

## Layout

```text
pypto_serving/
  cli/                         pypto-serving CLI implementation
  config/                      runtime, generation, and parallel configuration
  serving/                     engine, scheduler, KV cache, HTTP server, workers
  model/                       loading, common runtime, Qwen, and DeepSeek integrations
  worker/                      Simpler worker wrapper for NPU dispatch
  tools/profile/               Chrome-trace profiling support
pypto-lib/                     submodule providing model-specific PyPTO kernels
scripts/
  convert_deepseek_v4_to_w8a8.py  DeepSeek V4 checkpoint converter
tests/                         host-side unit tests and CI NPU accuracy guards
```

## Quick Checks

Initialize the kernel submodule after cloning:

```bash
git submodule update --init --recursive
python -m pip install --no-deps -e .
```

Show CLI help:

```bash
pypto-serving --help
```

## NPU Generation (offline)

Offline generation runs through the same engine as serving (scheduler, worker process, KV cache) from the `pypto-serving` CLI, without opening a port:

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --platform a2a3 \
  --device 0 \
  --max-model-len 512 \
  --prompt 'Huawei is' \
  --generate-config '{"max_new_tokens": 5}'
```

DeepSeek V4 Flash W8A8 offline generation on eight devices:

```bash
pypto-serving \
  --model /path/to/dsv4-flash-w8a8 \
  --devices 0,1,2,3,4,5,6,7 \
  --dp 8 --ep 8 \
  --max-model-len 512 \
  --long-prefill-token-threshold 2048 \
  --prompt 'Huawei is' \
  --generate-config '{"max_new_tokens": 20}' \
  --no-enable-prefix-caching \
  --num-speculative-tokens 1
```

Repeat `--prompt` for offline continuous batching. Add `--profile` to capture the generation window.

## HTTP Serving (OpenAI-compatible API)

Start the serving server with a multiprocess worker:

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --backend npu \
  --platform a2a3 \
  --device 0 \
  --max-model-len 512 \
  --port 8899
```

Send a generation request after the server logs `Application startup complete`:

```bash
# Health check
curl --noproxy "*" http://127.0.0.1:8899/health

# Completion
curl --noproxy "*" http://127.0.0.1:8899/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Huawei is", "max_tokens": 32, "temperature": 0.0}'

# Streaming
curl --noproxy "*" http://127.0.0.1:8899/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Huawei is", "max_tokens": 32, "stream": true}'

# Chat completion
curl --noproxy "*" http://127.0.0.1:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is 1+1?"}], "max_tokens": 32}'
```

Requests that omit sampling fields use the server-wide `GenerateConfig`
defaults for every model: `temperature=0.0` (greedy decoding) and `top_p=1.0`.
Override them per request or with `--generate-config` when starting the server.

## Local Monitoring

The serving process exposes cumulative engine metrics at `/metrics` in
Prometheus text format, including `vllm:` families for existing vLLM dashboards,
and at `/metrics/json` as structured JSON. Metrics cover
request latency, token traffic and throughput inputs, scheduler queues, KV cache
usage, prefix-cache hits, request outcomes, and MTP/DSpark draft acceptance,
acceptance length, and speculation fallbacks.

For a self-contained local dashboard with SQLite history, start the companion
tool from the repository root:

```bash
python -m tools.monitor \
  --target http://127.0.0.1:8899 \
  --port 9090
```

Open <http://127.0.0.1:9090>. See
[`tools/monitor/README.md`](tools/monitor/README.md) for retention, database, and
timezone options.

## Notes

- All model/device/runtime options are passed via CLI arguments. Run `pypto-serving --help` for the exact arguments available in the installed package. See `docs/cli-reference/pypto-serving.md` for the documented reference.
- Parallel serving notes live in `docs/user-guide/parallel.md`.
- DeepSeek V4 checkpoint preparation lives in [the MTP model guide](docs/models/deepseek-v4/mtp.md#checkpoint-conversion).
- Generated kernel artifacts are written under `build_output/` and are ignored by git.
- This repository expects PyPTO, CANN, torch, safetensors, transformers, and the local Ascend runtime environment to be available in the active Python environment.
- `pypto-lib/` is not included in the wheel. An editable checkout discovers its kernel submodule automatically; for any other installation, set `PYPTO_LIB_ROOT` to the root of a `pypto-lib` checkout before loading a model.
