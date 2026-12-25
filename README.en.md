# PyPTO Serving · Two-host PD images for Ascend A3

[简体中文](https://github.com/sjduan/pypto-serving/blob/main/README.md) · **English** · [GitHub Container Registry](https://github.com/sjduan/pypto-serving/pkgs/container/pypto-serving-pd) · [Project documentation](https://github.com/hw-native-sys/pypto-serving/tree/main/docs)

<a name="heterogeneous-prefilldecode-deployment"></a>

## Choose an image

These three releases target two Linux ARM64 Ascend A3 hosts with 16 NPUs each. A runs Prefill and B runs Decode. Use the same image tag and checkpoint on both hosts.

| Model | Image tag | Transport | DDR per node in this guide | Router |
| --- | --- | --- | ---: | --- |
| **DeepSeek V4.1 Flash** | `v41-a3-20261225-bf9dfa14` | [Native HCCS (default)](#v41-hccs) · [Mooncake / RoCE](#v41-mooncake) | 800 GB | A · 19460 |
| DeepSeek V4 Flash | `20261221-hccs-fb8a9b75-arm64` | [Native HCCS](#native-hccs) | Off | B · 8110 |
| DeepSeek V4 Flash | `20261211-60a525f-lib8184e6d-arm64` | [Mooncake / RoCE](#mooncake-roce) | 800 GB | B · 8110 |

**One V4.1 image supports both transports.** Generate the configuration with `pd-init`, launch services with `dsv41-pd`, and send requests to model `dsv41`. The two V4 releases below use `dsv4-pd` and model `dsv4`.

## DeepSeek V4.1 Flash on two A3 hosts

| Role | Host | Parallelism | Max sequences per node | HTTP | Control |
| --- | --- | --- | ---: | ---: | ---: |
| Prefill | A | DP4 × TP4, EP16 | 32 | 19461 | 29461 (HCCS) |
| Decode | B | DP16 × TP1, EP16, K5, FusedMoE | 64 | 19462 | 29462 |
| Router | A, inside the Prefill container | Capacity 256, up to 32 in-flight Prefill requests | — | 19460 | — |

- Both nodes use `DeepSeek-V4.1-Flash-1017-w8a8` with a 1,048,576-token context, prefix caching, bounded replay, asynchronous scheduling and device Engram. Prefill uses 8,192 tokens per DP group per step, 32,768 across the node, an 8,192-token per-request threshold and 0.97 HBM utilization.
- This guide sets `PD_DDR_BYTES=800000000000` for both HCCS and Mooncake, giving **800 GB each to P and D**. Omitting the variable selects the published image’s built-in 512 GB. Allow about 934 GiB per host for DDR and shared Engram data (about 189 GiB) combined, plus headroom for weight conversion and the runtime. The private 1 TiB shared-memory limit below is allocated on demand. To disable DDR, set `PD_DDR_BYTES` to `0` on both hosts when creating the containers.
- The image includes Serving [`bf9dfa14`](https://github.com/sjduan/pypto-serving/commit/bf9dfa1418acb3c509b1c674f0d63a7c07e26d25), Lib `5c979fab`, PyPTO `6f78f874`, Simpler `10d60254`, PTOAS 0.80, CANN 9.1.0 and Mooncake. Supply the host driver and weights separately. Restrict HTTP and control ports to a trusted network.
- **Validation scope.** The checks covered both provider configurations, module imports, mutual TLS for HCCS, compilation and cache reload for P/D graphs, and Router startup and shutdown. A two-host inference run with real weights is still pending for this image. Use step 4 to verify handoff and generation on your cluster.

### 1. Pull the image

Run this in Bash on both hosts. On a managed cluster, request devices through the local queue before the device steps in section 3 and keep the allocation until shutdown.

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:v41-a3-20261225-bf9dfa14
docker pull "$PD_IMAGE"
docker run --rm --network none "$PD_IMAGE" cat /workspace/pd/versions.json
```

The published digest is `sha256:11730b8b85e66da13ffed709a408fbf8641cb83a5c4ec6ea8eafe922125965cd`. The GHCR reference works directly, without the local tag shown inside the image.

### 2. Choose one transport

Run the following once on a trusted host. Replace the sample addresses with the two reachable IPv4 addresses. Keep `PD_IMAGE` from step 1 and generate each deployment in a fresh directory.

```bash
P_IP=192.0.2.10
D_IP=192.0.2.20
BOOT=$(mktemp -d "$HOME/dsv41-bootstrap.XXXXXX")
echo "$BOOT"
```

<a name="v41-hccs"></a>

#### Option A · Native HCCS (default)

Use two hosts in the same SuperPoD with Fabric V2 capable drivers and Linux pidfd support. P maps D's HBM and writes KV data over HCCS. Allow the two control endpoints on ports 29461 and 29462 to communicate. `pd-init` defaults to `--provider hccs`. The launcher sets `HCCL_INTER_HCCS_DISABLE=FALSE`.

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$BOOT:/out" "$PD_IMAGE" pd-init "$P_IP" "$D_IP" /out
```

Distribute the same `$BOOT/pd.json` to `$HOME/dsv41-hccs/` on both hosts. Use a secure channel to copy **only `$BOOT/prefill/` to A and only `$BOOT/decode/` to B** under that directory, retaining the role names. Each role directory contains `ca.pem`, `cert.pem` and `key.pem`. Keep each private key at mode 600. Both peers must use the same CA and the certificate SANs must match the configured IPs. Use `backend=hccs` in step 3.

<a name="v41-mooncake"></a>

#### Option B · Mooncake / RoCE

Check NPU RoCE interfaces, device IPs and routing on both hosts. Allow dynamic Mooncake ports and the Decode control endpoint on 29462. Mooncake is included. The launcher sets `HCCL_INTRA_ROCE_ENABLE=1` and defaults the HCCL host and NPU socket port ranges to `auto`.

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$BOOT:/out" "$PD_IMAGE" pd-init "$P_IP" "$D_IP" /out --provider mooncake
```

Copy only the generated `$BOOT/pd.json` to `$HOME/dsv41-mooncake/` on both hosts. Omit HCCS credentials. Set `backend=mooncake` in step 3.

**Switching transports.** Complete step 5 first. Generate and distribute a fresh configuration in a new directory using step 2, then create the corresponding containers in step 3. The `pd.provider` field in `pd.json` selects the transport. Changing only an environment variable or container name leaves that field unchanged.

### 3. Create the containers and check the configuration

Run the block on each host. Set `backend` to the choice from step 2, use `role=prefill` on A and `role=decode` on B, and adjust `MODEL` to the local checkpoint directory. The example expects devices 0–15 to be assigned to this deployment. Adapt the driver mounts to your host.

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:v41-a3-20261225-bf9dfa14
backend=hccs
role=prefill
PD_DIR="$HOME/dsv41-$backend"
MODEL=/mnt/data/models/DeepSeek-V4.1-Flash-1017-w8a8
node="dsv41-$backend-$role"

(
  set -eu
  test -r "$MODEL/config.json"
  test -s "$PD_DIR/pd.json"
  devices=(--device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc)
  for i in {0..15}; do devices+=(--device "/dev/davinci$i"); done
  mounts=(--mount "type=bind,src=$PD_DIR/pd.json,dst=/config/pd.json,readonly")
  for path in /usr/local/Ascend/driver/lib64 /usr/local/Ascend/driver/version.info \
    /etc/ascend_install.info /etc/hccn.conf /usr/local/dcmi \
    /usr/local/Ascend/driver/tools/hccn_tool /usr/local/bin/npu-smi; do
    [[ ! -e "$path" ]] || mounts+=(--mount "type=bind,src=$path,dst=$path,readonly")
  done
  if [[ "$backend" == hccs ]]; then
    for f in ca.pem cert.pem key.pem; do test -r "$PD_DIR/$role/$f"; done
    mounts+=(--mount "type=bind,src=$PD_DIR/$role,dst=/config/tls,readonly")
  fi
  docker run -d --init --name "$node" --network host --ipc private --shm-size 1t \
    --cap-add IPC_LOCK --cap-add SYS_NICE --ulimit memlock=-1:-1 \
    "${devices[@]}" "${mounts[@]}" \
    --mount "type=bind,src=$MODEL,dst=/models/DeepSeek-V4.1-Flash-1017-w8a8,readonly" \
    -v "$node-jit:/var/cache/pypto" -v "$node-state:/root/.local/state" \
    -e PD_DDR_BYTES=800000000000 "$PD_IMAGE"
  docker exec -e PD_CHECK_ONLY=1 "$node" /workspace/pd/run dsv41-pd "$role"
)
```

Look for `HOST_CONFIG_OK` on both hosts. With the HCCS settings above, expect `hccs prefill 4 4 32 800000000000` on A and `hccs decode 16 1 64 800000000000` on B. For RoCE the provider should be `mooncake`. At this point the containers are running and the configuration and dependencies have been checked. The models start in step 4.

### 4. Start the services and verify P → D

Keep the Bash variables from step 3. Set `backend` and `role` again if you reconnect. The first start compiles operators and loads weights. Each service runs in a separate tmux session inside its container with `ASCEND_GLOBAL_LOG_LEVEL=3` by default.

**Start Decode on B first.**

```bash
docker exec "dsv41-$backend-decode" tmux new-session -d -s decode \
  '/workspace/pd/run dsv41-pd decode >> /workspace/decode.log 2>&1'
```

**Then start Prefill and the Router on A.**

```bash
docker exec "dsv41-$backend-prefill" tmux new-session -d -s prefill \
  '/workspace/pd/run dsv41-pd prefill >> /workspace/prefill.log 2>&1'
docker exec "dsv41-$backend-prefill" tmux new-session -d -s router \
  '/workspace/pd/run dsv41-pd router >> /workspace/router.log 2>&1'
```

Inspect each model log on its host.

```bash
docker exec "dsv41-$backend-$role" tail -n 60 "/workspace/$role.log"
```

Check the Router on A. HTTP 503 and `no_replicas` can occur during initialization. Wait for `status=ok`, `replicas_ready=2` and `compatible_pairs=1` before sending a request.

```bash
docker exec "dsv41-$backend-prefill" tail -n 30 /workspace/router.log
curl --noproxy '*' -sS http://127.0.0.1:19460/health
```

Use the Router on A for this streaming check. Thinking is enabled by default. The example requests high reasoning effort, temperature zero and normal EOS handling.

```bash
curl --noproxy '*' -fsSN http://127.0.0.1:19460/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","temperature":0,"reasoning_effort":"high","messages":[{"role":"user","content":"What is 7 plus 2?"}],"max_tokens":256,"stream":true,"stream_options":{"include_usage":true}}'
```

Verify the reasoning stream, the answer 9, a normal finish reason, `usage` and the final `[DONE]`. If the health check passes but the first request fails, check certificates, control ports and Fabric mappings for HCCS, or RoCE interfaces and ports for Mooncake.

### 5. Stop and restart

Stop new traffic and drain in-flight requests. Confirm transfers, source page references and D reservations have retired. Run the following commands **one at a time** in Router → P → D order. Check the corresponding `/workspace/<role>.log` and wait for each session to exit. Confirm P released its mappings of D before stopping D. Check processes and device ownership if cleanup times out.

```bash
# A
docker exec "dsv41-$backend-prefill" tmux send-keys -t router C-c
# A
docker exec "dsv41-$backend-prefill" tmux send-keys -t prefill C-c
# B
docker exec "dsv41-$backend-decode" tmux send-keys -t decode C-c
```

For the same configuration, repeat step 4 in the existing containers. For interactive debugging run `source /workspace/pd/env.sh` inside the container. The code is under `/workspace/pypto-serving`, the SDK under `/workspace/sdk`, and version metadata in `/workspace/pd/versions.json`.

## DeepSeek V4 Flash · December 21 and December 11 images

Use the December 21 image for HCCS or the December 11 image for Mooncake / RoCE. Both use the DeepSeek V4 Flash DSpark K5 W8A8 checkpoint. Keep the same tag on P, D and the Router. On these two releases, **the Router runs in its own container on B**.

| Role | Host | Attention DP × TP | MoE EP | LM-head TP | Sequences per node | Tokens per step per node |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Prefill | A | 4 × 4 | 16 | 4 | 16 | 32,768 |
| Decode | B | 16 × 1 | 16 | 4 | 128 | 768 |
| Router | B | — | — | — | — | — |

<a name="native-hccs"></a>

## V4 Flash · Native HCCS deployment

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

## V4 Flash · Mooncake / RoCE deployment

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

[Component upgrades and rollback for the December 11 image](https://github.com/sjduan/pypto-serving/blob/8265aaa222cf1f57bed663f54bfbaf97a9933dc6/README.en.md#3-upgrade-the-components-inside-the-container)
