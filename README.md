# PyPTO Serving · 昇腾 A3 双机 PD 镜像

**简体中文** · [English](https://github.com/sjduan/pypto-serving/blob/main/README.en.md) · [GitHub 镜像仓](https://github.com/sjduan/pypto-serving/pkgs/container/pypto-serving-pd) · [项目文档](https://github.com/hw-native-sys/pypto-serving/tree/main/docs)

<a name="heterogeneous-prefilldecode-deployment"></a>

## 选择镜像

以下三个版本都用于两台 Linux ARM64 昇腾 A3 主机，每台 16 张 NPU。下文用 A 表示 Prefill 主机，B 表示 Decode 主机。请在两端使用同一个标签和同一套模型权重。

| 模型 | 镜像标签 | 部署方式 | 本指南每端 DDR | Router |
| --- | --- | --- | ---: | --- |
| **DeepSeek V4.1 Flash** | `v41-a3-20261225-bf9dfa14` | [原生 HCCS（默认）](#v41-hccs) · [Mooncake / RoCE](#v41-mooncake) | 800 GB | A · 19460 |
| DeepSeek V4 Flash | `20261221-hccs-fb8a9b75-arm64` | [原生 HCCS](#native-hccs) | 关闭 | B · 8110 |
| DeepSeek V4 Flash | `20261211-60a525f-lib8184e6d-arm64` | [Mooncake / RoCE](#mooncake-roce) | 800 GB | B · 8110 |

**V4.1 的两种网络使用同一镜像。** 使用 `pd-init` 生成配置，用 `dsv41-pd` 启动服务，请求模型名为 `dsv41`。后两版 V4 使用 `dsv4-pd` 和 `dsv4`，部署步骤见下方各自章节。

## DeepSeek V4.1 Flash · A3 双机部署

| 角色 | 主机 | 并行配置 | 每节点最大序列数 | HTTP | 控制端口 |
| --- | --- | --- | ---: | ---: | ---: |
| Prefill | A | DP4 × TP4，EP16 | 32 | 19461 | 29461（HCCS） |
| Decode | B | DP16 × TP1，EP16，K5，FusedMoE | 64 | 19462 | 29462 |
| Router | A，复用 Prefill 容器 | 容量 256，最多 32 条在途 Prefill | — | 19460 | — |

- 两端使用 `DeepSeek-V4.1-Flash-1017-w8a8`，上下文 1,048,576 tokens，开启 Prefix Cache、Bounded Replay、异步调度和 device Engram。P 每组每轮最多 8,192 tokens，全节点 32,768，单请求阈值 8,192，HBM 利用率 0.97。
- 本指南的 HCCS 和 Mooncake 部署均显式设置 `PD_DDR_BYTES=800000000000`，即 **P、D 各 800 GB**。省略该变量时，已发布镜像会使用内置值 512 GB。每端 DDR 与 Engram 共享区（约 189 GiB）合计约 934 GiB，还需为权重转换和运行时留足内存。下例使用独立的 1 TiB 共享内存上限，按需分配。要关闭 DDR，将两端容器命令中的 `PD_DDR_BYTES` 改为 `0`。
- 镜像内含 Serving [`bf9dfa14`](https://github.com/sjduan/pypto-serving/commit/bf9dfa1418acb3c509b1c674f0d63a7c07e26d25)、Lib `5c979fab`、PyPTO `6f78f874`、Simpler `10d60254`、PTOAS 0.80、CANN 9.1.0 和 Mooncake。宿主机提供驱动和权重。仅向可信网络开放服务及控制端口。
- **验证范围**　已检查两套后端配置、模块加载、HCCS 双向 TLS、P/D 图预编译与缓存重载、Router 启停。此镜像尚未完成双机带权重推理验证。请在目标集群按第 4 步验证实际交接和输出。

### 1. 拉取镜像

两台主机分别在 Bash 中执行。使用任务队列的集群，按本机规则申请设备，将第 3 步起的设备操作放在获配的任务内，直到服务退出再归还设备。

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:v41-a3-20261225-bf9dfa14
docker pull "$PD_IMAGE"
docker run --rm --network none "$PD_IMAGE" cat /workspace/pd/versions.json
```

发布摘要为 `sha256:11730b8b85e66da13ffed709a408fbf8641cb83a5c4ec6ea8eafe922125965cd`。本页的 GHCR 地址可直接使用，无需另打镜像内说明所用的本地标签。

### 2. 选择一种传输后端

在一台可信主机上执行一次。把两个示例地址换成两端互通的实际 IPv4 地址。保留第 1 步设置的 `PD_IMAGE`。每次部署使用新的空目录。

```bash
P_IP=192.0.2.10
D_IP=192.0.2.20
BOOT=$(mktemp -d "$HOME/dsv41-bootstrap.XXXXXX")
echo "$BOOT"
```

<a name="v41-hccs"></a>

#### 方案 A · 原生 HCCS（默认）

两端须在同一 SuperPoD 内，驱动支持 Fabric V2，Linux 支持 pidfd。P 映射 D 的 HBM，通过 HCCS 直接写入 KV。确保两端的 29461、29462 控制链路可达。`pd-init` 默认使用 `--provider hccs`，启动器设置 `HCCL_INTER_HCCS_DISABLE=FALSE`。

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$BOOT:/out" "$PD_IMAGE" pd-init "$P_IP" "$D_IP" /out
```

将同一份 `$BOOT/pd.json` 分发到两机的 `$HOME/dsv41-hccs/`。通过安全通道，**只给 A 复制 `$BOOT/prefill/`，只给 B 复制 `$BOOT/decode/`**，保留子目录名。每个目录含 `ca.pem`、`cert.pem`、`key.pem`，私钥权限保持 600。两机必须共用这次签发的 CA，证书 SAN 与配置 IP 一致。第 3 步用 `backend=hccs`。

<a name="v41-mooncake"></a>

#### 方案 B · Mooncake / RoCE

确认两端 NPU 的 RoCE 网卡、设备 IP 和路由可达，并允许 Mooncake 动态端口和 D 的控制端口 29462。镜像已包含 Mooncake。入口设置 `HCCL_INTRA_ROCE_ENABLE=1`，Host 和 NPU 的 HCCL 端口范围默认均为 `auto`。

```bash
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$BOOT:/out" "$PD_IMAGE" pd-init "$P_IP" "$D_IP" /out --provider mooncake
```

只将同一份 `$BOOT/pd.json` 分发到两机的 `$HOME/dsv41-mooncake/`，无需挂载 HCCS 证书。第 3 步用 `backend=mooncake`。

**切换后端**　先按第 5 步完整停服，再从第 2 步用新目录生成并分发另一套配置，按第 3 步创建对应容器。实际数据通道由 `pd.json` 的 `pd.provider` 决定。只改环境变量或容器名不会切换后端。

### 3. 创建容器并检查配置

两台主机分别执行。把 `backend` 设为第 2 步所选值，A 设 `role=prefill`，B 设 `role=decode`。按实际路径修改 `MODEL`。示例使用设备 0–15，执行前确认已获配这些设备。按宿主机环境补齐驱动挂载。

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

两端均应输出 `HOST_CONFIG_OK`。按本指南的 HCCS 配置，A 应显示 `hccs prefill 4 4 32 800000000000`，B 应显示 `hccs decode 16 1 64 800000000000`。RoCE 模式的后端应为 `mooncake`。该命令只检查配置和依赖。此时容器常驻，模型尚未启动。

### 4. 启动服务并验证 P → D

沿用第 3 步的 Bash 变量，重新登录后需重设 `backend` 和 `role`。首次启动需编译算子并加载权重。服务在容器内的独立 tmux 会话中运行，默认 `ASCEND_GLOBAL_LOG_LEVEL=3`。

**先在 B 启动 Decode。**

```bash
docker exec "dsv41-$backend-decode" tmux new-session -d -s decode \
  '/workspace/pd/run dsv41-pd decode >> /workspace/decode.log 2>&1'
```

**再在 A 启动 Prefill 和 Router。**

```bash
docker exec "dsv41-$backend-prefill" tmux new-session -d -s prefill \
  '/workspace/pd/run dsv41-pd prefill >> /workspace/prefill.log 2>&1'
docker exec "dsv41-$backend-prefill" tmux new-session -d -s router \
  '/workspace/pd/run dsv41-pd router >> /workspace/router.log 2>&1'
```

在各自主机查看模型日志。

```bash
docker exec "dsv41-$backend-$role" tail -n 60 "/workspace/$role.log"
```

在 A 检查 Router。初始化期间可能返回 HTTP 503 和 `no_replicas`。等到 `status=ok`、`replicas_ready=2`、`compatible_pairs=1` 后再发送请求。

```bash
docker exec "dsv41-$backend-prefill" tail -n 30 /workspace/router.log
curl --noproxy '*' -sS http://127.0.0.1:19460/health
```

在 A 通过 Router 验证流式输出。默认开启 thinking，示例显式使用高推理强度、温度 0，允许正常 EOS。

```bash
curl --noproxy '*' -fsSN http://127.0.0.1:19460/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv41","temperature":0,"reasoning_effort":"high","messages":[{"role":"user","content":"What is 7 plus 2?"}],"max_tokens":256,"stream":true,"stream_options":{"include_usage":true}}'
```

检查思考内容、答案 9、正常结束原因、`usage` 和最后的 `[DONE]`。若健康检查通过但首条请求失败，HCCS 路径先检查两边证书、控制端口及 Fabric 映射，Mooncake 路径先检查 RoCE 网卡与端口。

### 5. 关停和重启

停止接收新请求，等在途请求排空，确认无活动传输、源页引用和 D 端预留。按 Router → P → D 的顺序**逐条**执行。每次查看对应的 `/workspace/<角色>.log`，确认会话退出再继续。停 D 前须确认 P 已解除对 D 的映射。若出现资源回收超时，先核对进程及设备占用。

```bash
# A
docker exec "dsv41-$backend-prefill" tmux send-keys -t router C-c
# A
docker exec "dsv41-$backend-prefill" tmux send-keys -t prefill C-c
# B
docker exec "dsv41-$backend-decode" tmux send-keys -t decode C-c
```

同一配置可在原容器中重做第 4 步。容器内交互调试先执行 `source /workspace/pd/env.sh`。源码在 `/workspace/pypto-serving`，SDK 在 `/workspace/sdk`，版本记录在 `/workspace/pd/versions.json`。

## DeepSeek V4 Flash · 12 月 21 日与 12 月 11 日镜像

原生 HCCS 选择 12 月 21 日版，Mooncake / RoCE 选择 12 月 11 日版。均使用 DeepSeek V4 Flash DSpark K5 W8A8 权重，P、D 和 Router 使用同一标签。这两版的 **Router 在 B 机的独立容器中运行**。

| 角色 | 主机 | Attention DP × TP | MoE EP | LM-head TP | 每节点序列数 | 每节点每步 token 数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Prefill | A | 4 × 4 | 16 | 4 | 16 | 32,768 |
| Decode | B | 16 × 1 | 16 | 4 | 128 | 768 |
| Router | B | — | — | — | — | — |

<a name="native-hccs"></a>

## V4 Flash · 原生 HCCS 部署

这套镜像用于同一 SuperPoD 内的两台 ARM64 昇腾 A3 主机，每台 16 张卡，运行 DeepSeek V4 Flash DSpark K5。P 通过 Simpler Fabric V2 映射 D 的 HBM，以 ACL 异步 D2D 写入 KV。配置中显式选择 `hccs`，不会自动切到 Mooncake。两端需要支持 Fabric V2 的驱动、支持 pidfd 的 Linux 和同一份 W8A8 模型。镜像不含模型权重、宿主机驱动、私钥或压测数据。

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

镜像内已编译 PyPTO 和 Simpler，包含 CANN 9.1.0、Git、Vim、curl、top、tmux 和 OpenSSL。使用 [Serving #491](https://github.com/hw-native-sys/pypto-serving/pull/491) 实测的五文件 Lib 兼容补丁，已应用在内置 Lib，原补丁见 `/workspace/pd/compat/dspark.patch`。不要重复应用。默认开启 JIT 缓存，模型首次启动仍需要编译算子和加载权重。

### 1. 生成一套双机配置和证书

在一台可信的 ARM64 主机上执行一次。把示例地址替换成两机互通的 IPv4 地址。使用新的空目录。工具生成一个临时专用 CA，为两个角色分别签发有效期 365 天的证书，然后删除 CA 私钥。

```bash
PD_IMAGE=ghcr.io/sjduan/pypto-serving-pd:20261221-hccs-fb8a9b75-arm64
docker pull "$PD_IMAGE"
mkdir -m 700 "$PWD/pd-bootstrap"
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/pd-bootstrap:/out" "$PD_IMAGE" pd-init 192.0.2.10 192.0.2.20 /out
```

通过安全通道把相同的 `pd.json` 放到两机的 `$HOME/dsv4-hccs/`。只将 `prefill/` 复制到 A 的该目录，只将 `decode/` 复制到 B 的该目录。每个角色目录应包含 `ca.pem`、`cert.pem` 和仅部署用户可读的 `key.pem`。Router 只挂载 JSON。也可使用自己的专用 CA，证书需支持 TLS 1.3 双向认证，SAN 必须匹配配置地址。保持控制端口双向连通，HTTP 接口只开放给可信网络。

### 2. 创建常驻容器

两机都执行下方命令。设置实际权重目录，A 使用 `role=prefill`，B 改为 `role=decode`。示例与双机测试一样使用独立的 1 TiB 共享内存上限，按实际使用分配。创建容器不会拉起模型。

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

在 B 的同一终端再创建 Router 容器。

```bash
docker run -d --init --network host --name dsv4-router \
  --mount "type=bind,src=$PD_DIR/pd.json,dst=/config/pd.json,readonly" \
  -v hccs-router-versions:/workspace/versions "$PD_IMAGE"
```

### 3. 启动服务和验链

在相应主机上分别执行。先启动 D 和 P，再启动 Router 触发两端验链。只看到 Uvicorn 启动不代表已建链。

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

等两端都就绪、Router 通过配对检查并收到完整流式响应。初始化期间 `/internal/pd/descriptor` 可能返回 503。若持续失败，检查 SuperPoD、证书 SAN、两端 TCP 18000 和驱动版本。可在对应机器用 `docker exec dsv4-prefill tmux capture-pane -p -S -100 -t prefill` 查看 P 日志，D 端将两处 `prefill` 换成 `decode`。

默认配置对应这次 DDR OFF 的 C64 测试。两端上下文 1,048,576，输出上限 131,072，K5，开启前缀缓存和异步调度。P 每步 32,768 tokens，每组 8,192，最多 16 条，HBM 利用率 0.90，依赖池 131,072。D 每步 768 tokens，最多 128 条，HBM 利用率 0.95。

如需 DDR，启动前在两个模型容器的 `/workspace/pd/components.env` 分别加入 `export PD_DDR_BYTES=50000000000`，即每端 50 GB，并确认主机内存充足。已有预打包权重时，用 `PYPTO_DSPARK_PREPACKED_WEIGHTS` 指向角色对应的容器内文件，P 用 TP4，D 用 TP1。可用 `/workspace/pd/run pypto-prepack-deepseek-dspark --help` 查看生成参数。

### 4. 关停和重启

先停新请求并等在途请求排空，再按 Router → Prefill → Decode 逐个停止。每步等对应会话退出后再继续。P 需要先确认解除对 D 的映射，解除未确认时请检查两端日志，不能依赖 Mooncake 的 600 秒回收。容器保持运行，重新执行第 3 步即可重启服务。

```bash
# B
docker exec dsv4-router tmux send-keys -t router C-c
# A
docker exec dsv4-prefill tmux send-keys -t prefill C-c
# B
docker exec dsv4-decode tmux send-keys -t decode C-c
```

切换组件时，先在 `/workspace/versions` 准备新版本，再复制并修改 `/workspace/pd/components.env`。HCCS 使用 Python 3.12 的 ARM64 扩展。Lib 跟随 `SERVING_CHECKOUT/pypto-lib`，PyPTO 和 Simpler 需要匹配并支持跨机 Fabric 导出。用 `/workspace/pd/run cat /workspace/pd/versions.json` 查看出厂版本。三端应使用同版 PD 协议。

<a name="mooncake-roce"></a>

## V4 Flash · Mooncake / RoCE 部署

### 部署拓扑与组件版本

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

### 1. 启动容器

在两台主机上将以下配置保存为 `pd.json`，并把示例 IP 换成实际可达的 P、D 地址。模型的 HTTP 端口为 8000，Decode 的控制端口为 18000，Router 监听 8110。PD 控制端口和 Mooncake 端点使用支持 RoCE 的内网。

```json
{
  "replicas": [
    {"host": "192.0.2.10", "port": 8000, "role": "prefill"},
    {"host": "192.0.2.20", "port": 8000, "role": "decode"}
  ],
  "pd": {"capacity": 256}
}
```

在两台主机上执行以下设置，并填写各自的配置和权重路径。各服务可以单独停止或重启，容器会继续运行。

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

在 A 机执行 `start_model_container prefill`，在 B 机执行以下命令。

```bash
start_model_container decode
docker run -d --init --name dsv4-router --network host \
  --mount "type=bind,source=$PD_CONFIG,target=/config/pd.json,readonly" \
  --mount "type=volume,source=dsv4-router-versions,target=/workspace/versions" \
  "$PD_IMAGE"
```

### 2. 启动和重启服务

先在 B 机启动 Decode，再在 A 机启动 Prefill，最后在 B 机启动 Router。请在对应主机执行各条命令。断开主机连接后，服务仍会在各自的 tmux 会话中运行。

```bash
docker exec dsv4-decode tmux new-session -d -s decode '/workspace/pd/run dsv4-pd decode'
docker exec dsv4-prefill tmux new-session -d -s prefill '/workspace/pd/run dsv4-pd prefill'
docker exec dsv4-router tmux new-session -d -s router '/workspace/pd/run dsv4-pd router'
```

启动脚本默认使用 1,048,576 token 的上下文长度和 0.95 的 HBM 利用率，每个模型节点分配 800 GB DDR 池。主机内存和共享内存需容纳配置的 DDR 池和运行时开销。需要调整时，可在 `/workspace/pd/components.env` 中导出 `PD_DDR_BYTES`、`PD_MAX_MODEL_LEN` 和 `PD_MEMORY_UTILIZATION`。若要将 Decode 节点的序列数上限设为 256，在同一文件中导出 `PD_DECODE_SEQS_PER_DP=16`。此版本的 CLI 上限按 DP 分区设置。

使用 `docker exec dsv4-prefill tmux capture-pane -p -S -100 -t prefill` 可查看 Prefill 日志。等在途请求处理完毕后，按以下顺序停止 Router、Prefill 和 Decode，并等各会话退出。再次执行对应的启动命令即可在原容器内重启服务。

```bash
docker exec dsv4-router tmux send-keys -t router C-c
docker exec dsv4-prefill tmux send-keys -t prefill C-c
docker exec dsv4-decode tmux send-keys -t decode C-c
```

启动后，在 B 机通过 Router 检查服务是否就绪，并发起一次生成请求。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8110/health
curl --noproxy '*' -fsSN http://127.0.0.1:8110/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dsv4","messages":[{"role":"user","content":"What is 1+1?"}],"max_tokens":32,"stream":true}'
```

[12 月 11 日镜像的组件升级与回滚说明](https://github.com/sjduan/pypto-serving/blob/8265aaa222cf1f57bed663f54bfbaf97a9933dc6/README.md#3-在容器内升级组件)
