# pypto-serving

**简体中文** · [English](https://github.com/sjduan/pypto-serving/blob/main/README.en.md)

PyPTO Serving 是一个轻量级本地推理框架，可在昇腾 NPU 上通过 PyPTO 算子运行 Qwen3-14B 和 DeepSeek V4 的生成任务。项目提供可安装的 Python 包、模型执行器和命令行入口。

## 文档

完整文档位于 [`docs/`](docs/index.md)。常用入口如下。

- [安装](docs/get-started/installation.md)
- [快速开始](docs/get-started/quickstart.md)
- [在线服务](docs/user-guide/online-serving.md)
- [异构 Prefill/Decode 部署](#heterogeneous-prefilldecode-deployment)
- [命令行参考](docs/cli-reference/pypto-serving.md)
- [模型](docs/models/index.md)

<a name="heterogeneous-prefilldecode-deployment"></a>

## 异构 Prefill/Decode 部署

此 DeepSeek V4 Flash DSpark K5 镜像适用于两台 ARM64 昇腾 A3 主机，每台配有 16 张 NPU。两台主机使用相同的预打包 W8A8 权重和 PD 配置。镜像内置 Serving、Lib、PyPTO、Simpler、PTOAS、Mooncake、CANN，以及 Git、Vim、tmux 等常用工具。

| 角色 | 主机 | Attention DP × TP | MoE EP | LM-head TP | 每节点序列数 | 每节点每步 token 数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Prefill | A | 4 × 4 | 16 | 4 | 16 | 32,768 |
| Decode | B | 16 × 1 | 16 | 4 | 128 | 768 |
| Router | B | — | — | — | — | — |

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

### 3. 在容器内升级组件

镜像内置的 Serving 位于 `/workspace/pypto-serving`，Lib 位于其 `pypto-lib/` 子目录。版本记录见 `/workspace/pd/versions.json`。把新的代码检出目录和运行环境放在 `/workspace/versions` 下，并在对应容器的 shell 中执行以下命令。

```bash
mkdir -p /workspace/versions
cp /workspace/pd/components.env /workspace/versions/components.next.env
```

#### Serving 与 Lib 子模块

克隆所需的 Serving 版本，并初始化该版本固定的 Lib 提交。以下命令以发布分支为例。

```bash
next_serving=/workspace/versions/serving-next
git clone --branch dsv4-a3-ready https://github.com/sjduan/pypto-serving.git "$next_serving"
git -C "$next_serving" submodule update --init pypto-lib
```

若要在此 Serving 版本上验证另一版 Lib，从 Lib 的远程仓库获取兼容版本。将 `LIB_REF` 设为待验证的分支、标签或完整提交 SHA。

```bash
git -C "$next_serving/pypto-lib" fetch origin "$LIB_REF"
git -C "$next_serving/pypto-lib" checkout --detach FETCH_HEAD
```

在 `components.next.env` 中设置 `SERVING_CHECKOUT=/workspace/versions/serving-next`。启动脚本会从该检出目录下加载 Lib。

#### PyPTO、Simpler 与 PTO-ISA

检出所需的 PyPTO 版本 `PYPTO_REF`，并初始化它的 Simpler 子模块。若要更新 Simpler，请选择固定了目标 Simpler 提交的 PyPTO 版本。Simpler 的 A2/A3 构建会按 `pto_isa.pin` 选择 PTO-ISA。

```bash
next_sdk=/workspace/versions/sdk-next
mkdir -p "$next_sdk"
git clone https://github.com/hw-native-sys/pypto.git "$next_sdk/pypto"
git -C "$next_sdk/pypto" checkout --detach "$PYPTO_REF"
git -C "$next_sdk/pypto" submodule update --init --recursive runtime
```

在新的 Python 3.11 环境中，按 [SDK 安装指南](https://github.com/sjduan/pypto-serving/blob/60a525f294e6f691d56e75c3cb682ea71fc5befe/docs/get-started/installation.md) 构建并安装 PyPTO 与 Simpler 的 `build_package_a2a3` 包。该环境还需包含 Serving 的运行时依赖和匹配的原生 `_task_interface` 模块。在 `components.next.env` 中将 `PYPTO_CHECKOUT`、`SIMPLER_CHECKOUT`、`PTO_ISA_CHECKOUT` 和 `RUNTIME_VENV` 指向对应的检出目录和安装完成的环境。若继续使用当前编译器，将 `PTOAS_VENV` 指向其现有目录。

#### PTOAS

将兼容 ARM64 和 Python 3.11 的 wheel 装到独立环境中。在 `components.next.env` 中设置 `PTOAS_VENV=/workspace/versions/ptoas-next`。

```bash
next_ptoas=/workspace/versions/ptoas-next
/workspace/pd/run python -m venv --without-pip "$next_ptoas"
/workspace/pd/run python -m pip --python "$next_ptoas" install /path/to/ptoas-aarch64.whl
```

#### 启用新版本或回滚

使用候选配置检查所选工具和模块的导入路径。运行中的服务会继续使用当前配置，下次启动时再加载新配置。

```bash
export PD_COMPONENTS_FILE=/workspace/versions/components.next.env
/workspace/pd/run pypto-serving --help
/workspace/pd/run python -c 'import pypto, _task_interface, ptoas; print(pypto.__file__, _task_interface.__file__, ptoas.__file__)'
/workspace/pd/run ptoas --version
unset PD_COMPONENTS_FILE
```

等在途请求处理完毕并停止受影响的服务，然后在对应容器中应用候选配置。使用原来的启动命令重启服务，检查服务就绪状态并验证一次生成请求。Router、Prefill 和 Decode 需使用同一版本的 PD 协议。

```bash
cp /workspace/pd/components.env /workspace/versions/components.previous.env
cp /workspace/versions/components.next.env /workspace/pd/components.env
```

回滚时，停止受影响的服务，将 `components.previous.env` 恢复到 `/workspace/pd/components.env`，再重启服务。配置和组件更新在服务或容器重启后仍然有效。替换容器前，请把配置保存在 versions 卷里。JIT 卷用于保留已编译的算子。

[PD 部署指南](https://github.com/sjduan/pypto-serving/blob/60a525f294e6f691d56e75c3cb682ea71fc5befe/docs/user-guide/pd-disaggregation.md)

## 仓库结构

```text
pypto_serving/
  cli/                         pypto-serving 命令行实现
  config/                      运行时、生成和并行配置
  serving/                     引擎、调度器、KV 缓存、HTTP 服务和工作进程
  model/                       模型加载、公共运行时及 Qwen、DeepSeek 接入
  worker/                      用于 NPU 任务下发的 Simpler 工作进程封装
  tools/profile/               Chrome Trace 性能分析支持
pypto-lib/                     提供各模型 PyPTO 算子的子模块
scripts/
  convert_deepseek_v4_to_w8a8.py  DeepSeek V4 权重转换工具
tests/                         主机端单元测试和 CI 的 NPU 精度检查
```

## 快速验证

克隆仓库后，初始化算子子模块并安装 Serving。

```bash
git submodule update --init --recursive
python -m pip install --no-deps -e .
```

查看命令行帮助。

```bash
pypto-serving --help
```

## NPU 离线生成

通过 `pypto-serving` 命令可在本地离线生成。离线生成与在线服务共用引擎、调度器、工作进程和 KV 缓存，无需监听端口。

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --platform a2a3 \
  --device 0 \
  --max-model-len 512 \
  --prompt 'Huawei is' \
  --generate-config '{"max_new_tokens": 5}'
```

以下示例在八张 NPU 上运行 DeepSeek V4 Flash W8A8 离线生成。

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

重复传入 `--prompt` 可启用离线连续批处理。添加 `--profile` 可采集生成阶段的性能数据。

## HTTP 服务（兼容 OpenAI API）

使用多进程 worker 启动 HTTP 服务。

```bash
pypto-serving \
  --model /path/to/Qwen3-14B \
  --backend npu \
  --platform a2a3 \
  --device 0 \
  --max-model-len 512 \
  --port 8899
```

服务日志打印 `Application startup complete` 后，即可发送生成请求。

```bash
# 健康检查
curl --noproxy "*" http://127.0.0.1:8899/health

# 文本生成
curl --noproxy "*" http://127.0.0.1:8899/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Huawei is", "max_tokens": 32, "temperature": 0.0}'

# 流式生成
curl --noproxy "*" http://127.0.0.1:8899/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Huawei is", "max_tokens": 32, "stream": true}'

# 对话生成
curl --noproxy "*" http://127.0.0.1:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is 1+1?"}], "max_tokens": 32}'
```

请求省略采样字段时，所有模型均使用服务端 `GenerateConfig` 的默认值，即 `temperature=0.0`（贪心解码）和 `top_p=1.0`。可在单个请求中覆盖，也可在启动服务时通过 `--generate-config` 设置。

## 本地监控

服务进程通过 `/metrics` 暴露 Prometheus 文本格式的累计引擎指标，通过 `/metrics/json` 提供结构化的 JSON 指标。`vllm:` 指标族可供现有 vLLM 仪表盘使用。指标涵盖请求延迟、token 流量和吞吐统计、调度队列、KV 缓存用量、前缀缓存命中、请求结果，以及 MTP/DSpark 草稿的接受情况、接受长度和推测解码回退。

如需本地仪表盘和 SQLite 历史记录，可从仓库根目录启动监控工具。

```bash
python -m tools.monitor \
  --target http://127.0.0.1:8899 \
  --port 9090
```

打开 <http://127.0.0.1:9090>。数据保留、数据库和时区选项见 [`tools/monitor/README.md`](tools/monitor/README.md)。

## 说明

- 模型、设备和运行时选项均通过 CLI 传入。运行 `pypto-serving --help` 可查看当前安装版本的参数，详见 `docs/cli-reference/pypto-serving.md`。
- 并行服务的说明见 `docs/user-guide/parallel.md`。
- DeepSeek V4 权重准备流程见 [MTP 模型指南](docs/models/deepseek-v4/mtp.md#checkpoint-conversion)。
- 算子编译产物位于 `build_output/`，Git 会忽略该目录。
- 当前 Python 环境需能访问 PyPTO、CANN、torch、safetensors、transformers 和本机昇腾运行时。
- Serving wheel 与 `pypto-lib/` 算子子模块分别提供。以可编辑模式安装 Serving 时会自动找到算子子模块。使用其他安装方式时，请在加载模型前将 `PYPTO_LIB_ROOT` 指向 `pypto-lib` 的检出根目录。
