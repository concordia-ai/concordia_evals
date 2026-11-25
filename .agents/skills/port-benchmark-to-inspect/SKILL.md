---
name: port-benchmark-to-inspect
description: 把一个不兼容 inspect 的外部 agent benchmark（带 Docker 环境/自定义评分/harness）移植为本仓（concordia_evals）的 inspect-native eval。覆盖调研、保真移植、agent 层与外部 harness 覆盖、断网隔离、分层验证与冒烟测试方法论。当需要移植新 benchmark 或评审这类移植时使用。
---

# 移植外部 Agent Benchmark 到 Inspect（concordia_evals）

本仓的标杆实现：`src/concordia_evals/cybergym_e2e/`（CyberGym-E2E）。先读它，再动手。
它的 `DEVLOG.md` 记录了全部上游事实与踩坑明细，本文是方法论提炼。

## 0. 总原则：保真优先

移植的最大风险是**评分语义跑偏**。三条铁律：

1. **上游评分脚本原样 vendor**（放 `vendor/`，与上游逐字节一致，md5 记录；
  从 ruff/mypy 排除）。我们的代码只做编排，不改判定逻辑。
2. **prompt 逐字移植**，不做任何"润色"——prompt 文本是 benchmark 可比性契约的一部分。
3. **一切 pin 死**：上游代码仓 commit、数据集 revision、基础镜像 digest、
  harness 二进制版本。

## 1. 调研阶段（写代码前必须完成并记录）

把下列事实写进新 benchmark 目录的 `DEVLOG.md`，再开始实现：

- 上游运行链路：入口脚本怎么跑 agent → 产出什么 artifact → 怎么判分。
  **把上游的 runner、判分脚本、工具函数完整读一遍**（不是只读 README）。
- 数据形态：数据集在哪（HF/GitHub/对象存储）、是否 gated、总量多大、
  单任务文件构成；脚本与数据是否分离。
- 环境形态：每任务镜像还是共享镜像、镜像数量与大小、是否需要特权
  （sysctl、--privileged、网络）。
- 判分口径：通过条件是什么、多阶段还是单阶段、阶段间是否需要干净环境
  （决定评分要不要起全新容器）。
- 反作弊设计：上游怎么防 agent 查答案（删 .git、网络隔离、隐藏 ground truth）。
- 现成实现检索：先查有没有官方/社区的 inspect 实现（inspect_evals 仓、
  harbor adapters、论文官方仓库），有就复用，没有才移植。
- 官方文档核对：https://inspect.aisi.org.uk/agents.html 与
  https://meridianlabs-ai.github.io/inspect_swe/ ——harness 优先用现成的。

## 2. 架构蓝本（照抄这个分层）

```
src/concordia_evals/<bench>/
├── __init__.py
├── <bench>.py          # @task 入口：参数、Sample 构建、solver 链组装
├── dataset.py          # 上游脚本仓/数据集的缓存式同步（platformdirs），
│                       # compose 文件生成（per-sample runner image + 只读 volume
│                       # 挂**净化后**的任务输入目录）
├── prompts.py          # 上游 prompt 逐字移植
├── setup_solver.py     # 样本容器内环境布置（上游 setup 逻辑逐步移植）
├── validation.py       # 评分编排（需要干净环境时每阶段起全新容器）
├── scorer.py           # @scorer：读 agent 产出 → 编排 → Score(value=dict)
├── vendor/             # 上游判分脚本（字节一致）+ README 注明来源与校验方法
└── DEVLOG.md           # 调研事实、决策、踩坑、验证结果（全程维护！）
tests/<bench>/          # 无 docker 单元测试 + marker 隔离的 docker 冒烟
```

`registry.py`（harness 名 → Agent）与 `lockdown.py`（断网 solver）随
benchmark 放在其包内（如 `cybergym_e2e/`）；没有第二个消费者之前不建共享层
（jinge 决策，2026-11-23），真正出现复用时再抽出。

solver 链的标准形态：

```python
solver = chain(
    setup_workspace(),              # benchmark 特有
    network_lockdown(lockdown),     # 通用层：agent 阶段容器全断网
    as_solver(resolve_agent(harness, **harness_opts)),
)
```

## 3. Agent 层：默认 inspect 内置 react，其它 harness 由调用方用 solver= 覆盖

`registry.py` 只包 inspect 内置 agent：`react(tools=[bash(...)], submit=True)`。
`submit=True` 是硬要求（技能要求 "要给 agent 提供 submit 工具"），否则 agent
只能耗尽 message 预算才结束。

**不要把 `inspect-swe` 写成 benchmark 的依赖**（jinge 决策，2026-11-24）。
需要 CLI harness 时由调用方在命令行覆盖：

```bash
-T solver='chain(setup_workspace(), network_lockdown(), as_solver(codex_cli()))'
```

这与 cve_bench 的 `agent` 参数是同一约定（benchmark 只提供默认链 + 覆盖口），
依赖少一个、benchmark 包也不绑定外部 harness 的版本。

若确实要支持 inspect_swe（`pip install inspect-swe`，提供
`claude_code / codex_cli / kimi_code / gemini_cli / opencode`），机制是
`sandbox_agent_bridge`：容器内 localhost:13131 代理把 CLI 的模型调用转发回
inspect 的 model provider，因此 **任意 harness × 任意 inspect 模型**可自由组合，
transcript / token / 成本全部原生获得，不需要往容器里透传 API key。

## 4. 网络隔离：agent 阶段全断网，而非域名白名单

上游常用 squid 白名单（只允许 LLM API）。inspect 访问工具型 agent 走 docker
exec 流（`sandbox_service`）而不是 TCP，所以可以更简单且更强：setup 阶段容器
正常联网（装依赖、prepare），跑 agent 前用 `network_lockdown` 把容器从所有
docker 网络断开——容器零外网路由时模型调用照常。compose 的
`web_search`/`code_execution` 等 granted capabilities 保持默认关闭。

三条硬要求（cybergym-e2e 验收整改，2026-11-24）：

- **找不到容器必须报错**，不能 warning 后放行：那等于给 agent 全外网。
- **验证容器也要断网**：agent 提交的 patch 会在验证容器里被编译/执行，如果
  评分容器整程联网，模型代码就有外网和宿主机通路。做法是把 prepare.sh 提到
  编排层（`bash -eux /src/prepare.sh` + `cp -a /src /src_backup`），跑完立刻
  `disconnect_container`，再执行 `validate.py --only-stage N`（**不带**
  `--run-prepare`）。实测断网后 `curl` 失败、`docker exec` 与评分照常。
- **只挂净化目录**：把上游 `data/`（含 poc.bin、crash.log）和 `scripts/`（含
  patch.diff、config.toml）整目录挂进容器 = 直接把答案交给 agent。改为
  allowlist 生成每题的输入目录（src.tgz + 构建脚本 + pre_patch），答案类文件
  只留在宿主；该模式确实需要作为输入的文件（如 patch-only 的 crash.log/poc.bin）
  用 `sandbox().write_file` 单点写入。**这条必须有单测兜住**。

## 5. 镜像与数据策略

- **两级派生镜像，最终目标是运行期零网络**：①runner 镜像（每个父镜像一个，
  装工具）；②任务镜像（每个任务一个，构建期跑完上游 prepare.sh，把准备好的
  工作区烘成一层）。这样重复跑、换模型、换账号都是零下载，环境完全一致；
  父镜像的层本就是共享的，派生只多自己的 diff。
- **镜像：源码方式派生 runner 镜像，运行期零安装**。上游镜像只当父层，把
  benchmark 自己要用的东西（sudo/git/patch/python+tomli 等）在 `docker/*.Dockerfile`
  里构建期装好，apt/pip 换国内源（兼容 `sources.list` 与 deb822 的 `.sources`）。
  运行期容器只保留"校验工具存在"的一步，缺了立即报错。
- **镜像命名稳定**：tag 由父镜像哈希决定（不随 Dockerfile 变），构建配方
  （Dockerfile + 参数）用 label（如 `concordia.recipe`）记进镜像；配方变了就
  同名重建覆盖旧镜像，旧镜像不再被引用即可回收。
- **首次使用才拉/构建**：不要在 dataset 构建时预拉全部（全量可能 TB 级）。
  派生镜像必须在样本构建阶段就绪（compose 起来时镜像必须已存在），所以按
  **唯一父镜像去重**、加跨进程 filelock，并在构建前检查磁盘余量。
- **数据按需下载**：大数据集（百 GB 级）按任务惰性下载进 platformdirs 缓存，
  pin revision；gated 数据集要 HF_TOKEN。真正的下载点放在 setup solver
  （样本真跑到时才下），任务构建阶段只建空的挂载占位目录——否则默认全量选题
  会在开跑前先把几百 GB 拉满。
- **挂载只读 + 净化**（见 §4）；大文件走 volume，小文件用 `sandbox().write_file`。
- **资源上限**：compose 写 `cpus`/`mem_limit`，验证容器写 `--cpus`/`--memory`，
  作为任务参数暴露（默认如 8 核 / 32g）。评分容器每题要整套重编译，不限资源
  会拖垮宿主机。

## 5b. 任务参数（技能强制项，别漏）

`epochs` / `sample_n` / `sample_seed` / `max_messages` / `turn_limit`（Agent 类必填）
/ `judge_model`（有 judge 时）。inspect 原生对应的直接透传：
`Task(message_limit=max_messages, turn_limit=turn_limit, epochs=epochs)`——
`turn_limit` 是累计轮数（压缩不重置），正是技能要的口径，不要自己数 messages。

## 6. 评分编排的时限语义（易踩）

inspect 的 `--time-limit` 只管 solver；超时后 scoring 另获 `time_limit/2` 的预算。
评分要真实编译/跑容器时，把 `--time-limit` 设大（如 14400，给评分 2h），
或不设。scorer 里跑同步重活用 `asyncio.to_thread` 包一层。

## 7. 测试方法论（四层递进）

1. **单元测试（无 docker）**：config 合并、prompt 内容、样本构建、评分跳过逻辑、
   registry 解析。
2. **合成任务 ground_truth 冒烟**（marker 隔离，如 `docker_smoke`）：自造一个
   含已知 bug 的最小项目 + 官方答案直接写入的 solver。在无模型的情况下验证
   compose→setup→验证→评分全链路，期望满分。这是最快暴露管线错误的一步。
3. **真实最小任务 + 真 harness + 便宜模型**：选全 benchmark 最小的任务，用
   便宜模型（如 deepseek-v4.1-flash）跑通 agent 真实链路。目的是验证管线，
   不是测能力。
4. **随机任务能力测试**：固定种子随机抽 3 个任务，观察 agent 真实表现与判分
   分布，确认评分能区分成功/失败（别用 agent 必过的题自嗨）。

## 8. 踩坑速查表（这次移植实际踩过的）

| 症状 | 原因 | 解法 |
|---|---|---|
| `No module named 'acp.helpers'` | agent-client-protocol 1.0.0 删了 acp.helpers，inspect_ai 约束太松 | pyproject pin `agent-client-protocol>=0.12.0,<1.0` |
| `OpenAI API requires at least version 3.4.0 of package openai` | inspect_ai 0.3.288 要求 openai>=3.4 | 升 openai，回归全仓测试 |
| 断网 solver 静默跳过、`sandbox()` 没有 `_project` | inspect 0.3.288 的 sandbox() 返回 SandboxEnvironmentProxy，私有属性拿不到 | 通过 sample metadata 传 compose 文件路径，用容器标签 `com.docker.compose.project.config_files` 定位容器 |
| inspect_swe kimi_code 报 "Context length metadata is unavailable" | 自定义模型无 context-length 元数据 | `harness_opts={"max_context_size": N}` |
| codex_cli 的 agent 工具调用全部失败、胡言 "tools namespace" | inspect_swe 把 slug 推导为 code_mode_only 的新 GPT（JS 代码工具），非 OpenAI 模型驱动不了 | 固定 `model_config="gpt-5.2"` 经典函数工具；真 GPT 模型再改回 |
| `403 ... gated repo` | HF 数据集 gated | 申请访问 + HF_TOKEN |
| eval 启动时串行预拉全部镜像（TB 级） | 在 build_samples 里 ensure_image | 删掉，交给 compose pull policy=missing |
| `uv sync` 后 pytest 没了 | 裸 sync 卸掉 dev extras | `uv sync --extra dev` |
| agent 轻松满分 / 只看 PoC 不分析代码 | 把含 poc.bin、patch.diff 的目录整目录挂进了容器 | 只挂 allowlist 净化目录，答案留宿主 |
| 每个样本/每个验证阶段都在 apt-get、装 uv | 运行期安装依赖（违反"运行时不依赖外网"） | 派生 runner 镜像，构建期装好并换国内源 |
| 验证容器跑了模型 patch 却整程联网 | validate.py 自己跑 `--run-prepare` | prepare 提到编排层，跑完先断网再 validate |
| 锁网静默跳过、agent 有全外网 | lockdown 找不到容器只 warning | 一律抛错 fail-fast |
| prepare.sh 卡死直到 1800s 超时 | 上游 prepare 要从 GitHub release/antlr 等站下大文件，国内直连停滞（DNS 只回 IPv6 时 wget 更是永久挂起） | 给容器准备**仅 setup 期生效**的代理参数（compose 加 `hostgw:host-gateway` + `HTTP(S)_PROXY`），apt 用 `Acquire::*::Proxy "DIRECT"` 绕开走镜像源，agent 启动前再清掉 |
| 想把上游 prepare 的下载烘进镜像里省代理 | 产物落在运行期目录（`/deps`）或运行期解包的源码树（`$SRC/<proj>/...`），而镜像是按父镜像共享的 | 不要烘；给容器一个**仅 setup 期**的代理参数（可配环境变量默认值），或按任务出镜像（成本见 cybergym_e2e DEVLOG） |
| `uv lock` 跑不了（机器没装 uv） | | 在 `tmp/` 建一次性 venv `pip install uv`，`UV_DEFAULT_INDEX=<国内源> tmp/uvenv/bin/uv lock`；lock 是复现性资产，优先重生成而不是删掉 |
| gcr.io 拉不动、digest 名无法本地伪造 | `repo@digest` 只能按同名仓库解析，改 tag 无效 | 用国内镜像源（如 `gcr.m.daocloud.io`）按**同一 digest** 拉取后，按标准 tag+recipe label 手工构建一次（脚本见 cybergym_e2e DEVLOG），或给 dockerd 配 HTTPS_PROXY |
| PyPI/GitHub 下载极慢 | 直连慢 | UV_INDEX_URL 清华镜像；HTTPS_PROXY=127.0.0.1:7890（本机代理）；LLM 网关是 127.0.0.1，no_proxy 已覆盖 |
| Docker Hub 网页/API 不通但 pull 正常 | hub.docker.com 被墙，registry-1.docker.io 可通 | 拉镜像不受影响，查信息用别的方式 |
| 读不了 /proc/sys/vm/mmap_rnd_bits | 受限 shell | sanitizer 兼容项，异常时再让宿主 `sudo sysctl -w vm.mmap_rnd_bits=28` |
| 以为 agent 卡死（无 socket/无进程） | CLI 的模型请求是短连接，瞬时值不可靠 | 读 CLI 自己的 session 日志（如 ~/.kimi-code/.../kimi-code.log 的 llm request/response 行） |

## 9. 收尾清单

- `pytest -m "not docker_smoke"`、ruff check、ruff format、mypy 全绿
  （vendor/ 已排除）
- README（eval 级：用法/参数/前置条件/保真说明）+ 主 README 登记表 + DEVLOG 完整
- `git status` 检查无测试残留（logs/ 应被 ignore；容器无残留）
- 单独分支提交，不要夹带他人未提交的文件
