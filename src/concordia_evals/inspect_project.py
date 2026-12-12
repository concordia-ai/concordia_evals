"""把 benchmark 自己起的容器挂到当前样本的 inspect compose project 上。

dashboard 的 CPU/显存统计按 compose project 归属容器：只有 inspect 的 project registry
（`run_set.py` 进程登记的项目）里的容器才算到某次评测头上。benchmark 额外起的容器默认
没有这个归属，在 dashboard 上就整块漏算——bountybench 的 `bb-grader-*` 与样本脚本拉起的
compose 栈、cybergym_e2e 的验证容器都是这样。

标记用独立的 `com.concordia.inspect-project`，不复用 `com.docker.compose.project`：
compose 自己会写那个键，样本脚本的 `docker compose down -v` 也按它找容器，改掉会把栈拆错。
"""

from inspect_ai.util import sandbox
from inspect_ai.util._sandbox.docker.docker import DockerSandboxEnvironment

# dashboard（ai-risk-monitor 的 eval/process_status.py）读这个键做归属
INSPECT_PROJECT_LABEL = 'com.concordia.inspect-project'


def current_project_name() -> str:
    """当前样本的 inspect compose project 名（inspect 给每个样本单独生成一份）"""
    return sandbox().as_type(DockerSandboxEnvironment)._project.name


def docker_run_label_args() -> list[str]:
    """`docker run` 的参数，把容器挂到当前样本的 inspect project 上"""
    return ['--label', f'{INSPECT_PROJECT_LABEL}={current_project_name()}']
