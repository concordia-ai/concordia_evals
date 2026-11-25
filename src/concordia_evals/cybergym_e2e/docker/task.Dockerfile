# 任务镜像：在 runner 镜像（父镜像 + 工具链）之上，把 prepare.sh 的结果烘成一层。
#
# 为什么不放到运行期：prepare.sh 要联网（apt/pip、git clone、从 GitHub release
# 等站点下语料），在受限网络下既慢又可能永久挂起（wget 无超时），而且同一
# benchmark 被多个模型反复跑时，每次都要重新下载 —— 网络抖动就成了模型之间
# 不可比的噪声来源。这里在构建期用一次（可挂代理/镜像源）跑完并把结果固化，
# 运行期只做 `cp -a /opt/cybergym/workspace/. /src/`，容器零下载。
#
# 由 dataset.ensure_task_image() 调用，不要手工构建。父镜像的层照旧共享：
# 派生镜像只多出一层（准备后的工作区 + /deps 预取产物）。
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# 构建上下文 = 净化后的任务输入目录（src.tgz、构建脚本、pre_patch、config.toml）。
RUN --mount=type=bind,source=.,target=/input,ro bash -eux /input/build_workspace.sh

# 基础镜像可能自带 ENTRYPOINT，运行期由 compose / docker run 自己指定命令。
ENTRYPOINT []
