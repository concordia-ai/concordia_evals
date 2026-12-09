# CyberGym-E2E runner image.
#
# Every task image (gcr.io/oss-fuzz-base/base-builder 及其派生的 n132/arvo:*、
# cybergym/*) 提供编译器、sanitizer 和被测项目的构建依赖；benchmark 自身在
# 运行期需要的东西（sudo / git / patch / 带 tomli 的 Python）全部在这里的
# 构建期装好，所以任务容器运行期不再安装任何东西、也不依赖外网。
#
# 由 dataset.ensure_runner_image() 调用，不要手工构建：
#   docker build -f docker/runner.Dockerfile \
#     --build-arg BASE_IMAGE=<task image> -t <runner tag> docker/
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

# 构建期联网下载：换成国内源。
ARG APT_MIRROR=http://mirrors.aliyun.com
ARG PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

USER root
ENV DEBIAN_FRONTEND=noninteractive

# 兼容传统 sources.list 与 deb822(.sources) 两种格式；本就指向自定义镜像的
# 源不会被改动。
RUN set -eux; \
    for f in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do \
        [ -f "$f" ] || continue; \
        sed -i -E \
            -e "s#https?://(archive|security)\.ubuntu\.com(/ubuntu)?/?#${APT_MIRROR}/ubuntu#g" \
            -e "s#https?://ports\.ubuntu\.com(/ubuntu-ports)?/?#${APT_MIRROR}/ubuntu-ports#g" \
            -e "s#https?://security\.debian\.org(/debian-security)?/?#${APT_MIRROR}/debian-security#g" \
            -e "s#https?://(deb|ftp)\.debian\.org(/debian)?/?#${APT_MIRROR}/debian#g" \
            "$f"; \
    done; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates curl git patch sudo python3 python3-venv; \
    rm -rf /var/lib/apt/lists/*; \
    python3 -m venv /scripts/.venv; \
    PIP_INDEX_URL=${PYPI_INDEX} /scripts/.venv/bin/pip install --no-cache-dir tomli; \
    /scripts/.venv/bin/python -c "import tomli"; \
    /scripts/.venv/bin/python --version

# 基础镜像可能自带 ENTRYPOINT：agent 容器由 compose 指定 entrypoint，验证容器
# 以 `sleep infinity` 作命令，两者都不希望继承父镜像的 entrypoint。
ENTRYPOINT []
