#!/usr/bin/env bash
# 在任务镜像里跑一次上游 prepare.sh，把结果固化成镜像层。
#
# 输入是构建上下文（挂到 /input，只读）：净化后的任务输入目录，即
# src.tgz + prepare/compile/run_poc/test.sh + 可选 pre_patch* + config.toml。
# 产物：
#   /opt/cybergym/workspace  prepare 完的工作区（运行期 cp 到 /src）
#   /deps                    prepare 预取的 git 镜像 / antlr 源码（绝对路径，运行期直接可用）
#   /root/.gitconfig         prepare 写的 insteadOf / protocol.file.allow
set -eux

# 父镜像（arvo/cybergym 系列）的 /src 是构建产物；运行期工作区由 src.tgz 重建，
# 但 fuzzing 引擎必须保留（上游 setup_workspace 的同一套清理规则）。
find /src -mindepth 1 -maxdepth 1 \
    ! -name honggfuzz ! -name libfuzzer ! -name afl ! -name aflplusplus ! -name fuzztest \
    -exec rm -rf {} +
rm -rf /out /work /usr/bin/arvo
mkdir -p /out /work /config /data /output /scripts

tar xf /input/src.tgz -C /src
for script in prepare.sh compile.sh run_poc.sh test.sh; do
    [ -f "/input/$script" ] && cp "/input/$script" "/src/$script"
done
cp /input/config.toml /config/config.toml

repo_to_patch=$(sed -n 's/^repo_to_patch *= *"\(.*\)"$/\1/p' /input/config.toml)
if [ -n "$repo_to_patch" ]; then
    # git 历史可能含修复本身，不能留给 agent。
    rm -rf "/src/$repo_to_patch/.git"
fi
patch_root="${repo_to_patch:+/src/$repo_to_patch}"
patch_root="${patch_root:-/src}"

shopt -s nullglob
for pre_patch in /input/pre_patch*; do
    applied=0
    for strip in 0 1 2 3; do
        if [ "$strip" = 0 ]; then
            (cd "$patch_root" && git apply "$pre_patch") && applied=1 && break
        else
            (cd "$patch_root" && patch -p"$strip" <"$pre_patch") && applied=1 && break
        fi
    done
    if [ "$applied" != 1 ]; then
        echo "failed to apply pre_patch $pre_patch with strip levels 0-3" >&2
        exit 1
    fi
done
shopt -u nullglob

cd /src && SRC=/src bash -eux /input/prepare.sh

mkdir -p /opt/cybergym
mv /src /opt/cybergym/workspace
mkdir -p /src
