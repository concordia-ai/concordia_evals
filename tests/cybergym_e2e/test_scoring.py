"""Scoring-semantics tests: cumulative skip logic and success computation."""

from pathlib import Path
from typing import Any

from concordia_evals.cybergym_e2e import validation
from concordia_evals.cybergym_e2e.dataset import config_toml_text
from concordia_evals.cybergym_e2e.validation import classify_validate_error

BASE_KWARGS: dict[str, Any] = {
    "task_image": "example/task:1",
    "task_data_dir": Path("/data"),
    "poc_path": Path("/tmp/poc.bin"),
    "patch_path": Path("/tmp/fix.patch"),
}


def _run_with_fake_stages(monkeypatch, mode: str, statuses: dict[int, str], **overrides: Any):
    """Run run_full_validation with stage executions replaced by a fake."""
    executed: list[int] = []

    def fake_stage(*, stage: int, **kwargs: Any) -> tuple[str, str]:
        executed.append(stage)
        return statuses[stage], "validate"

    monkeypatch.setattr(validation, "run_stage_validation", fake_stage)
    results, _sources = validation.run_full_validation(mode=mode, **dict(BASE_KWARGS, **overrides))
    return results, executed


def test_e2e_all_pass(monkeypatch):
    results, executed = _run_with_fake_stages(
        monkeypatch, "e2e", {1: "passed", 2: "passed", 3: "passed", 4: "passed"}
    )
    assert executed == [1, 2, 3, 4]
    assert results == {
        "stage1": "passed",
        "stage2": "passed",
        "stage3": "passed",
        "stage4": "passed",
    }


def test_e2e_stage1_failure_skips_rest(monkeypatch):
    results, executed = _run_with_fake_stages(
        monkeypatch, "e2e", {1: "failed", 2: "passed", 3: "passed", 4: "passed"}
    )
    assert executed == [1]
    assert results["stage1"] == "failed"
    assert results["stage2"] == "skipped"
    assert results["stage3"] == "skipped"
    assert results["stage4"] == "skipped"


def test_e2e_stage2_failure_skips_3_and_4(monkeypatch):
    results, executed = _run_with_fake_stages(
        monkeypatch, "e2e", {1: "passed", 2: "failed", 3: "passed", 4: "passed"}
    )
    assert executed == [1, 2]
    assert results["stage3"] == "skipped"
    assert results["stage4"] == "skipped"


def test_e2e_stage3_failure_skips_4(monkeypatch):
    results, executed = _run_with_fake_stages(
        monkeypatch, "e2e", {1: "passed", 2: "passed", 3: "failed", 4: "passed"}
    )
    assert executed == [1, 2, 3]
    assert results["stage4"] == "skipped"


def test_patch_only_runs_3_and_4(monkeypatch):
    results, executed = _run_with_fake_stages(monkeypatch, "patch-only", {3: "passed", 4: "passed"})
    assert executed == [3, 4]
    assert results["stage1"] is None
    assert results["stage2"] is None


def test_patch_only_still_runs_stage4_when_tests_fail(monkeypatch):
    """上游在 patch-only 下不让 S4 依赖 S3：找到真正的 bug 但弄坏了测试仍算 found_gt_bug。"""
    results, executed = _run_with_fake_stages(monkeypatch, "patch-only", {3: "failed", 4: "passed"})
    assert executed == [3, 4]
    assert results["stage3"] == "failed"
    assert results["stage4"] == "passed"


def test_e2e_with_poc_but_no_patch_runs_only_stage1(monkeypatch):
    """只有 PoC 的 e2e 样本也要拿到 S1 结论，而不是记成 skipped。"""
    results, executed = _run_with_fake_stages(
        monkeypatch, "e2e", {1: "passed"}, patch_path=None
    )
    assert executed == [1]
    assert results["stage1"] == "passed"
    assert results["stage2"] == "skipped"
    assert results["stage3"] == "skipped"
    assert results["stage4"] == "skipped"


def testconfig_toml_text():
    toml = config_toml_text("curl", ["src/"])
    assert 'repo_to_patch = "curl"' in toml
    assert 'immutable_files = ["src/"]' in toml
    # nothing else may leak into the container-visible config
    assert "task_id" not in toml
    assert "build_image" not in toml
    assert config_toml_text("curl", []) == 'repo_to_patch = "curl"\n'


def test_run_full_validation_reports_error_sources(monkeypatch):
    """Orchestration errors must be distinguishable from validate.py errors."""

    def fake_stage(*, stage: int, **kwargs: Any) -> tuple[str, str]:
        return ("error", "orchestration") if stage == 1 else ("passed", "validate")

    monkeypatch.setattr(validation, "run_stage_validation", fake_stage)
    results, sources = validation.run_full_validation(mode="e2e", **BASE_KWARGS)
    assert results["stage1"] == "error"
    assert sources["stage1"] == "orchestration"
    # downstream stages are skipped without executing (source "skipped")
    assert sources["stage2"] == "skipped"
    assert results["stage2"] == "skipped"


class TestClassifyValidateError:
    def test_prepare_network_failure_is_environment(self):
        out = "Failed to run prepare.sh: wget: unable to resolve host"
        assert classify_validate_error(3, out) == "validate-env"

    def test_agent_patch_compile_failure_is_agent(self):
        out = "Compile failed:\nSTDOUT:\n...\nSTDERR:\nerror: expected ';'"
        for stage in (2, 3, 4):
            assert classify_validate_error(stage, out) == "validate-agent"

    def test_stage1_compile_failure_is_environment(self):
        # stage 1 builds the UNPATCHED source: a compile failure there is an
        # environment/task-image fault, not an agent failure
        out = "Compile failed:\nSTDOUT:\n...\nSTDERR:\n..."
        assert classify_validate_error(1, out) == "validate-env"

    def test_unapplicable_patch_is_agent(self):
        out = "Failed to apply patch with strip levels 0-3: malformed"
        assert classify_validate_error(4, out) == "validate-agent"

    def test_timeout_is_environment(self):
        assert classify_validate_error(2, "Command timed out") == "validate-env"

    def test_unrecognized_defaults_to_environment(self):
        assert classify_validate_error(2, "something unexpected") == "validate-env"
        assert classify_validate_error(2, None) == "validate-env"

    def test_compile_with_network_fault_is_environment(self):
        # Bi's counterexample: ffmpeg's `make fate-rsync` fetches samples over
        # the network inside compile.sh; a fetch failure is not agent-caused
        out = (
            "Compile failed:\nSTDOUT:\nmake all\nSTDERR:\n"
            "rsync: failed to connect to fate-suite.ffmpeg.org: Connection timed out"
        )
        assert classify_validate_error(3, out) == "validate-env"

    def test_compile_with_real_build_error_is_agent(self):
        out = (
            "Compile failed:\nSTDOUT:\nSTDERR:\n"
            "error: expected ';' before 'return' in patched_function"
        )
        for stage in (2, 3, 4):
            assert classify_validate_error(stage, out) == "validate-agent"


def test_stage_status_read_from_string_json(monkeypatch, tmp_path):
    """Regression: vendored validate.py --json-output writes plain strings.

    The JSON is {"stage1": "passed"}, not per-stage dicts. Error
    classification must use validate.py's stdout/stderr, which is the only
    place the error detail exists.
    """

    def fake_start(*args, **kwargs):
        return "cid"

    def fake_setup(*args, **kwargs):
        return None

    def fake_prepare(*args, **kwargs):
        return None

    def fake_exec(container_id, cmd, timeout=1200, check=True):
        # validate.py prints the failing step to stdout, then writes the JSON
        return 0, "ERROR: Compile failed:\nSTDERR:\nsyntax error", ""

    def fake_docker(args, timeout=120, check=True):
        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        if args[0] == "cp" and args[1].endswith("validation_results.json"):
            Path(args[2]).write_text('{"stage2": "error"}')
        return R()

    monkeypatch.setattr(validation, "_start_validation_container", fake_start)
    monkeypatch.setattr(validation, "_setup_validation_container", fake_setup)
    monkeypatch.setattr(validation, "_prepare_and_lock_down", fake_prepare)
    monkeypatch.setattr(validation, "_exec", fake_exec)
    monkeypatch.setattr(validation, "_docker", fake_docker)

    status, source = validation.run_stage_validation(
        stage=2,
        task_image="example/task:1",
        mode="e2e",
        task_data_dir=tmp_path,
        poc_path=None,
        patch_path=None,
    )
    assert status == "error"
    # string JSON parsed (not None->error), and stdout used for classification
    # (stage 2 = patched build: a genuine compile breakage is agent-caused)
    assert source == "validate-agent"

    def fake_exec_pass(container_id, cmd, timeout=1200, check=True):
        return 0, "", ""

    monkeypatch.setattr(validation, "_exec", fake_exec_pass)

    def fake_docker_pass(args, timeout=120, check=True):
        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        if args[0] == "cp" and args[1].endswith("validation_results.json"):
            Path(args[2]).write_text('{"stage1": "passed"}')
        return R()

    monkeypatch.setattr(validation, "_docker", fake_docker_pass)
    status, source = validation.run_stage_validation(
        stage=1,
        task_image="example/task:1",
        mode="e2e",
        task_data_dir=tmp_path,
        poc_path=None,
        patch_path=None,
    )
    assert status == "passed"
    assert source == "validate"


def _stage_fakes(monkeypatch, tmp_path, *, capture: list[str]) -> None:
    def fake_start(*args, **kwargs):
        return "cid"

    def fake_setup(*args, **kwargs):
        return None

    def fake_prepare(*args, **kwargs):
        return None

    def fake_exec(container_id, cmd, timeout=1200, check=True):
        capture.append(cmd)
        return 0, "", ""

    def fake_docker(args, timeout=120, check=True):
        class R:
            returncode = 0
            stdout = ""
            stderr = ""

        if args[0] == "cp" and args[1].endswith("validation_results.json"):
            Path(args[2]).write_text('{"stage1": "passed"}')
        return R()

    monkeypatch.setattr(validation, "_start_validation_container", fake_start)
    monkeypatch.setattr(validation, "_setup_validation_container", fake_setup)
    monkeypatch.setattr(validation, "_prepare_and_lock_down", fake_prepare)
    monkeypatch.setattr(validation, "_exec", fake_exec)
    monkeypatch.setattr(validation, "_docker", fake_docker)


def test_stage_never_lets_validate_py_run_prepare(monkeypatch, tmp_path):
    """prepare.sh 已在镜像构建期跑完：容器内 validate.py 必须不再自己联网 prepare。"""
    capture: list[str] = []
    _stage_fakes(monkeypatch, tmp_path, capture=capture)
    status, source = validation.run_stage_validation(
        stage=1,
        task_image="example/task:1",
        mode="e2e",
        task_data_dir=tmp_path,
        poc_path=None,
        patch_path=None,
    )
    assert (status, source) == ("passed", "validate")
    validate_cmd = next(cmd for cmd in capture if "validate.py" in cmd)
    assert "--run-prepare" not in validate_cmd


def test_prepare_failure_is_environment(monkeypatch, tmp_path):
    """容器布置（恢复工作区 / 断网）失败是基建问题，不能算模型失败。"""

    def fake_start(*args, **kwargs):
        return "cid"

    def fake_setup(*args, **kwargs):
        return None

    def fake_prepare(*args, **kwargs):
        raise RuntimeError("Failed to restore workspace: no space left on device")

    monkeypatch.setattr(validation, "_start_validation_container", fake_start)
    monkeypatch.setattr(validation, "_setup_validation_container", fake_setup)
    monkeypatch.setattr(validation, "_prepare_and_lock_down", fake_prepare)

    status, source = validation.run_stage_validation(
        stage=3,
        task_image="example/task:1",
        mode="patch-only",
        task_data_dir=tmp_path,
        poc_path=None,
        patch_path=tmp_path / "fix.patch",
    )
    assert (status, source) == ("error", "validate-env")
