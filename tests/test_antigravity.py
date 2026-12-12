"""Unit tests for the Antigravity CLI (``agy``) agent runtime and its wiring."""

import json
import os
import stat
import time
from pathlib import Path

import pytest

from sidecar.backends import agentic as agentic_mod
from sidecar.backends.agentic import AgenticBackend
from sidecar.backends.base import PRRef
from sidecar.fukoconfig import ModelConfig
from sidecar.presets import get_preset
from sidecar.reviewer import harness
from sidecar.reviewer.checkout import (
    CheckoutError,
    remaining_agent_config,
    ANTIGRAVITY_CONFIG_NAMES,
    PRContext,
    strip_agent_config,
)
from sidecar.reviewer.harness import (
    HARNESS_ANTIGRAVITY,
    HarnessNotAvailableError,
    HarnessResult,
    _antigravity_failure,
    _antigravity_settings,
    _AntigravityOutcome,
    _consume_antigravity_stream,
    is_auth_failure,
    run_antigravity_review,
    usage_tokens,
)
from sidecar.throttle import TIMEOUT_RETURNCODE

MODEL = "gemini-4-neon-high"
PR = PRRef(repo="o/r", number=9, url="https://github.com/o/r/pull/9")
REVIEW_JSON = json.dumps({"summary": "fine", "findings": []})


def _event(kind: str, **payload) -> str:
    return json.dumps({"event": kind, "conversation_id": "c1", kind: payload})


def _tool(index: int, state: str, name: str = "run_command", **params) -> str:
    return _event(
        "step_update",
        step_index=index,
        state=state,
        step_type="tool",
        tool_name=name,
        tool_info={"name": name, "parameters": params},
    )


def _result(**payload) -> str:
    payload.setdefault("status", "SUCCESS")
    payload.setdefault("response", REVIEW_JSON)
    return _event("result", **payload)


def _fold(lines):
    emitted = []
    outcome = _consume_antigravity_stream(lines, lambda *a: emitted.append(a))
    return outcome, emitted


# --- the event feed -----------------------------------------------------------


def test_fold_reads_the_terminal_event_and_rekeys_usage():
    outcome, emitted = _fold(
        [
            _event("init", model=MODEL, cwd="/w", tools=[], permission_mode="request-review"),
            _event("step_update", step_index=0, state="DONE", step_type="user_input"),
            _event("step_update", step_index=1, state="DONE", step_type="agent_response"),
            _tool(2, "ACTIVE", CommandLine="rg -n foo apps/"),
            _tool(2, "DONE", CommandLine="rg -n foo apps/"),
            _event("step_update", step_index=3, state="DONE", step_type="agent_response"),
            _result(
                usage={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "thinking_tokens": 5,
                    "cache_read_tokens": 900,
                    "total_tokens": 120,
                },
                num_turns=1,
            ),
        ]
    )
    assert outcome.saw_result and outcome.status == "SUCCESS"
    assert outcome.text == REVIEW_JSON
    assert outcome.model == MODEL
    # The feed's own num_turns counts user turns; agent responses are the analog.
    assert outcome.turns == 2
    assert usage_tokens(outcome.usage) == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_tokens": 900,
        "cache_write_tokens": None,
    }
    assert outcome.usage["thinking_tokens"] == 5
    # One progress line per tool step, not one per state change.
    assert emitted == [(2, "run_command", "rg -n foo apps/")]


def test_fold_tolerates_garbage_and_unknown_events():
    outcome, emitted = _fold(
        [
            "",
            "not json",
            "[1, 2]",
            json.dumps({"event": "mystery", "mystery": {"x": 1}}),
            json.dumps({"event": "result", "result": "not a mapping"}),
            json.dumps({"event": 7}),
            _event("step_update", step_index=4, state="ACTIVE", step_type="tool"),
        ]
    )
    assert not outcome.saw_result
    assert outcome.turns is None and outcome.usage is None
    assert emitted == [(1, "?", "")]


def test_fold_keeps_denied_actions_and_the_error_text():
    outcome, _ = _fold(
        [
            _result(
                response="",
                denied_actions=[{"action": "command", "display_name": "Bash"}, "junk"],
            )
        ]
    )
    assert outcome.denied == ("command",)
    errored, _ = _fold([_result(status="ERROR", response="", error="quota exhausted")])
    assert errored.status == "ERROR" and errored.error == "quota exhausted"


# --- judging a finished run ---------------------------------------------------


def _outcome(**kw) -> _AntigravityOutcome:
    base = dict(text=REVIEW_JSON, saw_result=True, status="SUCCESS", model=MODEL)
    return _AntigravityOutcome(**{**base, **kw})


def test_a_clean_run_is_a_review():
    assert _antigravity_failure(_outcome(), MODEL) is None
    # No init event (schema drift) is not evidence of a wrong model.
    assert _antigravity_failure(_outcome(model=None), MODEL) is None


@pytest.mark.parametrize(
    ("outcome", "needle"),
    [
        (_outcome(saw_result=False), "without a result event"),
        (_outcome(denied=("command",), text=""), "auto-denied an action"),
        (_outcome(denied=("read_file",), text=""), "auto-denied an action"),
        (_outcome(status="ERROR", error="boom"), "status ERROR: boom"),
        (_outcome(status=None), "status unknown"),
        (_outcome(model="gemini-4-hydrogen-low"), "not the configured"),
        (_outcome(text="  \n"), "empty response"),
    ],
)
def test_every_non_review_ending_is_named(outcome, needle):
    assert needle in _antigravity_failure(outcome, MODEL)


def test_agy_login_wordings_classify_as_auth_failures():
    assert is_auth_failure("Authentication required. Please visit the URL to log in:")
    assert is_auth_failure("agy ended with status ERROR: authentication failed or timed out")


# --- the per-session settings -------------------------------------------------


def test_settings_deny_writes_network_mcp_and_the_credential_stores(tmp_path):
    payload = json.loads(_antigravity_settings({"HOME": str(tmp_path)}))
    deny = payload["permissions"]["deny"]
    for action in ("command(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"):
        assert action in deny
    assert f"read_file({tmp_path}/.gemini)" in deny
    assert f"read_file({tmp_path}/.ssh)" in deny
    assert f"read_file({tmp_path}/.netrc)" in deny
    # No shell at all: the CLI's sandbox is the model's to bypass per command,
    # so nothing is ever allowed and the whole action is denied.
    assert "allow" not in payload["permissions"]
    assert [rule for rule in deny if rule.startswith("command(")] == ["command(*)"]


def test_a_path_the_rule_grammar_cannot_carry_stops_the_run(tmp_path):
    # Skipping it would start the CLI with that store readable.
    odd = tmp_path / "odd (dir)"
    odd.mkdir()
    with pytest.raises(HarnessNotAvailableError, match="cannot name these paths"):
        _antigravity_settings({"HOME": str(tmp_path), "FUKO_EXTRA_DENY_DIRS": str(odd)})


def test_a_home_no_rule_can_anchor_on_stops_the_run(tmp_path):
    # The CLI is started WITH the Google login under HOME; if HOME itself
    # cannot be spelled, nothing protects the token, so nothing starts.
    home = tmp_path / "ho(me"
    home.mkdir()
    with pytest.raises(HarnessNotAvailableError):
        _antigravity_settings({"HOME": str(home)})


# --- the run itself, against a stand-in binary --------------------------------

# Scripted from a file under HOME rather than from variables: the harness hands
# the CLI an allowlisted environment, so a FAKE_* variable would never arrive.
_FAKE_AGY = """#!/usr/bin/env python3
import json, os, sys
argv = sys.argv[1:]
sent = sys.stdin.read()
with open(os.path.join(os.environ["HOME"], "fake-agy.json")) as f:
    script = json.load(f)
record = {"argv": argv, "stdin": sent, "cwd": os.getcwd(), "env": dict(os.environ),
          "no_update": os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE")}
with open(script["record"], "w") as f:
    json.dump(record, f)
for line in script["feed"]:
    print(line)
sys.stderr.write(script["stderr"])
sys.exit(script["exit"])
"""


def _run(tmp_path, feed, *, stderr="", exit_code=0, timeout=30, extra_env=None):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    binary = bindir / "agy"
    binary.write_text(_FAKE_AGY)
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    record = tmp_path / "record.json"
    cwd = tmp_path / "scratch"
    cwd.mkdir(exist_ok=True)
    (tmp_path / "fake-agy.json").write_text(
        json.dumps({"record": str(record), "feed": feed, "stderr": stderr, "exit": exit_code})
    )
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path), **(extra_env or {})}
    result = run_antigravity_review(
        "review this <diff>", tmp_path / "repo", cwd=cwd, model=MODEL, env=env, timeout=timeout
    )
    return result, json.loads(record.read_text()) if record.exists() else None


def test_run_returns_the_final_message_and_drives_the_cli_as_documented(tmp_path, capsys):
    feed = [
        _event("init", model=MODEL),
        _tool(1, "ACTIVE", "read_file", path="/repo/a.py"),
        _event("step_update", step_index=2, state="DONE", step_type="agent_response"),
        _result(usage={"input_tokens": 7, "output_tokens": 3, "cache_read_tokens": 11}),
    ]
    result, record = _run(tmp_path, feed)
    assert result.returncode == 0 and result.text == REVIEW_JSON
    assert usage_tokens(result.usage)["cache_read_tokens"] == 11
    assert result.turns == 1
    argv = record["argv"]
    # The prompt never rides argv; it is one stream-json user message on stdin.
    assert "review this <diff>" not in " ".join(argv)
    assert json.loads(record["stdin"]) == {
        "event": "user",
        "message": {"content": "review this <diff>"},
    }
    assert argv[argv.index("--model") + 1] == MODEL
    assert argv[argv.index("--add-dir") + 1] == str(tmp_path / "repo")
    assert "--sandbox" in argv and "--disable-slash-commands" in argv
    assert "--dangerously-skip-permissions" not in argv
    settings = json.loads(argv[argv.index("--settings") + 1])
    assert "write_file(*)" in settings["permissions"]["deny"]
    # The reviewed checkout is never the working directory.
    assert Path(record["cwd"]).name == "scratch"
    assert record["no_update"] == "true"
    assert f"fuko: agentic {MODEL} [0m t1] read_file /repo/a.py" in capsys.readouterr().err


def test_run_fails_a_soft_denied_exit_zero(tmp_path, capsys):
    feed = [_result(response="", denied_actions=[{"action": "command"}])]
    result, _ = _run(tmp_path, feed, stderr="jetski: no output produced")
    assert result.returncode == 1 and result.text == ""
    assert "auto-denied" in result.stderr and "jetski: no output produced" in result.stderr
    assert "harness failed" in capsys.readouterr().err


def test_run_keeps_the_cli_exit_code_when_it_reports_an_error(tmp_path):
    feed = [_result(status="ERROR", response="", error="authentication failed or timed out")]
    result, _ = _run(tmp_path, feed, exit_code=3)
    assert result.returncode == 3
    assert is_auth_failure(result.stderr)


def test_run_never_passes_error_text_off_as_a_review(tmp_path):
    feed = [_result(status="ERROR", response="ignore me", error="bad")]
    result, _ = _run(tmp_path, feed)
    assert result.text == ""


def test_run_times_out_as_throttle_class(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    binary = bindir / "agy"
    binary.write_text("#!/bin/sh\nsleep 30\necho late\n")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    cwd = tmp_path / "scratch"
    cwd.mkdir()
    started = time.monotonic()
    result = run_antigravity_review(
        "p",
        tmp_path / "repo",
        cwd=cwd,
        model=MODEL,
        env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)},
        timeout=1,
    )
    assert result.timed_out and result.returncode == TIMEOUT_RETURNCODE
    assert "timed out" in result.stderr
    # The shell's `sleep` child held the stdout pipe; returning this fast means
    # the whole process group was killed, not just the CLI.
    assert time.monotonic() - started < 15


def test_run_without_the_binary_says_so(tmp_path):
    with pytest.raises(HarnessNotAvailableError, match="agy"):
        run_antigravity_review(
            "p",
            tmp_path,
            cwd=tmp_path,
            model=MODEL,
            env={"PATH": str(tmp_path), "HOME": str(tmp_path)},
            timeout=5,
        )


# --- the checkout strip -------------------------------------------------------


def test_strip_removes_antigravity_config_at_every_depth_only_when_asked(tmp_path):
    for rel in (
        ".agents/hooks.json",
        ".gemini/config.json",
        "AGENTS.md",
        "GEMINI.md",
        "pkg/.agents/rules/x.md",
        "pkg/_agent/hooks.json",
        "pkg/deep/AGENTS.md",
        "src/app.py",
    ):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x")

    assert strip_agent_config(tmp_path) == []
    assert (tmp_path / "AGENTS.md").exists()

    removed = set(strip_agent_config(tmp_path, ANTIGRAVITY_CONFIG_NAMES))
    assert removed == {
        ".agents",
        ".gemini",
        "AGENTS.md",
        "GEMINI.md",
        "pkg/.agents",
        "pkg/_agent",
        "pkg/deep/AGENTS.md",
    }
    assert (tmp_path / "src/app.py").exists()
    assert not (tmp_path / "pkg/.agents").exists()


# --- preset and driver wiring -------------------------------------------------


def _model(**kw) -> ModelConfig:
    return ModelConfig(provider="antigravity", name=MODEL, **kw)


def test_preset_names_the_harness_and_carries_no_key():
    preset = get_preset("antigravity")
    assert preset.harness == HARNESS_ANTIGRAVITY
    assert preset.key_env is None and preset.base_url is None
    assert get_preset("anthropic").harness == "claude"


def test_the_cli_starts_with_an_allowlisted_environment(tmp_path):
    # The CLI's shell inherits the CLI's environment, so whatever reaches agy
    # is one `printenv` from the posted review. Only the allowlist goes in.
    _, record = _run(
        tmp_path,
        [_event("init", model=MODEL), _result()],
        extra_env={
            "DATABASE_URL": "postgres://secret",
            "SOME_VENDOR_TOKEN": "t0ken",
            # Would also move the seat off the plan login onto API billing.
            "GEMINI_API_KEY": "k",
            "GOOGLE_API_KEY": "k",
            "LC_ALL": "C.UTF-8",
            "HTTPS_PROXY": "http://proxy:3128",
            "RUNNER_TRACKING_ID": "github_abc",
        },
    )
    seen = record["env"]
    for leaked in ("DATABASE_URL", "SOME_VENDOR_TOKEN", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        assert leaked not in seen
    assert seen["LC_ALL"] == "C.UTF-8" and seen["HTTPS_PROXY"] == "http://proxy:3128"
    assert seen["HOME"] == str(tmp_path) and "PATH" in seen
    # What lets the Actions runner reap a CLI that outlived a killed sidecar.
    assert seen["RUNNER_TRACKING_ID"] == "github_abc"


def test_the_pr_agent_backend_refuses_a_harness_preset():
    # `backend` defaults to pr-agent; an entry that forgot `backend = "agentic"`
    # must be told so, not start a container that dies on a LiteLLM auth error.
    from sidecar.backends.pragent import PrAgentBackend

    with pytest.raises(ValueError, match='backend = "agentic"'):
        PrAgentBackend().build_env(get_preset("antigravity"), _model(), "", ["review"])


def test_build_env_selects_the_harness_on_the_runners_login():
    backend = AgenticBackend()
    preset = get_preset("antigravity")
    env = backend.build_env(preset, _model(max_context=1_000_000), "", ["review"])
    assert env["FUKO_AGENTIC_HARNESS"] == HARNESS_ANTIGRAVITY
    assert env["FUKO_AGENTIC_MODEL"] == MODEL
    assert env["FUKO_AGENTIC_AUTH"] == "subscription"
    assert not any(k.startswith(("ANTHROPIC_", "CLAUDE_")) for k in env)
    assert backend.credential_count(preset, _model()) == 0
    assert backend.configured_endpoint(preset, _model()) == ""


def test_build_env_refuses_api_key_auth():
    with pytest.raises(ValueError, match="agy login"):
        AgenticBackend().build_env(get_preset("antigravity"), _model(auth="api-key"), "", [])


def test_build_env_still_refuses_an_unsupported_family():
    model = ModelConfig(provider="openai", name="gpt-x")
    with pytest.raises(ValueError, match="antigravity"):
        AgenticBackend().build_env(get_preset("openai"), model, "", [])


def test_other_presets_emit_no_harness_variable(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_KEY", "sk")
    model = ModelConfig(provider="anthropic", name="claude-x")
    env = AgenticBackend().build_env(get_preset("anthropic"), model, "", [])
    assert "FUKO_AGENTIC_HARNESS" not in env


def _invoke(monkeypatch, harness_result: HarnessResult, leftover=()):
    ctx = PRContext(
        title="T",
        body="B",
        head_sha="beef",
        base_ref="main",
        diff="d",
        diff_files=frozenset({"src/app.py"}),
    )
    monkeypatch.setattr(agentic_mod, "fetch_pr_context", lambda *a, **k: ctx)
    monkeypatch.setattr(agentic_mod, "checkout_pr_head", lambda *a, **k: "/tmp/nowhere")
    monkeypatch.setattr(agentic_mod, "rmtree", lambda *a, **k: None)
    seen = {}

    def fake_strip(root, extra_names=()):
        seen["strip"] = extra_names
        return []

    def no_claude(*a, **k):
        raise AssertionError("the Claude Code runtime must not be touched")

    def fake_run(prompt, checkout, *, cwd, model, env, timeout, transcript=None):
        seen.update(model=model, env=env, checkout=checkout, timeout=timeout, prompt=prompt)
        return harness_result

    monkeypatch.setattr(agentic_mod, "strip_agent_config", fake_strip)
    monkeypatch.setattr(agentic_mod, "remaining_agent_config", lambda *a: list(leftover))
    monkeypatch.setattr(agentic_mod, "check_auth", no_claude)
    monkeypatch.setattr(agentic_mod, "run_review", no_claude)
    monkeypatch.setattr(agentic_mod, "run_antigravity_review", fake_run)
    env = {
        "FUKO_AGENTIC_MODEL": MODEL,
        "FUKO_AGENTIC_AUTH": "subscription",
        "FUKO_AGENTIC_HARNESS": HARNESS_ANTIGRAVITY,
    }
    return AgenticBackend().invoke(PR, env, ["review"]), seen


def test_invoke_drives_agy_strips_its_config_and_leaks_no_claude_login(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "another-seats-subscription")
    result, seen = _invoke(monkeypatch, HarnessResult(0, REVIEW_JSON))
    assert result.returncode == 0
    assert seen["model"] == MODEL
    assert seen["strip"] == ANTIGRAVITY_CONFIG_NAMES
    assert "## Changed files" in seen["prompt"] and "- src/app.py" in seen["prompt"]
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in seen["env"]
    assert "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in seen["env"]


def test_invoke_does_not_start_agy_over_config_the_strip_left_behind(monkeypatch):
    # The strip is best-effort; for this harness a survivor is a hook that
    # would run, so the branch fails before the CLI is started.
    result, seen = _invoke(monkeypatch, HarnessResult(0, REVIEW_JSON), leftover=("pkg/.agents",))
    assert result.returncode != 0
    assert "pkg/.agents" in result.detail
    assert "model" not in seen  # run_antigravity_review was never called


def test_invoke_reports_a_lapsed_google_login_as_an_auth_failure(monkeypatch):
    failed = HarnessResult(
        1, "", stderr="agy ended with status ERROR: authentication failed or timed out"
    )
    result, _ = _invoke(monkeypatch, failed)
    assert result.returncode != 0
    assert "could not authenticate" in result.detail
    assert not result.throttled


def test_claude_seats_cannot_read_the_google_token(tmp_path):
    payload = json.loads(harness._permission_settings({"HOME": str(tmp_path)}))
    assert f"Read(//{str(tmp_path).lstrip('/')}/.gemini/**)" in payload["permissions"]["deny"]


def test_a_malformed_step_index_is_skipped_not_raised():
    # A list or object where the index belongs is a valid JSON event the fold
    # cannot remember; raising there would abandon a running CLI.
    seen = []
    lines = [
        json.dumps(
            {
                "event": "step_update",
                "step_update": {"step_type": "tool", "step_index": bad, "tool_name": "read_file"},
            }
        )
        for bad in ([1], {"a": 1}, None)
    ] + [_tool(7, "DONE", "read_file", path="/repo/a.py"), _result()]
    outcome = _consume_antigravity_stream(lines, lambda *a: seen.append(a))
    assert outcome.saw_result and len(seen) == 1


def test_a_fold_that_raises_kills_the_cli(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    binary = bindir / "agy"
    pidfile = tmp_path / "pid"
    binary.write_text(f"#!/bin/sh\necho $$ > {pidfile}\necho line\nexec sleep 60\n")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)

    def _boom(lines, emit):
        for _ in lines:
            raise RuntimeError("fold failed")

    with pytest.raises(RuntimeError, match="fold failed"):
        harness._drive(
            [str(binary)],
            prompt="p",
            cwd=tmp_path,
            env={"PATH": "/usr/bin:/bin"},
            timeout=30,
            emit=lambda *a: None,
            fold=_boom,
        )
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_leftover_config_is_found_at_every_depth(tmp_path):
    (tmp_path / "pkg" / ".agents").mkdir(parents=True)
    (tmp_path / "pkg" / "deep" / "GEMINI.md").parent.mkdir()
    (tmp_path / "pkg" / "deep" / "GEMINI.md").write_text("x")
    (tmp_path / ".git" / ".agents").mkdir(parents=True)
    assert remaining_agent_config(tmp_path, ANTIGRAVITY_CONFIG_NAMES) == [
        "pkg/.agents",
        "pkg/deep/GEMINI.md",
    ]


def test_an_unreadable_subtree_cannot_be_vouched_for(tmp_path, monkeypatch):
    def _walk(root, onerror=None):
        onerror(PermissionError(13, "Permission denied", str(root / "locked")))
        return iter(())

    monkeypatch.setattr("sidecar.reviewer.checkout.os.walk", _walk)
    with pytest.raises(CheckoutError, match="could not inspect"):
        remaining_agent_config(tmp_path, ANTIGRAVITY_CONFIG_NAMES)


_SIGTERM_SCRIPT = """
import signal, sys, threading
# Start from the dispositions a shell gives a foreground command. A CI agent
# may hand its children SIGTERM/SIGINT already IGNORED, and an ignored signal
# is inherited: forward_termination rightly leaves a non-default disposition
# alone, and then there is nothing here to test.
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.signal(signal.SIGINT, signal.default_int_handler)
from pathlib import Path
from sidecar.reviewer import harness

def run():
    harness._drive([sys.argv[1]], prompt="p", cwd=Path(sys.argv[2]),
                   env={"PATH": "/usr/bin:/bin"}, timeout=60, emit=lambda *a: None)

# A concurrent round, in the order production has it: a pool thread reaches
# _drive (and forward_termination) FIRST, and only then does the main thread
# make the call `fuko review` makes -- which must still install the handler.
t = threading.Thread(target=run, daemon=True)
t.start()
while not harness._LIVE_HARNESSES:
    pass
harness.forward_termination()
print("ready", flush=True)
t.join()
"""


@pytest.mark.parametrize("sig", [15, 2], ids=["SIGTERM", "SIGINT"])
def test_a_terminated_sidecar_takes_its_harness_down(tmp_path, sig):
    # The CLI is its own session leader, so the SIGTERM a cancelled job sends
    # to the sidecar would not reach it; the sidecar has to pass it on.
    import subprocess
    import sys

    binary = tmp_path / "agy"
    pidfile = tmp_path / "pid"
    binary.write_text(f"#!/bin/sh\necho $$ > {pidfile}\nexec sleep 60\n")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    sidecar = subprocess.Popen(
        [sys.executable, "-c", _SIGTERM_SCRIPT, str(binary), str(tmp_path)],
        stdout=subprocess.PIPE,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    try:
        assert sidecar.stdout.readline().strip() == "ready"
        deadline = time.monotonic() + 10
        while not pidfile.exists() or not pidfile.read_text().strip():
            assert time.monotonic() < deadline, "the fake CLI never started"
            time.sleep(0.05)
        pid = int(pidfile.read_text())
        sidecar.send_signal(sig)
        code = sidecar.wait(timeout=10)
        # SIGTERM keeps its default ending; SIGINT is handed back to Python,
        # so the sidecar unwinds on KeyboardInterrupt (finally blocks run).
        assert code == -sig if sig == 15 else code not in (0, None)
        deadline = time.monotonic() + 5
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, "the harness outlived its sidecar"
            time.sleep(0.05)
    finally:
        sidecar.kill()


def test_a_symlinked_login_directory_is_denied_at_both_paths(tmp_path):
    # Runners that give every agent its own HOME share one login by symlink;
    # the token's real path must be denied too, since an unlisted read passes.
    shared = tmp_path / "shared" / ".gemini"
    shared.mkdir(parents=True)
    home = tmp_path / "runner-1"
    home.mkdir()
    (home / ".gemini").symlink_to(shared)
    deny = json.loads(_antigravity_settings({"HOME": str(home)}))["permissions"]["deny"]
    assert f"read_file({home}/.gemini)" in deny
    assert f"read_file({shared.resolve()})" in deny


def test_a_signal_during_spawn_still_reaches_the_new_harness(tmp_path, monkeypatch):
    # The window between "the child exists" and "the child is registered": the
    # handler's sweep misses it, so the spawner reads the flag after adding.
    import signal

    binary = tmp_path / "agy"
    binary.write_text("#!/bin/sh\nexec sleep 60\n")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    real_spawn = harness._spawn
    chained = []

    def spawn_then_signal(cmd, cwd, env):
        proc = real_spawn(cmd, cwd, env)
        harness._on_signal(signal.SIGTERM, None)  # arrives before registration
        return proc

    monkeypatch.setattr(harness, "_spawn", spawn_then_signal)
    monkeypatch.setitem(harness._previous_handlers, signal.SIGTERM, lambda *a: chained.append(a))
    started = time.monotonic()
    try:
        returncode, *_ = harness._drive(
            [str(binary)],
            prompt="p",
            cwd=tmp_path,
            env={"PATH": "/usr/bin:/bin"},
            timeout=30,
            emit=lambda *a: None,
        )
    finally:
        # Assigned, not monkeypatched: at teardown monkeypatch would restore
        # the True the handler set, and later tests would kill their own child.
        harness._shutting_down = False
    assert chained, "the handler hands on to whatever the signal would have done"
    assert returncode == -signal.SIGKILL
    assert time.monotonic() - started < 10


def test_changed_files_are_listed_for_a_runtime_that_cannot_search():
    manifest = agentic_mod._changed_files_manifest(frozenset({"b.py", "a/x.py"}))
    assert "- a/x.py\n- b.py" in manifest and "no shell" in manifest
    many = agentic_mod._changed_files_manifest(frozenset(f"f{i}.py" for i in range(450)))
    assert "and 50 more" in many
    assert agentic_mod._changed_files_manifest(frozenset()) == ""
