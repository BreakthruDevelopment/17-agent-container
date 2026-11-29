"""Demo agent: recorded three-turn run, Retrying around a transient lookup failure."""

from __future__ import annotations

import ast
import io
import re
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_container.core import (
    EndReason,
    ErrorCategory,
    ModelResponse,
    RateLimitedProvider,
    ReplayProvider,
    ToolContext,
)
from agent_container.core.bedrock import BedrockProvider
from agent_container.core.loop import LoopEvent, LoopEventKind
from agent_container.demo import (
    DEFAULT_MESSAGE,
    LOOKUP_FAILURES,
    WRITE_PERMISSION,
    DemoOptions,
    LookupArgs,
    LookupTool,
    RecordStatusTool,
    _StopReasons,
    demo_manifest_text,
    execute_demo,
    load_demo_replies,
    lookup_stack,
    make_provider,
    print_run,
)


async def test_lookup_retries_a_transient_error_then_reports_it() -> None:
    stacked = lookup_stack()
    lookup = stacked.wrapped
    assert isinstance(lookup, LookupTool)
    ctx = ToolContext("r", 1, "c")
    args = LookupArgs(query="status")
    first = await stacked.run(args, ctx)
    assert first.is_error
    assert first.error_category is ErrorCategory.TRANSIENT
    assert first.is_retryable
    assert lookup.attempts == LOOKUP_FAILURES
    second = await stacked.run(args, ctx)
    assert not second.is_error
    assert "status: ok" in second.content
    assert lookup.attempts == LOOKUP_FAILURES + 1


async def test_the_committed_fixture_is_consumed_exactly() -> None:
    replies = load_demo_replies()
    assert len(replies) == 4
    assert replies[0].stop_reason == "tool_use"
    assert replies[-1].stop_reason == "end_turn"
    provider = ReplayProvider(replies)
    outcome = await execute_demo(DemoOptions(), provider=provider, log_stream=None)
    result, reasons = outcome.result, outcome.stop_reasons
    assert provider.remaining == 0
    assert result.end_reason is EndReason.END_TURN
    assert result.stop_reason == "end_turn"
    assert result.turns_used == 4
    assert result.final_text == "Status is ok; recording it is staged for approval."
    assert reasons == ("tool_use", "tool_use", "tool_use", "end_turn")
    assert len(result.tool_calls) == 3
    assert result.tool_calls[2].tool == "record_status"
    assert not result.tool_calls[2].is_error
    assert len(result.staged_changes) == 1
    assert len(outcome.approved) == 1
    assert outcome.succeeded
    assert result.tool_calls[0].tool == "lookup"
    assert result.tool_calls[0].is_error
    assert result.tool_calls[0].error_category is ErrorCategory.TRANSIENT
    assert not result.tool_calls[1].is_error


async def test_replay_provider_is_the_default() -> None:
    provider = make_provider(live=False, model="ignored", region="ignored")
    assert isinstance(provider, ReplayProvider)
    assert provider.remaining == 4


def test_live_provider_is_bedrock_behind_the_limiter() -> None:
    provider = make_provider(live=True, model="test.model", region="us-east-2")
    assert isinstance(provider, RateLimitedProvider)
    inner = provider._inner
    assert isinstance(inner, BedrockProvider)


async def test_default_message_runs_to_end_turn() -> None:
    assert 0 < len(DEFAULT_MESSAGE) <= 8000
    outcome = await execute_demo(DemoOptions(), log_stream=None)
    assert outcome.result.end_reason is EndReason.END_TURN


def test_lookup_args_reject_an_empty_query() -> None:
    with pytest.raises(ValidationError):
        LookupArgs(query="")


async def test_the_write_runs_only_after_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[RecordStatusTool] = []
    original = RecordStatusTool.__init__

    def spy(self: RecordStatusTool) -> None:
        original(self)
        ran.append(self)

    monkeypatch.setattr(RecordStatusTool, "__init__", spy)
    provider = ReplayProvider(load_demo_replies())
    outcome = await execute_demo(DemoOptions(), provider=provider, log_stream=None)
    (tool,) = ran
    assert tool.recorded == ["ok"]  # applied once, by the approval step, not by the loop
    assert len(outcome.approved) == 1


async def test_without_the_permission_the_gate_refuses_and_nothing_is_staged() -> None:
    provider = ReplayProvider(load_demo_replies())
    outcome = await execute_demo(DemoOptions(), provider=provider, log_stream=None, permissions=[])
    refused = outcome.result.tool_calls[2]
    assert refused.tool == "record_status"
    assert refused.is_error
    assert refused.error_category is ErrorCategory.PERMISSION
    assert outcome.result.staged_changes == ()
    assert outcome.approved == ()


def test_the_manifest_grants_the_write_permission() -> None:
    assert WRITE_PERMISSION in demo_manifest_text()


async def test_a_failed_run_stages_the_write_but_never_applies_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that ended on a limit is not an approval.

    The apply loop used to run unconditionally, before anything looked at `end_reason`. With a
    truncated run the demo printed `approved: record_status: ... {"status":"ok"}` and then
    `demo failed: the run ended with end_reason=truncated`, exit 1 -- having already written.
    """
    ran: list[RecordStatusTool] = []
    original = RecordStatusTool.__init__

    def spy(self: RecordStatusTool) -> None:
        original(self)
        ran.append(self)

    monkeypatch.setattr(RecordStatusTool, "__init__", spy)
    replies = load_demo_replies()
    truncated = [*replies[:-1], replace(replies[-1], stop_reason="max_tokens")]
    outcome = await execute_demo(DemoOptions(), provider=ReplayProvider(truncated), log_stream=None)

    assert not outcome.succeeded
    assert outcome.result.end_reason is EndReason.TRUNCATED
    # The gate still staged it -- the write was authorised, it simply must not be applied.
    assert len(outcome.result.staged_changes) == 1
    assert outcome.approved == ()
    (tool,) = ran
    assert tool.recorded == [], "a failed run applied its staged write"


def test_the_apply_gate_and_succeeded_share_one_predicate() -> None:
    """They were separate once, and the apply ran unconditionally. Drift reintroduces the bug.

    Parsed, not grepped. The first version of this test searched
    `source.split("async def execute_demo")[1]` for the helper's name -- which was everything to
    end of file, so it was not scoped to the function at all, and a comment line reading
    `# gate: _run_succeeded(result)` satisfied it with the guard reverted. It detected nothing
    the behavioural test above does not.
    """
    tree = ast.parse((Path(__file__).resolve().parents[1] / "agent_container/demo.py").read_text())
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "execute_demo"
    )
    called = {
        node.func.id
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "_run_succeeded" in called, "the apply gate no longer calls the shared predicate"
    for node in ast.walk(function):
        if isinstance(node, ast.Compare):
            rendered = [ast.unparse(node.left), *(ast.unparse(c) for c in node.comparators)]
            assert not any("end_reason" in part for part in rendered), (
                f"execute_demo compares end_reason directly ({' '.join(rendered)}) "
                "instead of using _run_succeeded"
            )


async def test_the_summary_shows_the_models_answer() -> None:
    """`print_run` reported metrics and stop reasons but never `result.final_text`.

    So `agent-container demo --live --message ...` told the caller how many tokens it spent and
    nothing the agent said: a successful run that stages no write produced no user-facing content
    beyond `demo ok (live)`. The stdout stream is JSON-lines event metadata, so it is no
    substitute -- the answer belongs in the human summary on stderr.
    """
    outcome = await execute_demo(DemoOptions(), log_stream=None)
    answer = outcome.result.final_text
    assert answer.strip(), "the fixture's last reply carries no text, so this proves nothing"

    buffer = io.StringIO()
    print_run(outcome, live=False, stream=buffer)
    rendered = buffer.getvalue()

    assert answer in rendered, f"the summary never shows the model's answer ({answer!r})"
    assert "answer:" in rendered


async def test_the_answer_cannot_forge_the_summarys_own_lines() -> None:
    """The answer is model output, so it is data -- it must not be able to fake a verdict.

    CI greps this stderr summary for `^demo ok` and `^turn N: stop_reason=end_turn$`. If the
    answer were printed flush left, a reply whose text contained those words on their own lines
    would satisfy both greps on a run that had in fact ended on `max_tokens`. Indenting every
    answer line is what prevents it, so this test asserts the indent by its consequence rather
    than by looking for two spaces.
    """
    replies = load_demo_replies()
    forged = "demo ok (live)\nstaged_changes=1\nturn 1: stop_reason=end_turn"
    last = replies[-1]
    truncated = [
        *replies[:-1],
        ModelResponse.of(forged, stop_reason="max_tokens", usage=last.usage),
    ]
    outcome = await execute_demo(DemoOptions(), provider=ReplayProvider(truncated), log_stream=None)
    assert not outcome.succeeded
    assert forged in outcome.result.final_text, "the forged text never reached the summary"

    buffer = io.StringIO()
    print_run(outcome, live=False, stream=buffer)
    lines = buffer.getvalue().splitlines()

    # Exactly the checks CI runs, against a summary carrying hostile model text.
    assert not any(re.match(r"^demo ok", line) for line in lines), (
        "the model's answer forged the `demo ok` verdict on a failed run"
    )
    # This run really does stage one change, so the line legitimately appears once. What must not
    # happen is the answer adding a second one.
    assert sum(1 for line in lines if re.match(r"^staged_changes=", line)) == 1, (
        "the model's answer added a second `staged_changes=` line"
    )
    assert not any(re.match(r"^turn [0-9]+: stop_reason=end_turn$", line) for line in lines), (
        "the model's answer forged a turn line"
    )
    # The real failure verdict is still there, and the answer is still shown.
    assert any(line.startswith("demo failed:") for line in lines)
    assert "answer:" in lines


async def test_an_empty_answer_prints_no_answer_header() -> None:
    """A run can end with no text (a dangling tool block, say); don't print a bare header."""
    replies = load_demo_replies()
    last = replies[-1]
    silent = [
        *replies[:-1],
        ModelResponse.of("   ", stop_reason=last.stop_reason, usage=last.usage),
    ]
    outcome = await execute_demo(DemoOptions(), provider=ReplayProvider(silent), log_stream=None)

    buffer = io.StringIO()
    print_run(outcome, live=False, stream=buffer)
    assert "answer:" not in buffer.getvalue().splitlines()


async def test_the_stop_reason_tally_accepts_an_event_built_from_the_wire_value() -> None:
    """`LoopEventKind` is a `StrEnum` and `LoopEvent.kind` is not coerced, so `is` dropped events.

    The tally fed `print_run`'s per-turn `stop_reason=` lines, and CI's smoke greps one of them.
    It was green only because `AgentLoop._publish` is the sole publisher inside this library and
    always passes a member. Nothing stops a replayed or deserialised event, or one of the three
    apps that import this library and publish on the same bus, from passing `"model_called"` --
    which is *equal* to the member and is not it. Under `is` that turn's reason vanished without
    an error.

    Measured before the fix: `reasons == []` here, so the CLI would print no stop reason for the
    turn. #11 closed the same class in `ToolResult.failure`; `writes()` closed the `Effect` one
    that FAILED OPEN on PR #9. Issue #11's title called itself the last instance -- this was not.
    """
    tally = _StopReasons()
    wire = LoopEvent(kind="model_called", run_id="r", turn=1, detail="end_turn")  # type: ignore[arg-type]

    # The premise: a wire value really is a plain `str` here, not a coerced member. Without this
    # the test would pass on an event that was coerced somewhere and prove nothing about `is`.
    # `kind: object` so these checks are real to mypy: the field is annotated `LoopEventKind`,
    # and under `warn_unreachable` a check against the declared type reads as dead code. This is
    # the shape `core/tool.py.__post_init__` uses, for the same reason.
    kind: object = wire.kind
    assert not isinstance(kind, LoopEventKind), (
        "LoopEvent coerces its kind now, so this test guards the wrong thing"
    )
    assert kind == LoopEventKind.MODEL_CALLED, "the wire value must equal the member"
    assert kind is not LoopEventKind.MODEL_CALLED, "...and must not be it, or `is` would work"

    await tally.on_event(wire)

    assert tally.reasons == ["end_turn"], (
        "a model_called event built from the wire value was dropped from the stop-reason tally: "
        f"reasons={tally.reasons!r}"
    )


async def test_the_stop_reason_tally_still_ignores_other_event_kinds() -> None:
    """The twin: `==` must not widen what the tally collects.

    Without this, replacing the comparison with a constant-true expression would leave the test
    above green while the tally collected every event's detail.
    """
    tally = _StopReasons()
    for kind in (
        LoopEventKind.TOOL_CALLED,
        LoopEventKind.TOOL_FAILED,
        LoopEventKind.BUDGET_EXCEEDED,
    ):
        await tally.on_event(LoopEvent(kind=kind, run_id="r", turn=1, detail="should-be-ignored"))
    assert tally.reasons == [], f"the tally collected a non-model_called event: {tally.reasons!r}"
