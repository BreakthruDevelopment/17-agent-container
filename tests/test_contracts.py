"""Run the shared contract suites against everything in this slice.

17.3 and 17.4 do the same with their own implementations: subclass, supply a factory, done.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import cast

import pytest
from pydantic import BaseModel, JsonValue, ValidationError

from agent_container.core import (
    AnyTool,
    Effect,
    ErrorCategory,
    ModelProvider,
    ModelResponse,
    StagedChange,
    Tool,
    ToolContext,
    ToolResult,
)
from agent_container.core.decorators import (
    MAX_DESCRIPTION_CHARS,
    Redacting,
    _RedactedStaged,
    limit_description,
)
from agent_container.testing import (
    ModelProviderContract,
    OverlapProbe,
    StagedCase,
    StagedChangeContract,
    ToolContract,
)
from tests.support import (
    DeleteTool,
    EchoArgs,
    EchoTool,
    PassThrough,
    ProbedReplay,
    pay_record_as_it_would_read,
    staged_pay_behind_a_clamp,
)

BITING_PATTERN = r"supplier"
"""A redaction pattern that matches the `pay` record, unlike the suite's usual `secret-\\d+`.

`secret-\\d+` appears nowhere in `pay: Pay a supplier. (arguments: {"amount":5000})`, so a case
using it exercises `Redacting`'s redaction step not at all: the redacted and unredacted renders of
the same record are byte-identical. Every case here that depends on the redaction step having an
effect uses this instead.

Sharing the constant stops the *constant* drifting, not a *case* drifting off it:
`test_the_omitted_step_really_changes_the_record` is what pins that the pattern actually bit, and
it has to read each dependent case's own `make_change()` to do so. Measured in PR #28's review.
"""


class TestReplayProviderContract(ModelProviderContract):
    def make_provider(
        self, replies: Sequence[ModelResponse], probe: OverlapProbe | None = None
    ) -> ModelProvider:
        return ProbedReplay(replies, probe)


class TestLeafToolContract(ToolContract):
    def make_tool(self) -> AnyTool:
        return EchoTool()

    def valid_input(self) -> Mapping[str, JsonValue]:
        return {"text": "hi"}

    def invalid_input(self) -> Mapping[str, JsonValue]:
        return {"text": 3}


class _WireValueTool(Tool[EchoArgs]):
    """A tool that answers invalid input *correctly* but names the category with the wire value.

    `contracts.py` ships in the wheel for apps 18, 19 and 20 to subclass, and its validation
    check asserted `result.error_category is ErrorCategory.VALIDATION`. A `StrEnum` member and
    an equal plain string are different objects, so a tool like this one failed the shared
    contract with `category was 'validation'` -- a message that reads as though the tool got it
    wrong when the tool got it right. That is the second half of #11, and the one that would
    have cost another app's builder an hour.

    Nothing in `contracts.py` changed to fix it: `ToolResult` now normalises the category at
    construction, so the identity check the suite already made is true for every result in the
    system. This subclass is what proves it, from the outside, exactly as a consumer would.
    """

    name = "echo"
    description = "Echo the text back."
    effect = Effect.READ
    input_model = EchoArgs

    async def run(self, args: EchoArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult.ok(f"echo: {args.text}")

    async def invoke(self, raw: Mapping[str, JsonValue], ctx: ToolContext) -> ToolResult:
        try:
            args = self.input_model.model_validate(dict(raw))
        except ValidationError:
            # The wire value, as a consumer's own helper or a category read out of JSON would
            # hand it over. Never echoes the input: the field names only.
            return ToolResult(
                "the input did not validate",
                is_error=True,
                error_category=cast(ErrorCategory, "validation"),
            )
        return await self.run(args, ctx)


class TestWireValueToolContract(ToolContract):
    """The whole shared suite against a tool that speaks wire values (#11)."""

    def make_tool(self) -> AnyTool:
        return _WireValueTool()

    def valid_input(self) -> Mapping[str, JsonValue]:
        return {"text": "hi"}

    def invalid_input(self) -> Mapping[str, JsonValue]:
        return {"text": 3}


class TestDecoratedToolContract(ToolContract):
    """Three decorators deep: still a tool, still the same effect, still walkable."""

    def make_tool(self) -> AnyTool:
        return PassThrough(PassThrough(PassThrough(DeleteTool())))

    def valid_input(self) -> Mapping[str, JsonValue]:
        return {"text": "hi"}

    def invalid_input(self) -> Mapping[str, JsonValue]:
        return {}


class TestToolCallChangeContract(StagedChangeContract):
    """`PermissionGate`'s own staged change, with a clamping hook beneath the gate."""

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp()
        return StagedCase(
            change,
            lambda: pay.paid,
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: pay_record_as_it_would_read(pay),
        )


class TestRedactedStagedContract(StagedChangeContract):
    """The same change seen through `Redacting`, which adds two steps of its own to the record.

    It reads `full_description` from the change beneath it, so it was frozen only if that one
    was, until #20 froze its redaction and its shortening at construction as well.
    """

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp()
        # `BITING_PATTERN`, not the suite's usual `secret-\d+`, which matches nothing in this
        # record: with it, the wrapper's redaction step had no effect and the suite's only
        # positive case for `_RedactedStaged` never exercised the step #21 froze. #26 item 4.
        redacting = Redacting(EchoTool(), [BITING_PATTERN])
        return StagedCase(
            _RedactedStaged(change, redacting.redact),
            lambda: pay.paid,
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: pay_record_as_it_would_read(pay, redacting.redact),
        )


class TestToolCallChangeStagingANonDefaultAmountContract(StagedChangeContract):
    """The same change, staging an amount that is not `ClampArgs`'s default.

    Item 6 of #20: the stage-time calibration makes `recomposed`'s pre-apply branch live, and
    that branch used to render from a default-valued `ClampArgs()`. Every other case here stages
    5000, which is exactly that default, so the branch was accidentally right and no test would
    have caught it being wrong. This case is what makes the fix fail when it regresses.
    """

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp(amount=7777, clamp_to=100)
        return StagedCase(
            change,
            lambda: pay.paid,
            approved_value="7777",
            rewritten_value="100",
            recomposed=lambda: pay_record_as_it_would_read(pay),
        )


# -- The contract suite must itself be able to fail -----------------------------------------------
# A contract suite that passes against a broken implementation is worse than no suite, because
# every downstream consumer inherits the false assurance. Apps 18 and 19 will subclass
# `StagedChangeContract` for their own staged changes, so the cases below pin that it bites. Each
# one defeated an earlier version of the suite; the message each now fails with is asserted, so a
# future change that makes one fail for an unrelated reason is not mistaken for coverage.


class _ThawedArgs(BaseModel):
    amount: int


class _Thawed(StagedChange):
    """Round 1's witness: the description is recomposed live, and `apply()` does nothing at all.

    Not frozen -- `thaw()` moves the record -- yet the declaration-based suite passed it green,
    because a no-op `apply()` cannot move anything *during* apply.
    """

    def __init__(self) -> None:
        self.args = _ThawedArgs(amount=5000)

    @property
    def description(self) -> str:
        return f"pay: {self.args.amount}"

    async def apply(self) -> None:
        return None

    def thaw(self) -> None:
        self.args.amount = 100


class _ThawedCase(StagedChangeContract):
    """Reports no applied call, because there is none."""

    def make_change(self) -> StagedCase:
        thawed = _Thawed()
        return StagedCase(
            thawed,
            lambda: [],
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: thawed.description,
        )


class _UnrewrittenCase(StagedChangeContract):
    """A real staged change, but the hook beneath leaves the arguments alone."""

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp(amount=5000, clamp_to=5000)
        return StagedCase(
            change,
            lambda: pay.paid,
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: pay_record_as_it_would_read(pay),
        )


class _ModelProbeCase(StagedChangeContract):
    """Defeated the one-sided guard: the probe reports the arguments model, not the scalar.

    `str(ClampArgs(amount=5000))` is `'amount=5000'`, which is not a substring of
    `'... (arguments: {"amount":5000})'`, so an "applied value absent from the record" check alone
    passed -- with the hook rewriting nothing. This probe shape is the idiom already used
    elsewhere in `tests/support.py`, so it is not a contrived one.
    """

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp(amount=5000, clamp_to=5000)
        return StagedCase(
            change,
            lambda: list(pay.received),
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: pay_record_as_it_would_read(pay),
        )


class _InvisibleArgs(BaseModel):
    amount: int = 5000
    memo: str = "none"


class _InvisiblyRewritten(StagedChange):
    """Round 4's witness: a live description, and a rewrite the record never displays.

    `apply()` changes `memo`, which `description` does not show, so a live description does not
    move and the suite's final equality passes. The difference check was then satisfied by a
    `recomposed` that differs on every call for a reason of its own -- here a read counter, in the
    review's other witnesses a timestamp or an extra pipeline step. Five of six witnesses of this
    shape passed the fourth version of the suite.
    """

    def __init__(self) -> None:
        self.args = _InvisibleArgs()
        self.calls: list[str] = []
        self.reads = 0

    @property
    def description(self) -> str:
        self.reads += 1
        return f"pay: {self.args.amount}"

    async def apply(self) -> None:
        self.args.memo = "100"
        self.calls.append(f"memo={self.args.memo}")

    def recomposed(self) -> str:
        return f"{self.description} (read #{self.reads})"

    def thaw(self) -> None:
        self.args.amount = 1


class _InvisiblyRewrittenCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        witness = _InvisiblyRewritten()
        return StagedCase(
            witness,
            lambda: witness.calls,
            approved_value="5000",
            rewritten_value="100",
            recomposed=witness.recomposed,
        )


class _MisrenderedCase(StagedChangeContract):
    """A real, **frozen** change whose `recomposed` is not the renderer that produced the record.

    `repr(ClampArgs(...))` differs from the record *because of* the rewrite, so it looks like the
    difference check firing correctly. This case witnesses that the calibration rejects a
    mis-specified renderer; it does not witness a false pass, because the change under it is
    genuinely frozen. `_MisrenderedThawedCase` below is the dangerous combination -- the same
    renderer over a record that does move.
    """

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp()
        return StagedCase(
            change,
            lambda: pay.paid,
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: repr(pay.received[-1] if pay.received else pay.staged_args),
        )


class _MisrenderedThawed(StagedChange):
    """B4 in full: a live record, a rewrite it never displays, and `repr(args)` as the renderer.

    The first version of this witness rewrote `amount`, which the record *does* display, so the
    live record moved and the suite's final equality caught it with no calibration present. It
    went red when the calibration was removed only because its `pytest.raises` pins the
    calibration's message -- a test red for a reason other than the one it names, which is this
    file's recurring defect and was caught in review. The rewrite is now of `memo`, invisible to
    the record, so this is a genuine round-4 bypass: measured passing the pre-calibration suite
    with a record that `thaw()` proves live.
    """

    def __init__(self) -> None:
        self.args = _InvisibleArgs()
        self.calls: list[str] = []

    @property
    def description(self) -> str:
        return f'pay: {{"amount":{self.args.amount}}}'

    async def apply(self) -> None:
        self.args.memo = "100"
        self.calls.append(f"memo={self.args.memo}")

    def thaw(self) -> None:
        self.args.amount = 1


class _MisrenderedThawedCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        change = _MisrenderedThawed()
        return StagedCase(
            change,
            lambda: change.calls,
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: repr(change.args),
        )


class _TruncatedCase(StagedChangeContract):
    """Defeated the one-sided guard: the arguments fall off the end of the description.

    A tool description long enough to push `full_description` past `MAX_DESCRIPTION_CHARS` means
    `limit_description` cuts the arguments away, so "applied value absent from the record" was
    trivially true and the equality then compared two identical truncated prefixes.
    """

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp(long_description=True)
        return StagedCase(
            change,
            lambda: pay.paid,
            approved_value="5000",
            rewritten_value="100",
            recomposed=lambda: pay_record_as_it_would_read(pay),
        )


def test_the_contract_rejects_a_change_whose_apply_reaches_nothing() -> None:
    """Round 1's witness. Not frozen, and the declaration-based suite passed it green."""
    thawed = _Thawed()
    before = thawed.description
    thawed.thaw()
    assert thawed.description != before, "this witness is supposed to be unfrozen"

    with pytest.raises(AssertionError, match="never reached the tool"):
        _ThawedCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_a_hook_that_does_not_rewrite_the_arguments() -> None:
    with pytest.raises(AssertionError, match="not the rewritten value"):
        _UnrewrittenCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_a_probe_too_coarse_to_show_the_rewrite() -> None:
    with pytest.raises(AssertionError, match="not the rewritten value"):
        _ModelProbeCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_a_description_that_truncated_the_arguments_away() -> None:
    with pytest.raises(AssertionError, match="does not report the approved value"):
        _TruncatedCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_a_recomposed_that_differs_for_its_own_reason() -> None:
    """Round 4's witness, and the reason the suite calibrates before applying.

    Distinct from `_InvisibleFieldCase` below, which the difference check already catches: there
    the renderer is the record's own, so rendering it after an invisible rewrite gives the record
    back unchanged and the check bites. Here the renderer differs on every call for a reason of
    its own -- a read counter -- so the difference check is satisfied while the rewrite is still
    one the record never displays, and the witness is provably unfrozen: `thaw()` moves it.
    """
    witness = _InvisiblyRewritten()
    before = witness.description
    witness.thaw()
    assert witness.description != before, "this witness is supposed to be unfrozen"

    with pytest.raises(AssertionError, match="does not render the record"):
        _InvisiblyRewrittenCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_a_renderer_that_is_not_the_records_renderer() -> None:
    """A mis-specified renderer, over a change that is genuinely frozen.

    Nothing here is unfrozen, so this pins only that the calibration refuses a renderer which is
    not the record's. The witness below is the same renderer over a record that moves.
    """
    with pytest.raises(AssertionError, match="does not render the record"):
        _MisrenderedCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_a_misrendered_record_that_also_moves() -> None:
    """B4 in full: provably unfrozen, the rewrite invisible to the record, `repr(args)` renderer.

    Distinct from `_MisrenderedCase` above, which is the same renderer over a change that is
    genuinely frozen and so witnesses only that the calibration refuses a mis-specified renderer.
    This one passed the pre-calibration suite outright.
    """
    change = _MisrenderedThawed()
    before = change.description
    change.thaw()
    assert change.description != before, "this witness is supposed to be unfrozen"

    with pytest.raises(AssertionError, match="does not render the record"):
        _MisrenderedThawedCase().test_applying_does_not_rewrite_the_approval_record()


class _InvisibleFieldArgs(BaseModel):
    shown: int = 5000
    hidden: str = "aaa"


class _InvisibleFieldChange(StagedChange):
    """Round 3's witness: the applied call rewrites a field the record never displays.

    The description is recomposed live, so this is not frozen -- `thaw()` moves it. But the
    rewritten field is absent from the rendered record, so all four substring relations hold with
    honest values, and the freeze assertion passed because a live description had nothing to
    show. Reachable for real: a `Field(exclude=True)` argument does this through the actual gate,
    and an approval prompt that renders a human summary rather than full JSON makes most
    arguments invisible -- at which point the suite's own constraints push the author towards
    exactly this configuration.
    """

    def __init__(self) -> None:
        self.args = _InvisibleFieldArgs()
        self.received: list[str] = []

    @property
    def description(self) -> str:
        return f'pay: Pay a supplier. (arguments: {{"shown":{self.args.shown}}})'

    async def apply(self) -> None:
        self.args.hidden = "zzz"
        self.received.append(self.args.hidden)

    def thaw(self) -> None:
        self.args.shown = 100


class _InvisibleFieldCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        change = _InvisibleFieldChange()
        return StagedCase(
            change,
            lambda: change.received,
            approved_value="5000",
            rewritten_value="zzz",
            recomposed=lambda: change.description,
        )


def test_the_contract_rejects_a_rewrite_the_record_never_displays() -> None:
    """The four substring relations all hold here, with honest values. Only `recomposed` sees it."""
    change = _InvisibleFieldChange()
    before = change.description
    change.thaw()
    assert change.description != before, "this witness is supposed to be unfrozen"

    with pytest.raises(AssertionError, match="never displays"):
        _InvisibleFieldCase().test_applying_does_not_rewrite_the_approval_record()


class _OmitsTheRedactionStepCase(StagedChangeContract):
    """B3: a renderer that omits only the wrapper's redaction step.

    Verified as caught during PR #22's review but never checked in, which is the shape of defect
    this repo keeps finding -- a check that exists only in a review is a check nobody runs. Item 3
    of #24.

    What makes it the subtle one: `pay_record_as_it_would_read(pay)` is not a fabrication and not
    a literal. It is the record's own pipeline, reading the very model object the applied call
    received, rendering a real byte-for-byte view of real state. It is simply not a view of *this*
    record, because the record under test is seen through `Redacting`, which adds a step the
    renderer leaves out. The difference check alone cannot tell that from a frozen record: the
    omitted step is not where the rewrite shows up. Only the stage-time calibration sees it.

    The pattern is `BITING_PATTERN`, a word the description actually contains, so the omission
    really changes the string -- `test_the_omitted_step_really_changes_the_record` pins that, and
    reads this case's own `make_change()` rather than rebuilding a parallel one, so changing the
    pattern here cannot leave that guard green (#26 item 1). With the suite's usual `secret-\\d+`,
    which matches nothing in this record, redaction is a no-op and both renderers agree: the case
    would go green and witness nothing at all.
    """

    def make_change(self) -> StagedCase:
        change, pay = staged_pay_behind_a_clamp()
        redacting = Redacting(EchoTool(), [BITING_PATTERN])
        return StagedCase(
            _RedactedStaged(change, redacting.redact),
            lambda: pay.paid,
            approved_value="5000",
            rewritten_value="100",
            # The record's pipeline, over real state -- but without the redaction step the
            # wrapper above adds. Honest, and not this record.
            recomposed=lambda: pay_record_as_it_would_read(pay),
        )


def test_the_omitted_step_really_changes_the_record() -> None:
    """Without this, B3 below would pass on a redaction that was a no-op.

    Reads the case's own `make_change()`, so there is one construction rather than two. The first
    version rebuilt its own `Redacting(EchoTool(), [r"supplier"])`, and measured: changing the
    pattern inside `_OmitsTheRedactionStepCase` alone left this guard green and turned B3 red with
    a bare `Failed: DID NOT RAISE AssertionError` -- the opaque message this guard exists to
    replace. Drift was still caught, so that was a readability loss rather than a hole, but one
    construction cannot drift from itself. #26 item 1.

    It guards both cases that need `BITING_PATTERN` to bite, not only B3's. PR #28's review
    measured the gap: replacing the constant with `secret-\\d+` inside
    `TestRedactedStagedContract.make_change()` alone left the whole suite green at 603 passed,
    because this guard read only `_OmitsTheRedactionStepCase`. A shared constant stops the
    constant drifting; it does not stop a *case* drifting off it, and only reading each case's
    own `make_change()` does. Non-blocking there because the drift weakens a positive case rather
    than letting something pass that should fail -- fixed here anyway, since an overstated
    guarantee in the suite that exists to catch overstated guarantees is the whole defect.
    """
    case = _OmitsTheRedactionStepCase().make_change()

    assert "[redacted]" in case.change.description, "the pattern never matched the record"
    assert case.change.description != case.recomposed(), (
        "the renderer that omits redaction agrees with the record anyway, so this case "
        "witnesses nothing"
    )

    # The suite's only positive case for `_RedactedStaged` (#26 item 4). Its own three tests pass
    # either way -- `recomposed` redacts too, so they agree whether or not the step does anything
    # -- which is exactly why the step has to be pinned from outside.
    positive = TestRedactedStagedContract().make_change()
    assert "[redacted]" in positive.change.description, (
        "TestRedactedStagedContract's pattern never matched the record, so the suite's only "
        "positive case for the wrapper exercises its redaction step not at all"
    )


def test_the_contract_rejects_a_renderer_that_omits_one_pipeline_step() -> None:
    """B3. The record itself is frozen, so this pins the calibration, not a false pass.

    The same standing as `_MisrenderedCase`: `_RedactedStaged` holds still (#20, #21), so there
    is no unfrozen record here to catch. What is pinned is that a renderer which is a genuine
    render of real state, differing from the record by one pipeline step rather than by
    fabrication, is still refused -- which is the claim the docstring of `StagedChangeContract`
    makes about why it calibrates before applying.
    """
    with pytest.raises(AssertionError, match="does not render the record"):
        _OmitsTheRedactionStepCase().test_applying_does_not_rewrite_the_approval_record()


class _OmittedStepArgs(BaseModel):
    amount: int = 5000
    memo: str = "aaa"


class _OmittedStepThawed(StagedChange):
    """B3 in full: a **live** record, a rewrite it never displays, and a renderer missing a step.

    `_OmitsTheRedactionStepCase` above is the omit-a-step renderer over a record that is genuinely
    frozen, so it pins only that the calibration refuses such a renderer. This is the combination
    that actually gets through: `StagedChangeContract`'s own docstring lists it among round 4's
    bypasses -- "one differing by a pipeline step the record has and it does not (which is not
    fabrication -- it can be a real, byte-for-byte render of real state, just not of the record
    under test)" -- and nothing checked it in. #26 item 3.

    Why each piece is needed, since the point is to be red for the calibration's reason and no
    other (the defect `_MisrenderedThawed`'s docstring records):

    - `description` recomposes on every read, so the record is **live**: `thaw()` moves it.
    - `apply()` rewrites `memo`, which the record never displays, so the suite's final equality
      sees an unmoved record and passes. A rewrite of `amount` would move the live record and the
      equality would catch it with no calibration present.
    - the record redacts and the case's renderer does not, so the two disagree at stage time
      (which is what the calibration catches) *and* after (which satisfies the difference check,
      for a reason unrelated to the rewrite -- exactly the loophole the calibration closed).

    Measured with the calibration neutralised: green. The record is provably live.
    """

    def __init__(self) -> None:
        self.args = _OmittedStepArgs()
        self.calls: list[str] = []

    def unredacted(self) -> str:
        """The record's pipeline, minus the redaction step. Real state, honestly rendered."""
        return f'pay: Pay a {BITING_PATTERN}. (arguments: {{"amount":{self.args.amount}}})'

    @property
    def description(self) -> str:
        return self.unredacted().replace(BITING_PATTERN, "[redacted]")

    async def apply(self) -> None:
        self.args.memo = "100"
        self.calls.append(f"memo={self.args.memo}")

    def thaw(self) -> None:
        self.args.amount = 1


class _OmittedStepThawedCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        change = _OmittedStepThawed()
        return StagedCase(
            change,
            lambda: change.calls,
            approved_value="5000",
            rewritten_value="100",
            recomposed=change.unredacted,
        )


def test_the_contract_rejects_an_omitted_step_over_a_record_that_also_moves() -> None:
    """B3's thawed twin: the combination that passed the pre-calibration suite.

    The twin of `test_the_contract_rejects_a_misrendered_record_that_also_moves`, which is the
    same escalation for the mis-specified-renderer shape.
    """
    change = _OmittedStepThawed()
    before = change.description
    change.thaw()
    assert change.description != before, "this witness is supposed to be unfrozen"

    # The rewrite really is invisible to the record, which is what makes the final equality
    # check pass and leaves the calibration as the only thing standing. Without this the witness
    # could be caught by the equality and the `pytest.raises` below would be red for the wrong
    # reason -- the defect `_MisrenderedThawed`'s docstring records.
    quiet = _OmittedStepThawed()
    staged = quiet.description
    asyncio.run(quiet.apply())
    assert quiet.description == staged, "apply() moved the record, so the equality would catch it"

    with pytest.raises(AssertionError, match="does not render the record"):
        _OmittedStepThawedCase().test_applying_does_not_rewrite_the_approval_record()


# -- The unshortened form (#36) -------------------------------------------------------------------
# `full_description` is not on the `StagedChange` ABC, so the suite reads it opportunistically. The
# witnesses below pin both halves of that: where it is offered, an unfrozen long form is rejected;
# where it is not, or is not a string, a conformant implementation still passes. Without the first
# the new check is decoration -- and `#34` measured that this exact mutation left app 17's own
# suite green, so it is not hypothetical.


class _LongFormArgs(BaseModel):
    amount: int = 5000


class _FrozenRecordBase(StagedChange):
    """A conformant staged change: the record is rendered once and holds still.

    The base for the witnesses below, so each differs from a passing implementation by exactly
    the one thing it is meant to witness. `apply()` rewrites the amount, which the renderer
    displays, so the stage-time calibration and the difference check are both satisfied and the
    only thing left to fail is whatever the subclass breaks.
    """

    def __init__(self) -> None:
        self.args = _LongFormArgs()
        self.calls: list[str] = []
        self._description = self.render()

    def render(self) -> str:
        """The record's own pipeline, over real state. Shared with the case as `recomposed`."""
        return f'pay: Pay a supplier. (arguments: {{"amount":{self.args.amount}}})'

    @property
    def description(self) -> str:
        return self._description

    async def apply(self) -> None:
        self.args.amount = 100
        self.calls.append(f"amount={self.args.amount}")


def _long_form_case(change: _FrozenRecordBase) -> StagedCase:
    return StagedCase(
        change,
        lambda: change.calls,
        approved_value="5000",
        rewritten_value="100",
        recomposed=change.render,
    )


class _ThawedLongForm(_FrozenRecordBase):
    """#13's defect one property along: `description` frozen, `full_description` still live.

    This is the mutation `#34` found guarded by nothing in app 17 -- `_description` captured at
    construction, `full_description` left as a render of `self._args` -- and the whole suite
    stayed green on it. `StagedChangeContract` is what apps 18, 19 and 20 run against their own
    staged changes, so the same implementation in app 18 would have passed there too, which is
    the gap `#36` exists to close.

    Everything else here is deliberately correct, so the new check is the only thing that can
    catch it: the record holds still, the rewrite is one both renderers display, and `apply()`
    really reaches the tool.
    """

    @property
    def full_description(self) -> str:
        """Live, which is the defect. Frozen, this would return `self._description`."""
        return self.render()


class _ThawedLongFormCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        return _long_form_case(_ThawedLongForm())


class _NoLongForm(_FrozenRecordBase):
    """Offers no `full_description` at all, which the ABC permits. Must pass, unchanged."""


class _NoLongFormCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        return _long_form_case(_NoLongForm())


class _NonStringLongForm(_FrozenRecordBase):
    """Offers `full_description`, but not as a string.

    `_RedactedStaged` guards its own read with `isinstance(..., str)` and falls back to
    `description`; the suite reads it the same way, so this must pass rather than crash on a
    comparison. The guard is the kind this repo has twice found untested, so it has a witness.
    """

    @property
    def full_description(self) -> int:
        return 5000


class _NonStringLongFormCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        return _long_form_case(_NonStringLongForm())


class _SummaryLongForm(_FrozenRecordBase):
    """A frozen long form that never reports the argument the record displays.

    Not a defect -- it does not move. But the suite cannot tell it from a live one, because a
    live one would not have moved either: the rewritten argument is invisible to it. Round 3's
    lesson (`_InvisibleFieldChange`) one property along. The premise says so instead of passing.
    """

    @property
    def full_description(self) -> str:
        return "pay: Pay a supplier."


class _SummaryLongFormCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        return _long_form_case(_SummaryLongForm())


def test_the_contract_rejects_an_unshortened_record_that_moves() -> None:
    """#36's witness. Provably unfrozen in the long form, and frozen everywhere else.

    The two assertions before the `raises` are what make this red for the right reason: the
    record itself holds still, so the suite's existing equality cannot be what fires, and the
    long form provably moves. Without the first, a witness that thawed both would be caught by
    the older check and this test would pass while the new one did nothing -- the defect
    `_MisrenderedThawed`'s docstring records.
    """
    witness = _ThawedLongForm()
    staged_record = witness.description
    staged_long = witness.full_description
    asyncio.run(witness.apply())

    assert witness.description == staged_record, (
        "this witness is supposed to be frozen in `description`, so that only the long-form "
        "check can catch it"
    )
    assert witness.full_description != staged_long, (
        "this witness is supposed to be unfrozen in `full_description`"
    )

    with pytest.raises(AssertionError, match="rewrote the unshortened record"):
        _ThawedLongFormCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_still_passes_a_change_that_offers_no_unshortened_form() -> None:
    """The opportunistic half: the ABC promises only `description`, and that must stay enough."""
    assert not hasattr(_NoLongForm(), "full_description"), (
        "this witness is supposed to offer no long form at all"
    )
    _NoLongFormCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_still_passes_a_change_whose_unshortened_form_is_not_a_string() -> None:
    """The `isinstance` half of the guard, which otherwise has no killer."""
    assert not isinstance(_NonStringLongForm().full_description, str), (
        "this witness is supposed to offer a non-string long form"
    )
    _NonStringLongFormCase().test_applying_does_not_rewrite_the_approval_record()


def test_the_contract_rejects_an_unshortened_form_that_cannot_show_the_freeze() -> None:
    """The one premise the long form has, on a change that is genuinely frozen.

    So this witnesses that the suite refuses an undiscriminating case rather than that it catches
    a defect -- the same standing as `_MisrenderedCase`. The two assertions pin that it is
    undiscriminating for the stated reason and no other: the long form holds still, *and* it
    never reports the approved value, which is why a live one would not have moved either.
    """
    summary = _SummaryLongForm()
    staged = summary.full_description
    asyncio.run(summary.apply())
    assert summary.full_description == staged, "this witness is supposed to be frozen"
    assert "5000" not in summary.full_description, (
        "this witness is supposed to omit the approved value, which is what makes it "
        "undiscriminating"
    )

    with pytest.raises(AssertionError, match="cannot show whether the long form is frozen"):
        _SummaryLongFormCase().test_applying_does_not_rewrite_the_approval_record()


class _ProsePolicyChange(StagedChange):
    """Conformant and fully frozen, with policy prose that names the clamped value.

    PR #37's review built this, and mirroring the record's *second* premise onto the long form
    rejected it. It is the shape that premise could not be right about: `description` really is
    `limit_description(full_description)`, both forms are rendered once at construction, and the
    only thing unusual about it is a tail of policy prose mentioning `100` -- which sits **beyond
    the display cap**, so the record's own premise cannot see it and the mirrored one was the
    only thing that fired. It held still and was told it could not be shown to hold still.

    Checked in as a positive case rather than left in the review, which is the shape of defect
    this repo keeps finding: B3 was "verified during review" and had no case for two PRs (#24
    item 3). `test_the_prose_witness_is_discriminating` pins that it still reaches past the cap,
    so it cannot quietly stop witnessing if `MAX_DESCRIPTION_CHARS` moves.
    """

    def __init__(self) -> None:
        self.args = _LongFormArgs()
        self.calls: list[str] = []
        self._full = self.render_full()
        self._description = limit_description(self._full)

    def render_full(self) -> str:
        return (
            f'pay: Pay a supplier. (arguments: {{"amount":{self.args.amount}}}) '
            # Derived from the cap so it cannot stop reaching past it, and no larger than it
            # has to be: `_require`'s messages are eager f-strings, so 8x the cap was built on
            # every long-form check whether it fired or not.
            + "Policy. " * (MAX_DESCRIPTION_CHARS // 4 + 1)
            + "Payments over 100 need a second approver."
        )

    def render(self) -> str:
        """The record's renderer: the long form, shortened. Shared with the case."""
        return limit_description(self.render_full())

    @property
    def description(self) -> str:
        return self._description

    @property
    def full_description(self) -> str:
        return self._full

    async def apply(self) -> None:
        self.args.amount = 100
        self.calls.append(f"amount={self.args.amount}")


class _ProsePolicyCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        change = _ProsePolicyChange()
        return StagedCase(
            change,
            lambda: change.calls,
            approved_value="5000",
            rewritten_value="100",
            recomposed=change.render,
        )


def test_the_prose_witness_is_discriminating() -> None:
    """Without this, the witness below could stop witnessing and still pass.

    It only discriminates while the prose mentioning the rewritten value falls *outside* the
    shortened record: inside it, the record's own premise fires and the long form's would be
    redundant rather than wrong. The same drift `test_the_omitted_step_really_changes_the_record`
    guards for `BITING_PATTERN`, and it reads the case's own `make_change()` for the same reason.
    """
    case = _ProsePolicyCase().make_change()
    change = case.change
    assert isinstance(change, _ProsePolicyChange)

    assert "100" not in change.description, (
        "the prose reaches inside the shortened record, so the record's own premise would fire "
        "and this witness no longer isolates the long form's"
    )
    assert "100" in change.full_description, (
        "the prose does not reach the long form at all, so there is nothing to witness"
    )
    assert change.description == limit_description(change.full_description), (
        "this witness is supposed to be library-shaped: description == shorten(full_description)"
    )


def test_the_contract_passes_a_frozen_long_form_whose_prose_names_the_rewritten_value() -> None:
    """Mirroring the record's second premise onto the long form failed this. Measured both ways.

    Proved frozen in both forms here, so a failure can only be the premise and not the change.
    """
    witness = _ProsePolicyChange()
    staged_record, staged_long = witness.description, witness.full_description
    asyncio.run(witness.apply())
    assert witness.description == staged_record, "this witness is supposed to be frozen"
    assert witness.full_description == staged_long, "this witness is supposed to be frozen"

    _ProsePolicyCase().test_applying_does_not_rewrite_the_approval_record()
    _ProsePolicyCase().test_reading_the_unshortened_form_twice_gives_the_same_answer()


class _CountingLongForm(_FrozenRecordBase):
    """A long form that differs on every read, for a reason of its own.

    Without the read-twice check this failed the freeze check instead, reporting that `apply()`
    rewrote the record -- the wrong cause, and one that sends a dependent reading its own
    `apply()`. The same distinction `_InvisiblyRewritten` draws for `recomposed`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    @property
    def full_description(self) -> str:
        self.reads += 1
        return f"{self.render()} [read {self.reads}]"


class _CountingLongFormCase(StagedChangeContract):
    def make_change(self) -> StagedCase:
        return _long_form_case(_CountingLongForm())


def test_the_contract_rejects_an_unshortened_form_that_moves_between_reads() -> None:
    """Diagnosed as a long form that will not hold still, not as a rewrite by `apply()`."""
    witness = _CountingLongForm()
    assert witness.full_description != witness.full_description, (
        "this witness is supposed to differ on every read"
    )

    with pytest.raises(AssertionError, match="full_description moved between reads"):
        _CountingLongFormCase().test_reading_the_unshortened_form_twice_gives_the_same_answer()
