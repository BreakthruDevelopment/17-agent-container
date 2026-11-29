from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import cast

import pytest
from pydantic import BaseModel

from agent_container.core import (
    Effect,
    ErrorCategory,
    Tool,
    ToolContext,
    ToolResult,
    innermost,
    walk_stack,
)
from tests.support import DeleteTool, EchoArgs, EchoTool, PassThrough

CTX = ToolContext(run_id="r", turn=1, tool_use_id="c")


def _wire(value: str) -> ErrorCategory:
    """A plain `str` where the annotation says `ErrorCategory`, which is the whole point of #11.

    The cast is the test's subject, not a convenience: it is exactly what an untyped caller --
    JSON, a consumer app's helper, a `# type: ignore` -- hands this library at runtime.
    """
    return cast(ErrorCategory, value)


def test_a_tool_must_declare_its_effect() -> None:
    class NoEffect(Tool[EchoArgs]):
        name = "x"
        description = "x"
        input_model = EchoArgs

        async def run(self, args: EchoArgs, ctx: ToolContext) -> ToolResult:
            return ToolResult.ok("")

    with pytest.raises(TypeError, match="effect"):
        NoEffect()  # type: ignore[abstract]  # the point of the test


def test_effect_is_read_or_write() -> None:
    assert {e.value for e in Effect} == {"read", "write"}


def test_the_innermost_tool_is_reachable_through_a_stack() -> None:
    leaf = DeleteTool()
    stack = PassThrough(PassThrough(PassThrough(leaf)))
    assert [type(t).__name__ for t in walk_stack(stack)] == [
        "PassThrough",
        "PassThrough",
        "PassThrough",
        "DeleteTool",
    ]
    assert innermost(stack) is leaf
    assert innermost(stack).effect is Effect.WRITE
    assert innermost(leaf) is leaf


def test_a_stack_that_wraps_itself_is_detected() -> None:
    a = PassThrough(EchoTool())
    a._inner = a  # build the cycle on purpose
    with pytest.raises(ValueError, match="wraps itself"):
        innermost(a)


def test_the_input_schema_is_json_schema() -> None:
    schema = EchoTool().input_schema()
    assert schema["type"] == "object"
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert "text" in properties


async def test_invalid_input_names_the_field_and_never_echoes_the_value() -> None:
    marker = "hunter2-do-not-echo"
    result = await EchoTool().invoke({"text": {"nested": marker}}, CTX)
    assert result.is_error
    assert result.error_category is ErrorCategory.VALIDATION
    assert "text" in result.content
    assert marker not in result.content


async def test_a_decorator_validates_with_the_wrapped_tools_model() -> None:
    inner = EchoTool()
    result = await PassThrough(inner).invoke({"text": "ok"}, CTX)
    assert not result.is_error
    assert [c.text for c in inner.calls] == ["ok"]


def test_input_model_is_a_pydantic_model() -> None:
    assert issubclass(EchoTool().input_model, BaseModel)


# -- ToolResult ----------------------------------------------------------------------------------


def test_ok_result_carries_no_error_fields() -> None:
    r = ToolResult.ok("fine")
    assert (r.is_error, r.error_category, r.is_retryable) == (False, None, False)


@pytest.mark.parametrize(
    ("category", "retryable"),
    [
        (ErrorCategory.TRANSIENT, True),
        (ErrorCategory.VALIDATION, False),
        (ErrorCategory.PERMISSION, False),
        (ErrorCategory.BUSINESS, False),
    ],
)
def test_error_results_default_retryability_by_category(
    category: ErrorCategory, retryable: bool
) -> None:
    r = ToolResult.error(category, "nope")
    assert r.is_error
    assert r.error_category is category
    assert r.is_retryable is retryable


def test_retryability_can_be_overridden() -> None:
    assert ToolResult.error(ErrorCategory.VALIDATION, "x", retryable=True).is_retryable
    assert not ToolResult.error(ErrorCategory.TRANSIENT, "x", retryable=False).is_retryable


def test_the_categories_are_exactly_the_specs() -> None:
    """The spec named four; `internal` was added on 2026-11-20 (review of PR #9).

    An unhandled exception in a tool is not `business` ("a rule said no") -- app 18 would explain a
    policy that does not exist. Adding the member now is free; adding it after 17.3 and 17.4 ship
    `match` statements over this enum is a break across four repos.
    """
    assert {c.value for c in ErrorCategory} == {
        "transient",
        "validation",
        "permission",
        "business",
        "internal",
    }


def test_inconsistent_results_are_rejected() -> None:
    with pytest.raises(ValueError, match="error_category"):
        ToolResult("x", is_error=True)
    with pytest.raises(ValueError, match="only an error"):
        ToolResult("x", is_retryable=True)
    with pytest.raises(ValueError, match="only an error"):
        ToolResult("x", error_category=ErrorCategory.BUSINESS)


# -- the wire value is coerced to a member (#11) --------------------------------------------------
#
# `ErrorCategory` is a `StrEnum`, so `"transient" == ErrorCategory.TRANSIENT` while
# `"transient" is ErrorCategory.TRANSIENT` is False. The annotations say `ErrorCategory`, but
# nothing enforces that at runtime, and a caller holding the wire value -- a tool reading a
# category out of JSON, a consumer app's own helper -- used to get a result whose
# `error_category` stayed a plain `str`. That made the retry flag wrong here and every
# downstream `is` and `match` wrong in the apps that import this library. The category is
# normalised at construction instead, so no site has to remember.


def test_the_wire_value_still_defaults_to_retryable() -> None:
    """`is_retryable` was False for `"transient"`: the old default compared with `is`.

    This is the defect #11 was filed for. It fails closed -- a transient error is reported
    instead of retried -- but app 20's throttling eval depends on the retry actually happening.
    """
    r = ToolResult.error(_wire("transient"), "throttled, try again")
    assert r.is_retryable is True
    assert r.error_category is ErrorCategory.TRANSIENT


def test_the_wire_value_is_a_member_however_the_result_was_built() -> None:
    """Not just through `error()`: direct construction and `replace` go through the same gate.

    `Cached` and `Redacting` rebuild results with `dataclasses.replace`, so a result that
    entered a decorator stack carrying a plain string used to leave it carrying one.
    """
    direct = ToolResult("nope", is_error=True, error_category=_wire("validation"))
    assert direct.error_category is ErrorCategory.VALIDATION

    copied = replace(direct, content="still nope")
    assert copied.error_category is ErrorCategory.VALIDATION


def test_an_unknown_category_is_a_value_error_not_a_default() -> None:
    """The library's standing rule, the same one `Policy(policy)` and `StopReason` follow.

    A raise inside a tool is turned by the loop into a non-retryable `internal` result with a
    fixed message, so this cannot reach the model or a client as text.

    `match=` is load-bearing, not decoration: bare, this test passed whatever the message said --
    including the stdlib enum's, which echoes the value it rejected. PR #30's review measured
    that.
    """
    with pytest.raises(ValueError, match="error_category"):
        ToolResult.error(_wire("nonsense"), "x")
    with pytest.raises(ValueError, match="error_category"):
        ToolResult("x", is_error=True, error_category=_wire("nonsense"))


def test_the_refusal_names_the_field_and_the_valid_values_never_the_value() -> None:
    """Both construction paths, because they used to give different messages.

    `error()` coerced with `ErrorCategory(category)`, whose message interpolates the rejected
    value; direct construction had a hand-written one that did not. A category can reach this
    library out of a consumer's parsed input, so neither should echo it. Measured on PR #30's
    first head: the `error()` line below failed with `'AKIA-not-a-category-0123456789' is not a
    valid ErrorCategory`.
    """
    looks_like_a_key = "AKIA-not-a-category-0123456789"
    builders: tuple[Callable[[], ToolResult], ...] = (
        lambda: ToolResult.error(_wire(looks_like_a_key), "m"),
        lambda: ToolResult("m", is_error=True, error_category=_wire(looks_like_a_key)),
        lambda: ToolResult("m", is_error=True, error_category=cast(ErrorCategory, 3)),
    )
    for build in builders:
        with pytest.raises(ValueError) as caught:
            build()
        message = str(caught.value)
        assert looks_like_a_key not in message
        assert "3 is not" not in message
        assert "error_category" in message
        # The valid values, and from the enum itself, so the message cannot drift off it.
        for category in ErrorCategory:
            assert category.value in message


def test_a_category_that_is_not_even_a_string_is_refused() -> None:
    """Nothing honest to coerce, so it is refused rather than stored for a later reader.

    The message names the field and not the value: this one is reachable from a tool.
    """
    with pytest.raises(ValueError, match="error_category"):
        ToolResult("x", is_error=True, error_category=cast(ErrorCategory, 3))


def test_a_string_subclass_is_handled_by_value_and_not_by_hashing() -> None:
    """An unhashable `str` subclass must still get a `ValueError`, not a `TypeError`.

    `_as_category` used to look `raw` up in a mapping, which hashes it. PR #30's review measured
    the hole: `__hash__ = None` on a `str` subclass turned the refusal into a `TypeError`, which
    is not what this function promises and not what callers catch. Matching by equality removes
    the question, and this is what holds it removed.

    The two halves are deliberate: an unhashable value that *is* a valid category is accepted, and
    one that is not is refused the ordinary way.
    """

    class Unhashable(str):
        __hash__ = None  # type: ignore[assignment]  # the point of the test

    assert (
        ToolResult.error(cast(ErrorCategory, Unhashable("transient")), "throttled").error_category
        is ErrorCategory.TRANSIENT
    )

    with pytest.raises(ValueError, match="error_category"):
        ToolResult("m", is_error=True, error_category=cast(ErrorCategory, Unhashable("nope")))


def test_a_non_string_that_claims_to_equal_everything_is_still_refused() -> None:
    """The `isinstance(raw, str)` guard, and why it is not decoration.

    Without it the equality walk accepts as well as refuses: this object answers True to any
    comparison, so it would be *stored* as whichever member the enum defines first -- `TRANSIENT`,
    the retryable one. A caller defying the annotation would get a retryable error out of
    nonsense rather than a refusal. PR #33's review measured that; this is what keeps the guard
    killable.
    """

    class EqualsAnything:
        def __eq__(self, other: object) -> bool:
            return True

        __hash__ = None  # type: ignore[assignment]  # unhashable on purpose: see the test above

    with pytest.raises(ValueError, match="error_category"):
        ToolResult("m", is_error=True, error_category=cast(ErrorCategory, EqualsAnything()))
    with pytest.raises(ValueError, match="error_category"):
        ToolResult.error(cast(ErrorCategory, EqualsAnything()), "m")


def test_retryability_is_decided_on_the_member_not_on_the_argument() -> None:
    """`error()` reads the coerced member, so the flag and the stored category cannot disagree.

    The first half pins the invariant over every member and its wire value. It is a guard and not
    a proof: every ordinary type agrees whether the flag is decided from the argument or from the
    member, so it cannot tell those two apart. The second half is the proof, and it needs an
    inconsistent `__eq__` because that is the only thing that separates them -- PR #33's review
    named this hole and this is what closes it.
    """
    for member in ErrorCategory:
        for supplied in (member, _wire(member.value)):
            result = ToolResult.error(supplied, "x")
            assert result.error_category is member
            assert result.is_retryable is (result.error_category is ErrorCategory.TRANSIENT)

    class TransientToTheMemberValidationToTheString(str):
        """Equal to the `TRANSIENT` member, and to the plain string `"validation"`.

        Contrived on purpose: a caller already defying the annotation. Decided from the argument,
        it is retryable (it equals the `TRANSIENT` member); decided from what is stored, it is a
        `validation` error and is not. One of those is an audit record that disagrees with itself.
        """

        def __eq__(self, other: object) -> bool:
            if isinstance(other, ErrorCategory):
                return other is ErrorCategory.TRANSIENT
            return other == "validation"

        __hash__ = None  # type: ignore[assignment]  # unhashable too, as above

    two_faced = ToolResult.error(
        cast(ErrorCategory, TransientToTheMemberValidationToTheString("x")), "m"
    )
    assert two_faced.error_category is ErrorCategory.VALIDATION
    assert two_faced.is_retryable is False


def test_coercion_does_not_loosen_the_consistency_rules() -> None:
    """A wire value must not become a way past `__post_init__`'s other checks."""
    with pytest.raises(ValueError, match="only an error"):
        ToolResult("x", error_category=_wire("business"))
