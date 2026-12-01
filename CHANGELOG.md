# Changelog

Apps 18, 19 and 20 pin this library by git tag, so this file records what each tag actually
contains. The version the library *declares* (`[project].version` in `pyproject.toml` and
`__version__` in `agent_container/__init__.py`) is what an installed `agent-container`
reports. `tests/test_packaging.py` keeps those two literals and the README's quoted copy in
agreement; CI's build step is what compares the built wheel's metadata with `__version__`.

Versioning, per the spec's "Versioning and pinning": `0.x`, pinned by tag in each
consumer's `pyproject.toml`, and **a breaking change bumps the minor version** so consumers
move deliberately.

## Unreleased — declares `0.2.0`, not yet tagged

<!-- This section's version numbers are hand-edited at release time and are deliberately
     outside `tests/test_packaging.py`'s guard: a changelog records what each release
     declared, including past ones, so it cannot be made to track `__version__`. -->

The commits listed below sit past `v0.1.1`. **No tag exists for this state**: tag
creation is blocked by policy in the scheduled environment that prepared this, so the
version is bumped here and the tag is left for whoever can cut one. Until then nothing
in this section reaches apps 18, 19 or 20, whatever they pin.

**Minor bump, not a patch.** `b2d9ed1` (#30) changes behaviour on a *valid* wire value,
measured against `v0.1.1`:

```
ToolResult.error("transient", "x")
  v0.1.1:  is_retryable=False   error_category='transient'      (a plain string)
  main:    is_retryable=True    error_category=ErrorCategory.TRANSIENT
```

`"transient"` is a declared member of `ErrorCategory`, so this is good input, not a
contract violation — and a consumer wrapping a tool in `Retrying` now retries a call it
previously abandoned. That is squarely the rule above, so `0.2.0`. (The same commit also
raises `ValueError` for a value *outside* the enum, which only affects input that already
violated the declared type; it is the weaker half of the argument.) `StrEnum` means
`error_category == "transient"` still holds either way, so nothing else moves. The
judgement is recorded rather than assumed: see `17-agent-container#27`.

- `#30` — `ToolResult.error_category` is normalised to an `ErrorCategory` member at
  construction, so `"transient"` off the wire is the member and not a look-alike string.
  `is_retryable` is then derived from the member, which is the consumer-visible change
  above. Unknown values raise. **The only change to the library's API behaviour in this
  release.** Two others change behaviour without being API: `#21` and `#25` change what a
  staged description reads after `apply()`, neither reachable through `ToolContext`, and
  `#31` changes the demo CLI's own printed tally (`agent_container.demo` does ship, and
  CI imports `validate_event_stream` from the built wheel; what `#31` changed is the
  private `_StopReasons` and the tally it prints, not the agent API). `#28` and `#35` are
  tests only; `#37` edits `agent_container/testing/contracts.py`, which ships -- consumers
  import it to run the shared contract suite -- but it tightens what that suite checks
  rather than changing runtime behaviour -- with one consequence worth stating, because
  `StagedChangeContract` is the suite a dependent runs against **its own**
  `StagedChange`: an implementation that freezes `description` and leaves
  `full_description` a live view of the arguments **passed that suite before `#37` and
  fails it after**. Measured with `contracts.py` reverted to `v0.1.1`, the checked-in
  witness `test_the_contract_rejects_an_unshortened_record_that_moves` reports `DID NOT
  RAISE`, so such an implementation really was told it conformed. **That is a red suite
  waiting for an adopter, not for apps 18, 19 and 20 as they stand**: the suite does not
  exist at `v0.1.0`, which 18 and 19 pin (`agent_container/testing/__init__.py` at that
  tag exports `ModelProviderContract`, `OverlapProbe` and `ToolContract` only), and none
  of the three imports `agent_container.testing` on its `main` today. What they will
  notice on the bump is `#30`'s `is_retryable` flip above.
- `#41` — the packaging guard reads a standalone `v` prefix as a **tag name**, not as a stale
  copy of the declared version. Nothing a consumer imports changes; this matters here because
  it is what lets the tag this section is waiting for be written down truthfully in the README
  once someone can cut it. Test-only (`tests/test_packaging.py`).
- `#40` — this file says what the `#37` suite tightening costs a dependent and what it does
  not, and the packaging guard stops reading a longer number as a copy of the declared
  version.
- `#38` — the declared version tracks the release: `0.2.0` in both `pyproject.toml` and
  `agent_container.__version__`, with `tests/test_packaging.py` holding those two literals
  and the README's quoted copy in agreement, and CI's build step comparing the built
  wheel's metadata against `__version__` (`.github/workflows/ci.yml`, not the test file --
  under today's static `[project].version` that metadata is a derived copy, as the test
  file's own docstring says).
- `#37`, `#35` — `StagedChangeContract` carries the `full_description` freeze, with the
  mutation that kills it checked in.
- `#31` — the demo's stop-reason tally compares `LoopEventKind` with `==`, not `is`.
- `#28`, `#25` — the gate's own shortening step is frozen at staging, and the B3 witness is
  checked in.
- `#23` — README.
- `#22` — `StagedChangeContract` calibrated, and what it cannot check corrected.
- `#21` — `_RedactedStaged`'s redaction and shortening steps frozen at staging.

## `v0.1.1` — `8b3d030` — declares `0.1.0`

Pinned by `20-discovery-workbench`.

- `#19` — **the approval record survives `apply()`.** `ToolCallChange`'s description is
  frozen at construction instead of recomposed on read, so an interceptor's `before` hook
  beneath the gate can no longer rewrite the audit text to agree with what ran (described
  5000, ran 100, record afterwards read 100). This is the one live defect fixed between the
  two tags.
- `#17` — slice 17.6: the `agent-container demo` CLI and the CI smoke test.
- `#15` — the review gate re-runs when Codex edits its state comment.

**It declares `0.1.0`, the same as the tag before it.** The two literals were not bumped
when this was tagged, so an installed copy is indistinguishable from `v0.1.0` — which is
exactly what `tests/test_packaging.py` now guards against recurring.

## `v0.1.0` — `9955f1f` — declares `0.1.0`

Pinned by `18-procure-to-pay` and `19-enablement-kit`. **Predates `#19`**, so neither app
has the approval-record freeze; `17-agent-container#27` tracks moving those pins.

- `#14` — slice 17.5: event bus, agent builder, YAML manifest, JSON-lines logger.
- `#12` — slice 17.4: decorators, interceptor chain, permission gate, staged changes,
  per-turn output cap, `Budget.child()`.
- `#10` — slice 17.3: Bedrock provider, stop-reason branches, reply recorder, model-call
  limiter, resumable transcript.
- `#9` — slice 17.2: core contracts and the agent loop.
- `#8` — slice 17.1: Python scaffolding and CI.
