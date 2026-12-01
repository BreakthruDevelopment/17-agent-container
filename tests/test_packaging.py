"""The version the library declares, and the one guard that can catch it drifting.

`v0.1.1` was tagged at `8b3d030` and ships `__version__ = "0.1.0"`, as does every commit
since: the two hand-maintained literals -- `[project].version` in `pyproject.toml` and
`__version__` in `agent_container/__init__.py` -- were never bumped, so an installed
`agent-container` reports `0.1.0` whether it was resolved from `v0.1.0` or `v0.1.1`.

That is the question `17-agent-container#27` exists to answer. Apps 18 and 19 pin `v0.1.0`,
which predates the approval-record freeze (`#13`/PR #19); app 20 pins `v0.1.1`, which
carries it. Nothing installed can tell those two apart, so "does this deployment have the
fix?" is answerable only by reading the consumer's `pyproject.toml` for a tag string --
which is why `20-discovery-workbench` grew `tests/test_app17_pin.py` to assert the pin
rather than the version.

The test this replaces was `assert __version__ == "0.1.0"`. It passed at `v0.1.0`, at
`v0.1.1` and at every commit after, because the literal it compared against was the stale
value itself: it looked like a version guard and could not fail for the drift it looked
like it was guarding. A literal on both sides of the comparison never catches a bump that
was not made.

What can fail instead: the two declarations must agree with each other. A bump that
touches one and forgets the other is red, in either direction -- mutation-checked both
ways, see the PR.

**What this file does not catch, stated rather than implied.** It cannot see git tags, so
it cannot catch the actual historical mistake: both literals stale *together* while a new
tag is cut. Reverting both to `0.1.0` -- `main`'s exact state -- leaves this file green,
because that tree is self-consistent and only the tag disagrees with it.
`actions/checkout@v5` fetches no tags, so no test here can close that; bumping before a
tag is a release step, recorded in `CHANGELOG.md` and tracked by
`17-agent-container#27`.

It also does not guard `uv.lock`, which records the project's own version as a fourth
copy. With `pyproject.toml` and `__version__` bumped and the lock left behind, this file
stays green and so does CI, because CI runs `uv sync --frozen`, which does not validate
the lock -- that is `17-agent-container#16`, Codex's, and not fixed here. Only
`uv lock --locked` catches it, and CI does not run it.

CI's build step additionally compares the built wheel's metadata with `__version__`.
With `[project].version` static under hatchling -- the derivation as it stands today --
that metadata is a *derived copy* of the same literal rather than an independent fifth
site, so as things are it cannot be red while this file is green. What it guards is a
change to that derivation: `dynamic = ["version"]`, or a hatch version hook, either of
which can make the wheel disagree with the literal while this file stays green. It is
kept for that, not as a second opinion on the literals.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from agent_container import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
README = REPO_ROOT / "README.md"

# `**Package:** `agent_container` X.Y.Z, git tag ...` -- the README's header line states the
# version in prose, which made it a declaration site nothing checked. PR #38 shipped a bump
# that left it reading the old value, and the review caught it there rather than a consumer
# catching it later. `X.Y.Z` deliberately, not a real version: a comment illustrating a text
# format is the one place in this file that must not carry a number of its own.
README_VERSION = re.compile(r"`agent_container`\s+(\d+\.\d+\.\d+)")


def _unguarded_spans(text: str, version: str) -> set[tuple[int, int]]:
    r"""Where `text` states `version` outside the guarded `README_VERSION` form.

    The declared version is matched as a whole version, not as a substring: a README
    mentioning `10.2.0` or `0.2.01` while the library declares `0.2.0` would otherwise be
    reported as an unguarded copy of it (`17-agent-container#39`, item 4).

    The boundary is a lookaround over digits and dots, **not** `\b` on both sides, which was
    the shape the issue suggested. Measured: `\b` also suppresses `v0.2.0`, and a tag-form
    copy of the *current* version is exactly the stale copy this check exists to catch --
    `README.md:148` states past versions in that form. `(?<![\d.])` excludes a longer number
    to the left while leaving a `v` prefix matchable; `(?![\d.])` does the same to the right.

    Split out of the test so both directions have a killer: a longer number that merely
    contains the declared version is not a copy, and a real copy is still found. Without
    them a boundary this narrow could stop detecting anything and stay green.
    """
    pattern = re.compile(rf"(?<![\d.]){re.escape(version)}(?![\d.])")
    everywhere = {m.span() for m in pattern.finditer(text)}
    guarded = {m.span(1) for m in README_VERSION.finditer(text)}
    return everywhere - guarded


def _declared_in_pyproject() -> str:
    with PYPROJECT.open("rb") as handle:
        project = tomllib.load(handle)["project"]
    return str(project["version"])


def test_pyproject_and_dunder_version_agree() -> None:
    """Two hand-maintained literals, one truth.

    This is the pair that drifted: `uv build` stamps the wheel from `pyproject.toml`, while
    anything importing the library reads `__version__`. Bumping either alone is the mistake
    this catches, and it needs no install state to catch it -- it reads the file on disk.
    """
    assert __version__ == _declared_in_pyproject(), (
        "pyproject.toml's [project].version and agent_container.__version__ disagree: "
        f"{_declared_in_pyproject()!r} vs {__version__!r}. Bump both, in one commit."
    )


def test_the_readme_quotes_the_declared_version() -> None:
    """The README states the version in prose, so it is a declaration site too.

    It is the site this PR's own review caught: the bump to `0.2.0` left `README.md:5`
    reading `0.1.0` and line 148 asserting outright that `pyproject.toml` said `0.1.0`.
    Prose is where a stale version survives longest, because nothing imports it.
    """
    found = README_VERSION.findall(README.read_text(encoding="utf-8"))
    assert found, (
        "README.md no longer states the package version in the form "
        "`` `agent_container` X.Y.Z ``, so this guard has stopped guarding anything. "
        "Restore the form or delete this test deliberately."
    )
    assert set(found) == {__version__}, (
        f"README.md quotes version(s) {sorted(set(found))} but the library declares "
        f"{__version__!r}. Update README.md:5 in the same commit as the bump."
    )


def test_the_readme_states_the_version_only_where_it_is_guarded() -> None:
    r"""Once per file, and checked rather than asserted in prose.

    `test_the_readme_quotes_the_declared_version` proves the guarded occurrence is right; it
    says nothing about an *unguarded* one elsewhere in the file. That gap is not theoretical:
    PR #38's first fix updated `README.md:148`'s copy of the version instead of removing it,
    which left the file correct and the next bump a repeat of the finding it was fixing, with
    a green suite.

    So: every occurrence of the declared version anywhere in `README.md` must be one of the
    occurrences `README_VERSION` matches. Spans, not counts -- two different single
    occurrences would otherwise compare equal.

    This cannot fire on the historical versions at `:148` (`v0.1.1`, `0.1.0`), which must
    stay put while `__version__` moves: only text equal to the *current* declared version is
    considered. That is what makes the property checkable without forcing the history to
    track, which is why the guarded pattern stays anchored to `` `agent_container` X.Y.Z ``
    rather than matching every `\d+\.\d+\.\d+`.
    """
    unguarded = _unguarded_spans(README.read_text(encoding="utf-8"), __version__)
    assert not unguarded, (
        f"README.md states the declared version {__version__!r} at "
        f"{sorted(unguarded)} outside the guarded "
        "`` `agent_container` X.Y.Z `` form, so those copies will go stale at the next bump "
        "without anything catching it. State it once, in the header line, and refer to that."
    )


def test_a_longer_number_containing_the_declared_version_is_not_a_copy_of_it() -> None:
    """The killer for the boundary: `#39` item 4's false positive.

    `10.2.0` and `0.2.01` contain `0.2.0` as a substring and are not statements of it.
    Removing either lookaround makes this test red.
    """
    text = "**Package:** `agent_container` 0.2.0\n\nSee also 10.2.0, 0.2.01 and 40.2.0.\n"
    assert _unguarded_spans(text, "0.2.0") == set()


def test_a_real_unguarded_copy_is_still_found_including_the_tag_form() -> None:
    r"""The other direction, so the boundary cannot go quietly vacuous.

    Two shapes that must stay caught: a bare copy in prose, and the same version written as
    a git tag. The tag form is why this uses lookarounds rather than `\b`, which suppresses
    it -- and a tag-form copy of the current version goes stale at the next bump exactly like
    a bare one.
    """
    bare = "**Package:** `agent_container` 0.2.0\n\nInstall 0.2.0 from the wheel.\n"
    tagged = "**Package:** `agent_container` 0.2.0\n\nPinned at `v0.2.0`.\n"
    assert len(_unguarded_spans(bare, "0.2.0")) == 1
    assert len(_unguarded_spans(tagged, "0.2.0")) == 1
