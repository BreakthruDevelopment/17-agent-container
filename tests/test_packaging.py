"""The version the library declares, and the one guard that can catch it drifting.

`v0.1.1` was tagged at `8b3d030` and ships `__version__ = "0.1.0"`, as did every commit up
to `#38`, which bumped both literals to `0.2.0` and added this file: until then the two
hand-maintained literals -- `[project].version` in `pyproject.toml` and `__version__` in
`agent_container/__init__.py` -- had never been bumped, so an installed `agent-container`
reports `0.1.0` whether it was resolved from `v0.1.0` or `v0.1.1`. Both published tags are
still in that state and nothing can change that; the guard below is about the next one.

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
tag is cut. Reverting both to `0.1.0` -- the state of `v0.1.0` and `v0.1.1` alike --
leaves this file green, because that tree is self-consistent and only the tag disagrees
with it.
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
    mentioning `19.9.9` or `9.9.99` while the library declares `9.9.9` would otherwise be
    reported as an unguarded copy of it (`17-agent-container#39`, item 4).

    The boundary is deliberately asymmetric, and no part of it is `\b`.

    To the right, `(?!\d|\.\d)` rejects a longer number (`9.9.99`, `9.9.9.1`) but **not a
    sentence-ending full stop**. `(?![\d.])` there reads `declares 9.9.9.` as a continuing
    version and skips a copy the bare `re.escape` match caught -- a guard weaker than the one
    it replaced. PR #40's review and Codex each measured that independently;
    `test_a_copy_at_the_end_of_a_sentence_is_still_found` is its regression guard.

    To the left, the pair `(?<!\d)(?<!\d\.)` rejects a longer number (`19.9.9`, `1.9.9.9`,
    `2026.9.9.9`) while still matching a version that merely *abuts* a dot which is not part
    of a number: `0.1.1..9.9.9` is a commit range, and a copy inside one is still a copy. A
    single `(?<![\d.])` loses that -- measured in PR #40's second review as the one shape the
    bare match caught and it did not. The two halves kill different things and each needed
    its own case: `(?<!\d)` rejects `19.9.9`, `(?<!\d\.)` rejects `1.9.9.9`, and dropping
    the latter left every test in this file green until that shape was added to the case
    below.

    The third lookbehind, `(?<!(?<![A-Za-z])v)`, rejects a **tag reference**:
    `17-agent-container#41`. A tag
    name and a declared version are different facts in this repo -- `v0.1.1` shipped declaring
    `0.1.0`, as `v0.1.0` had -- so ``The latest tag is `v0.2.0``` is a true statement about
    which tag exists, not a copy of what the library declares. It stays true while
    `__version__` moves, exactly as `README.md:148`'s history does, which is the same reason
    the guarded pattern is anchored rather than matching every `\d+\.\d+\.\d+`.

    Without it the guard fired precisely when the statement was most true: nothing fires today
    only because the README states `v0.1.1` while `0.2.0` is declared, and cutting the tag
    `#27` wants at the declared version and writing it down turned the suite red (measured, by
    appending one line to the README). At the *next* bump the same line would go quiet again on
    its own, the firing having never outlived the agreement it objected to.

    It excludes a **standalone** `v`, not any `v`, which is what the nesting is for: the inner
    `(?<![A-Za-z])` requires that the `v` itself not be preceded by a letter -- letters only,
    measured: `1v9.9.9` and `_v9.9.9` read as tags too -- so `v9.9.9` is a tag and
    `dev9.9.9` and `rev9.9.9` are not tags and are still reported. A bare `(?<!v)` reads one
    character and cannot tell those apart; it was this PR's first form, and `#45`'s review
    measuring that hole is why the nesting is here.
    `test_the_tag_exclusion_is_only_a_standalone_lowercase_v` pins the two *widening*
    directions -- widening to `(?<!v)` loses `dev9.9.9`, widening to `(?<![A-Za-z])` loses the
    capital. The third direction, that a tag is skipped at all, is **not** pinned there: it is
    pinned by `test_a_real_unguarded_copy_is_found_but_a_tag_reference_is_not` and
    `test_the_readme_survives_a_truthful_tag_line_at_the_declared_version`. Measured, dropping
    the lookbehind altogether leaves the extent test *green* while those two go red -- no count
    of how many other tests that mutation takes, for the reason
    `test_a_real_unguarded_copy_is_found_but_a_tag_reference_is_not`'s own docstring gives: re-run
    the mutation, do not trust a tally. Which is why the attribution matters: a reader who believed
    the extent test covered the tag direction would think a killer existed where none does. The
    extent test's own docstring says this correctly; this sentence used to contradict it 220
    lines away. Lowercase only, deliberately: a capital
    `V9.9.9` is reported, because `(?<![A-Za-z])` -- which would cover it -- is *wider* than
    this, not narrower (measured: it swallows `V9.9.9`, `dev9.9.9` and `rev9.9.9` alike), and
    this repo writes lowercase tags.

    What this costs, stated rather than discovered later: a genuine stale copy written as a
    standalone ``v0.2.0`` escapes. That is the trade `#41` names, and it is irreducible here --
    this file cannot distinguish the two facts from the declared version alone, because it never
    knows which tag exists, so it can only decline to misread one. Nothing checks that the
    README's tag lines name tags that exist; `#41` records that as the gap this leaves rather
    than one it closes, and closing it needs a check that reads `git tag`.

    The alternative `#41` weighed -- a second anchored pattern for the tag form, whose spans
    count as guarded -- is declined, and `#45`'s review sharpened the reason. Both shapes the
    README writes put the tag in backticks (``git tag `v0.1.1``` at `:5`, ``The latest tag is
    `v0.1.1``` at `:148`), so a pattern anchored on ``\`v(\d+\.\d+\.\d+)\``` would cover
    both and be narrower than this. It is declined because it trades this false positive for a
    new one the moment someone writes a tag without backticks, where a lookbehind on the `v`
    does not care about the surrounding punctuation.

    Split out of the test so each part of the boundary has a killer, and so the "still detects
    something" direction is checked at all: a boundary this narrow could otherwise stop
    detecting anything and stay green, which is this repo's recurring defect.
    """
    pattern = re.compile(rf"(?<!\d)(?<!\d\.)(?<!(?<![A-Za-z])v){re.escape(version)}(?!\d|\.\d)")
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
    r"""`#39` item 4's false positive, and the killer for all four number-boundary lookarounds.

    `19.9.9`, `1.9.9.9`, `2026.9.9.9`, `9.9.99`, `99.9.9` and `9.9.9.1` contain `9.9.9` and
    are not statements of it. Six shapes, four of them doing the work -- one per
    number-boundary lookaround, each measured alone: `19.9.9` kills `(?<!\d)`, `1.9.9.9` kills
    `(?<!\d\.)`, `9.9.99` kills the `\d` branch on the right and `9.9.9.1` the `\.\d` branch.
    `99.9.9` and `2026.9.9.9` are redundant with the first two, kept as the shapes a reader
    expects to see listed. Four is the minimum *of the number boundary*, and *which* four
    matters rather than how many. It is four and not five because `#45` added a fifth
    lookbehind, `(?<!(?<![A-Za-z])v)`, which is not a number boundary and for which this test
    is not a killer; that one is pinned by the tests named in `_unguarded_spans`'s tag-reference
    paragraph. The stronger claim below -- that every lookaround in this file has a killer --
    still holds at this head, and covers the fifth. PR #40's second-head list (`19.9.9`,
    `9.9.99`, `99.9.9`, `9.9.9.1`) left `(?<!\d\.)` with no killer at all -- dropping that
    lookaround kept every test in this file green until `1.9.9.9` was added.

    The version here is deliberately not the declared one: these four tests are about the
    boundary, not about this release, and a hardcoded `0.2.0` would read as if it were.
    """
    text = (
        "**Package:** `agent_container` 9.9.9\n\n"
        "See also 19.9.9, 1.9.9.9, 2026.9.9.9, 9.9.99, 99.9.9 and 9.9.9.1.\n"
    )
    assert _unguarded_spans(text, "9.9.9") == set()


def test_a_copy_at_the_end_of_a_sentence_is_still_found() -> None:
    r"""The regression guard for the right half of the boundary.

    A full stop is punctuation, not the start of a longer version. `(?![\d.])` in place of
    `(?!\d|\.\d)` makes this red -- and made the guard weaker than the bare `re.escape`
    match it replaced, which is the defect PR #40's review and Codex both found.
    """
    text = "**Package:** `agent_container` 9.9.9\n\nThe library declares 9.9.9.\n"
    at = text.rindex("9.9.9.")
    assert _unguarded_spans(text, "9.9.9") == {(at, at + len("9.9.9"))}


def test_a_real_unguarded_copy_is_found_but_a_tag_reference_is_not() -> None:
    r"""`#41`: the two directions in one test, because either alone can go vacuous.

    Spans, not counts, as `test_the_readme_states_the_version_only_where_it_is_guarded`
    does: two different single occurrences would otherwise compare equal.

    **Both halves are load-bearing, and they fail to opposite mutations** -- which is why they
    are not two tests. The bare copy is the "still detects something" direction: a boundary
    this narrow could otherwise stop detecting anything and stay green, which is this repo's
    recurring defect. The tag reference is a killer for the third lookbehind: dropping it
    reports `(50, 55)` here, where it should report nothing.

    No count of how many *other* tests that mutation takes is given, on purpose. Three drafts
    of this sentence tried, and all three were wrong -- each was true when written and rotted
    when the next commit added a neighbour, twice within `#45` itself. That is `#44`'s subject
    in `#44`'s file, and the lesson generalises past the wording: a docstring that counts its
    neighbours has made them its dependency. Re-run the mutation; do not trust a tally.

    The assertion flipped at `#41`. Before it, a tag line read as an unguarded copy -- stated
    at the time as a known consequence rather than a claim that it was right, with this test
    pinning the behaviour so it could not move by accident. `#41` is it moving deliberately:
    see `_unguarded_spans`'s docstring for why a tag name is not a declaration site, and what
    excluding it costs.
    """
    bare = "**Package:** `agent_container` 9.9.9\n\nInstall 9.9.9 from the wheel.\n"
    tagged = "**Package:** `agent_container` 9.9.9\n\nPinned at `v9.9.9`.\n"
    at_bare = bare.rindex("9.9.9")
    assert _unguarded_spans(bare, "9.9.9") == {(at_bare, at_bare + 5)}
    assert _unguarded_spans(tagged, "9.9.9") == set()


def test_the_readme_survives_a_truthful_tag_line_at_the_declared_version() -> None:
    r"""`#41` end to end, against the real `README.md` rather than a fixture.

    This is the scenario the issue was filed from: `#27` wants a tag cut at the declared
    version, and writing that down truthfully turned
    `test_the_readme_states_the_version_only_where_it_is_guarded` red. The guard tests above
    work on synthetic text with a deliberately unreal `9.9.9`, so none of them would notice if
    the real README grew a shape they do not model.

    Three assertions, and the first is not ceremony. `#45`'s review measured that **the bare
    half does not prove the real file was read**: `at_bare` is derived from the same string, so
    substituting `readme = ""` left this test green. What the bare half pins is that the guard
    still reports an unguarded non-`v` copy *at the right span*; what pins the file is the
    header-line assertion, which goes red the moment `README.md` stops stating the version in
    the guarded form -- the one shape this whole test is parasitic on.

    The tagged half is sensitive to the real file too (any unguarded copy already in
    `README.md` makes it red), but only by accident of the file being clean today, which is not
    something to rest a claim on.
    """
    readme = README.read_text(encoding="utf-8")
    assert README_VERSION.search(readme) is not None, (
        "README.md no longer states the version in the guarded form, so appending to it tests "
        "nothing about the real file. `test_the_readme_quotes_the_declared_version` owns that "
        "property; this is the assertion that stops *this* test passing vacuously."
    )

    tagged = f"{readme}The latest tag is `v{__version__}`.\n"
    bare = f"{readme}The latest tag is {__version__}.\n"
    at_bare = bare.rindex(__version__)

    assert _unguarded_spans(tagged, __version__) == set()
    assert _unguarded_spans(bare, __version__) == {(at_bare, at_bare + len(__version__))}


def test_the_tag_exclusion_is_only_a_standalone_lowercase_v() -> None:
    r"""The tag lookbehind's extent: `v9.9.9` is a tag, `dev9.9.9` and `V9.9.9` are not.

    Every lookaround in this file has a killer, because one without a killer is free to widen
    silently. `(?<!\d\.)` is the precedent -- it had none until `1.9.9.9` was added, and
    dropping it kept every test in the file green -- and `#45`'s first head repeated the
    mistake exactly: `(?<!v)` went in with no killer, and `(?<![A-Za-z])`, `(?<![vV])` and
    `(?<!\w)` each left the whole file green against it, a direction `main` had held through
    the old tagged assertion and the rename lost.

    Three directions, each dying to a different widening, so none can go vacuous:

    - **`dev9.9.9` is reported.** Widening to a bare `(?<!v)` loses it: that form reads one
      character and cannot tell a tag prefix from the last letter of a word, which is the hole
      `#45`'s review measured on this PR's first head.
    - **A capital `V9.9.9` is reported.** Widening to `(?<![A-Za-z])` loses it. Worth stating
      plainly because the first head's docstring had this backwards and called that form a
      *narrowing*: it is wider than what is here, swallowing `V9.9.9`, `dev9.9.9` and
      `rev9.9.9` alike.
    - **`v9.9.9` is not reported.** That half lives in
      `test_a_real_unguarded_copy_is_found_but_a_tag_reference_is_not` rather than here, so
      this test cannot pass by the exclusion having vanished altogether. It is named because
      the claim is three directions, each dying to a different widening, and one of them is
      elsewhere.

    **"A different widening", not "a distinct killer".** Measured per direction rather than per
    test run, only a bare `(?<!v)` is direction-exclusive: `(?<![A-Za-z])`, `(?<![vV])` and
    `(?<!\w)` each take the `dev9.9.9` direction *and* the capital one. pytest short-circuits on
    the first failing assert, so all three report the *same* first failure and the extra kill
    never appears in the output at all -- measured, those three give a byte-identical
    `assert set() == {(50, 55)}`, and only the bare form reports anything different. Per test
    run they look like three separate killers; per direction they are not. The directions are
    still three and none is vacuous -- each
    has at least one widening that kills it, and dropping the lookbehind kills neither of the
    two here, which is the point of naming the third elsewhere -- but a reader counting three
    separable killers from this list would be counting pytest's output, not the regex.
    """
    header = "**Package:** `agent_container` 9.9.9\n\n"
    capital = f"{header}Pinned at `V9.9.9`.\n"
    word_ending_in_v = f"{header}Install dev9.9.9 now.\n"
    at_capital = capital.rindex("9.9.9")
    at_word = word_ending_in_v.rindex("9.9.9")

    assert _unguarded_spans(capital, "9.9.9") == {(at_capital, at_capital + 5)}
    assert _unguarded_spans(word_ending_in_v, "9.9.9") == {(at_word, at_word + 5)}


def test_a_copy_abutting_a_dot_that_is_not_part_of_a_number_is_still_found() -> None:
    r"""A commit range, over the full cross-product of the three axes that have broken it.

    A range puts a dot next to a version without making it part of a longer number, and a copy
    inside one is still a copy. Three review rounds on this file each found a narrowing no
    fixture killed, and each time it was the same shape one axis over -- so the axes are
    enumerated here rather than sampled:

    - **Which end the version sits at** (`0.1.1..9.9.9` / `9.9.9..0.1.1`): the right end pins
      the left lookbehinds, the left end pins the right lookahead. `#42` was filed because only
      the right end was covered -- `(?!\d|\.\d|\.\.)` left all seven tests in this file green
      while `_unguarded_spans("git rev-list 9.9.9..HEAD", "9.9.9")` went from `{(13, 18)}` to
      `set()`.
    - **How many dots** (`..` / `...`): `#43`'s first review. `(?<!\.\.\.)` added to the
      lookbehinds left all seven green. `17-agent-container#44` item 2: the cause first given
      here -- that `..` is a prefix of `...` "on one side and not the other" -- was wrong, and
      the relation is **symmetric**. Measured at this head, each mutation alone, listing the
      fixtures that catch it:

      | Added | Caught by |
      | --- | --- |
      | `(?<!\.\.)` left | all four with the version on the right |
      | `(?<!\.\.\.)` left | `0.1.1...9.9.9`, `main...9.9.9` |
      | `\.\.` to the right | all four with the version on the left |
      | `\.\.\.` to the right | `9.9.9...0.1.1`, `9.9.9...main` |

      So at **both** ends a three-dot fixture subsumes the two-dot mutation and a two-dot
      fixture subsumes neither three-dot one -- the same way round on each side. What let
      `(?<!\.\.\.)` survive `#42`'s head was which fixtures that head happened to add (two-dot
      on each side), not prefix-hood having a side.
    - **What sits across the operator**, a version or a word (`main..9.9.9` / `9.9.9..HEAD`):
      `#43`'s second review. `(?!\d|\.+\d)`, a one-character edit, left all seven green and lost
      `git rev-list 9.9.9..0.1.1` -- a version-to-version range, which is this file's own
      right-end fixture read from the other end.

    2 x 2 x 2, so all eight cells are below. Several are redundant against the mutations named
    above; the cross-product is kept for the cells nobody has thought to mutate yet, which is
    where all three findings came from.

    **This is not a proof that no narrowing can pass.** An arbitrary regex has unboundedly many
    and three rounds found one each; what these eight give is every cell of the axes that have
    actually broken, so a fourth round has to find a new kind of mistake rather than the same
    one again. The claim this docstring is allowed to make is that one, and no more -- the
    earlier headlines ("at both ends", "both dot counts") were each falsified by the next round.

    `README.md` is the only file the guard reads and contains no commit range in either form
    (measured: zero matches for `[0-9A-Za-z]\.\.\.?[0-9A-Za-z]`). That is the standing
    property, and the only one this paragraph needs: these are the standard git idiom rather
    than a shape already present in the file the guard reads.

    The repo-wide count is kept, but as a dated measurement rather than a property: at `main`
    `ca78592`, for both the two-dot and the three-dot greps, the only tracked file that matches
    is this one. It rots the moment any other tracked file writes a commit range -- which is
    the failure mode `#44` item 1 was filed for, one paragraph away -- so it is written the way
    this file writes its other historical counts, naming the head it was taken at.

    `17-agent-container#44` item 1: that last clause used to read "the three-dot form matches
    nothing tracked at all", which was true of `main` at `70f6654` and false from `#43`, whose
    four three-dot fixtures are checked in above -- a clause in this file falsified by the file
    it is written in. The clause the paragraph now *relies* on is the README property stated at
    the top of this group; the count of what the repo happens to contain is kept in the
    paragraph between the two, demoted to a measurement at a named head, so it can go stale
    without falsifying anything above it. `#46` item 3 is where that split was decided.
    """
    header = "**Package:** `agent_container` 9.9.9\n\n"
    ranges = (
        "0.1.1..9.9.9",
        "0.1.1...9.9.9",
        "main..9.9.9",
        "main...9.9.9",
        "9.9.9..0.1.1",
        "9.9.9...0.1.1",
        "9.9.9..HEAD",
        "9.9.9...main",
    )
    for rng in ranges:
        text = f"{header}See git log {rng} for that.\n"
        at = text.index(rng) + rng.index("9.9.9")
        assert _unguarded_spans(text, "9.9.9") == {(at, at + len("9.9.9"))}, (
            f"the copy in the range {rng!r} was not reported"
        )
