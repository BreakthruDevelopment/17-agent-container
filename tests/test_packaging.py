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
`17-agent-container#27`. The third declaration site, the built wheel's own metadata --
which is what a consumer actually resolves -- is checked in CI's build step, against the
wheel rather than against an editable install whose metadata can be stale for reasons
that are not defects.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from agent_container import __version__

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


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
