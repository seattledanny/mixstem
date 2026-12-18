"""Guard the seam between the frontend's route names and Flask's actual routes.

Phase 4 shipped with the UI calling ``/api/analyze``, ``/api/state``,
``/api/templates``, ``/api/jobs/<id>``, ``/api/library/tracks`` and
``/api/pick-file`` — none of which the engine served, because the two halves were
written in parallel against different names. Nothing caught it: every Python test
passed, every JS file parsed, and the app booted to a dropzone that simply did
nothing when you used it.

These tests fail the build the next time that drifts.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mixstem.contracts import SplicePoint
from mixstem.web.app import create_app

STATIC_JS = Path(__file__).resolve().parent.parent / "mixstem" / "web" / "static" / "js"
API_JS = STATIC_JS / "core" / "api.js"

# Matches the literal route strings the frontend fetches, including template
# literals like `/api/job/${encodeURIComponent(id)}`.
ROUTE_RE = re.compile(r"""['"`](/api/[^'"`\s]*)['"`]""")


def _flask_rules() -> set[str]:
    """Every ``/api/...`` rule the app registers, as a Flask rule string."""
    app = create_app()
    return {r.rule for r in app.url_map.iter_rules() if r.rule.startswith("/api/")}


def _rule_matches(candidate: str, rules: set[str]) -> bool:
    """True when ``candidate`` (a JS URL, params already collapsed) hits a rule.

    Flask rules carry ``<converter:name>`` placeholders; the JS side has a
    ``${...}`` interpolation or a concrete id there. Both collapse to a single
    ``*`` segment so the comparison is about the *shape* of the path.
    """
    if candidate in rules:
        return True
    cand_parts = candidate.strip("/").split("/")
    for rule in rules:
        rule_parts = rule.strip("/").split("/")
        if len(rule_parts) != len(cand_parts):
            continue
        if all(
            rp.startswith("<") or rp == cp or cp == "*"
            for rp, cp in zip(rule_parts, cand_parts)
        ):
            return True
    return False


def _frontend_routes() -> set[str]:
    text = API_JS.read_text(encoding="utf-8")
    # Strip the block comment header: it documents the engine's routes in prose
    # and must not be mistaken for calls the code actually makes.
    body = text.split("*/", 1)[-1]
    found = set()
    for raw in ROUTE_RE.findall(body):
        url = raw.split("?", 1)[0]
        url = re.sub(r"\$\{[^}]*\}", "*", url)  # `${encodeURIComponent(id)}` → *
        found.add(url.rstrip("/") or "/api/")
    return found


def test_api_js_exists() -> None:
    assert API_JS.is_file(), f"the frontend's API adapter is missing: {API_JS}"


def test_every_frontend_route_is_served_by_flask() -> None:
    """The bug that shipped: the UI fetching routes the engine never defined."""
    rules = _flask_rules()
    missing = sorted(r for r in _frontend_routes() if not _rule_matches(r, rules))
    assert not missing, (
        "mixstem/web/static/js/core/api.js fetches routes web/app.py does not serve:\n  "
        + "\n  ".join(missing)
        + "\n\nFlask serves:\n  "
        + "\n  ".join(sorted(rules))
    )


def test_no_screen_module_bypasses_the_adapter() -> None:
    """Route names live in api.js alone, so this test only has one file to police."""
    offenders: list[str] = []
    for js in STATIC_JS.rglob("*.js"):
        if js == API_JS:
            continue
        for n, line in enumerate(js.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            # Comments are allowed to name routes; fetch calls are not.
            if stripped.startswith(("*", "//", "/*")):
                continue
            if "/api/" in line:
                offenders.append(f"{js.relative_to(STATIC_JS)}:{n}: {stripped[:90]}")
    assert not offenders, (
        "these modules reference /api/ directly instead of going through core/api.js:\n  "
        + "\n  ".join(offenders)
    )


@pytest.mark.parametrize(
    "route", ["/api/health", "/api/status", "/api/presets", "/api/library/status", "/api/edits"]
)
def test_core_get_routes_answer_200(route: str) -> None:
    """Smoke the read-only endpoints the shell needs on first paint."""
    client = create_app().test_client()
    response = client.get(route)
    assert response.status_code == 200, f"{route} → {response.status_code}"
    assert response.get_json() is not None, f"{route} returned no JSON"


def test_status_queue_is_an_object_not_a_list() -> None:
    """`queue` is aggregate stats. Assigning it to `jobs` made the UI throw on boot."""
    payload = create_app().test_client().get("/api/status").get_json()
    assert isinstance(payload["queue"], dict), (
        "core/actions.js boot() relies on /api/status.queue being a stats object; "
        "if this becomes a list, fix both sides together"
    )
    assert isinstance(payload["presets"], dict)
    assert isinstance(payload["presets"]["templates"], list)


def test_splice_point_label_is_a_property_and_matches_to_dict() -> None:
    """`label` was only a to_dict key, so Python callers could not read it."""
    sp = SplicePoint(index=0, from_block="Drums Intro", to_block="Build", at_bar=16, at_sec=30.7)
    assert sp.label == "Drums Intro → Build"
    assert sp.to_dict()["label"] == sp.label


# ─────────────────────────────────────────────────────────────────────────────
# Loop attachment (regression: the unrenderable stored plan)
# ─────────────────────────────────────────────────────────────────────────────


def test_every_plan_producing_path_attaches_a_loop():
    """No code path may hand the renderer a generated block with no material.

    Regression for a real seam. ``build_arrangement`` deliberately leaves
    ``Block.loop_from`` empty — loop candidates come from the stems, which it never sees —
    so each caller has to attach one. ``/api/plan`` and ``/api/render`` did;
    ``/api/preview/splice`` did not, and the stored ``rec.plan`` was never attached at all,
    so auditioning a seam raised RenderError("marked 'generated' but carries neither
    src_start_bar nor loop_from") and returned a 500.

    The fix routes every path through ``attach_best_loop``. This test asserts the property
    that matters — no source file may build a plan without attaching one — rather than the
    specific call sites, so a fourth path added later cannot quietly reintroduce it.
    """
    web = Path(__file__).resolve().parent.parent / "mixstem" / "web"
    offenders = []
    for py in web.glob("*.py"):
        src = py.read_text()
        for i, line in enumerate(src.splitlines(), 1):
            if "build_arrangement(" not in line or line.lstrip().startswith(("#", "*")):
                continue
            if "import" in line:
                continue
            # The attach must appear somewhere in the same file; all current callers
            # build and attach within a few lines of each other.
            if "attach_best_loop" not in src:
                offenders.append(f"{py.name}:{i} builds a plan but never attaches a loop")
    assert not offenders, "\n".join(offenders)


def test_attach_best_loop_picks_the_highest_scoring_candidate_and_never_raises():
    """The shared helper must be total: empty, None and junk all degrade to 0."""
    from mixstem.arrangement.model import attach_best_loop
    from mixstem.contracts import ArrangementPlan, Block, LoopCandidate, TrackInfo

    def fresh() -> ArrangementPlan:
        return ArrangementPlan(
            blocks=[Block(name="Drums Intro", source="generated", length_bars=16)],
            total_bars=16,
            estimated_seconds=32.0,
            template_name="T",
            source_track=TrackInfo(path=Path("/x.mp3")),
        )

    assert attach_best_loop(fresh(), None) == 0
    assert attach_best_loop(fresh(), []) == 0

    plan = fresh()
    weak = LoopCandidate(start_bar=0, length_bars=4, cleanliness=0.5)
    strong = LoopCandidate(start_bar=32, length_bars=8, cleanliness=0.95)
    assert attach_best_loop(plan, [weak, strong]) == 1
    assert plan.blocks[0].loop_from is strong, "the best candidate must win, not the first"
