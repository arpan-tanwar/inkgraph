import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from helpers import (
    DOT_GAIN_GRAPH,
    FIXTURES,
    REPO_ROOT,
    RISO_GRAPH,
    fixture_json,
    fixture_plan,
    make_pass,
    make_plan,
    needs_node,
    passthrough_plan,
    plan_json,
)
from inkgraph_cli.errors import PlanError
from inkgraph_cli.plan import (
    Canvas,
    PassOutput,
    compile_graph,
    estimate_vram_bytes,
    load_or_compile,
    load_plan,
    parse_plan,
)


def test_parses_the_riso_plan() -> None:
    plan = fixture_plan("two-color-riso.inkplan.json")
    assert plan.canvas == Canvas(2048, 2048)
    assert plan.image_uris == ("assets/portrait.png",)
    assert plan.passes[-1].kernel == "output@1"
    by_node = {p.node: p for p in plan.passes}
    misreg = by_node["misreg_blue"]
    assert (misreg.radius, misreg.margin, misreg.full_frame) == (2, 0, False)
    assert misreg.inputs == {"in": "screen_blue"}
    assert misreg.uniforms == {"u_offsetPx": (2, -1)}
    assert misreg.output == PassOutput("mask", "R8")
    assert by_node["screen_blue"].margin == 2
    assert by_node["src"].resources == {"image": "assets/portrait.png"}


def test_content_keys_are_read_verbatim() -> None:
    data = plan_json(8, 8, [make_pass("paper", "paper_stock@1", key="0123456789abcdef")])
    assert parse_plan(data).passes[0].key == "0123456789abcdef"


def test_optional_fields_may_be_absent() -> None:
    raw = make_pass("paper", "paper_stock@1")
    del raw["margin"], raw["fullFrame"]
    parsed = parse_plan(plan_json(8, 8, [raw])).passes[0]
    assert (parsed.margin, parsed.full_frame, parsed.resources) == (None, False, {})


Edit = Callable[[dict[str, Any]], object]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d.update(format="inkgraph"), "expected format"),
        (lambda d: d.update(version=2), "unsupported version"),
        (lambda d: d.update(version=True), "unsupported version"),
        (lambda d: d.update(extra=1), "unknown field"),
        (lambda d: d.pop("canvas"), "missing field"),
        (lambda d: d["canvas"].update(width=0), r"canvas\.width: must be in \[1, 16384\]"),
        (lambda d: d["canvas"].update(height=16385), r"canvas\.height"),
        (lambda d: d["canvas"].update(height=1.5), "expected an integer"),
        (lambda d: d.update(passes=[]), "non-empty"),
        (lambda d: d["passes"][0].pop("kernel"), r"missing field\(s\) kernel"),
        (lambda d: d["passes"][0].update(node="Src"), "invalid node id"),
        (lambda d: d["passes"][0].update(typo=1), "unknown field"),
        (lambda d: d["passes"][0].update(key="ABC"), "16 lowercase hex"),
        (lambda d: d["passes"][0].update(radius=-1), "radius"),
        (lambda d: d["passes"][0].update(radius=None), "unbounded radius"),
        (lambda d: d["passes"][0].update(fullFrame=True), "cannot have a margin"),
        (lambda d: d["passes"][0]["output"].update(format="R8"), "RGBA16F or mask/R8"),
        (lambda d: d["passes"][0].update(resources={"image": 3}), "object of strings"),
        (lambda d: d["passes"][0].update(uniforms={"u_x": "1"}), "finite number"),
        (lambda d: d["passes"][0].update(uniforms={"u_x": float("nan")}), "finite number"),
        (lambda d: d["passes"][1].update(inputs={"in": "later"}), "not an earlier pass"),
        (lambda d: d["passes"][1].update(node="src"), "more than once"),
        (lambda d: d["passes"][1].update(radius=3), "seams"),
        (lambda d: d["passes"][1].update(radius=None, margin=None, fullFrame=True), "tiled pass"),
    ],
)
def test_rejects_malformed_plans(edit: Edit, message: str) -> None:
    data = plan_json(
        8, 8, [make_pass("src", "image_source@1"), make_pass("out", "output@1", {"in": "src"})]
    )
    parse_plan(data)
    edit(data)
    with pytest.raises(PlanError, match=message):
        parse_plan(data)


def test_load_errors_name_the_file(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match=r"nope\.json"):
        load_plan(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(PlanError, match=r"bad\.json is not valid JSON"):
        load_plan(bad)
    bad.write_text('{"format": "other"}')
    with pytest.raises(PlanError, match="got 'other'"):
        load_or_compile(bad)


# ---------------------------------------------------------------------------
# VRAM estimate (test_executor.py checks it against real allocations)
# ---------------------------------------------------------------------------


def test_vram_of_a_chain() -> None:
    # src and out overlap: one RGBA16F and one RGBA8 texture.
    assert estimate_vram_bytes(passthrough_plan(100, 50)) == 100 * 50 * (8 + 4)
    assert estimate_vram_bytes(passthrough_plan(100, 50), 32) == 32 * 32 * (8 + 4)


def test_vram_reuses_dead_textures() -> None:
    grays = [make_pass("g0", "mask_to_gray@1", {"in": "m0"})]
    for i in range(1, 6):
        grays.append(make_pass(f"m{i}", "am_halftone@1", {"in": f"m{i - 1}"}))
    paper = make_pass("paper", "paper_stock@1")
    sep = make_pass("m0", "spot_separation@1", {"image": "paper"})
    out = make_pass("out", "output@1", {"in": "g5"})
    chain = [p for p in grays if p["node"] != "g0"]
    last = make_pass("g5", "mask_to_gray@1", {"in": "m5"})
    # Six masks in a row need two physical R8 textures; paper and g5 share one RGBA16F.
    plan = make_plan(10, 10, paper, sep, *chain, last, out)
    assert estimate_vram_bytes(plan) == 100 * (8 + 2 * 1 + 4)


def test_vram_counts_ping_pong_scratch_and_margins() -> None:
    one, two = (
        estimate_vram_bytes(fixture_plan(f"riso-dot-gain-{n}.inkplan.json"), 64) for n in (1, 2)
    )
    assert one < two


def test_tiling_needs_margins() -> None:
    raw = make_pass("paper", "paper_stock@1")
    del raw["margin"]
    plan = make_plan(8, 8, raw)
    assert estimate_vram_bytes(plan) > 0
    with pytest.raises(PlanError, match="recompile"):
        estimate_vram_bytes(plan, 4)
    with pytest.raises(PlanError, match="tile size"):
        estimate_vram_bytes(passthrough_plan(8, 8), 0)


# ---------------------------------------------------------------------------
# Compiling through graph-core
# ---------------------------------------------------------------------------


@needs_node
def test_compiles_the_riso_graph() -> None:
    """Also guards the checked-in plan fixture against drift."""
    assert load_or_compile(RISO_GRAPH) == fixture_plan("two-color-riso.inkplan.json")


@needs_node
@pytest.mark.parametrize("iterations", [1, 2, 3])
def test_dot_gain_fixtures_are_current(iterations: int) -> None:
    graph = json.loads(DOT_GAIN_GRAPH.read_text())
    next(n for n in graph["nodes"] if n["id"] == "gain_blue")["params"]["iterations"] = iterations
    compiled = compile_graph(json.dumps(graph))
    assert compiled == fixture_plan(f"riso-dot-gain-{iterations}.inkplan.json")


@needs_node
def test_compiler_errors_are_reported() -> None:
    graph = json.loads(RISO_GRAPH.read_text())
    graph["nodes"] = [n for n in graph["nodes"] if n["type"] != "OUTPUT"]
    graph["edges"] = [e for e in graph["edges"] if e["to"] != "out.in"]
    with pytest.raises(PlanError, match="E_NO_OUTPUT"):
        compile_graph(json.dumps(graph))


@needs_node
def test_compiler_warnings_are_passed_on() -> None:
    graph = json.loads(RISO_GRAPH.read_text())
    graph["nodes"].append({"id": "stray", "type": "PaperStock", "params": {}})
    warnings: list[str] = []
    plan = compile_graph(json.dumps(graph), on_warning=warnings.append)
    assert plan == fixture_plan("two-color-riso.inkplan.json")
    assert len(warnings) == 1
    assert "W_UNREACHABLE" in warnings[0]


def test_missing_dist_gives_the_build_command(tmp_path: Path) -> None:
    (tmp_path / "packages/shader-lib/shaders").mkdir(parents=True)
    with pytest.raises(PlanError, match="npm run build --workspace=@inkgraph/graph-core"):
        load_or_compile(RISO_GRAPH, tmp_path)


def test_plans_load_without_node(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "")
    plan = load_or_compile(FIXTURES / "two-color-riso.inkplan.json", REPO_ROOT)
    assert len(plan.passes) == len(fixture_json("two-color-riso.inkplan.json")["passes"])
