"""The analysis, inference, figures and size check, on synthetic checkpoints only."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import fixtures
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from scipy import stats as sps

from aer.bench import analysis, checkpoint, figures, manifest, policies, protocol, stats, universe
from aer.evaluation.inference import sign_flip_test_on_estimates

ROOT = fixtures.ROOT


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


bench_analyse = load("bench_analyse", ROOT / "tools" / "bench_analyse.py")


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("tree")
    fixtures.build_tree(root)
    return root


@pytest.fixture(scope="module")
def run_case(tree: Path, tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], dict]:
    done: dict[str, dict] = {}

    def run(case: str) -> dict:
        if case not in done:
            work = tmp_path_factory.mktemp(case)
            fixtures.write_checkpoints(case, work / "ckpt", manifest.digest(tree))
            tables = analysis.tables(analysis.checkpoints(work / "ckpt", tree, fixtures.SIZE), fixtures.SIZE)
            for name, rows in tables.items():
                analysis.write_csv(work / f"bench_{name}.csv", rows)
            primaries, null = analysis.derive(work, work, work / "bench_size_check.csv")
            done[case] = {
                "dir": work,
                "primary": {r["primary"]: r for r in primaries},
                "null": {r["arm"]: r for r in null},
                "tables": tables,
            }
            print(f"\n[{case}] null check failed for: {[r['arm'] for r in null if r['failed'] == 'yes'] or 'none'}")
            for r in primaries:
                print(
                    f"[{case}] {r['primary']}: n {r['n_universes']} left out {r['left_out']} estimate "
                    f"{r['estimate']:.4f} [{r['interval_low']:.4f}, {r['interval_high']:.4f}] holm p {r['p_holm']:.5f} "
                    f"family {r['holm_family']} {r['verdict']}; interpretable {r['interpretable']}; {r['note']}"
                )
        return done[case]

    return run


def q4(result: dict, cell: str, seed: int, policy: str) -> dict:
    rows = result["tables"]["q4"]
    (row,) = [r for r in rows if (r["cell"], r["universe"], r["policy"]) == (cell, seed, policy)]
    return row


def test_endpoints_on_a_five_row_fixture() -> None:
    prob = np.array([0.9, 0.2, 0.5, 0.0, 1.0])
    label = np.array([1, 0, 1, 0, 0])
    losses = [-math.log(0.9), -math.log(0.8), -math.log(0.5), -math.log(1 - 1e-6), -math.log(1e-6)]
    assert analysis.log_loss(prob, label) == pytest.approx(sum(losses) / 5)
    assert analysis.brier(prob, label) == pytest.approx((0.01 + 0.04 + 0.25 + 0.0 + 1.0) / 5)
    bins = analysis.age_bins(np.array([5, 9, 10, 60, 400]), prob, label)
    assert [(name, n) for name, n, _ in bins] == [("5-9", 2), ("10-24", 1), ("60-109", 1), ("110-400", 1)]
    assert bins[0][2] == pytest.approx((losses[0] + losses[1]) / 2)
    with pytest.raises(ValueError, match="fit age"):
        analysis.age_bins(np.array([4]), prob[:1], label[:1])


def test_adaptive_conformal_follows_a_hand_worked_ten_session_trace() -> None:
    """Burn-in scores 0.1 to 0.5 and then 0.1 to 0.4; every window probability is 0.75 and two labels are 0.

    The starting alpha is 0.17, the first grid value at which five scores give a finite quantile (0.5), so sessions 0
    to 4 call UP. At session 5 the first miss's score 0.75 has resolved and is the quantile: both classes, no call.
    """
    burn_in = [0.9, 0.8, 0.7, 0.6, 0.5, 0.9, 0.8, 0.7, 0.6]
    prob = np.array(burn_in + [0.75] * 10)
    label = np.array([1] * len(burn_in) + [0, 0] + [1] * 8)
    assert policies.initial_alpha(prob[9:12], np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 1.0) == pytest.approx(0.17)
    call, up = policies.adaptive_conformal(prob, label, window=9, matching=3, c_star=1.0)
    assert call.tolist() == [True] * 5 + [False] * 5
    assert up.all()


def test_margin_curve_and_random_policies() -> None:
    prob = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.45])
    call, up = policies.margin_policy(prob, 5, 0.4)
    assert call.tolist() == [False, False, False, True, True, False]
    assert up.tolist() == [True, True, True, True, True, False]
    assert policies.most_confident(prob, 0.5).tolist() == [False, False, True, True, True, False]
    call, up = policies.random_abstention(prob)
    assert call.all() and up.sum() == 5


def test_random_abstention_risks_the_base_error_rate() -> None:
    rng = np.random.default_rng(0)
    sessions = np.arange(protocol.BENCH.burn_in[0], protocol.BENCH.window_end)
    b4 = pd.DataFrame(
        {
            "arm": "B4",
            "ticker": "SYN1",
            "session": sessions,
            "prob": rng.random(len(sessions)),
            "label": rng.integers(0, 2, len(sessions)),
            "gate": 1,
        }
    )
    rows, curve = analysis.policy_rows(b4, protocol.BENCH)
    scored = b4[b4["session"] >= 950]
    base = float(((scored["prob"] >= 0.5) != scored["label"]).mean())
    by_policy = {r["policy"]: r for r in rows}
    assert by_policy["G4"]["selective_risk"] == pytest.approx(base)
    assert by_policy["G1"]["selective_risk"] == pytest.approx(base)  # every gate passed
    assert by_policy["G4"]["augrc"] == pytest.approx(base / 2)
    assert {r["risk"] for r in curve if r["policy"] == "G4"} == {base}
    assert curve[9]["coverage"] == 1.0 and curve[9]["risk"] == pytest.approx(base)


def test_holm_and_the_equivalence_rule() -> None:
    assert stats.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert stats.verdict(0.01, 0.001, 0.002, 0.005) == "significant"
    assert stats.verdict(0.2, -0.004, 0.004, 0.005) == "no effect of interest"
    assert stats.verdict(0.2, -0.004, 0.006, 0.005) == "inconclusive"
    assert stats.bca(np.full(20, 0.3), np.random.default_rng(0)) == (0.3, 0.3)


def test_bca_matches_a_hand_computation() -> None:
    d = np.random.default_rng(3).gamma(2.0, 0.01, 20) - 0.01  # skewed, so bias and acceleration both matter
    n = len(d)
    boot = d[np.random.default_rng(7).integers(0, n, (stats.N_RESAMPLES, n))].mean(axis=1)
    z0 = sps.norm.ppf(np.mean(boot < d.mean()))
    jack = np.array([np.delete(d, i).mean() for i in range(n)])
    u = jack.mean() - jack
    acceleration = np.sum(u**3) / (6 * np.sum(u**2) ** 1.5)

    def level(q: float) -> float:
        z = z0 + sps.norm.ppf(q)
        return float(sps.norm.cdf(z0 + z / (1 - acceleration * z)))

    expected = np.quantile(boot, [level(0.025), level(0.975)])
    assert abs(z0) > 1e-3 and abs(acceleration) > 1e-3
    assert stats.bca(d, np.random.default_rng(7)) == pytest.approx(tuple(expected), rel=0, abs=1e-9)


def test_clean_case(run_case: Callable[[str], dict]) -> None:
    result = run_case("clean")
    assert all(r["failed"] == "no" for r in result["null"].values())
    for name in ("P1", "P2", "P3", "P4", "P5", "P6"):
        row = result["primary"][name]
        assert row["estimate"] > 0 and row["verdict"] == "significant" and row["holm_family"] == 6, name
        assert row["interpretable"] == "yes" and row["n_universes"] == 20
        assert row["interval_low"] <= row["estimate"] <= row["interval_high"]
    assert len(result["tables"]["q4"]) == 100 * 4
    counts = {(r["cell"], r["platt_fallbacks_cell"]) for r in result["tables"]["q3"]}
    assert counts == {("s00", 20), ("s03-hom", 0), ("s03-split", 0), ("s06-hom", 0), ("s06-split", 0)}
    assert len(result["tables"]["reliability"]) == 5 * 6 * 10


def test_a_failed_null_check_makes_the_primaries_not_interpretable(run_case: Callable[[str], dict]) -> None:
    result = run_case("leak")
    assert [a for a, r in result["null"].items() if r["failed"] == "yes"] == ["B1"]
    assert {r["interpretable"] for r in result["primary"].values()} == {"no: null check failed"}
    assert result["primary"]["P1"]["verdict"] == "significant"  # still computed and reported


def test_p6_with_too_few_calls_leaves_the_holm_family(run_case: Callable[[str], dict]) -> None:
    result = run_case("p6_untestable")
    row = result["primary"]["P6"]
    assert (row["verdict"], row["n_universes"], row["left_out"]) == ("not testable", 9, 11)
    assert "P6-gap-sensitivity" not in result["primary"]
    assert {result["primary"][p]["holm_family"] for p in ("P1", "P2", "P3", "P4", "P5")} == {5}


def test_universes_under_the_call_count_are_left_out_and_counted(run_case: Callable[[str], dict]) -> None:
    result = run_case("left_out")
    row = result["primary"]["P6"]
    assert (row["n_universes"], row["left_out"], row["holm_family"]) == (17, 3, 6)
    assert row["note"].endswith("3 with G1 under 50 calls, 0 more with G3 under 50 calls")
    assert q4(result, "s03-hom", 5000, "G1")["n_calls"] == 0


def test_tied_paired_differences(run_case: Callable[[str], dict]) -> None:
    row = run_case("tied")["primary"]["P5"]
    assert (row["estimate"], row["interval_low"], row["interval_high"], row["p_raw"]) == (0.0, 0.0, 0.0, 1.0)
    assert row["verdict"] == "no effect of interest"


def test_an_empty_acceptance_set(run_case: Callable[[str], dict]) -> None:
    result = run_case("empty_g3")
    g3 = q4(result, "s03-hom", 5000, "G3")
    assert g3["n_calls"] == 0 and g3["coverage"] == 0 and math.isnan(g3["selective_risk"])
    row = result["primary"]["P6"]
    assert (row["n_universes"], row["left_out"]) == (19, 1)
    assert row["note"].endswith("0 with G1 under 50 calls, 1 more with G3 under 50 calls")


def test_one_missing_universe_is_refused_before_any_probability_is_read(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixtures.write_checkpoints("clean", tmp_path, manifest.digest(tree))
    checkpoint.path_for(tmp_path, "s06-split", 5019).unlink()
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: pytest.fail("a whole checkpoint was read"))
    with pytest.raises(SystemExit, match="1 of 100 checkpoints.*s06-split/5019"):
        bench_analyse.main(["--ckpt", str(tmp_path), "--out", str(tmp_path / "out")], root=tree, size=fixtures.SIZE)
    assert not (tmp_path / "out").exists()


def test_a_digest_mismatch_is_refused(tree: Path, tmp_path: Path) -> None:
    fixtures.write_checkpoints("clean", tmp_path, "0" * 64)
    with pytest.raises(SystemExit, match="100 of 100 checkpoints"):
        analysis.checkpoints(tmp_path, tree, fixtures.SIZE)
    other = tmp_path / "tree"
    fixtures.build_tree(other)
    with (other / "uv.lock").open("ab") as handle:
        handle.write(b"#\n")
    with pytest.raises(SystemExit, match="does not match the manifest"):
        analysis.checkpoints(tmp_path, other, fixtures.SIZE)


def test_two_runs_give_identical_bytes_with_the_bench_folders_absent(
    tree: Path, run_case: Callable[[str], dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = tmp_path / "ckpt"
    fixtures.write_checkpoints("clean", ckpt, manifest.digest(tree))
    opened: list[Path] = []
    for name in ("read_table", "ParquetFile"):
        real = getattr(pq, name)
        monkeypatch.setattr(pq, name, lambda p, *a, _real=real, **k: opened.append(Path(p)) or _real(p, *a, **k))
    outputs = []
    for run in ("a", "b"):
        out = tmp_path / run
        assert bench_analyse.main(["--ckpt", str(ckpt), "--out", str(out)], root=tree, size=fixtures.SIZE) == 0
        outputs.append({p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*") if p.is_file()})
    assert outputs[0] == outputs[1]
    assert sum(n.endswith(".csv") for n in outputs[0]) == 9 and sum(n.endswith(".svg") for n in outputs[0]) == 8
    assert all(b"<dc:date>" not in data for n, data in outputs[0].items() if n.endswith(".svg"))
    assert opened and all(p.is_relative_to(ckpt) for p in opened)
    assert not (tree / ".scratch").exists()

    reproduce = load("reproduce_bench", ROOT / "docs" / "report" / "reproduce.py")
    data, images = tmp_path / "a" / "docs" / "data", tmp_path / "a" / "docs" / "img" / "bench"
    assert {r["power_sesoi"] for r in analysis.read_csv(data / "bench_primary.csv")} == {"0.5", ""}  # "" is P6's extra
    shutil.copyfile(tree / manifest.SIZE_CHECK, data / "bench_size_check.csv")  # as the release does
    results = reproduce.check_bench(tmp_path / "rebuild", data, images)
    assert len(results) == 10 and set(results.values()) == {"MATCH"}
    assert reproduce.check_bench(tmp_path / "none", tmp_path, images) == {"bench tables and figures": "SKIPPED"}
    assert "bench_primary.csv" not in reproduce.private_data_files(data)


def test_size_check_on_a_fixture_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = tmp_path / "size-proxy.json"
    proxy.write_text(json.dumps({"P1": 0.004, "P6": 0.02, "P6_cell": "s03-hom"}), encoding="utf-8")
    monkeypatch.setattr(stats, "SIZE_VECTORS", 2000)
    monkeypatch.setattr(stats, "SIZE_FLIPS", 2000)
    assert bench_analyse.main(["--size-check", "--proxy", str(proxy), "--out", str(tmp_path)], root=tmp_path) == 0
    assert (tmp_path / manifest.SIZE_PROXY).read_bytes() == proxy.read_bytes()
    assert not (tmp_path / "docs" / "data").exists()
    rows = analysis.read_csv(tmp_path / manifest.SIZE_CHECK)
    assert len(rows) == (1 + 3) * 2 * 4 * 2
    for row in rows:
        if float(row["effect"]) == 0 and row["n"] == "20":
            assert abs(float(row["rate"]) - 0.05) < 0.03, row
    # normal noise, n 20: a two-sided 5% test has power 0.8 at about 0.66 standard deviations
    (first,) = {r["sd_at_power_80"] for r in rows if (r["primary"], r["distribution"]) == ("P1", "normal")}
    assert float(first) == pytest.approx(0.002 / 0.66, rel=0.08)
    assert analysis._power(rows, "P6", 17) == analysis._power(rows, "P6", 15)
    assert 0 < analysis._power(rows, "P1", 20) <= 1 and math.isnan(analysis._power(rows, "P2", 20))

    proxy.write_bytes(b'{\r\n"P1": 0.004}')
    with pytest.raises(SystemExit, match="CRLF"):
        bench_analyse.main(["--size-check", "--proxy", str(proxy), "--out", str(tmp_path)], root=tmp_path)

    proxy.write_text(json.dumps({"P6_cell": "s06-hom"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="pilot fixed P6"):
        bench_analyse.main(["--size-check", "--proxy", str(proxy), "--out", str(tmp_path)], root=tmp_path)


def test_a_missing_size_check_is_refused_by_name(tmp_path: Path) -> None:
    fixtures.build_tree(tmp_path)
    (tmp_path / manifest.SIZE_CHECK).unlink()
    with pytest.raises(SystemExit, match=f"{manifest.SIZE_CHECK} is missing"):
        bench_analyse.main([], root=tmp_path, size=fixtures.SIZE)


def test_a_primary_with_a_proxy_and_no_registered_power_is_refused(tmp_path: Path) -> None:
    fixtures.build_tree(tmp_path)
    rows = analysis.read_csv(tmp_path / manifest.SIZE_CHECK)
    analysis.write_csv(tmp_path / manifest.SIZE_CHECK, [r for r in rows if r["primary"] != "P2"])
    (tmp_path / "docs" / "bench" / "manifest-v1.txt").write_bytes(manifest.text(tmp_path).encode())
    fixtures.write_checkpoints("clean", tmp_path / "ckpt", manifest.digest(tmp_path))
    with pytest.raises(SystemExit, match="no registered power for P2"):
        bench_analyse.main(["--ckpt", str(tmp_path / "ckpt")], root=tmp_path, size=fixtures.SIZE)
    assert not (tmp_path / "docs" / "data" / "bench_primary.csv").exists()


def test_p6_needs_fifty_calls_from_g1_and_from_g3() -> None:
    q4 = {}
    for i, seed in enumerate(universe.UNIVERSE_SEEDS):
        calls = {"G1": 49 if i == 0 else 50, "G3": 49 if i in (0, 1, 2) else 50 + i}
        for policy, n in calls.items():
            risk = 0.4 - 0.001 * i if policy == "G3" else 0.45
            row = {"n_calls": str(n), "selective_risk": str(risk), "coverage_gap": "0.0"}
            q4[analysis.P6_CELL, seed, policy] = row
    main = analysis._p6(q4)[0]
    assert (main["n_universes"], main["left_out"]) == (17, 3)
    assert main["note"] == "1 with G1 under 50 calls, 2 more with G3 under 50 calls"
    assert (main["g3_calls_min"], main["g3_calls_median"]) == (49, 59.5)


def _from_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, computed: int) -> tuple[ModuleType, list]:
    """reproduce.py with both scripts stubbed; the run stub leaves `computed` checkpoints behind."""
    reproduce = load("reproduce_seeds", ROOT / "docs" / "report" / "reproduce.py")
    ran: list[tuple[list[str], list[str]]] = []

    def stub(command: list[str], **_: object) -> None:
        args = command[2:]
        if Path(command[1]).name == "bench_run.py":
            folder = Path(args[1])
            ran.append((command[1:], sorted(p.name for p in folder.iterdir())))
            for i in range(computed):
                path = folder / "ckpt" / "s00" / f"{i}.parquet"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        else:
            ran.append((command[1:], []))

    monkeypatch.setattr(reproduce.subprocess, "run", stub)
    monkeypatch.setattr(reproduce, "DATA_DIR", tmp_path)
    monkeypatch.setattr(reproduce, "COMMITTED_IMG", tmp_path)
    monkeypatch.setattr(reproduce, "BENCH_PILOT", tmp_path / "pilot.json")
    (tmp_path / "pilot.json").write_text("{}", encoding="utf-8")
    return reproduce, ran


def test_bench_from_seeds_is_a_clean_run_of_all_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    reproduce, ran = _from_seeds(tmp_path, monkeypatch, computed=100)
    for name in ("bench_q1.csv", "bench_size_check.csv"):
        (tmp_path / name).write_text("a\n", encoding="utf-8")
    scratch = tmp_path / "scratch"
    assert reproduce.bench_from_seeds(scratch) == {"from seeds: docs/data/bench_q1.csv": "DIFFERS"}
    out = scratch / "seeds"
    (run, at_start), (analyse, _) = ran
    assert at_start == ["pilot.json"]  # no checkpoint and nothing else
    assert [Path(run[0]).name, *run[1:]] == ["bench_run.py", "--root", str(out / "bench")]
    assert Path(analyse[0]).name == "bench_analyse.py"
    assert analyse[1:] == ["--ckpt", str(out / "bench" / "ckpt"), "--out", str(out)]
    assert "100 checkpoints computed" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="is not empty"):
        reproduce.bench_from_seeds(scratch)


def test_bench_from_seeds_fails_short_of_100_checkpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reproduce, ran = _from_seeds(tmp_path, monkeypatch, computed=99)
    with pytest.raises(RuntimeError, match="99 checkpoints"):
        reproduce.bench_from_seeds(tmp_path / "scratch")
    assert len(ran) == 1  # the analysis never starts


@pytest.mark.parametrize("n", [10, 20])
def test_the_vectorised_size_test_is_the_registered_test(n: int) -> None:
    vectors = np.random.default_rng(1).standard_normal((n, 40)) + 0.5
    single = [sign_flip_test_on_estimates(v, 0.0, 20_000, np.random.default_rng(2))[1] for v in vectors.T]
    expected = float(np.mean(np.array(single) < 0.05))
    assert stats.rejection_rate(vectors, 20_000, np.random.default_rng(3)) == pytest.approx(expected, abs=0.051)


def test_the_figure_colours_are_the_report_ones() -> None:
    report = load("build_figures_bench", ROOT / "docs" / "report" / "build_figures.py")
    for theme, colours in figures.PALETTES.items():
        assert colours.items() <= report.PALETTES[theme].items()
    assert set(universe.CELLS) >= {analysis.P6_CELL, analysis.NULL_CELL}
