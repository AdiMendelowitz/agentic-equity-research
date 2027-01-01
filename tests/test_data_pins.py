"""Every file under docs/data matches its pinned sha256."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "docs" / "data"

# The six scored evaluation files are scored offline from private inputs; these pins are their only public check.
# Hashed with CRLF replaced by LF: .gitattributes sets eol=lf, so a Windows working tree can hold CRLF where a CI
# checkout holds LF. A change to a pinned file is a data correction; its new value lands with the dated correction note.
PINS = {
    "bench_age_bins.csv": "b9574dba89b757b9314bfbf96066107b43128adda2817547d872ef073c9d3557",
    "bench_null_check.csv": "383b13f124ae30cb5b3235cf2b13c0a93a0f69a6730ebea195130c3d38176ef7",
    "bench_primary.csv": "6902eb61a0c4b3b43f19d7a125800143af68530a31d520796f71c03c943907a2",
    "bench_q1.csv": "6f7bea56de75c289de0d7435d204c9acafc263064ec319781acf13e13645c548",
    "bench_q2.csv": "88ec6787c7a9e297d2f66cdfdaf172de43afafe8007d939747e75cc2f8617158",
    "bench_q3.csv": "4acde195ead1573bf44c2a0826653fdee3fdaf5f2607710619c7c491eaa260aa",
    "bench_q4.csv": "faaafbceaec847f8ecf7c01e952be2357385ddc4317ab50e6d07c5220fc3e0ca",
    "bench_reliability.csv": "8f213f51ff87f9d0df2492049c41b3b95576a48d719852f41af94210f143042d",
    "bench_risk_coverage.csv": "8bb27af72b7ebbe89e9e83977ee7bda8eac30acf4fc4504629af00e755ed9a8e",
    "bench_size_check.csv": "e2089618b3f19fb5da33868bbcf7a8393ab991b50eeb322d3eeb441f39b19334",
    "detection_curve.csv": "9c613251bd1efc3a85d7c15bfd583848aae63685466ae21d9107ab196fdd9a83",
    "detection_curve_run1.csv": "202713abf67d50cc8b18c677ff62552118959b29324ee67b4f9aa55eb6868ce3",
    "detection_curve_v3.csv": "0a50a1d5272254ca935deb3e41ddadd87e82e5724a0a5c70ac1ded32def3b9f2",
    "eval_backtest_sharpe.csv": "2d141a345586dce7f13fbafbc678e1bd1504c7c24311400849a42c8645d29eda",
    "eval_baselines.csv": "87bf8a7c7f3ad4ecc7cfa990a4e51cd39885aca18fe0cb63aeb3b35c9dfc0547",
    "eval_calibration.csv": "bc7b05b5e6e2c5221ee19c05bc1bb14ebf5d801a61b6b57f0b21e6cc6dc05d6b",
    "eval_contract_rows.csv": "e3fa1b0960df993474a91cccdcd0ab40c2685b393138cf286deb5c3d87d584ba",
    "eval_design_effect.csv": "330bd5f9508b6f2b8be7a0f5244b2902576c39cec734e54477295687bedd28c8",
    "eval_edge_bounds.csv": "ba12fb82c61ea29a091c81e3e8ff2bdac90b1ce238fcb91aff3a53bd126859bb",
    "eval_gate_value.csv": "13a7531520bfbec9d680844221f395a9c7f3a17c23c7b40902b465e3953e2890",
    "eval_ml_gate.csv": "9ef46be9d28817b1bcc24859db35f7788d58047d743f9936d32532a334f34ff4",
    "eval_recommendation.csv": "65de7817226e5bd084b39baf19644b2dc946f7c33c46b9324d909d991b748afd",
    "eval_risk_coverage.csv": "c778382b38a0db946335e9218b2cf007891d29f88ee9d98c13ad690d44af040d",
    "eval_sample.csv": "c75b3c054ddac84b96626b3dd8c7aee2722e9cd2564f58fac0e37dcfe53ef7c7",
    "exploratory_zero_signal_v3.csv": "d9fc262968f8ddd860ef6118c56c41a8b1f5541b21f9e0f57887003d593a8e17",
    "explore_breadth.csv": "053ebe619389e640573282b3278af52c638f44289da0b2c3965dbda1bcc656ed",
    "explore_certainty.csv": "a62b090f638dfcac571bf0e43eed831ebc63e38ce1c9981eb0804b557aa06f36",
    "explore_drift.csv": "e9b90cee0f263a6f9fc4bf07ec27cec7364361092552f6c028b290a21a1f971b",
    "explore_memory.csv": "1bb1ce4a61a7e25913736657ce97c82c8e0df68012b193eca8f3e50c378ca51a",
    "explore_price_level.csv": "fc6ea2835ec508b7de636580133922c944595e6daebbcf4e0230aa3bd8ce42af",
    "explore_real_bands.csv": "f67b0deeeb2380638989d1346f7c83332db1a41d7844869030331bddd4a221a5",
    "explore_real_models.csv": "53700d19dad1ad4e110d0e5b6fec494886bb464af44ce2eaccaaff43d4ef5f98",
    "explore_rough_markets.csv": "94aaf90de2fc3c0a275aaa58942ee189dbbccbda13dc1848f2b0b1dedbda6089",
    "explore_signal_years.csv": "ed634d4f03602247d230a4292fb4ce08ba3a7c5b068b3856e1e98ed3cd8bf427",
    "llm_usage.jsonl": "d5c7eddc6c30a4075f8d4123ea1e40d46dd2ccd1d22e105857c0883b2249aff3",
    "panel_adoption.csv": "f53a6d8d3a45c62a6acb2d3269698a2a4f27497b934980f5461129c0ab37396d",
    "panel_null_check.csv": "7bba0ee40df1a03969f78a0b27ed5d1842d79836bd18e949c0f4650b3b5a7d25",
    "panel_policies.csv": "abac266c66b0e936b808e08b055cea310ead97d82473d991db1bbe7c0ce253b3",
    "panel_real_bands.csv": "cbc7e01ba65373231fa78a5ef357b09a185986f56911c68c013a5c2f7e914d81",
    "panel_real_blocks.csv": "9595d36c9f204e4cb26770d7bf75f813a8c7574d17cb42b5a1cfaecf4ca9c1f7",
    "panel_real_reversal.csv": "f39d129d5ec45f446951be848b5c1351d89d35d715dae6349737081f3ac4c593",
    "panel_real_summary.csv": "07041d0f29a916f570605d562573aea45bdb1c9881ae45a9c10c4e4c6ef6027d",
    "panel_reliability.csv": "c03b6bd9f1edb69c74705575f6542880f46906eba2ea23d6ad1d2596eb52e41a",
    "panel_switch.csv": "a437b7985c1c1befebc7e6892eb377b308ebec99e8900d2d9b7a25b671330492",
    "panel_tests.csv": "372ff15469a827e77cc6419d5617a7775176982f34f6222ce55203bbb3dab11a",
    "panel_universes.csv": "33ef092614e6aefdc7bf02e49dfc5484a347ce9639ff9af26f3178418854473a",
    "run_history.csv": "7ff05e608df31d025160e0ab2caa3d05a22e2fd9022f428ff6836b83b8270c1c",
}


def _normalised_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_pins_cover_exactly_the_files_on_disk() -> None:
    assert sorted(p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.rglob("*") if p.is_file()) == sorted(PINS)


def test_normalisation_ignores_line_endings_and_catches_content(tmp_path: Path) -> None:
    lf, crlf, edited = tmp_path / "lf.csv", tmp_path / "crlf.csv", tmp_path / "edited.csv"
    lf.write_bytes(b"a,b\n1,2\n")
    crlf.write_bytes(b"a,b\r\n1,2\r\n")
    edited.write_bytes(b"a,b\n1,3\n")
    assert _normalised_sha256(lf) == _normalised_sha256(crlf)
    assert _normalised_sha256(lf) != _normalised_sha256(edited)


def test_released_size_check_is_the_hashed_one() -> None:
    assert (DATA_DIR / "bench_size_check.csv").read_bytes() == (ROOT / "docs/bench/size-check-v1.csv").read_bytes()


@pytest.mark.parametrize("name", sorted(PINS))
def test_data_file_matches_its_pin(name: str) -> None:
    assert _normalised_sha256(DATA_DIR / name) == PINS[name]
