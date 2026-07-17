from __future__ import annotations

from pathlib import Path

from gridshock.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]


def test_fast_pipeline_creates_management_outputs(tmp_path: Path) -> None:
    result = run_pipeline(
        ROOT / "config" / "project.yaml",
        fast=True,
        output_root=tmp_path,
        scenario_directory=ROOT / "config" / "scenarios",
    )

    assert result["scenarios"] == 4
    assert result["borrowers"] > 0
    assert result["worst_scenario_expected_loss_eur"] > 0
    assert (tmp_path / result["report"]).exists()
    assert (tmp_path / result["executive_summary"]).exists()
    assert (tmp_path / "artifacts" / "tables" / "scenario_summary.csv").exists()
