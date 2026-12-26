from pathlib import Path

from model_selector.config import load_config, validate_config
from model_selector.pathsafety import PathEscape, inside
from model_selector.providers.http_util import _check_url


def test_config_validation_rejects_bad_budget():
    try:
        validate_config({"budget_usd": -1, "quality_bar": 0.8, "repeats": 1, "weights": {"quality": 1, "cost": 0, "latency": 0}, "candidates": [{}]})
        assert False
    except ValueError as exc:
        assert "budget_usd" in str(exc)


def test_live_example_config_loads():
    cfg = load_config(Path("examples/acme-itsm/model-selector.live.yaml"), offline=False)
    assert cfg["budget_usd"] == 2.0
    assert cfg["max_cases_per_task"] == 3
    assert cfg["repeats"] == 1


def test_path_escape_is_rejected(tmp_path: Path):
    root = tmp_path / "repo"
    root.mkdir()
    try:
        inside(root, root / ".." / "outside.py")
        assert False
    except PathEscape:
        pass


def test_metadata_url_is_rejected():
    try:
        _check_url("http://169.254.169.254/latest/meta-data")
        assert False
    except RuntimeError:
        pass
