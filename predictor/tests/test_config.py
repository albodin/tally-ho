"""Tests for config loading: env coercion and nonsense-value validation."""

import pytest

from windfall.config import Config, load_config, validate_config


def test_defaults_validate_clean():
    assert validate_config(Config()) == []


def test_env_list_override_parses_ints(monkeypatch):
    # used to come through as the raw string, iterated one character at a time
    monkeypatch.setenv("WINDFALL_GFS_DOWNLOAD_FXX", "0,3, 6")
    monkeypatch.setenv("WINDFALL_HRRR_DOWNLOAD_FXX", "[0 1 2]")
    cfg = load_config(None)
    assert cfg.gfs.download_fxx == [0, 3, 6]
    assert cfg.hrrr.download_fxx == [0, 1, 2]


@pytest.mark.parametrize("section,key,value", [
    ("integrator", "dt_seconds", 0.0),
    ("ensemble", "dt_seconds", -1.0),
    ("profile", "gfs_blend_distance_km", 0.0),
    ("integrator", "max_sim_seconds", float("nan")),
    ("ensemble", "n_members", -5),
    ("gfs", "cube_cache_mb", "lots"),
])
def test_nonsense_values_rejected(section, key, value):
    cfg = Config()
    setattr(getattr(cfg, section), key, value)
    problems = validate_config(cfg)
    assert any(f"{section}.{key}" in p for p in problems)


def test_load_config_raises_on_invalid_file(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[integrator]\ndt_seconds = 0\n")
    with pytest.raises(ValueError, match="integrator.dt_seconds"):
        load_config(p)


def test_cross_field_and_list_checks():
    cfg = Config()
    cfg.descent.b_min, cfg.descent.b_max = 10.0, 5.0
    cfg.ensemble.quantile = 1.5
    cfg.gfs.download_fxx = ["0", "1"]
    problems = " | ".join(validate_config(cfg))
    assert "b_min" in problems and "quantile" in problems and "download_fxx" in problems


def test_point_estimate_must_be_a_known_choice():
    from windfall.config import Config, validate_config

    cfg = Config()
    assert validate_config(cfg) == []
    cfg.ensemble.point_estimate = "median"
    assert any("point_estimate" in p for p in validate_config(cfg))
