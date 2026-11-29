"""Service-config loading checks (the engine's own rules live in
predictor/tests/test_config.py)."""

from tallyho.config import ColorsConfig, load_config


def test_invalid_colors_fall_back_to_defaults(tmp_path, monkeypatch, caplog):
    """Colors go into the dashboard's marker HTML (and get alpha suffixes), so
    a hand-edited file or env value that isn't #rrggbb must not get through."""
    path = tmp_path / "config.toml"
    path.write_text('[colors]\ntrack = "#ABCDEF"\n'
                    'prediction = "#fff\\"/><img src=x onerror=alert(1)>"\n')
    monkeypatch.setenv("TALLYHO_COLORS_LANDING", "red")
    cfg = load_config(path)
    assert cfg.colors.track == "#abcdef"                 # normalised
    assert cfg.colors.prediction == ColorsConfig().prediction
    assert cfg.colors.landing == ColorsConfig().landing
    assert sum("not a #rrggbb color" in r.getMessage() for r in caplog.records) == 2
