import experiments


def test_every_table_and_figure_is_produced(tmp_path, capsys):
    experiments.main(["--out", str(tmp_path), "--samples", "200"])
    printed = capsys.readouterr().out
    for heading in ("Table 1", "Table 2", "Table 3", "Short window"):
        assert heading in printed
    # Power kernel, t = 1, half of the memory: sqrt(1 - 0.5^0.2) = 0.3598 before the step error.
    assert "0.360" in printed
    for name in ("fig_paths", "fig_window"):
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
        assert (tmp_path / f"{name}.png").stat().st_size > 0
