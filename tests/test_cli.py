import csv

from tsfm.cli import main


def test_end_to_end(tmp_path, capsys):
    data, model, out = tmp_path / "demo.csv", tmp_path / "model.json", tmp_path / "forecast.csv"
    main(["make-data", str(data), "--length", "600"])
    main(["train", "--csv", str(data), "--season", "24", "--context", "48", "--horizon", "12",
          "--hidden", "8", "--epochs", "3", "--out", str(model)])
    main(["evaluate", "--csv", str(data), "--model", str(model), "--charts", "1"])
    main(["forecast", "--csv", str(data), "--model", str(model), "--out", str(out)])

    printed = capsys.readouterr().out
    assert "Test results" in printed and "seasonal naive" in printed
    rows = list(csv.reader(out.open()))
    assert rows[0] == ["step", "forecast"] and len(rows) == 13
