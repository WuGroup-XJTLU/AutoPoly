"""RESP2 独立 CLI 测试。"""

from AutoPoly.resp2_calc.cli import main


GAS_CONTENT = """C 0.0 0.0 0.0 -0.2
H 1.0 0.0 0.0 0.2
"""
SOLVENT_CONTENT = """C 0.0 0.0 0.0 -0.1
H 1.0 0.0 0.0 0.1
"""


def write_inputs(tmp_path, solvent_content=SOLVENT_CONTENT):
    gas_path = tmp_path / "gas.chg"
    solvent_path = tmp_path / "solvent.chg"
    gas_path.write_text(GAS_CONTENT, encoding="utf-8")
    solvent_path.write_text(solvent_content, encoding="utf-8")
    return gas_path, solvent_path


def test_cli_writes_resp2_csv(tmp_path, capsys):
    gas_path, solvent_path = write_inputs(tmp_path)
    output_path = tmp_path / "resp2.csv"

    exit_code = main(
        [
            "--gas-chg",
            str(gas_path),
            "--solvent-chg",
            str(solvent_path),
            "--net-charge",
            "0",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 0
    assert output_path.is_file()
    assert "RESP2 计算完成：2 个原子" in capsys.readouterr().out


def test_cli_reports_validation_error_without_output(tmp_path, capsys):
    gas_path, solvent_path = write_inputs(tmp_path)
    output_path = tmp_path / "resp2.csv"

    exit_code = main(
        [
            "--gas-chg",
            str(gas_path),
            "--solvent-chg",
            str(solvent_path),
            "--net-charge",
            "-1",
            "--output",
            str(output_path),
        ]
    )

    assert exit_code == 1
    assert not output_path.exists()
    assert "RESP2 计算失败" in capsys.readouterr().err
