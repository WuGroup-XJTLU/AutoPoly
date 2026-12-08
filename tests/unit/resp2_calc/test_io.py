"""RESP2 电荷文件读写测试。"""

import csv

import pytest

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.resp2_calc import (
    Resp2Config,
    calculate_resp2,
    read_chg,
    write_resp2_csv,
)


GAS_CONTENT = """C 0.0 0.0 0.0 -0.2
H 1.0 0.0 0.0 0.2
"""
SOLVENT_CONTENT = """C 0.0 0.0 0.0 -0.1
H 1.0 0.0 0.0 0.1
"""


def test_read_chg_preserves_order_and_parses_fifth_column(tmp_path):
    path = tmp_path / "gas.chg"
    path.write_text(f"\n{GAS_CONTENT}\n", encoding="utf-8")

    atoms = read_chg(path)

    assert len(atoms) == 2
    assert [atom.atom_index for atom in atoms] == [1, 2]
    assert [atom.element for atom in atoms] == ["C", "H"]
    assert [atom.charge for atom in atoms] == pytest.approx([-0.2, 0.2])


@pytest.mark.parametrize(
    "content, message",
    [
        ("C 0.0 0.0 0.0\n", "5 列"),
        ("C 0.0 invalid 0.0 0.0\n", "无效"),
        ("\n", "不包含原子电荷"),
    ],
)
def test_read_chg_rejects_invalid_content(tmp_path, content, message):
    path = tmp_path / "invalid.chg"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        read_chg(path)


def test_write_resp2_csv_preserves_both_phases_and_result(tmp_path):
    gas_path = tmp_path / "gas.chg"
    solvent_path = tmp_path / "solvent.chg"
    output_path = tmp_path / "nested" / "resp2.csv"
    gas_path.write_text(GAS_CONTENT, encoding="utf-8")
    solvent_path.write_text(SOLVENT_CONTENT, encoding="utf-8")
    result = calculate_resp2(
        read_chg(gas_path),
        read_chg(solvent_path),
        Resp2Config(target_net_charge=0),
    )

    assert write_resp2_csv(result, output_path) == output_path

    with output_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == [
        "atom_index",
        "element",
        "x",
        "y",
        "z",
        "q_gas",
        "q_solvent",
        "q_resp2",
    ]
    assert float(rows[0]["q_gas"]) == pytest.approx(-0.2)
    assert float(rows[0]["q_solvent"]) == pytest.approx(-0.1)
    assert float(rows[0]["q_resp2"]) == pytest.approx(-0.15)
