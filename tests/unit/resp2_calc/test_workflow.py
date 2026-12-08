"""RESP2 两相电荷计算与校验测试。"""

from dataclasses import replace

import pytest

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.resp2_calc import AtomicCharge, Resp2Config, calculate_resp2


def make_charges(charges, element="C"):
    return tuple(
        AtomicCharge(index, element, float(index), 0.0, 0.0, charge)
        for index, charge in enumerate(charges, start=1)
    )


def test_calculate_resp2_averages_matching_charges():
    gas = make_charges((-0.20, 0.30, -0.10))
    solvent = make_charges((-0.10, 0.20, -0.10))

    result = calculate_resp2(gas, solvent, Resp2Config(target_net_charge=0))

    assert [atom.resp2_charge for atom in result.atoms] == pytest.approx(
        [-0.15, 0.25, -0.10]
    )
    assert result.total_charge == pytest.approx(0.0)
    assert result.residual == pytest.approx(0.0)


def test_calculate_resp2_uses_delta_and_real_net_charge():
    gas = make_charges((0.8, 0.2))
    solvent = make_charges((0.4, 0.6))

    result = calculate_resp2(
        gas,
        solvent,
        Resp2Config(target_net_charge=1, delta=0.25),
    )

    assert [atom.resp2_charge for atom in result.atoms] == pytest.approx([0.7, 0.3])
    assert result.total_charge == pytest.approx(1.0)


def test_calculate_resp2_rejects_atom_count_mismatch():
    with pytest.raises(ValidationError, match="原子数不一致"):
        calculate_resp2(
            make_charges((0.0,)),
            make_charges((0.0, 0.0)),
            Resp2Config(target_net_charge=0),
        )


def test_calculate_resp2_rejects_element_mismatch():
    gas = make_charges((0.0,), element="C")
    solvent = make_charges((0.0,), element="N")

    with pytest.raises(ValidationError, match="元素不一致"):
        calculate_resp2(gas, solvent, Resp2Config(target_net_charge=0))


def test_calculate_resp2_rejects_coordinate_mismatch():
    gas = make_charges((0.0,))
    solvent = (replace(gas[0], x=2.0),)

    with pytest.raises(ValidationError, match="坐标不一致"):
        calculate_resp2(gas, solvent, Resp2Config(target_net_charge=0))


def test_calculate_resp2_rejects_invalid_phase_net_charge():
    gas = make_charges((0.2, 0.2))
    solvent = make_charges((0.0, 0.0))

    with pytest.raises(ValidationError, match="气相电荷和"):
        calculate_resp2(gas, solvent, Resp2Config(target_net_charge=0))


def test_config_requires_valid_delta_and_explicit_finite_net_charge():
    with pytest.raises(ValidationError, match="delta"):
        Resp2Config(target_net_charge=0, delta=1.5)
    with pytest.raises(ValidationError, match="target_net_charge"):
        Resp2Config(target_net_charge=float("nan"))
