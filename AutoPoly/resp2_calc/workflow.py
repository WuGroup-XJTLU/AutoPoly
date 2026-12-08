"""RESP2 两相电荷校验与加权平均工作流。"""

import math
from typing import Sequence

from ..core.exceptions import ValidationError
from .io import PathLike, read_chg, write_resp2_csv
from .models import AtomicCharge, Resp2AtomCharge, Resp2Config, Resp2Result


def _validate_phase_charge(
    atoms: Sequence[AtomicCharge],
    phase_name: str,
    config: Resp2Config,
) -> None:
    total_charge = math.fsum(atom.charge for atom in atoms)
    residual = total_charge - config.target_net_charge
    if abs(residual) > config.charge_tolerance:
        raise ValidationError(
            f"{phase_name}电荷和为 {total_charge:.12g}，"
            f"与目标净电荷 {config.target_net_charge:.12g} 的残差为 "
            f"{residual:.3g}，超过容差 {config.charge_tolerance:.3g}。"
        )


def calculate_resp2(
    gas_charges: Sequence[AtomicCharge],
    solvent_charges: Sequence[AtomicCharge],
    config: Resp2Config,
) -> Resp2Result:
    """校验两相 RESP 电荷并逐原子计算 RESP2。

    计算公式为 `q_resp2 = (1 - delta) * q_gas + delta * q_solvent`。
    本函数不自动均摊电荷残差；输入或结果不满足容差时会直接报错。

    Args:
        gas_charges: 气相 RESP 原子电荷。
        solvent_charges: 溶剂相 RESP 原子电荷，顺序必须与气相一致。
        config: RESP2 计算配置，必须显式指定真实目标净电荷。

    Returns:
        包含逐原子原始值和 RESP2 值的结果。

    Raises:
        ValidationError: 原子映射、坐标或电荷和检查失败。
    """

    if not gas_charges or not solvent_charges:
        raise ValidationError("气相和溶剂相电荷都不能为空。")
    if len(gas_charges) != len(solvent_charges):
        raise ValidationError(
            f"两相原子数不一致：气相 {len(gas_charges)}，"
            f"溶剂相 {len(solvent_charges)}。"
        )

    _validate_phase_charge(gas_charges, "气相", config)
    _validate_phase_charge(solvent_charges, "溶剂相", config)

    resp2_atoms = []
    for gas_atom, solvent_atom in zip(gas_charges, solvent_charges):
        if gas_atom.atom_index != solvent_atom.atom_index:
            raise ValidationError(
                f"两相原子序号不一致：{gas_atom.atom_index} 与 "
                f"{solvent_atom.atom_index}。"
            )
        if gas_atom.element != solvent_atom.element:
            raise ValidationError(
                f"原子 {gas_atom.atom_index} 的元素不一致："
                f"{gas_atom.element} 与 {solvent_atom.element}。"
            )
        gas_coordinates = (gas_atom.x, gas_atom.y, gas_atom.z)
        solvent_coordinates = (solvent_atom.x, solvent_atom.y, solvent_atom.z)
        if not all(
            math.isclose(
                gas_value,
                solvent_value,
                rel_tol=0.0,
                abs_tol=config.coordinate_tolerance,
            )
            for gas_value, solvent_value in zip(gas_coordinates, solvent_coordinates)
        ):
            raise ValidationError(
                f"原子 {gas_atom.atom_index} 的两相坐标不一致；"
                "RESP2 要求两个单点波函数来自同一优化几何。"
            )

        resp2_charge = (
            (1.0 - config.delta) * gas_atom.charge
            + config.delta * solvent_atom.charge
        )
        resp2_atoms.append(
            Resp2AtomCharge(
                atom_index=gas_atom.atom_index,
                element=gas_atom.element,
                x=gas_atom.x,
                y=gas_atom.y,
                z=gas_atom.z,
                gas_charge=gas_atom.charge,
                solvent_charge=solvent_atom.charge,
                resp2_charge=resp2_charge,
            )
        )

    result = Resp2Result(atoms=tuple(resp2_atoms), config=config)
    if abs(result.residual) > config.charge_tolerance:
        raise ValidationError(
            f"RESP2 电荷和残差 {result.residual:.3g} 超过容差 "
            f"{config.charge_tolerance:.3g}；请检查上游拟合，不自动中和。"
        )
    return result


def run_resp2(
    gas_path: PathLike,
    solvent_path: PathLike,
    output_path: PathLike,
    config: Resp2Config,
) -> Resp2Result:
    """读取两相 `.chg` 文件，计算 RESP2 并写出 CSV。

    Args:
        gas_path: 气相 `.chg` 文件路径。
        solvent_path: 溶剂相 `.chg` 文件路径。
        output_path: 输出 CSV 文件路径。
        config: RESP2 计算配置。

    Returns:
        已通过全部校验的 RESP2 结果。
    """

    gas_charges = read_chg(gas_path)
    solvent_charges = read_chg(solvent_path)
    result = calculate_resp2(gas_charges, solvent_charges, config)
    write_resp2_csv(result, output_path)
    return result
