"""RESP2 电荷计算的数据结构。"""

import math
from dataclasses import dataclass
from typing import Tuple

from ..core.exceptions import ValidationError


@dataclass(frozen=True)
class AtomicCharge:
    """Multiwfn `.chg` 文件中的一个原子记录。

    Attributes:
        atom_index: 从 1 开始的原子序号。
        element: 元素符号。
        x: X 坐标，单位为 Angstrom。
        y: Y 坐标，单位为 Angstrom。
        z: Z 坐标，单位为 Angstrom。
        charge: 原子电荷，单位为 elementary charge。
    """

    atom_index: int
    element: str
    x: float
    y: float
    z: float
    charge: float

    def __post_init__(self) -> None:
        if self.atom_index < 1:
            raise ValidationError("atom_index 必须从 1 开始。")
        if not self.element.strip():
            raise ValidationError("element 不能为空。")
        values = (self.x, self.y, self.z, self.charge)
        if not all(math.isfinite(value) for value in values):
            raise ValidationError(
                f"原子 {self.atom_index} 的坐标和电荷必须是有限数。"
            )


@dataclass(frozen=True)
class Resp2Config:
    """RESP2 计算配置。

    Attributes:
        target_net_charge: 体系真实目标净电荷，必须显式提供。
        delta: 溶剂相电荷权重；气相权重为 `1 - delta`。
        charge_tolerance: 每相及最终电荷和的允许误差，单位为 elementary charge。
        coordinate_tolerance: 两相坐标比较的绝对容差，单位为 Angstrom。
    """

    target_net_charge: float
    delta: float = 0.5
    charge_tolerance: float = 1e-4
    coordinate_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not math.isfinite(self.target_net_charge):
            raise ValidationError("target_net_charge 必须是有限数。")
        if not math.isfinite(self.delta) or not 0.0 <= self.delta <= 1.0:
            raise ValidationError("delta 必须是 [0, 1] 内的有限数。")
        if not math.isfinite(self.charge_tolerance) or self.charge_tolerance <= 0.0:
            raise ValidationError("charge_tolerance 必须是正有限数。")
        if (
            not math.isfinite(self.coordinate_tolerance)
            or self.coordinate_tolerance < 0.0
        ):
            raise ValidationError("coordinate_tolerance 必须是非负有限数。")


@dataclass(frozen=True)
class Resp2AtomCharge:
    """一个原子的两相电荷及 RESP2 结果。"""

    atom_index: int
    element: str
    x: float
    y: float
    z: float
    gas_charge: float
    solvent_charge: float
    resp2_charge: float


@dataclass(frozen=True)
class Resp2Result:
    """完整的 RESP2 逐原子计算结果。"""

    atoms: Tuple[Resp2AtomCharge, ...]
    config: Resp2Config

    @property
    def total_charge(self) -> float:
        """返回 RESP2 电荷总和。"""

        return math.fsum(atom.resp2_charge for atom in self.atoms)

    @property
    def residual(self) -> float:
        """返回 RESP2 电荷总和与目标净电荷之差。"""

        return self.total_charge - self.config.target_net_charge
