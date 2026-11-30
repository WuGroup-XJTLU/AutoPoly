"""RESP2 电荷文件读写。"""

import csv
from pathlib import Path
from typing import Tuple, Union

from ..core.exceptions import ValidationError
from .models import AtomicCharge, Resp2Result

PathLike = Union[str, Path]


def read_chg(path: PathLike) -> Tuple[AtomicCharge, ...]:
    """读取 Multiwfn 五列 `.chg` 文件。

    每行依次包含元素、X/Y/Z 坐标和电荷，空行会被忽略，原子顺序保持不变。

    Args:
        path: 输入 `.chg` 文件路径。

    Returns:
        按文件顺序排列的原子电荷记录，序号为 1-based。

    Raises:
        ValidationError: 文件为空、列数错误或数值无效。
        OSError: 文件无法读取。
    """

    input_path = Path(path)
    atoms = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            fields = stripped.split()
            if len(fields) != 5:
                raise ValidationError(
                    f"{input_path} 第 {line_number} 行应有 5 列，"
                    f"实际为 {len(fields)} 列。"
                )
            try:
                atom = AtomicCharge(
                    atom_index=len(atoms) + 1,
                    element=fields[0],
                    x=float(fields[1]),
                    y=float(fields[2]),
                    z=float(fields[3]),
                    charge=float(fields[4]),
                )
            except (ValueError, ValidationError) as exc:
                raise ValidationError(
                    f"{input_path} 第 {line_number} 行无效：{exc}"
                ) from exc
            atoms.append(atom)

    if not atoms:
        raise ValidationError(f"{input_path} 不包含原子电荷记录。")
    return tuple(atoms)


def write_resp2_csv(result: Resp2Result, path: PathLike) -> Path:
    """将原始两相电荷和 RESP2 结果写入 CSV。

    Args:
        result: RESP2 计算结果。
        path: 输出 CSV 路径；不存在的父目录会被创建。

    Returns:
        输出文件路径。
    """

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "atom_index",
                "element",
                "x",
                "y",
                "z",
                "q_gas",
                "q_solvent",
                "q_resp2",
            )
        )
        for atom in result.atoms:
            writer.writerow(
                (
                    atom.atom_index,
                    atom.element,
                    format(atom.x, ".16g"),
                    format(atom.y, ".16g"),
                    format(atom.z, ".16g"),
                    format(atom.gas_charge, ".16g"),
                    format(atom.solvent_charge, ".16g"),
                    format(atom.resp2_charge, ".16g"),
                )
            )
    return output_path
