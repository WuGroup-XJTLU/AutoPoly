"""QM 工作流的标准几何读写与标识。"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

from ..core.exceptions import ValidationError

PathLike = Union[str, Path]
BOHR_TO_ANGSTROM = 0.529177210903

_ELEMENTS = """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce
Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl
Mc Lv Ts Og
""".split()
_ELEMENT_SET = frozenset(_ELEMENTS)


@dataclass(frozen=True)
class Geometry:
    """按输入顺序保存的 Cartesian 几何，坐标单位为 Angstrom。"""

    symbols: Tuple[str, ...]
    coordinates: Tuple[Tuple[float, float, float], ...]
    comment: str = ""

    def __post_init__(self) -> None:
        if not self.symbols:
            raise ValidationError("输入几何不能为空。")
        if len(self.symbols) != len(self.coordinates):
            raise ValidationError("元素数量与坐标数量不一致。")
        for atom_index, (symbol, coordinates) in enumerate(
            zip(self.symbols, self.coordinates), start=1
        ):
            if symbol not in _ELEMENT_SET:
                raise ValidationError(
                    f"原子 {atom_index} 的元素符号无法识别：{symbol}。"
                )
            if len(coordinates) != 3 or not all(
                math.isfinite(value) for value in coordinates
            ):
                raise ValidationError(f"原子 {atom_index} 的坐标无效。")

    @property
    def atom_count(self) -> int:
        return len(self.symbols)

    def to_xyz(self) -> str:
        lines = [str(self.atom_count), self.comment]
        for symbol, coordinates in zip(self.symbols, self.coordinates):
            lines.append(
                "{:<2} {:.12f} {:.12f} {:.12f}".format(symbol, *coordinates)
            )
        return "\n".join(lines) + "\n"

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_xyz().encode("utf-8")).hexdigest()


def read_xyz(path: PathLike, units: str = "angstrom") -> Geometry:
    """读取标准 XYZ，并在需要时从 Bohr 转换为 Angstrom。"""

    input_path = Path(path)
    normalized_units = units.strip().lower()
    if normalized_units not in ("angstrom", "bohr"):
        raise ValidationError("几何坐标单位只支持 angstrom 或 bohr。")

    with input_path.open("r", encoding="utf-8") as handle:
        lines = handle.readlines()
    if len(lines) < 2:
        raise ValidationError(f"{input_path} 不是完整的 XYZ 文件。")
    try:
        atom_count = int(lines[0].strip())
    except ValueError as exc:
        raise ValidationError(f"{input_path} 第一行必须是原子数。") from exc
    if atom_count <= 0:
        raise ValidationError("XYZ 原子数必须是正整数。")

    atom_lines = [line for line in lines[2:] if line.strip()]
    if len(atom_lines) != atom_count:
        raise ValidationError(
            f"{input_path} 声明了 {atom_count} 个原子，实际有 {len(atom_lines)} 行坐标。"
        )

    scale = 1.0 if normalized_units == "angstrom" else BOHR_TO_ANGSTROM
    symbols = []
    coordinates = []
    for atom_index, line in enumerate(atom_lines, start=1):
        fields = line.split()
        if len(fields) != 4:
            raise ValidationError(f"XYZ 原子 {atom_index} 应有元素和三列坐标。")
        symbol = fields[0].strip().capitalize()
        try:
            xyz = tuple(float(value) * scale for value in fields[1:])
        except ValueError as exc:
            raise ValidationError(f"XYZ 原子 {atom_index} 的坐标无效。") from exc
        symbols.append(symbol)
        coordinates.append(xyz)

    return Geometry(
        symbols=tuple(symbols),
        coordinates=tuple(coordinates),
        comment=lines[1].rstrip("\n"),
    )


def write_xyz(geometry: Geometry, path: PathLike) -> Path:
    """写出标准 XYZ，不采用 Psi4 molecule 文本格式。"""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(geometry.to_xyz(), encoding="utf-8")
    return output_path
