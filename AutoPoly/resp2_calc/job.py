"""严格 JSON 作业输入、默认值和规范化配置。"""

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from ..core.exceptions import ValidationError

PathLike = Union[str, Path]

_DEFAULT_OUTPUT = {
    "directory": "resp2_run",
    "optimized_geometry": "geometry/optimized.xyz",
    "psi4_input": "qm/optimization.in",
    "psi4_output": "qm/optimization.out",
    "charges_csv": "charges/resp2.csv",
    "charges_json": "charges/resp2.json",
    "qc_json": "qc/qc.json",
    "qc_markdown": "qc/qc.md",
}


@dataclass(frozen=True)
class Resp2Job:
    """经过完整校验和默认值展开的 RESP2 QM 作业。"""

    data: Dict[str, Any]
    source_path: Path

    @property
    def source_directory(self) -> Path:
        return self.source_path.parent

    @property
    def geometry_path(self) -> Path:
        path = Path(self.data["molecule"]["geometry"]["path"])
        if path.is_absolute():
            return path
        return self.source_directory / path

    @property
    def geometry_units(self) -> str:
        return self.data["molecule"]["geometry"]["units"]

    @property
    def output_directory(self) -> Path:
        path = Path(self.data["output"]["directory"])
        if path.is_absolute():
            return path
        return self.source_directory / path

    def output_path(self, key: str) -> Path:
        return self.output_directory / self.data["output"][key]

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)


def _mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{path} 必须是 JSON object。")
    return value


def _section(raw: Mapping[str, Any], key: str, path: str = "") -> Mapping[str, Any]:
    value = raw.get(key, {})
    return _mapping(value, f"{path}{key}")


def _fields(raw: Mapping[str, Any], allowed: Tuple[str, ...], path: str) -> None:
    unknown = sorted(set(raw) - set(allowed))
    if unknown:
        raise ValidationError(f"{path} 包含未知字段：{', '.join(unknown)}。")


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{path} 必须是非空字符串。")
    return value.strip()


def _number(value: Any, path: str, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{path} 必须是数值。")
    result = float(value)
    if not math.isfinite(result):
        raise ValidationError(f"{path} 必须是有限数。")
    if minimum is not None and result < minimum:
        raise ValidationError(f"{path} 不能小于 {minimum}。")
    return result


def _positive_number(value: Any, path: str) -> float:
    result = _number(value, path)
    if result <= 0.0:
        raise ValidationError(f"{path} 必须是正数。")
    return result


def _keyword(value: Any, path: str) -> str:
    result = _string(value, path)
    if any(character.isspace() for character in result) or any(
        character in result for character in "{}"
    ):
        raise ValidationError(f"{path} 包含无效关键字字符。")
    return result


def _integer(value: Any, path: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{path} 必须是不小于 {minimum} 的整数。")
    return value


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValidationError(f"{path} 必须是 boolean。")
    return value


def _method(raw: Mapping[str, Any], default_basis: Optional[str]) -> Dict[str, Any]:
    _fields(raw, ("functional", "dispersion", "basis"), "method")
    functional = _string(raw.get("functional", "M06-2X"), "method.functional")
    if functional.lower().replace("_", "-") in ("m06-2x", "m062x"):
        functional = "M06-2X"
    dispersion = _string(raw.get("dispersion", "GD3"), "method.dispersion").upper()
    basis = raw.get("basis", default_basis)
    if basis is not None:
        basis = _keyword(basis, "method.basis")
    elif default_basis is not None:
        raise ValidationError("单点基组不能为 null。")
    return {"functional": functional, "dispersion": dispersion, "basis": basis}


def _scf(raw: Mapping[str, Any]) -> Dict[str, Any]:
    _fields(raw, ("type", "e_convergence", "d_convergence"), "scf")
    return {
        "type": _keyword(raw.get("type", "DF"), "scf.type").upper(),
        "e_convergence": _positive_number(
            raw.get("e_convergence", 1e-10), "scf.e_convergence"
        ),
        "d_convergence": _positive_number(
            raw.get("d_convergence", 1e-8), "scf.d_convergence"
        ),
    }


def _properties(raw: Mapping[str, Any]) -> Tuple[str, ...]:
    value = raw.get("properties", ["dipole"])
    if not isinstance(value, list) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValidationError("properties 必须是字符串数组。")
    properties = tuple(item.strip().lower() for item in value)
    unknown = sorted(set(properties) - {"dipole"})
    if unknown:
        raise ValidationError(f"暂不支持计算性质：{', '.join(unknown)}。")
    return properties


def _relative_output_path(value: Any, path: str) -> str:
    result = Path(_string(value, path))
    if result.is_absolute() or ".." in result.parts:
        raise ValidationError(f"{path} 必须是输出目录内的相对路径。")
    return str(result)


def _normalize(raw: Mapping[str, Any]) -> Dict[str, Any]:
    _fields(
        raw,
        (
            "schema_version",
            "job_name",
            "molecule",
            "optimization",
            "single_point",
            "resp",
            "resp2",
            "resources",
            "output",
        ),
        "resp2_job",
    )
    if _integer(raw.get("schema_version", 1), "schema_version") != 1:
        raise ValidationError("当前只支持 schema_version = 1。")

    molecule = _mapping(raw.get("molecule"), "molecule")
    _fields(
        molecule,
        (
            "name",
            "geometry",
            "charge",
            "multiplicity",
            "symmetry",
            "no_reorient",
            "no_com",
        ),
        "molecule",
    )
    geometry = _mapping(molecule.get("geometry"), "molecule.geometry")
    _fields(geometry, ("path", "format", "units"), "molecule.geometry")
    geometry_format = _string(geometry.get("format", "xyz"), "geometry.format").lower()
    if geometry_format != "xyz":
        raise ValidationError("当前 JSON QM 工作流只支持标准 XYZ 几何。")
    units = _string(geometry.get("units", "angstrom"), "geometry.units").lower()
    if units not in ("angstrom", "bohr"):
        raise ValidationError("geometry.units 只支持 angstrom 或 bohr。")
    if _integer(molecule.get("charge"), "molecule.charge", 0) != 0:
        raise ValidationError("当前 QM 工作流只接受中性体系：molecule.charge = 0。")
    if _integer(molecule.get("multiplicity"), "molecule.multiplicity") != 1:
        raise ValidationError("当前 QM 工作流只接受单重态：molecule.multiplicity = 1。")
    symmetry = _string(molecule.get("symmetry", "c1"), "molecule.symmetry").lower()
    if symmetry != "c1":
        raise ValidationError("当前 QM 工作流固定 molecule.symmetry = c1。")
    for key in ("no_reorient", "no_com"):
        if not _boolean(molecule.get(key, True), f"molecule.{key}"):
            raise ValidationError(f"当前 QM 工作流固定 molecule.{key} = true。")

    optimization = _section(raw, "optimization")
    _fields(
        optimization,
        ("enabled", "engine", "method", "scf", "properties"),
        "optimization",
    )
    if _string(optimization.get("engine", "psi4"), "optimization.engine").lower() != "psi4":
        raise ValidationError("当前几何优化后端固定为 psi4。")

    single_point = _section(raw, "single_point")
    _fields(single_point, ("method", "scf", "solvent", "properties"), "single_point")
    solvent = _section(single_point, "solvent", "single_point.")
    _fields(solvent, ("name", "model", "radii_set"), "single_point.solvent")
    solvent_name = _string(solvent.get("name", "tol"), "solvent.name").lower()
    solvent_name = {"tol": "toluene"}.get(solvent_name, solvent_name)
    solvent_model = _string(solvent.get("model", "pcm"), "solvent.model").lower()
    if solvent_model != "pcm":
        raise ValidationError("当前隐式溶剂模型固定为 ddX PCM。")

    resp = _section(raw, "resp")
    _fields(
        resp,
        ("grid", "restraint_height_stage_1", "restraint_height_stage_2", "charge_constraints"),
        "resp",
    )
    grid = _section(resp, "grid", "resp.")
    _fields(grid, ("vdw_point_density",), "resp.grid")
    constraints = _section(resp, "charge_constraints", "resp.")
    _fields(
        constraints,
        (
            "symmetric_atoms_are_equivalent",
            "symmetric_methyls",
            "symmetric_methylenes",
        ),
        "resp.charge_constraints",
    )

    resp2 = _section(raw, "resp2")
    _fields(
        resp2,
        ("delta", "neutralize", "charge_tolerance", "coordinate_tolerance"),
        "resp2",
    )
    delta = _number(resp2.get("delta", 0.5), "resp2.delta", 0.0)
    if delta > 1.0:
        raise ValidationError("resp2.delta 必须位于 [0, 1]。")
    if not _boolean(resp2.get("neutralize", True), "resp2.neutralize"):
        raise ValidationError("当前 QM 工作流始终均摊最终 RESP2 残差。")

    resources = _section(raw, "resources")
    _fields(resources, ("threads", "memory_gb"), "resources")
    output = _section(raw, "output")
    _fields(output, tuple(_DEFAULT_OUTPUT), "output")

    return {
        "schema_version": 1,
        "job_name": _string(raw.get("job_name", "resp2_job"), "job_name"),
        "molecule": {
            "name": _string(molecule.get("name", "molecule"), "molecule.name"),
            "geometry": {
                "path": _string(geometry.get("path"), "molecule.geometry.path"),
                "format": geometry_format,
                "units": units,
            },
            "charge": 0,
            "multiplicity": 1,
            "symmetry": "c1",
            "no_reorient": True,
            "no_com": True,
        },
        "optimization": {
            "enabled": _boolean(optimization.get("enabled", True), "optimization.enabled"),
            "engine": "psi4",
            "method": _method(_section(optimization, "method", "optimization."), None),
            "scf": _scf(_section(optimization, "scf", "optimization.")),
            "properties": list(_properties(optimization)),
        },
        "single_point": {
            "method": _method(
                _section(single_point, "method", "single_point."), "def2-TZVP"
            ),
            "scf": _scf(_section(single_point, "scf", "single_point.")),
            "solvent": {
                "name": solvent_name,
                "model": "pcm",
                "radii_set": _string(
                    solvent.get("radii_set", "uff"), "solvent.radii_set"
                ).lower(),
            },
            "properties": list(_properties(single_point)),
        },
        "resp": {
            "grid": {
                "vdw_point_density": _positive_number(
                    grid.get("vdw_point_density", 15.0),
                    "resp.grid.vdw_point_density",
                )
            },
            "restraint_height_stage_1": _number(
                resp.get("restraint_height_stage_1", 0.0005),
                "resp.restraint_height_stage_1",
                0.0,
            ),
            "restraint_height_stage_2": _number(
                resp.get("restraint_height_stage_2", 0.001),
                "resp.restraint_height_stage_2",
                0.0,
            ),
            "charge_constraints": {
                key: _boolean(constraints.get(key, default), f"resp.charge_constraints.{key}")
                for key, default in (
                    ("symmetric_atoms_are_equivalent", False),
                    ("symmetric_methyls", True),
                    ("symmetric_methylenes", True),
                )
            },
        },
        "resp2": {
            "delta": delta,
            "neutralize": True,
            "charge_tolerance": _positive_number(
                resp2.get("charge_tolerance", 1e-4), "resp2.charge_tolerance"
            ),
            "coordinate_tolerance": _positive_number(
                resp2.get("coordinate_tolerance", 1e-6),
                "resp2.coordinate_tolerance",
            ),
        },
        "resources": {
            "threads": _integer(resources.get("threads", 8), "resources.threads"),
            "memory_gb": _positive_number(
                resources.get("memory_gb", 8), "resources.memory_gb"
            ),
        },
        "output": {
            "directory": _string(output.get("directory", "resp2_run"), "output.directory"),
            **{
                key: _relative_output_path(output.get(key, default), f"output.{key}")
                for key, default in _DEFAULT_OUTPUT.items()
                if key != "directory"
            },
        },
    }


def load_resp2_job(path: PathLike) -> Resp2Job:
    """读取严格 JSON，拒绝未知字段并返回默认值展开后的作业。"""

    source_path = Path(path).resolve()
    with source_path.open("r", encoding="utf-8") as handle:
        try:
            raw = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"{source_path} 不是有效 JSON：{exc}") from exc
    normalized = _normalize(_mapping(raw, "resp2_job"))
    return Resp2Job(data=normalized, source_path=source_path)


def optimization_basis(job: Resp2Job, atom_count: int) -> str:
    configured = job.data["optimization"]["method"]["basis"]
    if configured is not None:
        return configured
    return "def2-TZVP" if atom_count <= 30 else "def2-SVP"


def psi4_method(method: Mapping[str, Any]) -> str:
    """将配置层泛函和色散组合映射为 Psi4 方法关键字。"""

    functional = method["functional"].lower()
    dispersion = method["dispersion"].upper()
    if dispersion in ("NONE", "OFF"):
        return functional
    suffixes = {"GD3": "-d3", "GD3BJ": "-d3bj"}
    if dispersion not in suffixes:
        raise ValidationError(f"暂不支持色散设置：{dispersion}。")
    return functional + suffixes[dispersion]
