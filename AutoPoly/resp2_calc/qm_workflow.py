"""由 `resp2_job.json` 驱动的 Psi4 + PsiRESP RESP2 工作流。"""

import csv
import json
import math
import os
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

from ..core.exceptions import ValidationError
from .geometry import BOHR_TO_ANGSTROM, Geometry, read_xyz, write_xyz
from .job import Resp2Job, load_resp2_job, optimization_basis, psi4_method

_COV_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
}


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def _prepare_output(job: Resp2Job) -> Path:
    output = job.output_directory
    if output.exists() and any(output.iterdir()):
        raise ValidationError(
            f"输出目录必须不存在或为空，以避免覆盖已有计算：{output}。"
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "scr").mkdir(exist_ok=True)
    return output


def _write_normalized_job(job: Resp2Job, atom_count: int) -> None:
    normalized = job.to_dict()
    normalized["molecule"]["geometry"]["path"] = "geometry/input.xyz"
    normalized["molecule"]["geometry"]["units"] = "angstrom"
    normalized["optimization"]["method"]["basis"] = optimization_basis(job, atom_count)
    normalized["output"]["directory"] = "."
    _write_json(job.output_directory / "resp2_job.normalized.json", normalized)


def _optimization_input(job: Resp2Job, geometry: Geometry) -> str:
    method = dict(job.data["optimization"]["method"])
    method["basis"] = optimization_basis(job, geometry.atom_count)
    scf = job.data["optimization"]["scf"]
    optimized_path = job.output_path("optimized_geometry").resolve()
    lines = [
        f"memory {job.data['resources']['memory_gb']:g} GB",
        "",
        "molecule molecule {",
        "0 1",
    ]
    for symbol, coordinates in zip(geometry.symbols, geometry.coordinates):
        lines.append("  {:<2} {:.12f} {:.12f} {:.12f}".format(symbol, *coordinates))
    lines.extend(
        [
            "  symmetry c1",
            "  no_reorient",
            "  no_com",
            "}",
            "",
            "set {",
            f"  basis {method['basis'].lower()}",
            f"  scf_type {scf['type'].lower()}",
            f"  e_convergence {scf['e_convergence']:g}",
            f"  d_convergence {scf['d_convergence']:g}",
            "}",
            "",
            f"E_opt, wfn = optimize({psi4_method(method)!r}, return_wfn=True)",
        ]
    )
    if "dipole" in job.data["optimization"]["properties"]:
        lines.append("oeprop(wfn, 'DIPOLE', title='OPTIMIZED')")
    lines.extend(
        [
            "optimized = wfn.molecule()",
            f"coordinates = optimized.geometry().to_array() * {BOHR_TO_ANGSTROM!r}",
            f"with open({str(optimized_path)!r}, 'w') as handle:",
            "    handle.write(str(optimized.natom()) + '\\n')",
            f"    handle.write({geometry.sha256!r} + ' optimized by Psi4\\n')",
            "    for index in range(optimized.natom()):",
            "        values = coordinates[index]",
            "        handle.write('{:<2} {:.12f} {:.12f} {:.12f}\\n'.format(",
            "            optimized.symbol(index), values[0], values[1], values[2]))",
            "",
        ]
    )
    return "\n".join(lines)


def _run_optimization(job: Resp2Job, geometry: Geometry) -> Tuple[Geometry, Dict[str, Any]]:
    if not job.data["optimization"]["enabled"]:
        write_xyz(geometry, job.output_path("optimized_geometry"))
        return geometry, {"status": "skipped", "reason": "input geometry is already optimized"}

    input_path = job.output_path("psi4_input")
    output_path = job.output_path("psi4_output")
    input_path.parent.mkdir(parents=True, exist_ok=True)
    input_path.write_text(_optimization_input(job, geometry), encoding="utf-8")
    driver_log = output_path.with_suffix(".driver.log")
    environment = os.environ.copy()
    environment["PSI_SCRATCH"] = str(job.output_directory / "scr")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = str(job.data["resources"]["threads"])
    command = [
        "psi4",
        "-n",
        str(job.data["resources"]["threads"]),
        "-i",
        str(input_path),
        "-o",
        str(output_path),
    ]
    with driver_log.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            cwd=str(job.output_directory),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0 or not job.output_path("optimized_geometry").is_file():
        raise ValidationError(
            f"Psi4 几何优化失败，退出码 {completed.returncode}；日志：{output_path}。"
        )
    optimized = read_xyz(job.output_path("optimized_geometry"))
    if optimized.symbols != geometry.symbols:
        raise ValidationError("Psi4 优化后元素顺序与输入几何不一致。")
    return optimized, {
        "status": "passed",
        "engine": "psi4",
        "method": psi4_method(job.data["optimization"]["method"]),
        "basis": optimization_basis(job, geometry.atom_count),
        "input": str(input_path.relative_to(job.output_directory)),
        "output": str(output_path.relative_to(job.output_directory)),
    }


def _guess_connectivity(geometry: Geometry):
    import numpy as np

    missing_radii = sorted(set(geometry.symbols) - set(_COV_RADII))
    if missing_radii:
        raise ValidationError(
            f"缺少以下元素的共价半径，无法安全推断连接关系：{', '.join(missing_radii)}。"
        )
    coordinates = np.asarray(geometry.coordinates, dtype=float)
    connectivity = []
    for first in range(geometry.atom_count):
        for second in range(first + 1, geometry.atom_count):
            first_symbol = geometry.symbols[first]
            second_symbol = geometry.symbols[second]
            if first_symbol not in _COV_RADII or second_symbol not in _COV_RADII:
                continue
            cutoff = _COV_RADII[first_symbol] + _COV_RADII[second_symbol] + 0.45
            if np.linalg.norm(coordinates[first] - coordinates[second]) < cutoff:
                connectivity.append((first, second, 1.0))
    return connectivity


def _build_resp_job(job: Resp2Job, geometry: Geometry, phase: str, phase_dir: Path):
    import numpy as np
    import psiresp
    import qcelemental as qcel

    coordinates_bohr = np.asarray(geometry.coordinates, dtype=float) / BOHR_TO_ANGSTROM
    qcmol = qcel.models.Molecule(
        symbols=list(geometry.symbols),
        geometry=coordinates_bohr.reshape(-1),
        molecular_charge=0,
        molecular_multiplicity=1,
        connectivity=_guess_connectivity(geometry),
    )
    molecule = psiresp.Molecule(
        qcmol=qcmol,
        optimize_geometry=False,
        keep_original_orientation=True,
    )
    method = job.data["single_point"]["method"]
    qm_options = psiresp.QMEnergyOptions(method="b3lyp", basis="6-31g*")
    object.__setattr__(qm_options, "method", psi4_method(method))
    object.__setattr__(qm_options, "basis", method["basis"].lower())
    scf = job.data["single_point"]["scf"]
    qm_options.keywords = {
        "scf_type": scf["type"].lower(),
        "e_convergence": scf["e_convergence"],
        "d_convergence": scf["d_convergence"],
    }
    if phase == "solvent":
        solvent = job.data["single_point"]["solvent"]
        qm_options.keywords.update(
            {
                "ddx": True,
                "ddx_model": solvent["model"],
                "ddx_solvent": solvent["name"],
                "ddx_radii_set": solvent["radii_set"],
            }
        )

    resp_config = job.data["resp"]
    resp_job = psiresp.TwoStageRESP(
        molecules=[molecule], working_directory=phase_dir / "work"
    )
    resp_job.n_processes = 1
    resp_job.grid_options = psiresp.GridOptions(
        vdw_point_density=resp_config["grid"]["vdw_point_density"]
    )
    resp_job.qm_esp_options = qm_options
    resp_job.resp_options = psiresp.RespOptions(
        restraint_height_stage_1=resp_config["restraint_height_stage_1"],
        restraint_height_stage_2=resp_config["restraint_height_stage_2"],
    )
    constraint_config = resp_config["charge_constraints"]
    constraints = psiresp.ChargeConstraintOptions()
    constraints.symmetric_atoms_are_equivalent = constraint_config[
        "symmetric_atoms_are_equivalent"
    ]
    constraints.symmetric_methyls = constraint_config["symmetric_methyls"]
    constraints.symmetric_methylenes = constraint_config["symmetric_methylenes"]
    resp_job.charge_constraints = constraints
    return resp_job


def _write_chg(path: Path, geometry: Geometry, charges) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for symbol, coordinates, charge in zip(
            geometry.symbols, geometry.coordinates, charges
        ):
            handle.write(
                "{:<2} {:.12f} {:.12f} {:.12f} {:.16g}\n".format(
                    symbol, *coordinates, charge
                )
            )


def _collect_single_point(job: Resp2Job, phase: str, phase_dir: Path) -> Dict[str, Any]:
    import numpy as np
    import qcelemental as qcel

    result_paths = list((phase_dir / "work" / "single_point").glob("*.msgpack"))
    if len(result_paths) != 1:
        raise ValidationError(f"{phase} 相缺少唯一的 Psi4 QCSchema 单点结果。")
    result = qcel.models.AtomicResult.parse_file(result_paths[0])
    energy = float(result.return_result)
    if not result.success or not math.isfinite(energy):
        raise ValidationError(f"{phase} 相 Psi4 单点未正常完成或能量无效。")
    output_path = phase_dir / "single_point.out"
    output_path.write_text(result.stdout or "", encoding="utf-8")
    summary = {
        "status": "passed",
        "energy_eh": energy,
        "result": str(result_paths[0].relative_to(job.output_directory)),
        "output": str(output_path.relative_to(job.output_directory)),
    }
    if "dipole" in job.data["single_point"]["properties"]:
        dipole = result.properties.scf_dipole_moment
        if dipole is None or not np.all(np.isfinite(dipole)):
            raise ValidationError(f"{phase} 相单点缺少请求的偶极矩。")
        dipole_values = [float(value) for value in dipole]
        summary["dipole_au"] = dipole_values
        summary["dipole_magnitude_au"] = float(np.linalg.norm(dipole_values))
    return summary


def _run_phase(job: Resp2Job, geometry: Geometry, phase: str):
    import numpy as np

    phase_dir = job.output_directory / "resp" / phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    resp_job = _build_resp_job(job, geometry, phase, phase_dir)
    log_path = phase_dir / "driver.log"
    with log_path.open("w", encoding="utf-8") as log:
        with redirect_stdout(log), redirect_stderr(log):
            for attempt in range(2):
                try:
                    charges = np.asarray(resp_job.run(), dtype=float).reshape(-1)
                    break
                except SystemExit:
                    script = phase_dir / "work" / "single_point" / "run_single_point.sh"
                    if attempt or not script.is_file():
                        raise
                    completed = subprocess.run(
                        ["bash", str(script)],
                        cwd=str(script.parent),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                    if completed.returncode != 0:
                        raise ValidationError(
                            f"{phase} 相 Psi4 单点失败，退出码 {completed.returncode}。"
                        )
            else:
                raise ValidationError(f"{phase} 相 PsiRESP 未返回电荷。")
    single_point_summary = _collect_single_point(job, phase, phase_dir)
    if charges.size != geometry.atom_count or not np.all(np.isfinite(charges)):
        raise ValidationError(f"{phase} 相 RESP 电荷数量或数值无效。")
    if resp_job.stage_1_charges is None or resp_job.stage_2_charges is None:
        raise ValidationError(f"{phase} 相 RESP 未完整执行两个阶段。")

    charge_sum = float(math.fsum(float(value) for value in charges))
    tolerance = job.data["resp2"]["charge_tolerance"]
    if abs(charge_sum) > tolerance:
        raise ValidationError(
            f"{phase} 相 RESP 电荷和 {charge_sum:.12g} 超出中性体系容差 {tolerance:.3g}。"
        )
    charges_path = phase_dir / f"{phase}.chg"
    _write_chg(charges_path, geometry, charges)
    stage_metrics = {}
    for name, stage in (
        ("stage_1", resp_job.stage_1_charges),
        ("stage_2", resp_job.stage_2_charges),
    ):
        difference = float(stage._matrix.charge_difference)
        tolerance = float(stage.convergence_tolerance)
        if not math.isfinite(difference) or difference > tolerance:
            raise ValidationError(
                f"{phase} 相 RESP {name} 未收敛：charge_difference={difference:.6g}，"
                f"容差={tolerance:.6g}。"
            )
        stage_metrics[name] = {
            "charge_difference": difference,
            "convergence_tolerance": tolerance,
        }
    stage_1 = np.asarray(resp_job.stage_1_charges.charges, dtype=float).reshape(-1).tolist()
    stage_2 = np.asarray(resp_job.stage_2_charges.charges, dtype=float).reshape(-1).tolist()
    _write_json(
        phase_dir / "charges.json",
        {
            "phase": phase,
            "atom_count": geometry.atom_count,
            "geometry_sha256": geometry.sha256,
            "charge_sum": charge_sum,
            "stage_1_charges": stage_1,
            "stage_2_charges": stage_2,
            "charges": charges.tolist(),
            "fit_metrics": stage_metrics,
        },
    )
    return charges, single_point_summary, {
        "status": "passed",
        "charge_sum": charge_sum,
        "stage_1_completed": True,
        "stage_2_completed": True,
        "fit_metrics": stage_metrics,
        "charges": str(charges_path.relative_to(job.output_directory)),
        "log": str(log_path.relative_to(job.output_directory)),
        "working_directory": str((phase_dir / "work").relative_to(job.output_directory)),
    }


def _write_charge_results(
    job: Resp2Job,
    geometry: Geometry,
    gas_charges,
    solvent_charges,
) -> Dict[str, Any]:
    import numpy as np

    delta = job.data["resp2"]["delta"]
    raw = (1.0 - delta) * gas_charges + delta * solvent_charges
    raw_residual = float(math.fsum(float(value) for value in raw))
    correction = raw_residual / geometry.atom_count
    final = raw - correction
    final_total = float(math.fsum(float(value) for value in final))
    tolerance = job.data["resp2"]["charge_tolerance"]
    if abs(final_total) > tolerance:
        raise ValidationError("RESP2 残差均摊后的总电荷不满足容差。")

    csv_path = job.output_path("charges_csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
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
                "q_resp2_raw",
                "q_resp2_final",
            )
        )
        for index, (symbol, coordinates, q_gas, q_solvent, q_raw, q_final) in enumerate(
            zip(
                geometry.symbols,
                geometry.coordinates,
                gas_charges,
                solvent_charges,
                raw,
                final,
            ),
            start=1,
        ):
            writer.writerow(
                (index, symbol, *coordinates, q_gas, q_solvent, q_raw, q_final)
            )

    neutralization = {
        "raw_residual": raw_residual,
        "atom_count": geometry.atom_count,
        "correction_per_atom": correction,
        "final_total_charge": final_total,
        "tolerance": tolerance,
    }
    result = {
        "schema_version": 1,
        "job_name": job.data["job_name"],
        "configuration": job.to_dict(),
        "geometry_sha256": geometry.sha256,
        "atoms": [
            {
                "atom_index": index,
                "element": symbol,
                "x": coordinates[0],
                "y": coordinates[1],
                "z": coordinates[2],
                "q_gas": float(q_gas),
                "q_solvent": float(q_solvent),
                "q_resp2_raw": float(q_raw),
                "q_resp2_final": float(q_final),
            }
            for index, (symbol, coordinates, q_gas, q_solvent, q_raw, q_final) in enumerate(
                zip(
                    geometry.symbols,
                    geometry.coordinates,
                    gas_charges,
                    solvent_charges,
                    raw,
                    final,
                ),
                start=1,
            )
        ],
        "delta": delta,
        "neutralization": neutralization,
    }
    _write_json(job.output_path("charges_json"), result)
    return neutralization


def _write_qc(
    job: Resp2Job,
    status: str,
    configuration: Mapping[str, Any],
    input_geometry: Geometry,
    optimized_geometry: Geometry,
    stages: Mapping[str, Any],
    neutralization: Mapping[str, Any],
    error: str = "",
) -> None:
    incomplete_status = "passed" if status == "passed" else "not_completed"
    checks = [
        {"name": "neutral_singlet", "required": True, "status": "passed"},
        {"name": "geometry_mapping", "required": True, "status": incomplete_status},
        {"name": "two_stage_resp", "required": True, "status": incomplete_status},
        {"name": "finite_charges", "required": True, "status": incomplete_status},
        {"name": "neutralization", "required": True, "status": incomplete_status},
    ]
    if status == "failed":
        checks.append(
            {"name": "workflow", "required": True, "status": "failed", "reason": error}
        )
    artifacts = {
        key: value
        for key, value in (
            ("input_geometry", "geometry/input.xyz"),
            ("optimized_geometry", job.data["output"]["optimized_geometry"]),
            ("charges_csv", job.data["output"]["charges_csv"]),
            ("charges_json", job.data["output"]["charges_json"]),
        )
        if (job.output_directory / value).is_file()
    }
    qc = {
        "schema_version": 1,
        "status": status,
        "configuration": configuration,
        "input": {
            "source": str(job.geometry_path),
            "atom_count": input_geometry.atom_count,
            "elements": list(input_geometry.symbols),
            "geometry_sha256": input_geometry.sha256,
            "optimized_geometry_sha256": optimized_geometry.sha256,
        },
        "checks": checks,
        "stages": stages,
        "neutralization": neutralization,
        "artifacts": artifacts,
    }
    if error:
        qc["error"] = error
    _write_json(job.output_path("qc_json"), qc)

    lines = [
        "# RESP2 QC 报告",
        "",
        f"- 状态：`{status}`",
        f"- 原子数：{input_geometry.atom_count}",
        f"- 输入几何 SHA-256：`{input_geometry.sha256}`",
        f"- 优化几何 SHA-256：`{optimized_geometry.sha256}`",
    ]
    if neutralization:
        lines.extend(
            [
                f"- RESP2 原始残差：`{neutralization['raw_residual']:.12g} e`",
                f"- 每原子均摊量：`{neutralization['correction_per_atom']:.12g} e`",
                f"- 最终总电荷：`{neutralization['final_total_charge']:.12g} e`",
            ]
        )
    if error:
        lines.append(f"- 失败原因：{error}")
    qc_markdown = job.output_path("qc_markdown")
    qc_markdown.parent.mkdir(parents=True, exist_ok=True)
    qc_markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_qm_resp2(job_path) -> Dict[str, Any]:
    """执行 JSON 定义的优化、两相 RESP 和 RESP2，并返回最终结果。"""

    job = load_resp2_job(job_path)
    output = _prepare_output(job)
    input_geometry = read_xyz(job.geometry_path, job.geometry_units)
    write_xyz(input_geometry, output / "geometry" / "input.xyz")
    _write_normalized_job(job, input_geometry.atom_count)
    optimized_geometry = input_geometry
    stages: Dict[str, Any] = {}
    neutralization: Dict[str, Any] = {}
    configuration = job.to_dict()
    configuration["optimization"]["method"]["basis"] = optimization_basis(
        job, input_geometry.atom_count
    )
    current_stage = "optimization"
    try:
        optimized_geometry, optimization_summary = _run_optimization(job, input_geometry)
        stages["optimization"] = optimization_summary
        _write_json(
            output / "geometry" / "geometry.json",
            {
                "atom_count": input_geometry.atom_count,
                "elements": list(input_geometry.symbols),
                "input_sha256": input_geometry.sha256,
                "optimized_sha256": optimized_geometry.sha256,
                "units": "angstrom",
            },
        )

        import qcengine

        qcengine.config.get_config().ncores = job.data["resources"]["threads"]
        qcengine.config.get_config().memory = job.data["resources"]["memory_gb"]
        environment_names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        previous_environment = {name: os.environ.get(name) for name in environment_names}
        for name in environment_names:
            os.environ[name] = "1"
        try:
            current_stage = "gas_resp"
            gas_charges, gas_single_point, gas_summary = _run_phase(
                job, optimized_geometry, "gas"
            )
            stages["gas_single_point"] = gas_single_point
            stages["gas_resp"] = gas_summary
            current_stage = "solvent_resp"
            solvent_charges, solvent_single_point, solvent_summary = _run_phase(
                job, optimized_geometry, "solvent"
            )
            stages["solvent_single_point"] = solvent_single_point
            stages["solvent_resp"] = solvent_summary
        finally:
            for name, value in previous_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        current_stage = "resp2"
        neutralization = _write_charge_results(
            job, optimized_geometry, gas_charges, solvent_charges
        )
        stages["resp2"] = {"status": "passed", **neutralization}
        _write_qc(
            job,
            "passed",
            configuration,
            input_geometry,
            optimized_geometry,
            stages,
            neutralization,
        )
    except Exception as exc:
        stages[current_stage] = {"status": "failed", "error": str(exc)}
        _write_qc(
            job,
            "failed",
            configuration,
            input_geometry,
            optimized_geometry,
            stages,
            neutralization,
            f"{current_stage}: {exc}",
        )
        raise

    return {
        "job": job,
        "output_directory": output,
        "geometry": optimized_geometry,
        "neutralization": neutralization,
        "charges_json": job.output_path("charges_json"),
        "charges_csv": job.output_path("charges_csv"),
        "qc_json": job.output_path("qc_json"),
    }
