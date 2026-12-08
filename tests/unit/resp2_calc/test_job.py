"""RESP2 JSON 作业输入与标准几何测试。"""

import json

import pytest

from AutoPoly.core.exceptions import ValidationError
from AutoPoly.resp2_calc.geometry import read_xyz, write_xyz
from AutoPoly.resp2_calc.job import load_resp2_job, optimization_basis, psi4_method


def write_job(tmp_path, data):
    path = tmp_path / "resp2_job.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def minimal_job():
    return {
        "schema_version": 1,
        "molecule": {
            "geometry": {"path": "optimized.xyz", "format": "xyz", "units": "angstrom"},
            "charge": 0,
            "multiplicity": 1,
        },
    }


def test_load_job_expands_full_qm_defaults(tmp_path):
    job = load_resp2_job(write_job(tmp_path, minimal_job()))

    assert job.data["molecule"]["charge"] == 0
    assert job.data["molecule"]["multiplicity"] == 1
    assert job.data["optimization"]["enabled"] is True
    assert job.data["optimization"]["method"] == {
        "functional": "M06-2X",
        "dispersion": "GD3",
        "basis": None,
    }
    assert job.data["single_point"]["method"]["basis"] == "def2-TZVP"
    assert job.data["single_point"]["solvent"] == {
        "name": "toluene",
        "model": "pcm",
        "radii_set": "uff",
    }
    assert job.data["resp"]["grid"]["vdw_point_density"] == 15.0
    assert job.data["resp2"]["delta"] == 0.5
    assert job.data["resp2"]["neutralize"] is True


def test_load_job_honors_preoptimized_geometry_and_method_overrides(tmp_path):
    data = minimal_job()
    data["optimization"] = {"enabled": False}
    data["single_point"] = {
        "method": {"functional": "B3LYP", "dispersion": "GD3BJ", "basis": "def2-SVP"},
        "solvent": {"name": "THF"},
    }

    job = load_resp2_job(write_job(tmp_path, data))

    assert job.data["optimization"]["enabled"] is False
    assert job.data["single_point"]["method"]["functional"] == "B3LYP"
    assert job.data["single_point"]["solvent"]["name"] == "thf"
    assert psi4_method(job.data["single_point"]["method"]) == "b3lyp-d3bj"


def test_load_job_rejects_unknown_fields_and_nonneutral_system(tmp_path):
    data = minimal_job()
    data["molecule"]["unknown"] = True
    with pytest.raises(ValidationError, match="未知字段"):
        load_resp2_job(write_job(tmp_path, data))

    data = minimal_job()
    data["molecule"]["charge"] = 1
    with pytest.raises(ValidationError, match="中性"):
        load_resp2_job(write_job(tmp_path, data))


def test_load_job_rejects_disabled_neutralization(tmp_path):
    data = minimal_job()
    data["resp2"] = {"neutralize": False}
    with pytest.raises(ValidationError, match="始终均摊"):
        load_resp2_job(write_job(tmp_path, data))


def test_load_job_rejects_null_single_point_basis_and_invalid_resources(tmp_path):
    data = minimal_job()
    data["single_point"] = {"method": {"basis": None}}
    with pytest.raises(ValidationError, match="单点基组"):
        load_resp2_job(write_job(tmp_path, data))

    data = minimal_job()
    data["resources"] = {"memory_gb": 0}
    with pytest.raises(ValidationError, match="正数"):
        load_resp2_job(write_job(tmp_path, data))


def test_optimization_basis_uses_atom_count(tmp_path):
    job = load_resp2_job(write_job(tmp_path, minimal_job()))
    assert optimization_basis(job, 30) == "def2-TZVP"
    assert optimization_basis(job, 31) == "def2-SVP"


def test_xyz_round_trip_preserves_order_and_standard_header(tmp_path):
    source = tmp_path / "geometry.xyz"
    source.write_text(
        "2\ncomment\nO 0.0 0.0 0.0\nH 0.0 0.0 1.0\n", encoding="utf-8"
    )
    geometry = read_xyz(source)
    output = tmp_path / "nested" / "optimized.xyz"

    write_xyz(geometry, output)
    restored = read_xyz(output)

    assert output.read_text(encoding="utf-8").splitlines()[:2] == ["2", "comment"]
    assert restored.symbols == ("O", "H")
    assert restored.coordinates == geometry.coordinates
    assert restored.sha256 == geometry.sha256


def test_read_xyz_converts_bohr_to_angstrom(tmp_path):
    source = tmp_path / "geometry.xyz"
    source.write_text("1\n\nH 0.0 0.0 2.0\n", encoding="utf-8")
    geometry = read_xyz(source, units="bohr")
    assert geometry.coordinates[0][2] == pytest.approx(1.058354421806)
