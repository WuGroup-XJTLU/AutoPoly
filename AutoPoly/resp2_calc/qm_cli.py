"""`resp2_job.json` QM + RESP2 工作流的独立命令行入口。"""

import argparse
import subprocess
import sys
from typing import Optional, Sequence

from ..core.exceptions import ValidationError
from .qm_workflow import run_qm_resp2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m AutoPoly.resp2_calc.qm_cli",
        description="执行 JSON 定义的 Psi4 优化、两相 RESP 和 RESP2 电荷计算。",
    )
    parser.add_argument("--job", required=True, help="严格 JSON 格式的 resp2_job.json")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_qm_resp2(args.job)
    except (OSError, ValidationError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"RESP2 QM 计算失败：{exc}", file=sys.stderr)
        return 1

    neutralization = result["neutralization"]
    print(
        "RESP2 计算完成：{} 个原子，最终总电荷 {:.12g} e。".format(
            result["geometry"].atom_count, neutralization["final_total_charge"]
        )
    )
    print(f"均摊前残差：{neutralization['raw_residual']:.12g} e")
    print(f"每原子均摊量：{neutralization['correction_per_atom']:.12g} e")
    print(f"结果目录：{result['output_directory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
