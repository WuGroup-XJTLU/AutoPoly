"""RESP2 两相电荷平均的独立命令行入口。"""

import argparse
import sys
from typing import Optional, Sequence

from ..core.exceptions import ValidationError
from .models import Resp2Config
from .workflow import run_resp2


def build_parser() -> argparse.ArgumentParser:
    """构建 RESP2 命令行参数解析器。"""

    parser = argparse.ArgumentParser(
        prog="python -m AutoPoly.resp2_calc.cli",
        description="校验气相和溶剂相 Multiwfn .chg 文件并计算 RESP2 电荷。",
    )
    parser.add_argument("--gas-chg", required=True, help="气相 RESP .chg 文件")
    parser.add_argument("--solvent-chg", required=True, help="溶剂相 RESP .chg 文件")
    parser.add_argument("--output", required=True, help="RESP2 CSV 输出路径")
    parser.add_argument(
        "--net-charge",
        required=True,
        type=float,
        help="体系真实目标净电荷，必须显式指定",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.5,
        help="溶剂相权重，默认 0.5",
    )
    parser.add_argument(
        "--charge-tolerance",
        type=float,
        default=1e-4,
        help="电荷和容差，默认 1e-4 e",
    )
    parser.add_argument(
        "--coordinate-tolerance",
        type=float,
        default=1e-6,
        help="两相坐标绝对容差，默认 1e-6 Angstrom",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """运行 RESP2 命令行工作流并返回进程退出码。"""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = Resp2Config(
            target_net_charge=args.net_charge,
            delta=args.delta,
            charge_tolerance=args.charge_tolerance,
            coordinate_tolerance=args.coordinate_tolerance,
        )
        result = run_resp2(
            gas_path=args.gas_chg,
            solvent_path=args.solvent_chg,
            output_path=args.output,
            config=config,
        )
    except (OSError, ValidationError) as exc:
        print(f"RESP2 计算失败：{exc}", file=sys.stderr)
        return 1

    print(
        f"RESP2 计算完成：{len(result.atoms)} 个原子，"
        f"总电荷 {result.total_charge:.12g} e，"
        f"残差 {result.residual:.3g} e。"
    )
    print(f"结果已写入：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
