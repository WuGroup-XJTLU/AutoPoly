#!/usr/bin/env python3
"""演示 RESP2 两相电荷平均；示例数值不是化学参数化结果。"""

from AutoPoly.resp2_calc import AtomicCharge, Resp2Config, calculate_resp2


gas_charges = (
    AtomicCharge(1, "C", 0.0, 0.0, 0.0, -0.20),
    AtomicCharge(2, "H", 0.63, 0.63, 0.63, 0.30),
    AtomicCharge(3, "H", -0.63, -0.63, 0.63, -0.10),
)
solvent_charges = (
    AtomicCharge(1, "C", 0.0, 0.0, 0.0, -0.10),
    AtomicCharge(2, "H", 0.63, 0.63, 0.63, 0.20),
    AtomicCharge(3, "H", -0.63, -0.63, 0.63, -0.10),
)

result = calculate_resp2(
    gas_charges,
    solvent_charges,
    Resp2Config(target_net_charge=0),
)

for atom in result.atoms:
    print(
        f"原子 {atom.atom_index} {atom.element}: "
        f"q_gas={atom.gas_charge:.6f}, "
        f"q_solvent={atom.solvent_charge:.6f}, "
        f"q_resp2={atom.resp2_charge:.6f}"
    )
print(f"RESP2 总电荷：{result.total_charge:.6f} e")
