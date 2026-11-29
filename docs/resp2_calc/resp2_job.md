# `resp2_job.json` 输入设计

日期：2026-11-29

本文记录当前已经确认的 `resp2_job.json` 几何优化、两相单点、RESP 和 RESP2 输入契约。

## 1. 文件与示例约定

- 正式作业输入文件名为 `resp2_job.json`，使用 UTF-8 编码和严格 JSON 语法，不直接包含注释。
- `qc.json` 只表示运行后的 QC 输出报告，不作为作业输入。
- 带逐项注释的通用示例为 [`examples/resp2_job.example.jsonc`](examples/resp2_job.example.jsonc)。JSONC 仅用于展示填写说明，复制为正式 `resp2_job.json` 时需要移除注释。
- 示例不预设分子类型、SMILES、元素组成或具体几何。
- 输入文件中的相对几何路径以 `resp2_job.json` 所在目录为基准；各产物路径以 `output.directory` 为基准。
- 加载时拒绝未知字段，并展开默认值。输出目录中的 `resp2_job.normalized.json` 保存实际规范化配置、解析后的优化基组和 `tol → toluene` 等规范化结果。

## 2. 输入结构

| 顶层字段 | 职责 |
|---|---|
| `molecule` | 初始几何来源、坐标单位、电荷、多重度及几何保持设置 |
| `optimization` | 是否优化，以及 Psi4 泛函、色散、优化基组和 SCF 设置 |
| `single_point` | 两相共用的方法、基组、SCF 设置和溶剂相 ddX 设置 |
| `resp` | ESP 格点、两阶段 restraint 和电荷等效约束 |
| `resp2` | 两相权重、最终残差均摊和数值容差 |
| `resources` | 本次计算的 CPU 线程数和内存上限 |
| `output` | 独立运行目录及几何、电荷和 QC 产物路径 |

`schema_version` 当前固定为 `1`。`job_name` 和 `molecule.name` 是用户标识，不决定分子类型，也不参与计算方法选择。

## 3. 分子与几何

- `molecule.geometry.path` 是必须提供的初始几何文件。当前 JSON QM 工作流读取标准 XYZ，支持 `angstrom` 和 `bohr` 输入单位；内部统一转换为 Angstrom。
- 初始几何中的原子顺序是后续优化、单点和 RESP 阶段的原子映射基准，不能因格式转换而静默重排。
- `charge` 和 `multiplicity` 必须显式填写，当前分别固定为 `0` 和 `1`。省略或其他取值均在提交计算前报错。
- `symmetry` 当前固定为 `c1`，`no_reorient` 和 `no_com` 当前固定为 `true`。
- 输入和优化几何均写出为标准 XYZ：第一行为原子数，第二行为注释，后续逐行保存元素和坐标。不能直接把 Psi4 `save_string_xyz()` 的文本当作标准 XYZ 产物。
- 每次运行同时保存 `geometry/input.xyz`、`geometry/optimized.xyz` 和 `geometry/geometry.json`，以原子数、元素序列和规范化几何 SHA-256 建立阶段契约。

## 4. 几何优化

| 字段 | 当前约定 |
|---|---|
| `optimization.enabled` | 默认 `true`；输入已经优化时可设为 `false`，跳过重复优化 |
| `optimization.engine` | 当前固定为 `psi4` |
| `optimization.method.functional` | 可配置，默认 `M06-2X` |
| `optimization.method.dispersion` | 可配置，默认 `GD3` |
| `optimization.method.basis` | 可配置；省略时原子数 `<= 30` 使用 `def2-TZVP`，`> 30` 使用 `def2-SVP` |
| `optimization.scf.type` | 默认 `DF` |
| `optimization.scf.e_convergence` | 默认 `1e-10` |
| `optimization.scf.d_convergence` | 默认 `1e-8` |
| `optimization.properties` | 可选；`dipole` 表示优化后输出偶极矩 |

默认组合 `M06-2X + GD3` 映射为 Psi4 `m06-2x-d3`。Psi4 1.9.1 真实日志已确认该关键字使用 Grimme D3 zero-damping，而不是 D3BJ。

`e_convergence` 和 `d_convergence` 是 SCF 收敛参数，不是几何优化的力或位移收敛阈值。当前使用 Psi4 默认优化收敛设置；最终力、位移、优化步数和能量属于输出及 QC 数据。

当 `optimization.enabled = false` 时，输入几何被复制为本次运行唯一的 `geometry/optimized.xyz`，两相直接共用该几何，不生成虚假的优化输入或成功记录。

## 5. 两相单点

- `single_point.method` 与优化方法分别配置，默认仍为 `M06-2X + GD3`。
- `single_point.method.basis` 默认 `def2-TZVP`，气相和溶剂相共用同一基组。
- `single_point.scf` 默认使用 `DF`、`e_convergence = 1e-10` 和 `d_convergence = 1e-8`。
- `single_point.solvent.name` 默认 `tol`，规范化为 `toluene`。
- 溶剂相使用 ddX：`model = pcm`、`radii_set = uff`；气相不添加 ddX 设置。
- 两相均读取同一 `geometry/optimized.xyz`，不分别优化、旋转、平移或改变原子顺序。
- `single_point.properties = ["dipole"]` 时，从 QCSchema `AtomicResult` 提取 `scf_dipole_moment`。

每相固定保存 QCSchema `.msgpack` 结果和原始 Psi4 `single_point.out`。QC 记录单点状态、能量（Eh）、偶极矩（a.u.）及产物相对路径；能量非有限数、计算失败或缺少请求的偶极矩时阻止成功输出。

## 6. 两阶段 RESP

| 字段 | 默认值 |
|---|---|
| `resp.grid.vdw_point_density` | `15.0 points/Angstrom^2` |
| `resp.restraint_height_stage_1` | `0.0005` |
| `resp.restraint_height_stage_2` | `0.001` |
| `resp.charge_constraints.symmetric_atoms_are_equivalent` | `false` |
| `resp.charge_constraints.symmetric_methyls` | `true` |
| `resp.charge_constraints.symmetric_methylenes` | `true` |

气相和溶剂相分别在 `resp/gas/` 和 `resp/solvent/` 下运行，保存 PsiRESP 驱动日志、单点结果、两阶段电荷、最终 `.chg` 和 `charges.json`。

PsiRESP 0.4.2 在首次生成单点输入后会退出并要求运行 `run_single_point.sh`。工作流只在该脚本确实存在时执行它，再续跑同一 PsiRESP 作业；脚本失败、单点失败或重试后仍无电荷均按失败处理，不跳过 QM 阶段。

每相检查 Stage 1 和 Stage 2 均已执行，记录 `charge_difference` 和 `convergence_tolerance`。未收敛、原子数不符、元素顺序不符、电荷非有限数或电荷和超出容差时，不生成成功的最终 RESP2 结果。

## 7. RESP2 平均与残差均摊

`resp2.delta` 默认 `0.5`：

```text
q_resp2_raw[i] = (1 - delta) * q_gas[i] + delta * q_solvent[i]
```

当前 `resp2.neutralize` 固定为 `true`，始终执行最终残差均摊：

```text
raw_residual = sum(q_resp2_raw) - 0
correction_per_atom = raw_residual / n_atoms
q_resp2_final[i] = q_resp2_raw[i] - correction_per_atom
```

- 不根据 `raw_residual` 大小设置质量失败阈值。
- 必须保留 `q_gas`、`q_solvent`、`q_resp2_raw` 和 `q_resp2_final`。
- CSV 和 JSON 均报告 `raw_residual`、`correction_per_atom` 和 `final_total_charge`。
- 均摊后总电荷必须在 `resp2.charge_tolerance` 内等于零，默认容差为 `1e-4 e`。
- 均摊不回写或覆盖两相原始 RESP 电荷。

## 8. 资源、产物与执行

- `resources.threads` 是正整数，`resources.memory_gb` 是以 GB 计的正数。
- CPU affinity、cpuset、容器参数和远程调度信息由运行环境指定，不属于通用作业输入。
- 每次运行使用不存在或为空的独立 `output.directory`，框架不删除或覆盖已有计算目录。
- 默认产物为 `charges/resp2.csv`、`charges/resp2.json`、`qc/qc.json` 和 `qc/qc.md`，路径可在 `output` 中设置。
- 最终 CSV 至少包含 `atom_index,element,x,y,z,q_gas,q_solvent,q_resp2_raw,q_resp2_final`。

运行命令：

```bash
python -m AutoPoly.resp2_calc.qm_cli --job resp2_job.json
```

成功摘要报告原子数、最终总电荷、均摊前残差、每原子均摊量和输出目录。失败时保留已产生的输入、日志及失败 QC，并返回非零退出码。
