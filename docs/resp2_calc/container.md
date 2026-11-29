# RESP2 容器化计算环境交接文档

日期：2026-11-29
交付范围：`AutoPoly/resp2_calc` 子模块的容器化 QM 计算环境（Psi4 + PsiRESP 链）

## 1. 定位与现状

`resp2_calc` 的 `workflow.py` / `models.py` / `io.py` / `cli.py` 保留
**RESP2 两相电荷的后处理**（读 .chg → 校验 → δ 加权平均）。新增的
`job.py` / `geometry.py` / `qm_workflow.py` / `qm_cli.py` 提供由严格
`resp2_job.json` 驱动的 Psi4 优化、两相单点、PsiRESP 两阶段拟合和 RESP2 输出。

QM+RESP 使用全开源的 "Psi4 + PsiRESP" 链（已在 cis-PI 三聚体上完成双引擎
数值验证，见 §5），全部版本钉版打包为容器镜像，可在任意装有 Docker 或
Singularity/Apptainer 的机器上运行。

本目录新增文件均为**新增**，未改动任何已有代码、文档与配置。

## 2. 交付清单

```
AutoPoly/resp2_calc/
├── container/
│   ├── Dockerfile              # 镜像构建文件（micromamba + explicit spec）
│   ├── resp2_explicit.txt      # 229 个 conda 包的 build-hash 锁定规格
│   ├── resp2_1.1.tar.gz        # 镜像压缩包（965 MB，docker save | gzip）
│   ├── smoke.sh                # 冒烟自检脚本（版本/能量/全流程）
│   ├── smoke.slurm             # SLURM 提交模板（SCUT_HPC1 已验证）
│   └── .gitignore              # 排除 tar.gz / sif / scr / 运行产物
└── scripts/
    └── run_tier1.py            # 已验证的 PsiRESP 两相 RESP2 驱动（参考实现）
```

SHA-256（校验用）：

| 文件 | SHA-256 |
|---|---|
| resp2_1.1.tar.gz | 18cad7448e7094a80e95c2e629eb06b69b45ad66f3a8b5c345626b38e81a8f80 |
| Dockerfile | f07c7caa9c8c41e1f62f3b7969170b9c65cc705834d30c433a0da40c500bfd41 |
| resp2_explicit.txt | dc06b50c3ca021d763760fd4854c21cfa1c70eb2fb9f89a65a5b728e08acd98a |
| smoke.sh | c10b2d2392af97a8cfcf46435e550ed7f3f3bdf566ba30558bb2fa8c312f8e7f |
| smoke.slurm | aa30d236f8242fe795597462f8052a481415d71459d69165c625cefa9e0c826f |
| run_tier1.py | bc97d23c78b5feb5563aee7f6e911b65f0ad07dbfdc2177b6a9f51f86970a56d |

`resp2_1.1.tar.gz` 体积大且可由 Dockerfile + spec 重建，已被 `.gitignore`
排除，**不要提交进 git**；共享时用 scp/网盘分发文件本身即可。

## 3. 环境内容

镜像 `resp2:1.1`（约 4.3 GB，linux-64）内含 conda-forge 环境：

- psi4 1.9.1（HF/DFT/MP2 等 3063 个注册方法，543 个内置基组）
- psiresp 0.4.2（RESP/RESP2 两阶段拟合）
- rdkit 2022.09.4、pydantic 1.10.21（psiresp 兼容性钉版，勿升级）
- pyddx 0.6.0（ddX 隐式溶剂：lpb/pcm/cosmo，184 种命名溶剂）
- pcmsolver 1.2.3（备选，柔性链上 GePol 空穴不稳定，不推荐）
- simple-dftd3 1.1.0、qcengine / qcelemental、libint 2.9.0

关键钉版：`python=3.9`、`libint=2.9.0`（2.13/2.14 在 psi4 1.9.1 上段错误）、
`rdkit<2023`、`pydantic<2`。重建环境必须沿用 `resp2_explicit.txt`。

## 4. 使用方法

### 4.1 Docker（工作站/服务器）

```bash
# 载入镜像（或自行 docker build）
docker load -i resp2_1.1.tar.gz

# 运行（以宿主用户身份，绑定核段，挂载工作目录）
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e LOGNAME=$USER \
  --cpuset-cpus=0-11 -v $PWD:/work resp2:1.1 /work/smoke.sh
```

注意三个容器特有的坑（均已踩过并固化进 smoke.sh）：

1. `PSI_SCRATCH` 指向的目录必须预先存在，psi4 不会自动创建；
2. `--user uid:gid` 运行时必须传 `-e LOGNAME=<用户名>`，否则 qcengine
   的 `getpass.getuser()` 崩溃；
3. 输出目录要以可写方式挂载，容器内 uid 与宿主不同会写不进去。

JSON 作业入口：

```bash
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e LOGNAME=$USER \
  -e PYTHONPATH=/repo -e PSI_SCRATCH=/work/scr \
  --cpuset-cpus=0-11 \
  -v /path/to/AutoPoly:/repo:ro -v $PWD:/work \
  resp2:1.1 "cd /work && python -m AutoPoly.resp2_calc.qm_cli --job resp2_job.json"
```

输入字段见 `docs/resp2_calc/resp2_job.md`。每次运行使用不存在或为空的独立输出目录；
框架不会删除或覆盖已有计算目录。

### 4.2 Singularity / Apptainer（HPC 集群，已验证 SCUT_HPC1）

```bash
module load singularity/3.7.1
singularity build resp2.sif docker-archive://resp2_1.1.tar.gz
singularity exec --bind $PWD:/work resp2.sif /work/smoke.sh
```

- Singularity 无需 root、无需 LOGNAME 补丁，sif 单文件拷贝即走；
- **注意**：Singularity 会把宿主 /tmp 绑进容器，镜像内的 scratch 路径
  会被覆盖——smoke.sh 已改为在挂载目录内建 `scr/`，正式脚本沿用同一做法；
- SLURM 提交参考 `smoke.slurm`（cpuXeon6458，单节点 8 核，qos=normal，
  作业 2159478 已于 2026-11-27 验证通过）。

### 4.3 冒烟自检（部署后必跑）

```bash
/work/smoke.sh   # 需要同目录有 water_ddx.in / monomer_m062x.in / SP_gas.fchk / run_tier1.py
```

预期输出基准值（能量单位 Eh，跨机器差 ≤1e-9 属正常 CPU 噪声）：

| 检查项 | 期望值 |
|---|---|
| psi4 / psiresp / rdkit / pyddx 版本 | 1.9.1 / 0.4.2 / 2022.09.4 / 0.6.0 |
| 水 M06-2X+ddX(toluene)/def2-TZVP | −76.42968807 |
| 单体 C5H10 M06-2X/def2-TZVP | −196.50431623 |
| RESP2 冒烟（hf/sto-3g，41 原子） | Σq ≈ 0（<1e-12） |

冒烟输入文件已归档在 `container/testdata/`（water_ddx.in、
monomer_m062x.in、SP_gas.fchk）。用法：把 testdata 与 smoke.sh、
scripts/run_tier1.py 拷到同一工作目录后执行 §4 的运行命令即可。

## 5. 科学验证摘要（2026-11-26 完成）

cis-PI 三聚体（C15H26，41 原子）上 Psi4+PsiRESP 对照 Gaussian+Multiwfn
的 RESP2(δ=0.5) 电荷：

| 指标 | B3LYP-D3BJ/def2-TZVP | M06-2X-D3/def2-TZVP |
|---|---|---|
| mean \|Δq\| | 0.023 e | 0.021 e |
| RMS Δq | 0.033 e | 0.032 e |
| max \|Δq\| | 0.123 e | 0.131 e |

两级别的最大偏差均在同一个深埋 sp² 碳（ESP 拟合固有病态，与引擎无关）。
**结论：平替成立。**

必须固化的计算约束（run_tier1.py 已内置）：

1. 格点密度 ≥15 点/Å²（psiresp 默认 1.0 严重欠定，电荷系统性萎缩）；
2. 等效约束：CH₂/CH₃ 内 H 等效、对称重原子不等效；
3. Minnesota 泛函显式 `e_convergence=1e-10 / d_convergence=1e-8`；
4. 溶剂用 ddX（`ddx_model=pcm, ddx_solvent=toluene, ddx_radii_set=uff`）；
5. 拟合阶段 `OMP_NUM_THREADS=1`（防 fork+BLAS 死锁）；
6. **跨引擎/跨阶段传几何必须先校验坐标一致性**（Tier 2 曾因此踩坑：
   误用优化前初始坐标与优化终态坐标对比，距离矩阵 RMS 差 1.23 Å）。

## 6. 许可

镜像内全部为开源组件，可自由再分发：psi4（LGPL-3.0+BSD+MIT）、
psiresp（LGPLv3）、pyddx（LGPLv3）、pcmsolver（LGPL-3.0）、
simple-dftd3（LGPL-3.0-or-later）、libint（LGPL-3.0）、
rdkit / qcengine / qcelemental / gau2grid（BSD-3）、pydantic（MIT）、
numpy / scipy（BSD-3）、msgpack（Apache-2.0）。
均未修改上游源码；AutoPoly 以 import/调用方式使用，无开源义务。
被平替的 Gaussian（商业专有）与 Multiwfn（非 OSI，学术免费、
再分发受限）不在镜像内，也不可打入镜像。

## 7. 后续工作建议

1. 将 `scripts/run_tier1.py` 重构为 `resp2_calc` 的正式 API（遵循
   `workflow.py` 的 models/io/workflow 分层与 Google-style docstring），
   并补 `tests/unit/resp2_calc/`；
2. 接入几何一致性校验（坐标哈希 / 距离矩阵 RMS）作为 pipeline 契约；
3. 聚合物 chgconst 约束拟合与角色传递（独立阶段，未实现前不得宣称支持）；
4. 镜像若需更新，改 Dockerfile/spec 后递增 tag 重建并重新冒烟，
   不要在运行中的镜像里热改环境。
