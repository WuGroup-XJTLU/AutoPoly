# RESP2 calculation feature

## 开发边界

- 所有开发在 `feature/resp2_calc` 分支进行，基线分支为 `v2.0`。
- 仅允许新增 RESP2 功能相关文件，不修改或删除已有代码、文档、配置、测试及已有 `AGENTS.md`。
- 不修改 `AutoPoly/__init__.py`、`mkdocs.yml`、`pyproject.toml`、`setup.py` 和现有模块入口。
- 现有功能仅通过公开 API 调用，不修改原函数签名和默认行为。
- 不使用 monkey patch，不让现有 `core` 模块反向依赖本功能。
- 如必须修改现有文件才能完成集成，先停止并说明原因，不直接修改。

## 命名与文档

- 文件名、目录名、变量名、函数名和类名使用 English。
- 变量和函数使用 `snake_case`，类使用 `PascalCase`，常量使用 `UPPER_SNAKE_CASE`。
- 文档和必要说明以中文为主，专业术语及缩写保留 English，例如 RESP2、GAFF2、charge fitting。
- 新文档放在 `docs/resp2_calc/`，不修改原有文档和导航。
- 新代码遵循根目录 `AGENTS.md` 的 Python 兼容性、安全和测试要求。

## 科学计算约束

- 显式记录并检查真实净电荷，不默认所有体系都是中性体系。
- 两相原子数、元素、顺序和坐标必须一致；RESP2 默认逐原子进行 `0.5/0.5` 平均。
- 保留气相、溶剂相和 RESP2 原始值，不用自动中和掩盖上游拟合错误。
- 聚合物 `chgconst`、角色传递和 GAFF2 拓扑生成属于后续独立阶段，未完成前不得宣称已支持。
- 不自动提交 Gaussian、Multiwfn 或其他远程计算作业。

## 验证

- 单元测试放在 `tests/unit/resp2_calc/`，使用临时目录，不写入源码目录。
- 至少运行 `pytest tests/unit/resp2_calc` 和真实 CLI 冒烟测试。
- 提交前检查 `git diff --name-status v2.0...HEAD` 与 `git status --short`，确认没有修改允许范围之外的已有文件。
