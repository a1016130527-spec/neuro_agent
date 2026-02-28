# 阶段级合同测试实现报告

## 1. 目标
建立“步骤级输入/输出合同”测试，验证已实现功能在执行阶段的参数传递、上下文链接、事件流与产出结构是否符合约定。

## 2. 覆盖策略

### 2.1 Mock 合同测试（默认 CI 跑）
文件：`tests/unit/test_stage_contracts_all_steps.py`

- 覆盖动作集合（20 个）
  - inspect_data
  - preprocess_standardize_space
  - parcellate_and_extract
  - calculate_lateralization
  - generate_report
  - load_connectivity_matrix
  - threshold_matrix
  - compute_graph_metrics
  - build_static_connectivity_matrix
  - auto_annotate_static_map
  - region_functional_enrichment
  - region_gene_enrichment
  - fc_functional_enrichment
  - gene_expression_map
  - gene_expression_decoding
  - receptor_gene_colocalization
  - parcellate_brain
  - build_connectivity_matrix
  - aal_find_lr_ids
  - build_aal_roi_mask_nifti

- 合同断言点
  - 每个动作均能被 `executer_agent` 调度执行。
  - 每步输出都写入 `output_var`，在最终 `final_results` 可见。
  - `preprocess_standardize_space` 必须产生 `ants_progress` 与 `mni_update` 事件。
  - `calculate_lateralization` / `auto_annotate_static_map` 必须产生 `roi_update` 事件。
  - `generate_report` 必须收到 `_context`、`_trace_log`、`_run_start_ts`。
  - 多步 pipeline 中，后续步骤能正确引用前一步输出（数据链接合同）。

- 完整性约束
  - 从 `app/core/toolbox.py` AST 读取所有 public method（非 `_` 开头），
    断言都被纳入动作合同集合。

### 2.2 Real 合同测试（可选，`integration_real`）
文件：`tests/integration_real/test_real_stage_contracts.py`

- `test_real_stage_contract_static_pipeline_minimal`
  - 用真实 NIfTI 构造输入。
  - 验证 `inspect_data` 的输出结构。
  - 验证 `parcellate_and_extract` 的真实调用合同：可产出输出文件或结构化结果。
  - 若环境缺少外部依赖（如 atlas/工具），按 `skip` 处理，不误报为功能错误。

- `test_real_stage_contract_planner_finish_event`
  - 验证 `planner_agent` 在真实环境下至少返回 `planner_finish` 或 `error` 终止事件，确保事件合同闭环。

## 3. CI 接入方式
文件：`scripts/ci.sh`

- 默认运行 `not integration_real`。
- 覆盖门禁按模块执行：
  - `app.api.routes:95`
  - `app.agents.executer:35`（当前基线）
  - `app.agents.planner:17`（当前基线）
- `RUN_REAL_INTEGRATION=1` 时额外执行 `integration_real` 契约测试。

## 4. 已知限制
- 当前 `executer/planner` 距离 95% 仍有较大缺口，已采用基线门禁防止阻塞开发。
- Real 合同测试受运行环境影响（模型服务、atlas 数据、外部命令），所以对环境不可达场景做了 `skip`。
- 该阶段重点是“步骤合同正确性”，不是统计结果生物学正确性（后者需 golden dataset + 数值基准测试）。

## 5. 如何执行

- 默认（mock 合同 + 路由/单测）：
  - `scripts/ci.sh`

- 包含 real 合同测试：
  - `RUN_REAL_INTEGRATION=1 scripts/ci.sh`

- 单独跑阶段合同：
  - `pytest tests/unit/test_stage_contracts_all_steps.py -vv`
  - `pytest -m integration_real tests/integration_real/test_real_stage_contracts.py -vv`
