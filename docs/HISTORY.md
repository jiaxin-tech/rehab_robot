# 历史方案与清理来源索引

更新：2026-11-30。当前入口只保留仍适用的操作、实现边界和研究计划；旧长文、重复初稿及累计测试报告由Git保留，不在工作树中同时展示多套“当前流程”。本页说明旧路径去了哪里，不将历史命令恢复为现场操作。

## 从哪个版本查看原文

本轮清理前的完整版本为提交 `c74eb7ab`，分支 `paper-personalized-load`，仓库 `https://github.com/jiaxin-tech/rehab_robot`。旧文可用 `git show c74eb7ab:仓库相对路径` 查看，或在Git历史中按该提交和原路径打开。该操作只读，不需要切换工作区或覆盖当前文件。

## 已合并的文档

| 旧路径（均位于docs） | 当前承接内容 | 移除原因 |
|---|---|---|
| `EXPERIMENT.md` | [操作总手册](NEXT_LAB_OPERATIONS.md)、[SDK运行](REAL_ROBOT_RUNBOOK.md) | 安装/接口总览重复 |
| `INDEPENDENT_TCP_EXPERIMENT.md` | [解析TCP实现参考](TCP_FORCE_EXPERIMENT.md) | 仅指向旧正式入口，现改为实现边界 |
| `FORCE_DRIVEN_DESIGN_REVIEW.md` | [当前研究](CURRENT_WORKFLOW.md)、[解析TCP实现参考](TCP_FORCE_EXPERIMENT.md) | 方法取舍已确定，旧“正式主线”措辞过期 |
| `PAPER_ARCHITECTURE.md` | [当前研究](CURRENT_WORKFLOW.md)、[联合设计](JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md) | 已有新联合优化论文，旧章节/时间候选混杂 |
| `PAPER_CODE_AUDIT.md` | [当前研究](CURRENT_WORKFLOW.md)、[结果索引](RESULTS_INDEX.md) | 固定日期测试计数与旧快照不代表当前代码 |
| `EMPTY_LOAD_LAB_CHECKLIST.md` | [SDK运行](REAL_ROBOT_RUNBOOK.md)、[90秒空载](TAUGHT_TRAJECTORY_WORKFLOW.md) | 原24秒候选、旧参数和“尚未提交”调试状态过期 |
| `MANUAL_LAB_COMMANDS_2026-11-14.md` | [操作总手册](NEXT_LAB_OPERATIONS.md)、日期假腿报告 | 旧诊断与Git回传命令重复 |
| `DRAG_TEACHING_WORKFLOW.md` | [手动结束采路径](DRAG_PATH_CAPTURE_WORKFLOW.md)、[旧示教报告](lab/TAUGHT_TRAJECTORY_REVIEW_2026-11-15.md) | 定时录制被无预设时长入口取代，旧处理保留来源 |
| `ACTIVE_LEG_TEACHING_WORKFLOW.md` | [带腿参考计划](REFERENCE_AND_COMBINED_CAPTURE_PLAN.md) | 旧定时示教和控制边界合并 |
| `LOADED_DIAGNOSTIC_WORKFLOW.md` | [带腿参考计划](REFERENCE_AND_COMBINED_CAPTURE_PLAN.md) | 静止采集已完成，重复步骤和暂停状态过期 |
| `MICRO_LIFT_10S_WORKFLOW.md` | [带腿参考计划](REFERENCE_AND_COMBINED_CAPTURE_PLAN.md) | 10cm标量参考不是可执行路径，重复静止命令已移除 |
| `KNEE_EXTENSION_LIMIT_WORKFLOW_HISTORY_2026-11-29.md` | [厂家当前流程](KNEE_EXTENSION_LIMIT_WORKFLOW.md)、[原始越界记录](lab/KNEE_LIMIT_BREACH_2026-11-28.md) | 旧全文副本由Git保留，避免与当前流程并列 |

`CURRENT_WORKFLOW.md`、`NEXT_LAB_OPERATIONS.md`、`REAL_ROBOT_RUNBOOK.md`、`TCP_FORCE_EXPERIMENT.md`与 `REFERENCE_AND_COMBINED_CAPTURE_PLAN.md` 已重写为当前单一入口，旧全文同样可在 `c74eb7ab` 查阅。厂家限位原文、图像、实际参数记录与日期实验报告保留，不改写历史发生的事实。

## 论文与软件报告

当前论文集中在 `paper/current/`。旧第一稿 `paper/draft_20261130/` 及算法第二稿原路径 `paper/draft_20261130_v2/` 可在清理前提交查看；第一稿过窄的“仅节奏”研究范围已由形状与节奏联合设计替代。

2026年12月16日更新了中英文论文与现场计划。此前单份算法稿、两张旧裁图和验证记录保留在提交 `40aabc55` 的 `paper/current/`。原始数据和实测图仍保存在各会话目录中。

固定的 `PAPER_EVIDENCE_SNAPSHOT.json` 及旧生成脚本不再作为现行证据；旧累计JUnit XML只表示当时离线软件检查，不是物理结果。测试历史计数另存[历史测试汇总](validation/historical_test_runs.csv)，当前测试应直接按 `pytest-core.ini` 重跑，不能把历史累计数相加当新增能力。

日期开发记录 `docs/validation/DRAG_PATH_CAPTURE_2026-11-28.md`、`ROBOT_SETUP_READBACK_2026-11-28.md` 与 `docs/lab/` 的观察、故障和结果核验原文保留。它们的“当时状态”不自动成为当前状态。

## 旧实验会话归档

早期非 `manual_lab` 展开会话合并到[旧会话归档](../data/legacy_lab_sessions_20261130.zip)，逐文件来源与哈希记录在[配套manifest](../data/legacy_lab_sessions_20261130_manifest.json)，读取方法见[数据说明](../data/README.md)。旧日期报告中的 `results/empty_load_*`、`observe_*`、`rt_link_*` 等路径按归档内原相对路径理解，不代表删除了失败证据。

`results/manual_lab/` 下的现场记录、完整原始CSV、失败日志、计划、几何来源与论文引用位置保留。测试临时产物、缓存和一次性运行脚本不作为论文证据；清理它们不能改变原始实验结论。

## 本次清理验证

740个历史数据文件从112168428字节合并为31780185字节ZIP，逐文件哈希一致；原六文件子归档全部包含且字节相同，合并后移除重复子集。旧`results/empty_load_022/run_hold_diagnostic.py`为无调用的一次性运动诊断脚本，删除脚本，保留其会话数据。旧审计工具`scripts/audit_paper_evidence.py`因固定来源清单与当前功能脱节而删除。

清掉10329个本地生成测试文件及根`.pytest_cache`，共约121MiB；没有清空包含参考数据和排版依赖的`.cache`。31个测试文件均有有效覆盖，未发现重复体，保留并统一发现；882项离线回归全部通过，详见[验证记录](validation/README.md)。

已核验所有当前Markdown本地链接。`docs/lab/`仅更新指向已合并说明和测试索引的导航链接，实验事实、原始数据和结果数值未改；`results/manual_lab/`无内容改动。论文最新正文、Word及图像迁移到`paper/current/`时保留原字节。
