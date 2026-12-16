# 文档索引

更新于2026年12月16日。仓库主入口见[README](../README.md)。

## 当前工作

| 内容 | 入口 |
|---|---|
| 论文工作稿 | [中文稿](../paper/current/中文论文_六维路径重建与负荷评价.docx)、[英文稿](../paper/current/English_Manuscript_Pose_Paths_and_Endpoint_Loads.docx)、[来源和复算](../paper/current/README.md) |
| 现场日历与方案 | [实验规划](../paper/current/experiment_plan.md)、[试次登记空表](../paper/current/trial_log_template.csv) |
| 研究目标、进展与排期 | [当前工作流](CURRENT_WORKFLOW.md) |
| 形状与节奏联合优化 | [开发设计](JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md) |
| 实验室每次操作与回传 | [现场总手册](NEXT_LAB_OPERATIONS.md) |
| 代码与保留依赖 | [代码地图](CODE_MAP.md) |
| 已有真实结果与失败 | [结果索引](RESULTS_INDEX.md) |

最新6D路径已经录制并轻修，见[11月29日复核](lab/DRAG_PATH_REVIEW_2026-11-29.md)。尚无该路径的时间律或自动执行；论文的新联合方案也未接入旧学习器。

## 现场专题

- [拖动采空间路径](DRAG_PATH_CAPTURE_WORKFLOW.md)：手动结束，只读记录完整位置与朝向。
- [工具与坐标读取](ROBOT_SETUP_READBACK_WORKFLOW.md)、[珞石工具/TCP与负载](ROKAE_TOOL_SETUP_WORKFLOW.md)：前者为只读诊断，后者说明实际设置与辨识边界。
- [膝伸直侧限位](KNEE_EXTENSION_LIMIT_WORKFLOW.md)：厂家步骤、保存分组及原文页图；旧数值不是当前阈值。
- [带腿参考与联合观测](REFERENCE_AND_COMBINED_CAPTURE_PLAN.md)：安装、主动/被动协议、几何、采集与执行分别验收。
- [SDK与诊断运行](REAL_ROBOT_RUNBOOK.md)：设备接口、停止、空载诊断与旧入口范围。
- [静态几何备用路线](RIGID_LEG_GEOMETRY_WORKFLOW.md)：拖动不可用时的建模信息，不是任意XYZ带腿运动入口。

## 结果及历史实现

当前日期化数据保留在`results/manual_lab/`；[结果索引](RESULTS_INDEX.md)连接原始目录及`docs/lab/`复核。早期真实/失败/诊断记录见[data归档](../data/README.md)。

- [90秒旧空载流程](TAUGHT_TRAJECTORY_WORKFLOW.md)、[90秒设计](CONTINUOUS_90S_WORKFLOW.md)、[70秒历史](TAUGHT_70S_REVIEW.md)：旧示教位置派生、固定朝向，仅适用对应空载验证。
- [旧解析TCP学习接口](TCP_FORCE_EXPERIMENT.md)、[原六参数离线对照](PASSIVE_TRAINING.md)：保留实现和复现边界，不是新联合优化已部署。
- [历史方案与删除映射](HISTORY.md)、[历史测试汇总](validation/README.md)：原文与旧报告可从清理前Git提交恢复。
- [分支来源](BRANCH_INTEGRATION_2026-11-14.md)：2026年11月14日整合时的事实，不作为当前状态。

记录模板：[实验记录](templates/LAB_RECORD_TEMPLATE.md)、[刚性连接](templates/RIGID_SHANK_SETUP_RECORD.md)、[带腿示教](templates/ACTIVE_LEG_TEACHING_RECORD.md)。厂家资料和实际实验记录不因旧操作说明合并而改写。
