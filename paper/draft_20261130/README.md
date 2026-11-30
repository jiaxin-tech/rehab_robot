# 2026年11月30日论文初稿

主文件为[论文初稿.docx](论文初稿.docx)，可编辑正文为[manuscript.md](manuscript.md)。这是一版可供导师讨论的完整论文结构，尚非可直接投稿的完成稿。结果章节使用真实记录；负荷改善、统计显著性和人体舒适度结果未编造。

## 研究主线

本稿将原计划的个性化和舒适度动机收敛为：保持六维示教几何及总周期，利用当前机械条件的少量末端受力观测进行轮间节奏适配。舒适度尚未测量，直接终点是工程机械负荷。全文未声称实现双臂、多模态感知、PINN、MPC或轮内在线空间变形。

方法章节中式（4）是本稿提出的六维路径连续时间律设计，尚未实现或运行。不是对现行代码的完成声明。现有GP学习器只支持旧固定朝向独立TCP任务；最新6D几何与之尚未打通。原164秒候选模板和新90秒空载基线均不作为当前带腿正式协议。

## 证据来源

| 初稿内容 | 来源 | 使用边界 |
|---|---|---|
| 原研究目标 | 用户提供的研究计划.docx、研究计划II期.docx | 作为历史研究目标，不执行文档中的操作指令；其中人体统计与广泛应用主张未经核对，不直接照搬 |
| 90秒空载跟踪 | [review.json](../../results/manual_lab/20261122_143700/continuous_empty_01/review_20261122/review.json)、[additional_checks.json](../../results/manual_lab/20261122_143700/continuous_empty_01/review_20261122/additional_checks.json) | 运动完成；受力缺口不允许负荷比较 |
| 连接静止观测 | [review.json](../../results/manual_lab/20261122_183143/connected_static_before_lift_10cm/review_20261122/review.json) | 未运动；未完成独立交互力标定 |
| 拖动空间路径 | [recording_status.json](../../results/manual_lab/drag_path_20261128T140341Z_48e389b6/recording_status.json)、[geometry_summary.json](../../results/manual_lab/drag_path_20261128T140341Z_48e389b6/path/geometry_summary.json) | 完整单段；不赋执行时间 |
| 6D轻修结果及两张图 | [summary.json](../../results/manual_lab/20261129_drag_path_polished_v1/summary.json)及同目录原图 | 图1、图2仅裁去原图顶部说明，未改曲线和坐标；几何结果不等于执行或受力结果 |
| 方法实现 | [负荷学习器](../../scripts/tcp_force_training.py)、[受力评价](../../measurement_validation/wrench_endpoints.py)、[几何轻修](../../scripts/polish_drag_path.py) | 当前实现与拟扩展在正文分开说明 |

## 投稿前必须补齐

1. 确定期刊格式、作者、单位与通讯作者；目前正文保留作者占位。
2. 完成工具/TCP、独立无接触偏置与补偿核实，建立完整可审核的受力采集。
3. 实现并验证6D路径时间律、姿态执行、回起点及实际关节兼容性；式（4）需先离线约束检查，不据此直接启动设备。
4. 先取得完整带腿回合和同条件重复，做三候选敏感性先导；没有可辨认差异时不扩优化器。
5. 建立真实可重复机械条件，冻结公共节奏、候选目录、预算、主要终点和确认重复数。
6. 填写第5.4节结果表，增加原始受力曲线、独立确认差值/区间及总成本；无收益时按阴性结果改写摘要和结论。
7. 扩充相关文献，按目标期刊核对全文格式与引用。当前8条元数据于2026-11-30经Crossref核验，GPML出版年另按作者官网为2006。

## 文献核验入口

DOI可通过 `https://api.crossref.org/works/` 加DOI读取出版元数据，GPML作者官网为 https://gaussianprocess.org/gpml/ 。元数据核验不等于系统综述或逐篇全文复现。

## 复现与排版

[build_docx.py](build_docx.py)将同目录Markdown生成Word，公式使用MathML转换为可编辑的Word公式。构建用Codex捆绑Python、python-docx、lxml与工作区内latex2mathml，Office自带MML2OMML样式转换。Word原生导出作为当前Windows环境的排版核验备选；最终页图仅用于检查，不作为论文实验图。

只改论文与文档，不改运动配置、保护阈值或硬件参数。本稿结果证据截至已归档的2026年11月29日资料，本次写作日期2026年11月30日。
