# 六维路径重建、末端负荷与工况适配

更新于 2026 年 12 月 16 日。中文和英文是同一研究的两个工作稿，均未署名、未套用特定期刊模板。几何和采集结果已复算。带腿运动的减载与个体化收益还需实验。上一版算法文稿和原裁图可在 Git 提交 `40aabc55` 的本目录找到。

| 用途 | Word | 可编辑源文件 |
|---|---|---|
| 中文论文 | [单臂辅助下肢运动的六维路径重建与负荷评价](中文论文_六维路径重建与负荷评价.docx) | [中文正文](manuscript.md) |
| English manuscript | [Reconstructing Pose Paths and Assessing Endpoint Loads in Robot-Assisted Leg Motion](English_Manuscript_Pose_Paths_and_Endpoint_Loads.docx) | [English text](manuscript_en.md) |
| 实验规划 | [原实验设计 Word](后续实验规划_至20270115.docx) | [1 月分工与交接](next_visit.md)、[原实验方案](experiment_plan.md)、[试次登记 CSV](trial_log_template.csv) |

**12 月 31 日补充**　操作者确认两次示教均刚性连接假腿，计划完成相同动作与幅度。按各自起点计算，抬升差为 87.33 mm。见[手拖误差的影响与采集任务表](demo_sensitivity.md)、[实测与模拟分项结果](demo_sensitivity.json)及[离线复现](demo_sensitivity.py)。该补充未改动原始记录或论文快照。

## 本轮审查后优先改什么

1. **先核实几何可比性。** 两次拖动的起点相差 22.60 mm 和 10.44°，最高点相差 88.00 mm。按相同任务重录或验收 A、B。不要直接把 D1、D2 当作两种个体或同任务组。
2. **统一预算，按路径选平滑强度。** 两条路径均比较 0、1、10、100。预算内最低粗糙度分别对应强度 1、10。调整只发生在建立参考时。之后冻结同一模板的几何、锚点和哈希。
3. **优先补齐同步和受力证据。** U 的 Z 分量占误差平方和 85.79%，可优先检查竖直分量及调度关系。S 仅有机器人数据。J 未采满。新试次要求完整覆盖、同一作用点、工具和偏置核验、实际派发及正常退出。
4. **减少实机搜索次数。** 先用两形状和三节奏的小目录做直接选择。三个阶段等权时间分数为拟定主指标，进度分数、整轮 RMS、原单位分量与峰值同时保留。用新轮次比较公共、本地和另一工况的推荐。未独立确认的单因素比较只作筛选描述。
5. **将个性化限定到可测条件。** 两种工况若选中同一方案，应报告共同偏好。没有同步动态负荷时只报告方法与采集证据。原计划中的双臂、视觉触觉融合、人体评分和在线形变不属于本次实证范围。

## 数值与文件对应

| 编号 | 原始来源 | 用途 |
|---|---|---|
| D1 | [较早示教](../../results/manual_lab/drag_path_20261128T135658Z_0cb046a3/recording_manifest.json) | 本次从原始 CSV 重新提取 2,629 点 |
| D2 | [较新示教](../../results/manual_lab/drag_path_20261128T140341Z_48e389b6/recording_manifest.json)、[11 月 29 日轻修](../../results/manual_lab/20261129_drag_path_polished_v1/summary.json) | 2,502 点，4,008 个导出位姿。核对保存的几何节点及误差 |
| U | [旧 90 秒几何](../../results/manual_lab/20261115_continuous_90s_v1/geometry.json)、[实测审核](../../results/manual_lab/20261122_143700/continuous_empty_01/review_20261122/review.json) | 11 月 15 日示教位置派生，固定朝向空载，无法获得有效全轮负荷 |
| S | [连接静止复核](../../results/manual_lab/20261122_183143/connected_static_before_lift_10cm/review_20261122/review.json) | 独立静止读数，未验证接触力标定 |
| J | [假腿超时](../../docs/lab/LEG_CAPTURE_FAILURE_2026-11-22.md) | 假腿独立复测依据 |
| 数值对照 | [复算与逐文件校验值](results.json) | 解析负荷函数使用 D2 的阶段标记，未给实机分配节奏 |

[离线分析](reanalyse.py)仅从已有记录读取几何与测量。时间律和分阶段统计未接入机器人控制。旧[学习器](../../scripts/tcp_force_training.py)仍只支持解析往返。新形状库、变朝向自动执行和关节保护必须独立验收。详见[当前工作流](../../docs/CURRENT_WORKFLOW.md)及[实际操作](../../docs/NEXT_LAB_OPERATIONS.md)。

## 离线复现

在仓库根目录用项目 Python 运行，输出到本地缓存。测试使用 NumPy、SciPy、pandas 和 Matplotlib。中文绘图使用微软雅黑或兼容中文字体。

```powershell
& .\.venv\Scripts\python.exe -X utf8 paper/current/reanalyse.py --out .cache/paper_check
& .\.venv\Scripts\python.exe -m pytest -c pytest-core.ini -q tests/test_paper_phase_metrics.py tests/test_polish_drag_path.py
```

[排版入口](build_docx.py)读取两份正文、规划和语言对应的图，使用 python-docx、lxml、latex2mathml 与 Microsoft Office 的 MML2OMML.XSL。建议用单独文档环境运行并指定 `--out .cache/word_check`，以免覆盖手工编辑的 Word。表中数字是冻结的研究快照，新数据需先复核再同步更新两份 Markdown 和 Word。[验证记录](draft_validation.json)保存本版文件校验值与未验证事项。
