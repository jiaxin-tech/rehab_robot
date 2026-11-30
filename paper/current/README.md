# 论文算法修订版

本版响应“同时优化路径形状和快慢”，主文件为[Word算法修订版](论文初稿_算法修订版.docx)，[Markdown正文](manuscript.md)可继续编辑。这里是唯一工作稿目录；旧第一稿及第二稿原路径由Git提交`c74eb7ab`保留，恢复方式见[历史索引](../../docs/HISTORY.md)。

## 主要修改

论文改为“基于末端受力反馈的单臂下肢辅助运动路径与节奏个体化联合优化”。补充13组公式、完整轮间算法步骤及单因素对照。当前还不是可投稿的实证完成稿，联合方案需要实现和实验。

1. 明确“空载”是工况，参考来源分别为解析生成、旧示教位置形状派生重建、新完整6D示教。第5.1节90秒结果只对应第二种，不是最新6D路径回放。
2. 区分一次性参考轻修与训练时的形状修改。轻修参数固定在研究版本中，不让每轮隐含变化。
3. 近期联合变量为形状类别j、节奏θ₁和θ₂。形状来自逐条验收的6D模板库，时间来自明确二维平滑时钟；不是优化4008个离散点，也不把编号当连续距离。
4. 连续改形另列为机构约束路线，需可靠关节角、轴线和夹具TCP标定，以同一前向模型共同生成位置与朝向。不能由一条拖动记录推导任意可达形状。
5. 以时间平均负荷L_t为主终点，预声明报告进度平均L_ξ。减少高负荷姿态时间占比不等于同姿态受力下降；不同路径的归一进度也不等于相同关节姿态。
6. 新GP按形状分类、按二维节奏建模，每个形状有自己的参考基线，最后比较绝对负荷。增加公共联合、仅形状、仅节奏、简单联合及GP联合对照。

## 实现状态

| 模块 | 当前状态 | 后续工作 |
|---|---|---|
| 解析往返与90秒空载生成器 | 已有代码，来源不同 | 保留为原证据，不充当新带腿轨迹 |
| 完整6D采集与几何轻修 | 已有一条离线处理记录 | 明确收尾及共同任务，逐条验证 |
| 可训练形状库 | 尚未建立 | 先取得至少两条任务一致、可达且不同的形状 |
| 二维时钟及6D候选生成 | 本文提出，尚未实现 | 输出位姿、导数、阶段时间和约束审核 |
| 可变朝向实机执行 | 旧执行器仍固定朝向 | 独立实现并验收，不关闭现有阻止 |
| 三阶段及进度负荷指标 | 尚未实现；旧代码仅两分支时间RMS | 先离线验证积分、时钟映射和缺口处理 |
| 混合输入GP与联合账本 | 尚未实现；旧学习器仅independent_tcp | 新特征、新研究签名、每形状初始化 |
| 联合优化收益 | 没有物理结果 | 先做小型形状×节奏敏感性，再冻结正式比较 |

本次仅修改论文和算法设计，没有修改运动代码、保护阈值、驱动器参数或现有原始记录。新公式不表示已经可以下发设备。

## 接下来按什么顺序开发

先冻结共同任务与形状参数接口，解决最新开放端点及刚性连接的完整6D可执行性，再开发时钟、三阶段审核与双负荷指标。只有候选能完整执行且采集可靠，才接入联合训练器。模型训练放在最后不能颠倒，是因为原始负荷标签必须有稳定的生成参数及可比任务。

近期以“经验证的形状库内选择”为可完成主线。若必须连续生成新形状，则先做有效关节标定及机构模型校验，另行估算周期；不以逐XYZ改点或模板间插值绕过这个工作。

## 轨迹来源依据

| 内容 | 明确来源 |
|---|---|
| 非示教解析往返 | [independent_tcp_trajectory.py](../../control/independent_tcp_trajectory.py) |
| 非示教微动 | [realtime_link_diagnostic.py](../../control/realtime_link_diagnostic.py) |
| 10秒标量上抬 | [preview_micro_lift_reference.py](../../scripts/preview_micro_lift_reference.py) |
| 旧原始拖动 | [11月15日manifest](../../results/manual_lab/20261115_143705/drag_teach_01/recording_manifest.json) |
| 旧示教→分段固定朝向派生 | [design_taught_trajectory.py](../../scripts/design_taught_trajectory.py) |
| 旧分段几何→90秒连续曲线 | [continuous_taught_trajectory.py](../../control/continuous_taught_trajectory.py)、[geometry.json](../../results/manual_lab/20261115_continuous_90s_v1/geometry.json) |
| 90秒实际会话计划 | [tcp_plan.json](../../results/manual_lab/20261122_143700/continuous_empty_01/tcp_plan.json) |
| 90秒跟踪及缺口 | [review.json](../../results/manual_lab/20261122_143700/continuous_empty_01/review_20261122/review.json)、[additional_checks.json](../../results/manual_lab/20261122_143700/continuous_empty_01/review_20261122/additional_checks.json) |
| 新完整6D路径 | [geometry_summary.json](../../results/manual_lab/drag_path_20261128T140341Z_48e389b6/path/geometry_summary.json) |
| 新6D轻修数值及图 | [summary.json](../../results/manual_lab/20261129_drag_path_polished_v1/summary.json)及同目录原图 |

90秒源几何SHA为9f574601221e527095eeef628faa36d93a139b3dbffdf3746616bc79c44b16f4，父几何f565ad65aa7c4b5106bd9b5f634fd4197f31272cca2609d84cf049a8af25994a，原11月15日CSV为5045dc6623cdd5a5f391c93e810b9926679255341155b490c3c4aa025e7e3a8f。来源链已复核，未把90秒归于11月28日新轨迹。

## 文档核验

来源与方法分别经过独立只读审查。Word中的显示公式直接从Markdown解析，避免正文和公式映射漂移；图像仍为原始结果图裁去说明标题，未改数据曲线。旧版参考文献与数值证据保留；新增算法部分明确标为拟实施，不新增虚构收益或人体结果。
