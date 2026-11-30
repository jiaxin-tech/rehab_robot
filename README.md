# 面向机械负荷降低的单臂假腿轨迹适配

**11月30日：已更新[论文算法修订版](paper/draft_20261130_v2/论文初稿_算法修订版.docx)。** 按用户要求改为路径形状与节奏联合优化，补齐轨迹来源、联合参数、双负荷指标和对照；[版本说明](paper/draft_20261130_v2/README.md)及[开发设计](docs/JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md)区分已实现与待开发内容。旧初稿保留。

**11月29日本轮：按厂家文档收紧膝伸直侧软限位。** [操作说明](docs/KNEE_EXTENSION_LIMIT_WORKFLOW.md)已补配置、保存地址/进制和原文依据；当前参数待回传，新下限未指定。

**11月28日当前：改用原厂拖动采集路径，时间以后单独设定。** 更新后双击`record_drag_path.cmd`，看到RECORDING再拖动，完成并停稳后按回车正常结束，自动导出完整位置、朝向和无执行时间的空间点。步骤见[拖动采路径](docs/DRAG_PATH_CAPTURE_WORKFLOW.md)。程序不负责开启拖动或消除原厂报警，也不回放路径；用户报告软限位已生效，具体参数仍按[现场记录](docs/lab/KNEE_LIMIT_BREACH_2026-11-28.md)分时留档。

**仓库入口：[文档索引](docs/INDEX.md) · [实验结果索引](docs/RESULTS_INDEX.md)。** 当前现场状态、下一步操作、历史证据和离线参考已分开列出。

**11月29日：最新拖动路径已复核并生成[6D轻修预览](results/manual_lab/20261129_drag_path_polished_v1/README.md)。** 位置最大修改1.55mm、姿态0.411°，保持三维去回分支与实测端点；端点仍差21.23mm/9.76°。时间尚未分配，当前先查看[复核与处理记录](docs/lab/DRAG_PATH_REVIEW_2026-11-29.md)，不重复录制或直接回放。

采路径会顺手保存能读到的起始工具/坐标元数据，无需先另跑读取。独立的`read_robot_setup.cmd`保留作诊断，见[读取步骤](docs/ROBOT_SETUP_READBACK_WORKFLOW.md)。拖动不可用时的[静态几何规划](docs/RIGID_LEG_GEOMETRY_WORKFLOW.md)保留为备用路线。

**历史结果：连接后10秒静止采集已完成，无需重复。** 18:31记录含501条有效受力数据，就绪后无失效，见[回传复核](docs/lab/CONNECTED_STATIC_REVIEW_2026-11-22.md)。操作者此前确认可顺畅带腿拖动，但假腿ADS采集尚无新的完整成功证据。[带腿参考与联合采集计划](docs/REFERENCE_AND_COMBINED_CAPTURE_PLAN.md)中的复测、示教和运动均为暂停后的恢复计划，当前不执行。10厘米/10秒仍是离线参考，尚无可执行刚性连接轨迹。

**假腿采集复核（11月22日15:22）：已读取219帧后刷新位超时，记录中驱动器无故障。** 已修复进度发送阻塞采样的问题并补充读取轨迹诊断；实际超时诱因待复测。该问题见[假腿独立十秒诊断](docs/lab/LEG_CAPTURE_FAILURE_2026-11-22.md)；当前机器人静止观测独立进行，不代表假腿采集已恢复。

**2026-11-22：空载已完整执行90秒、4501个目标，预记录约122ms；受力仍有两处约0.24秒缺口，质量审核未通过。** 见[最新空载复核](docs/lab/EMPTY_90S_REVIEW_2026-11-22.md)。操作者确认髋基座固定、髋膝自由转动，机械臂刚性接在近膝的小腿处；固定朝向的空载曲线不能直接用于这种连接。[刚性连接现场流程](docs/LOADED_DIAGNOSTIC_WORKFLOW.md)保留为恢复计划，当前暂停位姿录制与自动回放。

**90秒连续示教空载方案保留。** 抬升—高位前伸—回收下降，固定工具朝向；三段间不停留、不停速。首尾各5秒平滑加减速，中间80秒沿曲线约3.50厘米/秒匀速。配置为 `config/continuous_taught_90s.empty.json`，空载上限0.13米/秒、0.45米/秒²。该配置的通过不能替代刚性连接的运动学核对。

2026-11-15。当前分支整合自 `cleanup/unified-dummy-leg-mainline`，保留机械臂实测 TCP 和六维受力驱动的正式方法。论文研究受控机械条件下的轨迹适配，以降低机械负荷作为舒适度相关设计目标；没有人体舒适评价或临床效果结论。

**空载验证入口为[新示教曲线空载步骤](docs/TAUGHT_TRAJECTORY_WORKFLOW.md)。** 默认幅度参数均为1。为了不停速通过两个转折，原三段接头已圆顺，最高抬升和最远前伸幅度恢复为原值；几何改动量见[90秒设计说明](docs/CONTINUOUS_90S_WORKFLOW.md)。70秒回传、原425秒基线和超限草案均保留作历史记录。新模式只接入空载验证，旧直线GP候选暂不适用于它；补录见[拖动录制说明](docs/DRAG_TEACHING_WORKFLOW.md)。

70秒回传最大跟随误差约2.65毫米，未见意外倍速，但受力数据仍有5处约322～324毫秒缺口，整轮质量审核未通过，详见[回传复核](docs/lab/EMPTY_70S_REVIEW_2026-11-15.md)。90秒连续节奏不代表这些采集问题已修复。

完整阶段仍见[实验操作总手册](docs/NEXT_LAB_OPERATIONS.md)。论文方案见[当前工作流](docs/CURRENT_WORKFLOW.md)，分支来源见[整合记录](docs/BRANCH_INTEGRATION_2026-11-14.md)。

唯一正式流程为：独立 TCP 候选 → ROKAE 执行 → 实际任务与原始数据审核 → 直接受力指标 → 有限候选决策 → 下一轮重新准备并显式启动。学习发生在轮间，SDK仍执行实时笛卡尔位置控制。训练不需要患者姿态、髋中心、连接偏移或腿长，也不读取假腿角度/关节力矩；假腿数据可保留作独立台架验证和保护。

`config/experiment.json`保留原现场安装和限值；以下原三候选80/80、100/80、80/100秒与论文164秒模板均属于旧直线任务参考。当前新示教曲线先使用独立空载模板，不沿用这些候选训练。

新增[论文配置模板](config/paper_personalized_load.template.json)提出80/80、70/90、90/70秒的同空间任务、164秒固定周期比较，**仅供现场审核**。模板的安装/机械条件身份未填写，补偿和偏置仍为false/null，会阻断正式带载学习；旧字段`training.enabled=false`并非TCP受力训练总开关。保守重定时若使实际候选周期改变，本批固定周期比较应被拒绝；不得放宽限速来通过。0.9m目标、-0.2m水平位移与原限值均仅沿用配置，不是新的现场适用性证明。

个性化的验证必须包含开发条件中冻结的公共候选、等成本简单选择和独立复测。`TCP_FORCE_GP_EI`是待验证方法，不能把GP/EI名称或相对原参考的改善当成个性化创新。六参数/物理先验/残差GP和旧E2/E3仅作有条件的离线对照。

新曲线可先做不连接设备的空载配置检查：

~~~powershell
.\.venv\Scripts\python.exe -m scripts.lab_session check --config config/continuous_taught_90s.empty.json --empty-load
~~~

READY仅说明空载配置检查通过；现场仍需prepare后看当前起点预览，再由操作者显式run。新模式拒绝带载学习。旧直线带载流程需真实受力标定，不能填假值取得READY。

离线回归：

~~~powershell
.\.venv\Scripts\python.exe -m pytest -c pytest-core.ini -q --junitxml=.cache/paper_branch_tests.xml
~~~

软件测试通过不代表真机优化或临床效果。当前没有完整带假腿多轮优化结果。原始采样点不是独立试验，假腿机械配置不是不同患者，机器人任务完成也不等于肢体关节活动范围已验证。实验室硬截止为2027年1月15日，按每周两次、每次三至四小时的单人现场时间收敛。

其他说明：[实验指南](docs/EXPERIMENT.md)、[代码地图](docs/CODE_MAP.md)、[设计取舍](docs/FORCE_DRIVEN_DESIGN_REVIEW.md)、[原六参数条件适配记录](docs/PASSIVE_TRAINING.md)。
