# 实验结果与证据索引

更新时间：2026-11-30。以下状态来自已提交会话状态及复核；“完成”只表示相应流程结束，不等于论文结论成立。早期非manual_lab会话已无损归档，见[data说明](../data/README.md)及逐文件manifest；日期化manual_lab原始记录保留原路径。

## 当前最重要的记录

| 日期/目录 | 状态 | 证据范围 | 结论边界 |
|---|---|---|---|
| [drag_path_20261128T140341Z_48e389b6](../results/manual_lab/drag_path_20261128T140341Z_48e389b6/) | `COMPLETE`空间录制 | 24143条有效状态、2502空间位姿，完整连续单段 | 新6D示教，原始193.135秒不是未来执行时间 |
| [20261129_drag_path_polished_v1](../results/manual_lab/20261129_drag_path_polished_v1/README.md) | 离线几何轻修 | 4008点，最大编辑1.550485mm/0.410606°，完整来源哈希 | `timing_assigned=false`、`ready_for_replay=false`；端点差21.23mm/9.76°保留。见[复核](lab/DRAG_PATH_REVIEW_2026-11-29.md) |
| [robot_setup_20261128T130018Z_1f1ba266](../results/manual_lab/robot_setup_20261128T130018Z_1f1ba266/README.md) | `CAPTURE_INCOMPLETE` | 缓存状态与部分工具字段 | 不能称完整工具/TCP标定 |
| [20261122_183143/connected_static_before_lift_10cm](../results/manual_lab/20261122_183143/connected_static_before_lift_10cm/) | `OBSERVATION_COMPLETE` | 机器人静止位姿、501条有效受力、SDK元数据 | 0条运动命令；工具/TCP实际选择、假腿抱闸和可达路径仍未验证。见[复核](lab/CONNECTED_STATIC_REVIEW_2026-11-22.md) |
| [20261122_143700/continuous_empty_01](../results/manual_lab/20261122_143700/continuous_empty_01/) | `EMPTY_LOAD_COMPLETE` | 90秒、4501个目标、机器人跟随与原始受力 | 旧11月15日示教位置派生曲线，非新6D回放；受力有缺口，不能作负荷样本。见[复核](lab/EMPTY_90S_REVIEW_2026-11-22.md) |
| [20261122_152201/connected_static10s](../results/manual_lab/20261122_152201/connected_static10s/) | `FAILED` | 连接后假腿采集219帧及失败日志 | 刷新位超时；保留失败，不归因于驱动器或代码已修复。见[失败记录](lab/LEG_CAPTURE_FAILURE_2026-11-22.md) |
| [20261122_lift_reference_10s_100mm_v1](../results/manual_lab/20261122_lift_reference_10s_100mm_v1/) | 离线参考 | 10秒、上抬100毫米、501点五次曲线 | `ready_for_execution=false`；没有TCP起点、朝向或刚性连接映射 |
| [20261122_loaded_diagnostic_v1](../results/manual_lab/20261122_loaded_diagnostic_v1/) | 离线设计 | 带载诊断配置和预览 | 未访问硬件，固定朝向路径不作为刚性带腿可行性证明 |

## 按日期的会话

| 目录 | 状态/类型 | 说明 |
|---|---|---|
| `drag_path_20261128T135658Z_0cb046a3` | 完整录制归档 | 45790条有效状态，不与后续路径拼接 |
| `drag_path_20261128T140332Z_bc9f7837` | 静止记录 | 266条状态，NO_REVIEWABLE_PATH，不算动态路径 |
| `drag_path_20261128T140341Z_48e389b6`、`20261129_drag_path_polished_v1` | 当前录制及轻修 | 见上表与来源链 |
| `20261128_geometry_static_01`、`20261128_robot_setup_network_precheck_01/02` | 静态/网络诊断 | 不作为路径执行或联合训练样本 |
| `20261122_183143` | 观测完成 | 当前连接后静止观测；见上表 |
| `20261122_152201` | 失败 | 连接后静止+假腿采集超时；保留原始CSV和日志 |
| `20261122_143700` | 空载完成 | 90秒连续空载真机记录；受力复核未通过 |
| `20261122_143016` | 失败/准备记录 | 90秒会话的另一轮，保留失败状态 |
| `20261115_170137` | 失败 | 连续90秒历史启动失败 |
| `20261115_161440` | 空载完成 | 70秒/示教空载回传，受力缺口复核未通过 |
| `20261114_174300` | 空载完成 | 历史TCP/空载回传与诊断组合 |
| `20261114_174002` | 观测完成 | 历史30秒机器人观测和假腿诊断 |
| `20261115_continuous_90s_v1` | 离线设计 | 90秒连续曲线几何、时序和摘要 |
| `20261115_taught_design_v1` | 离线设计 | 原始拖动示教几何设计 |
| `20261115_taught_70s_v1` | 离线设计 | 70秒候选设计 |
| `20261115_taught_70s_approved_v1` | 离线配置/设计 | 70秒审核配置和输出 |
| `20261122_micro_lift_reference_10s_v1` | 离线参考 | 历史1毫米/10秒参考，保留不覆盖 |
| `20261122_lift_reference_10s_100mm_v1` | 离线参考 | 当前10厘米/10秒参考 |
| `20261122_loaded_diagnostic_v1` | 离线设计 | 带载诊断预览和输出配置 |
| `20261114_164210`、`20261114_170304_inspect`、`20261115_143705` | 诊断/设计 | 早期检查、工具示教和预览；按各目录内摘要解释 |

## 证据使用规则

- `OBSERVATION_COMPLETE`只证明观测流程结束；同时看有效样本、时间缺口、清理结果和`motion_commanded`。
- `EMPTY_LOAD_COMPLETE`只证明空载会话完成；不能外推为带腿安全或负荷改善。
- `FAILED`记录不能删除或重命名为成功；失败原因和原始文件是实验边界的一部分。
- `summary.json`中的`hardware_accessed=false`表示离线生成；离线图和CSV不能作为真机运动记录。
- 论文正式结果只能使用冻结配置、完整原始数据、实际任务审核和同一机械条件下的重复试验。
