# 让控制器导出工具与坐标，不再手抄

当前用户选择[拖动采路径](DRAG_PATH_CAPTURE_WORKFLOW.md)，新录制器已附带可用的起始机器人元数据，本页独立读取不是必须先做的一步。

2026-11-28。机器人控制器能提供自身运动学、已经保存的工具/工件几何和当前位姿。外接假腿的髋膝轴线、连接关系和可用关节范围不属于机器人自身模型，仍需安装依据。本入口只解决机器人已有数据的自动读取，不启动辨识或轨迹。

## 在旧实验电脑运行

先保存尚未回传的实验文件，在`paper-personalized-load`分支更新代码。保持装置静止，关闭其他使用SDK的采集或运动程序，然后双击仓库根目录的`read_robot_setup.cmd`。

它使用该仓库已有的`.venv`和`config/robot_pose_teaching_only.json`：机器人192.168.50.103、旧采集电脑192.168.50.209。先检查网络；不通或实际网卡地址与配置不符时保留失败报告，不改网卡、不打开SDK。当前聊天电脑此前检查无法连通6666/7777端口，不能把这次检查当成控制器离线的证明。

若更习惯PowerShell，也可在仓库运行：

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m scripts.read_robot_setup --config config/robot_pose_teaching_only.json --tool-name g_tool_2
```

脚本自动建立新目录`results/manual_lab/robot_setup_<UTC时间>_<随机编号>/`，不覆盖旧记录。保留整个目录并按原方式回传，成功、缺项、失败都回传，不只截取某个数。

## 能导出什么

- 已保存的`g_tool_2`定义：法兰偏移的平移、姿态和4×4矩阵，以及已有质量、重心、惯量字段；零值如实保存，不当作已标定证明。
- 工件定义、当前SDK工具组及负载，Base相对World、法兰相对Base的几何。
- 缓存的Base TCP位姿/矩阵、关节角和主机接收时间；各次SDK查询记录自己的时间，不能当作同步时序。
- 每项查询的缺失、错误，以及断开是否成功。

SDK中的米、弧度和完整矩阵避免了手抄HMI A/B/C顺序不明的问题。但命名工具存在与SDK工具组不能独立证明HMI/RL当前选用项；报告保留`hmi_active_tool_confirmed=false`，结合操作者此前给出的`g_tool_2`名称核对。

程序不发运动目标、使能、模式切换、工具写入、清错或辨识命令。SDK连接/断开仍可能影响原厂会话。采集结束不替操作者停车，也不改变假腿状态。

`CAPTURE_COMPLETE`仅表示所需读取与清理完成；`CAPTURE_INCOMPLETE`表示仍有缺项，其他状态在JSON中说明原因。任何状态的`ready_for_execution`都为false。工具几何读通后，继续按[带腿几何规划](RIGID_LEG_GEOMETRY_WORKFLOW.md)补足假腿轴线与夹具约束，再形成适用路径。

离线36项检查与本机网络预检结果见[验证记录](validation/ROBOT_SETUP_READBACK_2026-11-28.md)。随后旧实验电脑已回传[不完整读取报告](../results/manual_lab/robot_setup_20261128T130018Z_1f1ba266/robot_setup.json)：缓存状态有效，若干Frame矩阵校验未通过，不能称为完整标定。当前拖动路径处理不依赖该独立报告为COMPLETE。
