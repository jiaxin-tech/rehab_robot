# SDK运行与诊断手册

更新：2026-11-30。现场任务从[实验操作总手册](NEXT_LAB_OPERATIONS.md)进入，本页合并SDK、短诊断、停止及故障判据。旧六参数/原候选运动说明已移出当前操作入口，历史来源见[历史索引](HISTORY.md)。

## 环境与实际控制链路

Windows x64、Python3.12，SDK位于 `hardware/windows/xcoresdk/`，包括 `xCoreSDK.dll`、`xCoreSDK_python.cp312-win_amd64.pyd` 和类型声明。项目按0.7.0运行；更换SDK、控制代码、TCP、负载或安装后，既往诊断不能直接证明新状态。

仅新建环境时在仓库根目录执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-win-py312.lock.txt
```

已有环境直接使用 `.venv\Scripts\python.exe`。环境安装不会设置控制器工具、负载、模式或网卡。现场配置按实际IP、本机网卡、TCP、工具负载、坐标、工作空间和监控限制核对；不能复制名义参数冒充标定。

现行执行器使用实时笛卡尔位置控制：准入目标进入SDK Cartesian schedule，1 ms callback在已持久化并准入的目标之间插值平移。当前要求固定朝向；不是关节角控制、实时力控制或已完成的六维可变朝向回放。状态接收使用零超时队列轮询，受力查询独立记录时效与清理。名义1 ms周期不等于已证明硬实时。

## 只读诊断怎样判定

`diagnose_robot`支持状态、受力和对齐诊断；`lab_session observe`保存联合观测。程序不发运动目标，但SDK连接与断开可能影响原厂会话，同一设备不要并行运行多套SDK程序。具体本次配置与入口见[总手册](NEXT_LAB_OPERATIONS.md)。

不能只凭查询均值或文件存在判通过。应核对有效样本数、启动前后状态、`ever_ready`、就绪后失效、状态/力时龄、两者时差、最大间隔、首个故障以及正常断连。无接触偏置需独立确认；带腿受载时不把均值清零。

## 空载毫米级实时链路

仅在机械臂与假腿/人体脱开、现场确认基座+Z毫米位移与返回可行、停止手段可用时使用。准备读取当前位置并冻结计划，不运动，每次新目录：

```powershell
$rtSession = 'results/manual_lab/' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '/rt_link_1mm'
& .\.venv\Scripts\python.exe -X utf8 -m scripts.test_realtime_motion prepare --session $rtSession --step-mm 1
```

核对 `PREPARED`、起点、工具、预览与现场条件后，下面命令才真实运动：

```powershell
& .\.venv\Scripts\python.exe -X utf8 -m scripts.test_realtime_motion run --session $rtSession --live --confirm-unloaded --operator-confirmation "I CONFIRM SUPERVISED SLOW ROBOT MOTION"
```

默认测试为1 mm、约11 s的五次平滑闭合往返，允许位移范围0.5至2.0 mm。判通过须有 `COMPLETE`、实际运动、正向与返回反馈验证、轨迹完成原因及同会话清理；callback启动或命令日志存在不能单独证明运动。失败换新目录重新准备，不扩大位移或门限。

整条旧90秒空载流程集中在[空载曲线步骤](TAUGHT_TRAJECTORY_WORKFLOW.md)。它的固定朝向曲线不能带腿使用；空载运动完成与完整受力测量也应分别判定。

## 首个故障与停止

| 现象 | 核对依据 | 处理原则 |
|---|---|---|
| 起点或朝向不匹配 | 当前状态、`anchor.json`、准备后是否移动或换工具 | 新目录重新准备，不扩大起点容差 |
| 状态陈旧、力陈旧或查询超时 | 原始时刻、间隔、原生查询耗时、对齐记录 | 不跨缺口填补或加宽限时掩盖失效 |
| `19-kInstabilityDetection`、命令迟到 | 首条控制器报警、callback/dispatch时序、主机负载 | 主机100 ms端点预算不能替代控制器1 ms连续供包 |
| 碰撞、力或力矩超限 | 实际接触、工具负载、坐标/参考点及原始受力 | 不提高限制硬跑，不以清零隐藏负荷 |
| 已记录命令但机器人不动 | 实际TCP反馈、控制器模式、权限及报警 | 发送意图不等于派发，派发不等于运动 |
| 假腿刷新超时 | 原始ADS读取、刷新位与进度诊断 | 先独立复测，不猜PDO偏移或跳过故障检查 |

健康、日志、碰撞或SDK错误触发停止后，保留整个会话。正常结束次序包括callback完成、确认停稳、停止实时循环和运动，再退出RT、断开；必须检查清理证据。若设备仍在动或正常停止无效，按现场原厂停止/急停处理，程序返回不等于物理停稳。

## 可选空载回位

`scripts.restore_session_tcp`保留为单独工具。只有已脱开假腿/人体、现场监督且旧路径仍畅通时，才从新读取的位置准备逆序小分段。默认要求当前位置靠近源会话冻结路径，不提供避障；直接直线方案不作为常规恢复步骤。先检查完整路线、姿态和工作空间，再由操作者显式运行，不自动接在故障处理后。

该工具限定分段和速度，并在段间核对新的TCP状态、力与清理。源文件存在不证明路线可达；当前位置、TCP或工具变化后新建回位会话。挂腿情况下不使用此空载回位工具。

## 证据与代码检查

保留状态JSON、报告、anchor、预览、完整dispatch、原始机器人状态/受力/查询事件、配置和提交号，台架采集另保留leg原始与stderr。所有实验从新目录开始，原始失败不改写成成功。

离线检查使用：

```powershell
& .\.venv\Scripts\python.exe -m pytest -c pytest-core.ini -q
```

测试验证代码行为，不作为真机可行或优化收益。日期实验记录见[结果索引](RESULTS_INDEX.md)，旧调试参数和已合并手册见[历史索引](HISTORY.md)。
