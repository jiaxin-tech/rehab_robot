# 实验操作总手册

更新于 2026 年 12 月 31 日。合作同学负责按[1 月现场任务单](../paper/current/next_visit.md)完成假腿独立采集、联合静止观测和结果回传。项目发起人接收原始目录，完成算法与离线核对，并反馈下一次补采项。本页保留更新与回传方法。研究安排见[当前工作流](CURRENT_WORKFLOW.md)。

## 现在从哪里开始

| 当前任务 | 入口 | 当前状态 |
|---|---|---|
| 查看论文与开发范围 | [联合设计](JOINT_TRAJECTORY_OPTIMIZATION_DESIGN.md) | 路径形状与节奏联合优化待实现 |
| 查看最新参考路径 | [11月29日6D路径复核](lab/DRAG_PATH_REVIEW_2026-11-29.md) | 已有完整录制和轻修，无需重复采集 |
| 确需补录六维形状 | [拖动采路径](DRAG_PATH_CAPTURE_WORKFLOW.md) | 原厂拖动准备好后双击 `record_drag_path.cmd`；程序只读 |
| 读取工具与坐标 | [机器人设置读取](ROBOT_SETUP_READBACK_WORKFLOW.md) | 可选诊断；采路径会附带能取得的起始元数据 |
| 工具/TCP、负载与辨识问题 | [珞石设置流程](ROKAE_TOOL_SETUP_WORKFLOW.md) | 核对实际选用项；不能把SDK零值当已标定证明 |
| 膝伸直侧边界 | [厂家软限位流程](KNEE_EXTENSION_LIMIT_WORKFLOW.md) | 操作者报告已恢复；进一步收紧的新读数和阈值待补 |
| 假腿采集超时 | [独立十秒复测](lab/LEG_CAPTURE_FAILURE_2026-11-22.md) | 已有219帧后失败记录，尚未证明修复 |
| 带腿参考与联合观测 | [带腿计划](REFERENCE_AND_COMBINED_CAPTURE_PLAN.md) | 几何、控制协议及观测分开验收，当前无新6D自动回放入口 |
| 脱腿空载链路复核 | [SDK与诊断](REAL_ROBOT_RUNBOOK.md)、[旧90秒空载步骤](TAUGHT_TRAJECTORY_WORKFLOW.md) | 仅适用空载，不用旧固定朝向曲线带腿运行 |

连接后的10秒机器人静止观测已经完成，不重复要求采集；旧观察中没有ADS，不能据此认定假腿采集通过。最新路径尚有21.23 mm与9.76°端点差，后续需单独定义收尾、时间与执行支持。

## 每次到场先保存再更新

在旧电脑进入实际已有仓库。历史路径为 `C:\Users\liumai\fjx\rehab_robot`；已迁移时用当前路径，不创建空仓库或重建虚拟环境代替。

```powershell
git branch --show-current
git status --short
git diff --cached --name-only
```

应处于 `paper-personalized-load`。有未回传记录先按下节保存；代码、配置或暂存区有其他改动时先核对，不自动stash、reset、clean或覆盖。工作区干净后：

```powershell
git pull --ff-only origin paper-personalized-load
if ($LASTEXITCODE -ne 0) { throw '更新失败，保留现场文件。' }
$labPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $labPython -PathType Leaf)) { throw '找不到项目已有Python。' }
& $labPython -X utf8 -c "import sys,struct; print(sys.executable); print(sys.version); print('bits=',struct.calcsize('P')*8)"
```

安装环境仅在新电脑需要时进行：Windows x64、Python3.12、仓库自带xCoreSDK0.7.0；已有环境不重复安装。依赖与SDK说明见[运行手册](REAL_ROBOT_RUNBOOK.md)。

## 一次操作保留一个完整新目录

手动采路径和机器人设置读取会自行生成目录。其他入口按对应文档传入尚未存在的会话路径，统一使用 `results/manual_lab/` 或 `results/paper_study/`；不要复用失败目录，也不要直接修改已冻结计划或会话配置。

每轮记录实际工具/TCP、负载、连接、假腿模式与支撑、起点、停止办法和异常文本。模板见[实验记录](templates/LAB_RECORD_TEMPLATE.md)、[刚性连接记录](templates/RIGID_SHANK_SETUP_RECORD.md)。新安装、工具或控制协议变化后新建研究历史，不能沿用旧身份冒充同条件。

成功或失败都保留整个目录：原始CSV/JSONL、配置、状态、预览、派发、诊断、停止清理和报告。`EMPTY_LOAD_COMPLETE`只证明相应运动流程结束；完整受力审核、实际反馈与清理应分别核对。诊断 `DIAGNOSTIC_ONLY` 不能作为正式负荷或训练观测。

## 回传已有结果

下面先输入本次实际已有目录，不要输入整个results。先核对暂存区没有其他待提交内容，再暂存这一个目录：

```powershell
$returnRoot = Read-Host '输入本次实际已有的results/manual_lab或results/paper_study目录'
if (-not (Test-Path -LiteralPath $returnRoot -PathType Container)) { throw '目录不存在，未暂存。' }
git diff --cached --name-only
git status --short
```

确认目录和原始文件清单；原始CSV的 `git check-attr text -- <实际CSV路径>` 应为 `text: unset`。然后：

```powershell
git add -- $returnRoot
if ($LASTEXITCODE -ne 0) { throw '暂存失败，保留目录。' }
git diff --cached --stat
git diff --cached --name-only
```

确认清单只有拟回传内容后再提交。不要使用 `git add .` 混入其他现场修改：

```powershell
git commit -m "Record lab session results and failures"
if ($LASTEXITCODE -ne 0) { throw '提交失败，保留文件。' }
git push origin paper-personalized-load
if ($LASTEXITCODE -ne 0) { throw '推送失败，保留本地提交，不要强推。' }
git log -1 --oneline
```

回传用于离线审核，不改写账本中的原机绝对路径来继续运行。远端有新提交导致推送拒绝时保留本地提交和错误，正常整合后再推，不强推覆盖。

## 停止与继续条件

异常时先确认设备实际停止；软件退出不代替原厂正常停止、急停和控制器保护。保留首个失败原因，不通过提高力限、放宽时效、屏蔽驱动错误或反复清错重跑取得完成状态。空载回位是单独的受控工具，不用于挂腿恢复，详见[运行手册](REAL_ROBOT_RUNBOOK.md)。

当前没有可直接运行的新六维刚性带腿轨迹，旧被动假腿守卫与主动膝控制也不是同一协议。先完成[带腿参考与观测计划](REFERENCE_AND_COMBINED_CAPTURE_PLAN.md)中的缺项，再开发并验收适用入口。旧解析学习器的接口见[TCP受力实现参考](TCP_FORCE_EXPERIMENT.md)，不把它当新联合优化已部署。
