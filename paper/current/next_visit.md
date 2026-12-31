# 1 月 15 日前的实验分工与数据交接

2026 年 12 月 31 日更新。分支 `paper-personalized-load`。目标是在 2027 年 1 月 15 日前完成现场工作。下列四次为建议窗口，按实验同学实际到场时间调整。

**合作同学负责现场实验。** 核对设备、采集数据、记录安装和异常、回传完整原始目录。第一次只做静止采集。可直接看[安装表](#实验同学到场后填写的安装表)和[操作顺序](#实验同学第一次到场按-180-分钟安排)。

**项目发起人负责算法与离线分析。** 定义任务、处理六维示教、设计节奏、核查数据质量、评价负荷并整理论文图表。每次收到数据，反馈可用区间、存在的问题和下一次要补的记录。

## 今天可以并行做的事

- [ ] **实验同学**检查旧电脑上 11 月 29 日后是否有未回传记录，有就先保存并回传。复制下方安装表，已确认的部分先填好。现场补右列。详细记录可用[完整表格](../../docs/templates/RIGID_SHANK_SETUP_RECORD.md)。
- [ ] **双方**先填[示教任务定义表](demo_sensitivity.md#生成器与现场记录怎么衔接)，分别写下四个动作标记的目标依据和当次实际结果。原始示教时长可保留，执行节奏在离线阶段单独设计。
- [ ] **算法负责人**用文末的四点对照表和[平滑敏感性结果](demo_sensitivity.md)核对阶段划分。最高点只用于描述行程。抬升结束和前伸结束优先使用双方事先约定、能复核的姿态或关节标记，记录不清时注明待核实。
- [ ] **算法负责人**用旧失败会话复核三路时间。收到新数据后，以同一会话的主机时钟计算共同覆盖，标出中断位置。用一行反馈说明这次能分析什么、缺什么、下次补什么。

## 四次到场与交付

| 建议窗口 | 实验同学在现场做什么 | 算法负责人离线交付什么 |
|---|---|---|
| 1 月 5 日 | 假腿独立静止 10 秒，通过后联合静止 10 秒。交两份原始目录和一份安装表，失败也回传 | 三路采集时间图、各自最大间隔、首尾重叠秒数和下一步建议 |
| 1 月 7 日 | 先补上一轮缺项。若支撑、关节保护、原厂拖动和现场操作条件均已核实，按[采集说明](../../docs/DRAG_PATH_CAPTURE_WORKFLOW.md)争取同一动作独立示教 3 次 | 四个关键位姿对照表、各路径的平滑误差和可用档位。确认下次沿用的任务定义 |
| 1 月 12 日 | 保持同一安装和任务，换一天再争取 3 次。注明任何变化 | 比较日内与跨日差异，在相同几何预算下比较固定强度与逐条选择强度。检查阶段时长是否一致 |
| 1 月 14 日 | 按反馈补关键缺项，逐项核对成功、失败次数和原始目录备份 | 冻结分析清单，输出位姿对比图、采集时序图和逐次结果表，核对中英文稿 |

若现场无法可靠拖动，实验同学补跨日静止记录和安装证据，算法负责人用已有 D1、D2 研究平滑和节奏敏感性。已采齐且复核通过的内容无需重做。两天各 3 条是重复性研究的采集目标。有关工况适配和减载的结论仍需要另行验证带腿变朝向执行、机构约束、关节保护、复位和受力标定，并完成独立动态对照。原[完整实验设计](experiment_plan.md)保留备查。

## 实验同学到场后填写的安装表

中列来自[11 月安装记录](../../docs/RIGID_LEG_GEOMETRY_WORKFLOW.md)与[诊断配置](../../config/continuous_taught_90s.loaded_diagnostic.json)，只供对照。右列按当日实际情况填写。

| 核对项目 | 既有记录 | 当天补填 |
|---|---|---|
| 设备与普通网口 | 珞石 XMC12-R1300-W7G3B4，控制柜 192.168.50.103，旧电脑 192.168.50.209 | 设备、地址是否一致 ______ |
| 支撑和夹具 | 髋基座固定，髋膝可转，小腿近膝刚性夹持 | 当前支撑、夹具、关节保护依据 ______ |
| 连接尺寸 | 报告髋膝轴距约 572 mm，膝轴至夹点约 150 mm。夹点与 TCP 可能不同 | 尺寸口径、夹点方向及偏移 ______ |
| 机械臂工具 | 此前报告名称为 g_tool_2，完整标定待核对 | 当前工具、工件、TCP、质量与重心 ______ |
| 假腿驱动器 | drive1 髋、drive4 膝。诊断配置要求两轴均未使能 | 各轴 6041、603F、6061、6064 当前显示 ______ |
| 膝伸直侧 | 曾有越界，操作者后来报告恢复 | 现有保护依据及参数读回 ______。无需触限复现 |

## 实验同学第一次到场，按 180 分钟安排

| 用时 | 操作 | 离开这一步的条件 |
|---|---|---|
| 0–30 分钟 | 在装有 TwinCAT 的旧电脑核对已有分支、记录、支撑及驱动状态。照[总手册](../../docs/NEXT_LAB_OPERATIONS.md)保存后更新 | 现场与只读诊断配置一致。否则只记录差异 |
| 30–60 分钟 | 执行第 1 段，只读假腿 10 秒 | 查看报告和 CSV 实际跨度。失败就保存诊断，暂停联合采集 |
| 60–100 分钟 | 独立采集完整后执行第 2 段，机械臂与假腿联合静止 10 秒 | 检查三份 CSV、命令行数和退出状态。异常即保留原目录 |
| 100–145 分钟 | 短测正常且三路覆盖初查通过时，可按拟定时长另做联合静止长测。否则记录第一条报错，补齐安装表 | 一份长测目录或一份写清失败位置和证据的记录 |
| 145–180 分钟 | 检查原始文件、报告、安装表，按[总手册](../../docs/NEXT_LAB_OPERATIONS.md)回传 | 记下完整目录、提交号及下一项未解决问题 |

### 第 1 段，假腿独立记录

在旧电脑已有仓库根目录打开 PowerShell。保持设备停稳、小腿可靠支撑。当前诊断配置要求 drive1 和 drive4 均未使能。实际状态不符时先记录，勿为通过检查切换模式、改限位或改守卫。两段均不发送运动目标。请分开运行，在同一窗口读完第一段报告再决定是否继续。

```powershell
$studyPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$studyConfig = 'config/continuous_taught_90s.loaded_diagnostic.json'
if (-not (Test-Path -LiteralPath $studyPython -PathType Leaf)) { throw '请先核对旧电脑项目环境' }
$visit = 'results/manual_lab/' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$legOnly = Join-Path $visit 'leg_only10s'
& $studyPython -X utf8 -m scripts.diagnose_leg_capture --config $studyConfig --session $legOnly --duration-s 10 --live
$legExit = $LASTEXITCODE
Write-Host "独立采集退出码 $legExit  目录 $legOnly"
Get-Content -LiteralPath (Join-Path $legOnly 'report.md') -Encoding UTF8
$legResult = Get-Content -LiteralPath (Join-Path $legOnly 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$legResult | Format-List status,csv_complete_acknowledged,cleanup_error
$legResult.csv_summary | Format-List rows,recorded_span_s,maximum_recorded_gap_s
```

核对退出码 0、`CAPTURE_COMPLETE`、`csv_complete_acknowledged` 为 true，实际跨度接近请求的 10 秒。最大间隔字段单位为秒，乘 1000 后记入下方毫秒栏。超时、提前结束或关闭异常时，保存首条报错以及整个目录。重点看 `leg/leg_capture_diagnostics.json`、`leg/progress_delivery_diagnostics.json` 和 `leg/leg.csv`。若还没产生目录，保存原始终端错误。见[上次失败及诊断依据](../../docs/lab/LEG_CAPTURE_FAILURE_2026-11-22.md)。

### 第 2 段，联合静止记录

确认旧电脑普通网口和控制柜地址与配置一致，没有其他 SDK 会话，上一段已经退出。下列 `observe` 会真实连接机械臂和假腿，仅用于静止采集。

```powershell
if ($legExit -ne 0 -or $legResult.status -ne 'CAPTURE_COMPLETE' -or $legResult.csv_complete_acknowledged -ne $true) { throw '请先核对独立采集报告' }
$pairDir = Join-Path $visit 'paired_static10s'
& $studyPython -X utf8 -m scripts.lab_session observe --config $studyConfig --session $pairDir --duration 10
$pairExit = $LASTEXITCODE
Write-Host "联合采集退出码 $pairExit  目录 $pairDir"
Get-Content -LiteralPath (Join-Path $pairDir 'report.md') -Encoding UTF8
$pairResult = Get-Content -LiteralPath (Join-Path $pairDir 'round_status.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$pairResult | Format-List status,motion_commanded,reason,capture_cleanup_error
$pairResult.robot_timing | Format-List ever_ready,invalid_after_ready
$pairResult.quality | Format-List rows,duration_s,findings
$commandFile = Join-Path $pairDir 'robot/trajectory_command.csv'
if (Test-Path -LiteralPath $commandFile -PathType Leaf) {
    Write-Host '运动命令行数' @((Import-Csv -LiteralPath $commandFile)).Count
} else {
    Write-Host '缺少命令文件，不能从文件确认行数'
}
```

检查退出码 0、`OBSERVATION_COMPLETE`、`motion_commanded=False`，并核对命令文件没有数据行。记下是否曾就绪、就绪后失效次数及假腿采集提示。可用下文的只读脚本现场查看重叠时长，详细复核由算法负责人完成。即使显示完成也要保存缺口和异常。长测仅复用第 2 段的静止观测命令，换用新目录和实际拟测时长。旧的 90 秒空载运动入口不适用于刚性带腿。

## 实验同学离场前回传

- 一次尝试保留一个原始目录。独立采集保留 `leg_only10s/`，联合采集保留 `paired_static10s/`。即使失败也保留配置、CSV、报告和诊断日志。如果还没生成目录，记录首条报错及对应步骤。
- 示教时单独保留完整的 `drag_path_*/` 目录，注明是否实际带腿、安装是否变化、哪一轮中断。无需在现场手工拼表或修剪原始文件。
- 按[回传步骤](../../docs/NEXT_LAB_OPERATIONS.md)提交本次目录和记录，再把提交号、目录名和异常现象发给算法负责人。首次短测失败时，直接交接失败记录即可。

### 实验同学可直接复制的回传记录

```text
日期与提交号 ______   本次目录 ______   安装版本 ______
drive1 / drive4 实际模式、使能和故障 ______   工具、TCP、负载、支撑 ______
独立采集状态 ______   行数 ______   实际跨度 ____ s   最大间隔 ____ ms
联合静止状态 ______   运动命令条数 ____   三路首尾重叠 ____ s（可留给算法负责人）
就绪后失效 ____ 次   现场是否拖动或自动运动 ______
首个异常及日志路径 ______   文件关闭和回传结果 ______   下一步 ______
```

## 上一次为什么没有可用的联合记录

11 月 22 日联合记录中，假腿只留下 219 帧，跨度 0.478 秒。第一条有效受力查询中点在假腿最后一帧后约 3.50 秒，三路记录没有重叠。另一次 501 条受力的静止记录没有同步假腿数据。

![旧联合会话中假腿、位姿和受力的有效时间范围](figures/static_overlap_zh.png)

## 算法负责人收到记录后核对三路时间

下段只读取 CSV，不连接硬件。在仓库根目录指定本机已有项目 Python 和完整的联合会话目录。以下示例使用[旧失败记录](../../results/manual_lab/20261122_152201/connected_static10s/round_status.json)。分析新数据时把 `$pairDir` 改为同学回传的联合目录。现场如在第 2 段的窗口中初查，沿用原变量，跳过前两行赋值。只比较同一台采集电脑同一次会话的主机时钟。

```powershell
$studyPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$pairDir = 'results/manual_lab/20261122_152201/connected_static10s'
@'
from pathlib import Path
import csv, math, sys
session = Path(sys.argv[1])
intervals = []
for name, relative, stamp in [
    ("leg", "leg/leg.csv", lambda r: int(r["host_monotonic_ns"])/1e9),
    ("pose", "robot/robot_state.csv", lambda r: float(r["host_time_s"])),
    ("wrench", "robot/robot_wrench.csv", lambda r: (float(r["query_start_s"])+float(r["query_end_s"]))/2),
]:
    with (session/relative).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    t = [stamp(r) for r in rows if name=="leg" or r["valid"].strip().lower() in ("true","1")]
    if not t or not all(math.isfinite(s) for s in t) or any(b<=a for a,b in zip(t,t[1:])):
        raise SystemExit(name+" missing or invalid timestamps")
    gaps = [1000*(b-a) for a,b in zip(t,t[1:])]
    print(name, "valid/rows", len(t), len(rows), "span_s", round(t[-1]-t[0],4),
          "max_gap_ms", round(max(gaps),3) if gaps else "N/A")
    intervals.append((t[0],t[-1]))
print("overlap_s", round(max(0,min(b for a,b in intervals)-max(a for a,b in intervals)),4))
'@ | & $studyPython -X utf8 - $pairDir
```

`overlap_s` 是三路首末有效时间的交集长度，单位秒。旧失败会话应输出 0。若请求 10 秒、实际只有几秒，记录缺口和启动情况，先查原因。即使首尾重叠接近 10 秒，也要看内部间隔、无效行、刷新及清理日志。这个数不能证明硬件同步、精确 500 Hz 或具备运动条件。

## 算法负责人复核示教时用的四点基准

按[离线分析中的 spatial 函数](reanalyse.py)分别处理[示教 D1](../../results/manual_lab/drag_path_20261128T135658Z_0cb046a3/recording_manifest.json)和[示教 D2](../../results/manual_lab/drag_path_20261128T140341Z_48e389b6/recording_manifest.json)。下列索引从 0 开始，指空间采样后的节点。位置差为三维欧氏距离，姿态差为相对旋转的最小转角。这里只按旧论文规则将最大 Y 点作前伸标记。新采集前先核实实际前伸方向、坐标和任务定义。

| 对齐标记 | D1 索引 | D2 索引 | 位置差 mm | 姿态差 ° |
|---|---:|---:|---:|---:|
| 起点 | 0 | 0 | 22.60 | 10.44 |
| 最高 Z 点 | 1089 | 816 | 179.82 | 15.94 |
| 最大 Y 点 | 1245 | 1299 | 57.60 | 9.44 |
| 终点 | 2628 | 2501 | 21.23 | 9.76 |

操作者已补充确认，D1、D2 均刚性带腿且计划完成相同幅度。两次最高点沿 Z 相差 88.00 mm，三维位置相差 179.82 mm。扣除各自起始高度后，抬升仍相差 87.33 mm。旧记录用于算法开发和重复性问题分析，暂不作等任务负荷对照。

新一批记录先明确任务和容差依据，目标为两天各 3 条。首日筛出符合要求的实际示教，再选出具有代表性的一条并固定，用另一天复测。若缺少独立目标依据，报告重复性，把准确性留待标定后核查。

## 算法负责人接着做阶段对齐

先给 D1、D2 套用同一条五次进度函数。用[复算结果](results.json)中各自的 `phase_boundaries`，反解 `u = 10t³ − 15t⁴ + 6t⁵` 的归一化时刻，再取相邻时刻差。预期抬升、前伸、回收的时间占比如下，百分数已四舍五入。

| 示教 | 抬升 | 前伸 | 回收 |
|---|---:|---:|---:|
| D1 | 44.72% | 3.06% | 52.23% |
| D2 | 41.10% | 9.90% | 49.00% |

前伸占比不同，说明只统一总时长仍会混入阶段节奏差异。下一步在离线预览里给两条路径设定相同的四个任务时刻，保留各自几何，检查进度单调性和连接处的速度、加速度连续性。输出一张调整前后的阶段时间对照表和一张进度曲线图。旧路径仍然存在空间差异，不能据此比较实际减载效果。
