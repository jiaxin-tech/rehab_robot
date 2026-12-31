# 1 月 15 日前，现场和离线各做什么

2026 年 12 月 31 日更新。按两周、每周两次、每次 3 至 4 小时安排，具体日期可随实验室开放时间平移。以 2027 年 1 月 14 日为最后现场日。原[实验设计](experiment_plan.md)中的 12 月排期已过，未回传的数据先核对再决定是否补做。

**第一次到场只解决一个问题。** 假腿关节、机器人位姿和末端受力能否在同一段静止时间内连续记录？两次旧会话不能拼接。11 月 22 日联合记录中，假腿只留下 219 帧，跨度 0.478 秒。第一条有效受力查询中点在假腿最后一帧后约 3.50 秒，三路记录没有重叠。另一次 501 条受力的静止记录没有同步假腿数据。

![旧联合会话中假腿、位姿和受力的有效时间范围](figures/static_overlap_zh.png)

## 今天分工，约 30 分钟

- [ ] 现场负责人核对旧电脑是否有 11 月 29 日后未回传的会话，优先保留完整原目录、配置和提交号。已有合格的独立和联合静止记录就直接复核，省下重复采集时间。
- [ ] 把下面的安装表复制到本次记录里。到场只补右列。需要更详细的安装记录时用[完整表格](../../docs/templates/RIGID_SHANK_SETUP_RECORD.md)。
- [ ] 同学负责离线核对。先用旧联合会话复现零重叠，再给新会话做三路时间图。每条线上标出首末有效样本、最大间隔和失效位置，交付一张图、一张按会话汇总的表。没有新会话时可先复核下方四点差异。

### 安装信息核对表

中列来自[11 月安装记录](../../docs/RIGID_LEG_GEOMETRY_WORKFLOW.md)与[诊断配置](../../config/continuous_taught_90s.loaded_diagnostic.json)，只供对照。右列按当日实际情况填写。

| 核对项目 | 既有记录 | 当天补填 |
|---|---|---|
| 设备与普通网口 | 珞石 XMC12-R1300-W7G3B4，控制柜 192.168.50.103，旧电脑 192.168.50.209 | 设备、地址是否一致 ______ |
| 支撑和夹具 | 髋基座固定，髋膝可转，小腿近膝刚性夹持 | 当前支撑、夹具、关节保护依据 ______ |
| 连接尺寸 | 报告髋膝轴距约 572 mm，膝轴至夹点约 150 mm。夹点与 TCP 可能不同 | 尺寸口径、夹点方向及偏移 ______ |
| 机械臂工具 | 此前报告名称为 g_tool_2，完整标定待核对 | 当前工具、工件、TCP、质量与重心 ______ |
| 假腿驱动器 | drive1 髋、drive4 膝。诊断配置要求两轴均未使能 | 各轴 6041、603F、6061、6064 当前显示 ______ |
| 膝伸直侧 | 曾有越界，操作者后来报告恢复 | 现有保护依据及参数读回 ______。无需触限复现 |

## 第一次到场，按 180 分钟安排

| 用时 | 操作 | 离开这一步的条件 |
|---|---|---|
| 0–30 分钟 | 在装有 TwinCAT 的旧电脑核对已有分支、记录、支撑及驱动状态。照[总手册](../../docs/NEXT_LAB_OPERATIONS.md)保存后更新 | 现场与只读诊断配置一致。否则只记录差异 |
| 30–60 分钟 | 执行第 1 段，只读假腿 10 秒 | 查看报告和 CSV 实际跨度。失败就保存诊断，暂停联合采集 |
| 60–100 分钟 | 独立采集完整后执行第 2 段，机械臂与假腿联合静止 10 秒 | 查看三路实际覆盖和退出情况。异常即保留原目录 |
| 100–145 分钟 | 如两项通过，按拟定实验时长另做一次联合静止长测。否则定位首个失败环节，补齐安装记录 | 一份长测目录或一份写清失败位置和证据的记录 |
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

检查退出码 0、`OBSERVATION_COMPLETE`、`motion_commanded=False`，并核对命令文件没有数据行。检查机器人是否曾就绪、就绪后失效次数、假腿数据问题以及三路共同覆盖。即使显示完成也要保存缺口和异常。长测仅复用第 2 段的静止观测命令，换用新目录和实际拟测时长。旧的 90 秒空载运动入口不适用于刚性带腿。

## 离场前，核对三路数据是否在同一时间段

在同一窗口运行下段，只读取已经写好的 CSV。若想先用[旧失败记录](../../results/manual_lab/20261122_152201/connected_static10s/round_status.json)演练，在仓库根目录指定已有项目 Python 为 `$studyPython`，再把 `$pairDir` 设成 `'results/manual_lab/20261122_152201/connected_static10s'`。只在同一电脑、同一会话的主机时钟下比较。

```powershell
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

## 四次到场怎么分工

| 建议日期 | 现场负责人 | 同学可以交付 |
|---|---|---|
| 1 月 5 日，第一次 | 完成上面两段记录，补齐安装信息。已有合格记录则直接复核 | 将新旧两次的三路时间画在同一张图上，每个会话共用一个时间零点 |
| 1 月 7 日，第二次 | 优先补采集缺口。若原厂拖动、支撑、关节保护和单人操作条件均已核实，按[采集说明](../../docs/DRAG_PATH_CAPTURE_WORKFLOW.md)争取同一动作独立示教 3 次，四点规则预先固定 | 给每条记录算四个位姿的差异、最大平滑改动和合格档位，保留失败记录 |
| 1 月 12 日，第三次 | 保持相同安装及任务，换一天再争取 3 次。记录任何工况改动 | 比较日内和跨日差异。固定平滑强度与逐条选强度使用同一组数据和预算 |
| 1 月 14 日，第四次 | 只补明确的缺项。核对原始目录、成功和失败次数、版本及备份 | 交付一张采集时序图、一张六维路径对比图和一张逐次结果表，核对中英文稿数字 |

如果第 2 次仍无法可靠拖动，使用现有 D1、D2 做离线平滑与节奏敏感性分析，剩余现场时间补跨日静止采集和安装证据。若有之前未回传的带腿实验，先单独审核其变朝向执行、机构相容性、关节保护、复位和受力标定证据，再评估能否增加负荷对照。静止记录和重复示教只支持测量与路径方法结论。工况个性化减载仍需独立动态对照。

## 同学复核用的四点基准

按[离线分析中的 spatial 函数](reanalyse.py)分别处理[示教 D1](../../results/manual_lab/drag_path_20261128T135658Z_0cb046a3/recording_manifest.json)和[示教 D2](../../results/manual_lab/drag_path_20261128T140341Z_48e389b6/recording_manifest.json)。下列索引从 0 开始，指空间采样后的节点。位置差为三维欧氏距离，姿态差为相对旋转的最小转角。这里只按旧论文规则将最大 Y 点作前伸标记。新采集前先核实实际前伸方向、坐标和任务定义。

| 对齐标记 | D1 索引 | D2 索引 | 位置差 mm | 姿态差 ° |
|---|---:|---:|---:|---:|
| 起点 | 0 | 0 | 22.60 | 10.44 |
| 最高 Z 点 | 1089 | 816 | 179.82 | 15.94 |
| 最大 Y 点 | 1245 | 1299 | 57.60 | 9.44 |
| 终点 | 2628 | 2501 | 21.23 | 9.76 |

两次最高点沿 Z 相差 88.00 mm，三维位置相差 179.82 mm。两条示教只用来检查几何差异，不作为等任务负荷对照。新记录先以第一条合格示教为固定参考，在看受力结果前记录共同任务容差。目标为两天各 3 条，实际获得几条就报告几条。

**离场记录可直接复制**

```text
日期与提交号 ______   本次目录 ______   安装版本 ______
drive1 / drive4 实际模式、使能和故障 ______   工具、TCP、负载、支撑 ______
独立采集状态 ______   行数 ______   实际跨度 ____ s   最大间隔 ____ ms
联合静止状态 ______   运动命令条数 ____   三路首尾重叠 ____ s
就绪后失效 ____ 次   假腿 / 位姿 / 受力最大间隔 ____ / ____ / ____ ms
首个异常及日志路径 ______   文件关闭和回传结果 ______   下一步 ______
```
