# 控制器设置自动读取：离线与网络预检验证

日期：2026-11-28。分支：`paper-personalized-load`。

## 已验证

```powershell
& 'D:\rehab_robot\.venv\Scripts\python.exe' -m pytest -c pytest-core.ini -q tests/test_read_robot_setup.py tests/test_robot_setup_metadata.py
```

结果：36 passed，0.67s。覆盖读取命名工具/工件、SDK工具组、Base/法兰/缓存状态的真实字段契约；保留实际零值与查询缺项，拒绝非法矩阵和缺失缓存；不访问写接口；保持旧工具元数据字段不变。CLI覆盖真实NetworkProbeResult返回类型、网络不通/本地接口不符不构造SDK、失败/取消后的清理、清理失败留档及已有目录拒绝覆盖。测试使用替代SDK对象，不加载原生连接。

## 本机实际预检

- [首次报告](../../results/manual_lab/20261128_robot_setup_network_precheck_01/robot_setup.json)：真实网络返回为NetworkProbeResult，首版CLI错误地按dict调用，记录AttributeError。已修正to_dict转换并添加真实返回类型回归；原失败目录未覆盖。
- [修正后报告](../../results/manual_lab/20261128_robot_setup_network_precheck_02/robot_setup.json)：NETWORK_UNREACHABLE，6666与7777均无连接，路由选用10.31.104.74。sdk_connection_attempted=false，未构造SDK或读取机器人设置，未发运动或写参数。

当前聊天电脑无法连接不等于控制器自身离线。旧采集电脑192.168.50.209的现场命名工具/坐标读取尚待运行；本次没有新增真实工具参数或带腿轨迹结果。测试通过和CAPTURE_COMPLETE均不替代安装几何、工具标定有效性或运动审核，ready_for_execution始终false。

现场入口见[读取步骤](../ROBOT_SETUP_READBACK_WORKFLOW.md)。本轮未改动90秒曲线、配置中的运动保护阈值或刚性连接执行阻止。
