# 软件验证记录

当前离线回归统一由仓库根目录的`pytest-core.ini`发现`tests/`。运行命令：

```powershell
.\.venv\Scripts\python.exe -m pytest -c pytest-core.ini -q
```

11份历史累计JUnit XML已合并为[历史测试表](historical_test_runs.csv)，保存原路径、当时计数、时间、状态和SHA256。原XML可从提交`c74eb7ab`按路径恢复。历史计数不能相加，也不能当作当前版本已通过测试；现场和论文证据以[结果索引](../RESULTS_INDEX.md)为准。

专题开发记录保留：[采空间路径](DRAG_PATH_CAPTURE_2026-11-28.md)、[读取工具设置](ROBOT_SETUP_READBACK_2026-11-28.md)。这些是对应日期的软件验证，不是实机优化结果。

2026-11-30本次清理后：**31个测试文件、882项全部通过，耗时418.36秒，无失败或跳过。** 其中原白名单遗漏5个当前文件、77项检查，现已统一自动发现。两个历史起点测试已改读独立夹具，52项定向检查也通过。

全量详细JUnit产物存`.cache/repository_cleanup_tests.xml`，不再重复提交完整测试日志。验证仅使用离线数据和替代设备接口，未连接或控制设备。
