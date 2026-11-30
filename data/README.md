# 数据与历史会话归档

## 当前文件

| 文件或目录 | 内容 |
|---|---|
| `experiment_data.zip`、`experiment_summary.csv` | 原有参考数据与模型资产；现有代码仍使用，保持原字节 |
| `legacy_lab_sessions_20261130.zip` | 原来展开在results根目录的740个早期真机、失败和诊断文件，原路径保留为ZIP成员名 |
| `legacy_lab_sessions_20261130_manifest.json` | 归档SHA256、逐文件大小及SHA256、原提交与旧六文件子归档来源 |
| `results/manual_lab/`（仓库根目录） | 当前日期化原始记录、几何设计和复核，保持原路径和字节 |

历史ZIP约31.8MB，原展开文件约112.2MB。归档前后逐文件内容核验通过。旧`lab_evidence_20261114.zip`只包含其中6个文件，已核对完全重复后合并，不继续保留另一份子集。旧一次性运动脚本不属于归档的数据清单，已从工作树删除；Git可恢复。

**这些历史记录包含真实设备数据，不能称为合成测试输出。** `hardware_accessed=false`的预览元数据只描述预览步骤，不能据此否定同会话的真实执行。

## 查看或解压

先核对整个ZIP的SHA256与manifest中`archive_sha256`一致。只读列出内容：

```powershell
.\.venv\Scripts\python.exe -m zipfile -l data/legacy_lab_sessions_20261130.zip
```

需要复算某次旧记录时解压到一个新缓存目录，例如：

```powershell
.\.venv\Scripts\python.exe -m zipfile -e data/legacy_lab_sessions_20261130.zip .cache/legacy_lab_sessions
```

原路径以`results/`开头，例如解压后的`.cache/legacy_lab_sessions/results/empty_load_118/anchor.json`。日期复核中提及的旧`results/...`路径按该归档内部路径解释。不要把历史会话重新当成当前运动目录。

两个离线训练测试需要的旧起点已单独复制为[测试夹具](../tests/fixtures/README.md)，按原字节和SHA核对，测试不再依赖展开的旧现场目录。旧实验状态、记录中的绝对路径与原哈希未改写。
