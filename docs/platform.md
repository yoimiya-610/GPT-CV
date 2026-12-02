# 批量分析与平台集成

## 命令行

在项目根目录同步依赖后，可以运行 `uv run --locked electrochem` 或 `uv run --locked python -m electrochem`。已安装的软件包提供同名 `electrochem` 命令。

```powershell
uv run --locked electrochem esw anodic-a.csv anodic-b.csv --direction anodic --metadata lsv.yaml
uv run --locked electrochem fc spike.csv --blank blank.csv --metadata spike.yaml --blank-metadata blank.yaml --concentration-mm 1.0 --solvent-id EC-DMC --dilution-fraction 0.005
uv run --locked electrochem dataset experiment.yaml --common-config configs/common.yaml --esw-config configs/esw.yaml --fc-config configs/fc.yaml --output-dir outputs/analysis --format json --format csv --format xlsx --plot-format png --plot-format pdf
uv run --locked electrochem synthetic --no-plots
uv run --locked electrochem dataset data/synthetic/dataset.json --format json --format xlsx
uv run --locked electrochem test -- -q
```

可在独立目录复现合成数据的批量导入、报告和图形输出。

```powershell
uv run --locked electrochem synthetic --output-dir synthetic-check
uv run --locked electrochem dataset synthetic-check/data/synthetic/dataset.json --output-dir synthetic-check/runs --format json --format csv --format xlsx --plot-format png
```

`--metadata` 读取 `TraceMetadata` 字段的 YAML 映射，例如 `reference_electrode`、`electrode_material`、`electrode_area_cm2`、`scan_rate_v_s` 和 `r_u_ohm`。使用 `--blank-metadata` 单独提供空白的实测元数据。多个不同制备条件、空白、剂量、扫速或复测由数据集清单表达。

`--diagnostics` 开启默认 PNG 图。可重复指定 `--plot-format`，选择 PNG、SVG 或 PDF。可用 `--plot-style monochrome` 和 `--dpi 300` 控制样式及光栅分辨率。分析报告对模拟输入保留 `synthetic` 标识。单文件和多文件模式用 `--synthetic-data` 指定，数据集在样品或轨迹上声明。

## 数据集清单

清单接受 YAML 或 JSON。点位和阈值按字段后缀中的单位提供。轨迹路径相对清单文件，也可使用绝对路径。同一个样品下的 `metadata` 用于提供明确共享的元数据。每条轨迹也可用 `{path, metadata, import_config, synthetic}` 映射提供覆盖。省略 `formulation_id` 时使用样品编号。

同一个映射内的重复字段会报错并指出行列位置。轨迹级 `import_config.column_map` 和 `import_config.units` 按字段覆盖公共配置，其他字段继承，报告记录合并后的设置。使用同一 XLSX 中的多条轨迹时，在每条轨迹的 `import_config.sheet_name` 中声明所在的数据工作表。

```yaml
schema_version: 1
samples:
  - method: esw
    sample_id: S1-A
    formulation_id: F1
    direction: anodic
    trace: lsv/S1-A.csv
    cycle2_data: lsv/S1-A-repeat-cycle.csv
  - method: esw-window
    sample_id: W1
    formulation_id: F1
    metadata:
      reference_electrode: Li/Li+
      electrode_material: platinum
      electrode_area_cm2: 0.20
      scan_rate_v_s: 0.05
      sample_state: fresh independent aliquots
    anodic:
      sample_id: W1-A
      trace:
        path: lsv/W1-A.xlsx
        import_config:
          sheet_name: Sweep
        metadata:
          r_u_ohm: 34
          ir_compensation_status: none
    cathodic:
      sample_id: W1-C
      trace:
        path: lsv/W1-C.csv
        metadata:
          r_u_ohm: 36
          ir_compensation_status: none
  - method: fc
    sample_id: C1
    formulation_id: F1
    metadata:
      reference_electrode: LTO
      electrode_material: platinum
      electrode_area_cm2: 0.20
      scan_rate_v_s: 0.05
    traces:
      - trace_id: spike-1
        trace: cv/C1-spike.csv
        fc_concentration_mm: 1.0
        solvent_id: EC-DMC
        dilution_fraction: 0.005
        reference_drift_bound_v: 0.001
    blank_cv:
      trace_id: blank
      trace: cv/C1-blank.csv
      fc_concentration_mm: 0
      solvent_id: EC-DMC
      dilution_fraction: 0.005
    concentration_series:
      - trace_id: dose-0-5
        trace: cv/C1-dose-0-5.csv
        fc_concentration_mm: 0.5
        solvent_id: EC-DMC
        dilution_fraction: 0.005
```

ESW 可选 `ocp_v`。Fc 的多扫速和独立复测放入 `traces`，其中独立复测填写 `replicate_id`。不同剂量放入 `concentration_series`。还可声明 `swv_data`、`prior_window_v`、`reference_calibration`、`blank_reference_alignment` 和 `experiment_metadata`。这些字段沿用 Python 数据模型，`swv_data` 中用 `trace` 指定净电流数据文件。每个 Fc 样品内的各轨迹编号应唯一。

## 报告与程序联接

每批运行在指定父目录内创建一个独立运行目录，CLI 输出该目录的完整路径。

| 文件 | 内容 |
|---|---|
| `reports/NNNN.json` | 单样品全量结果、分析时间、版本、完整分析和导入配置、来源、哈希、单位、电极、参比、QC、评分、错误和实验建议 |
| `batch.json` | 请求 JSON 汇总时生成。含样品顺序、失败统计、描述符和分项报告相对路径 |
| `summary.csv` | 请求 CSV 汇总时生成。保留缺失值和样品顺序，可导入批量筛选平台 |
| `summary.xlsx` | 请求 XLSX 汇总时生成。含 `Samples` 描述符和 `Sources` 来源索引 |
| `diagnostics/` | 已请求并成功绘制的诊断图。双向窗口各出一张方向图 |
| `analysis.log` | JSON Lines 运行日志，含每项结果、样品失败和产物失败 |

批次汇总默认生成 JSON 与 CSV。逐样品证据文件始终生成，汇总行可追溯到证据文件。CSV 中疑似公式的文本以单引号导出，原始标识可从 JSON 读取。JSON 的不可用数值为 `null`，CSV 和 XLSX 使用空单元格。汇总分别记录首次与持续窗口的下界及开闭性。方向通过但组合边界未能形成有效窗口时，报告保留方向证据并给出组合边界的复核建议。

进程退出码 `0` 表明已完成且产物写入成功。正常运行后的质量门控拒发、删失和待复核仍有独立科学状态。退出码 `1` 表明存在样品失败或产物失败，可用报告和日志定位，其他样品已继续处理。退出码 `2` 表明命令、清单结构或全局配置有误。

```python
from electrochem import ExperimentConstraints, analyze_esw_batch, analyze_fc_batch

constraints = ExperimentConstraints(maximum_fc_concentration_mm=1.5)
# anodic 和 cathodic 是 LSVInput，spiked_with_controls 是 CVInput。
esw_records = analyze_esw_batch([anodic, (anodic, cathodic)])
fc_records = analyze_fc_batch([spiked_with_controls], constraints=constraints)
for record in (*esw_records, *fc_records):
    print(record.sample_id, record.outcome, record.failure, record.recommendation)
```

Python 批量 API 接收已构建的样品模型，按输入顺序返回 `AnalysisRecord`。文件导入失败的隔离由清单和 CLI 入口处理。已有单项 API 照常使用，也可把其结果直接传给 `recommend_next_experiment(result, constraints)`。

## 实验建议与实测校准

实验建议依据 QC 和当前证据选择一项后续操作。通过条件的样品可以结束分析。需要延长扫描时，只有显式提供同参比的许可电位范围，且边界在已测终点之外，建议才包含许可限值。竞争 Fc 峰对的补充剂量来自 `FcConfig.additional_fc_concentration_mm`，只有上限允许时才写入数值。所有待执行建议要求人工审批。

CLI 可通过 `--constraints` 载入许可范围。以下仅展示字段和单位，实际值由具体电极、参比、化学体系和仪器限制决定。

```yaml
minimum_potential_v: 2.0
maximum_potential_v: 4.3
reference_electrode: Li/Li+
maximum_fc_concentration_mm: 1.5
```

1. 先用带原始表头和仪器记录的样本验证列映射、单位、时间轴及部分补偿信息。核对报告中的源文件 SHA-256 和换算系数。
2. 用独立空白、稳定体系和同配方复测估计仪器噪声、分辨率及参比漂移。保留用来设定参数的样本和用于检验参数的样本。
3. 对 ESW 比较静默段、阈值敏感性、持续区和不同扫速的边界偏移。按几何面积和实验定义选定电流或电流密度阈值。
4. 对 Fc 比较匹配空白、浓度响应、扫速和复测。分开记录归属正确率、正式内标覆盖率、中点误差和不发布原因。
5. 锁定 YAML 后对保留样本重新评估，按仪器、参比、扫速和采样步长报告。合成验收中的峰位和边界误差用于开发回归，实测精度由后续实验给出。
