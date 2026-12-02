# 电化学数据自主分析引擎

本项目面向锂电池电解液筛选，已实现公共数据处理、表观 ESW 判别和质量控制，以及 Fc/Fc⁺ 峰对归属、交叉验证与内标换算。

## 项目使用说明

本项目通过命令行和 Python API 使用。通常先整理仪器导出文件和实验元数据，再运行分析，最后查看汇总、逐样品报告和诊断图。

| 要完成的工作 | 入口 |
|---|---|
| 暂无实验数据，体验完整流程 | [合成数据快速体验](#合成数据快速体验) |
| 查找单向表观稳定边界或提取 Fc 内标 | [准备实测输入](#准备实测输入) · [单文件与同条件多文件](#单文件与同条件多文件) |
| 计算双向表观窗口或处理多扫速、浓度梯度和对照 | [使用数据集清单](#使用数据集清单) |
| 解读数值、质量标记和失败信息 | [查看与解读报告](#查看与解读报告) |
| 集成到 Python 脚本 | [在 Python 中运行](#在-python-中运行) |

### 安装与启动

在项目根目录打开 PowerShell。已安装 `uv` 时，执行以下命令。依赖版本由仓库的 `uv.lock` 固定。

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
$env:UV_PYTHON = '3.13'
uv sync --locked
uv run --locked electrochem --version
uv run --locked electrochem --help
```

Python 3.10 也已通过测试。需要使用独立的 3.10 环境时，在专用 PowerShell 窗口设置 `$env:UV_PROJECT_ENVIRONMENT = '.venv310'` 和 `$env:UV_PYTHON = '3.10'`，再执行 `uv sync --locked`。在同一窗口运行后续命令可沿用指定的解释器。已安装本项目的软件包也可直接运行 `electrochem` 或 `python -m electrochem`。

### 合成数据快速体验

以下示例生成 46 个合成基准场景并读回 CSV，随后输出 JSON、CSV 和 Excel 汇总。生成文件集中在 `outputs/readme-demo/`，输入和报告均带有合成数据标记。

```powershell
$demoDir = Join-Path $PWD 'outputs/readme-demo'
uv run --locked electrochem synthetic --output-dir $demoDir --no-plots --no-stress

$manifest = Join-Path $demoDir 'data/synthetic/dataset.json'
$analysisDir = Join-Path $demoDir 'analysis'
$runDir = uv run --locked electrochem dataset $manifest --output-dir $analysisDir --format json --format csv --format xlsx
$runDir
(Get-Content -LiteralPath (Join-Path $runDir 'batch.json') -Raw -Encoding utf8 | ConvertFrom-Json).totals
```

当前基准数据的 `completed` 为 46，`failed` 为 0。完成分析的样品仍可能出现删失、待复核或不发布正式内标。运行目录中的 `summary.xlsx` 适合浏览，`reports/` 保留每个样品的完整分析。

要生成全部噪声与分辨率压力结果和典型诊断图，运行 `uv run --locked electrochem synthetic --output-dir $demoDir`。此命令将完整验收报告写到 `$demoDir/outputs/reports/synthetic_validation.json`。

### 准备实测输入

保留仪器导出的原始行序、换向点、表头、带符号电流和可用时间列。常规文件可直接使用 CSV、TXT 或 XLSX。示例文件名、元数据和数值都应替换为实验记录。

| 准备事项 | 填写方式 |
|---|---|
| 每条轨迹的基础列 | 至少提供电位和电流。ESW 可使用总电流或电流密度。Fc 输入需要实测总电流及正反向扫描。时间和程序电位列有助于追溯 |
| 列名和单位 | 可识别 `Ewe/mV`、`I (µA)`、`time_s` 和 `j (mA/cm²)`。表头未声明单位时，在导入配置中明确提供 |
| 电极和参比 | 记录 `reference_electrode`、`electrode_material` 和 `electrode_area_cm2`。同名参比有多个实际标尺时，记录 `reference_scale_id` |
| 扫描和补偿 | `scan_rate_v_s` 使用 V/s，`temperature_k` 使用 K，`r_u_ohm` 使用 Ω。按仪器记录填写 `ir_compensation_status`。部分补偿可填写 `ir_compensation_fraction` 或已知的 `instrument_compensation_ohm` |
| Fc 对照 | 分别保存加标与同条件空白轨迹。记录浓度、溶剂、稀释分数和可用的参比漂移上限。两条轨迹均记录电极预处理、样品状态、温度和实测溶液电阻 |
| 双向 ESW | 准备同配方且条件可比的独立阳极和阴极轨迹。记录 `sample_state`、电极和扫速以支持配对 |

以下是与轨迹文件分开保存的元数据模板，例如 `anodic.yaml`。已知的未补偿实验可填 `none`，无法确认时填 `unknown`。

```yaml
reference_electrode: "Li/Li+"
electrode_material: platinum
electrode_preparation: polished before each sweep
electrode_area_cm2: 0.20
scan_rate_v_s: 0.05
temperature_k: 298.15
r_u_ohm: 34.0
ir_compensation_status: none
sample_state: fresh independent aliquot
```

以下 `instrument.yaml` 示例适用于无单位的自定义表头。将 `Voltage`、`Current` 替换为文件中的原始列名，并填入导出文件实际使用的单位。XLSX 有多个工作表时设置 `sheet_name`，表头位于第 3 行时设置 `header_row: 3`。

```yaml
import_config:
  column_map:
    potential: Voltage
    current: Current
  units:
    potential: mV
    current: uA
  header_row: 1
```

### 单文件与同条件多文件

在项目根目录替换下列输入路径。路径带空格时使用引号。

**单向 ESW。** 用 `--direction anodic` 或 `--direction cathodic` 声明扫描方向。可加 `--ocp-v` 提供 OCP，用 `--cycle2` 提供单个样品的第二圈。

```powershell
uv run --locked electrochem esw anodic.csv --direction anodic --metadata anodic.yaml --diagnostics
uv run --locked electrochem esw anodic-a.csv anodic-b.csv --direction anodic --metadata anodic.yaml --format xlsx
uv run --locked electrochem esw custom.csv --direction anodic --metadata anodic.yaml --common-config instrument.yaml
```

**Fc 内标。** 分别提供加标和空白的元数据。单条 CV 可先筛查候选峰。正式内标需要满足空白或浓度响应等证据与质量门控。

```powershell
uv run --locked electrochem fc spike.csv --metadata spike.yaml --blank blank.csv --blank-metadata blank.yaml --concentration-mm 1.0 --solvent-id EC-DMC --dilution-fraction 0.005 --reference-drift-bound-v 0.001 --plot-format svg
```

`--concentration-mm` 表示 mmol/L，`--dilution-fraction 0.005` 表示稀释分数 0.5%，`--reference-drift-bound-v 0.001` 表示 1 mV 漂移上限。同一命令直接传入多个文件时，每个文件是独立样品并共用该命令的选项。不同样品有独立元数据、空白对照或复测时，使用清单为每条轨迹指定条件。

### 使用数据集清单

双向窗口、不同元数据或混合任务使用一个 YAML 或 JSON 清单。把以下示例保存为 `experiment.yaml`，再把 `trace` 路径改成实际文件。相对路径从清单所在目录解析。样品级 `metadata` 供本样品的轨迹共用，轨迹也可声明自己的 `metadata` 和 `import_config`。

```yaml
schema_version: 1
samples:
  - method: esw-window
    sample_id: W1
    formulation_id: F1
    metadata:
      reference_electrode: "Li/Li+"
      electrode_material: platinum
      electrode_area_cm2: 0.20
      scan_rate_v_s: 0.05
      sample_state: fresh independent aliquot
    anodic:
      trace:
        path: lsv/anodic.csv
        metadata:
          r_u_ohm: 34.0
          ir_compensation_status: none
    cathodic:
      trace:
        path: lsv/cathodic.xlsx
        import_config:
          sheet_name: Sweep
        metadata:
          r_u_ohm: 36.0
          ir_compensation_status: none
  - method: fc
    sample_id: C1
    formulation_id: F1
    metadata:
      reference_electrode: "Li/Li+"
      electrode_material: platinum
      electrode_preparation: polished before each sweep
      electrode_area_cm2: 0.20
      scan_rate_v_s: 0.05
      temperature_k: 298.15
      sample_state: fresh matched aliquot
    traces:
      - trace_id: spike
        trace:
          path: cv/spike.csv
          metadata:
            r_u_ohm: 4.0
            ir_compensation_status: none
        fc_concentration_mm: 1.0
        solvent_id: EC-DMC
        dilution_fraction: 0.005
        reference_drift_bound_v: 0.001
    blank_cv:
      trace_id: blank
      trace:
        path: cv/blank.csv
        metadata:
          r_u_ohm: 4.1
          ir_compensation_status: none
      fc_concentration_mm: 0.0
      solvent_id: EC-DMC
      dilution_fraction: 0.005
```

```powershell
uv run --locked electrochem dataset experiment.yaml --common-config configs/common.yaml --esw-config configs/esw.yaml --fc-config configs/fc.yaml --output-dir outputs/analysis --format json --format csv --format xlsx --plot-format png --plot-format pdf
```

- 单向 ESW 清单项用 `method: esw`，填写 `direction` 和 `trace`，可追加 `ocp_v` 和 `cycle2_data`。
- Fc 多扫速和独立复测加入 `traces`，独立复测填写不同的 `replicate_id`。不同剂量加入 `concentration_series`。同一样品中的 `trace_id` 应唯一。更完整的清单字段见 [批量分析与平台集成](docs/platform.md)。
- `--common-config` 管理导入和预处理。ESW 阈值、持续区和质量门限使用 `--esw-config`，Fc 峰对、归属及内标门控使用 `--fc-config`。默认配置位于 `configs/`。实测调参时可复制相应 YAML，只覆盖有实验依据的参数。
- `--constraints` 可载入实验许可范围的 YAML。电位限制用 `minimum_potential_v`、`maximum_potential_v` 和相同的 `reference_electrode` 声明，Fc 剂量上限用 `maximum_fc_concentration_mm` 声明。报告中的待执行建议需要人工审批。

### 查看与解读报告

CLI 会在 `--output-dir` 下新建 `run-时间-编号/` 并打印其完整路径。默认父目录为 `outputs/analysis/`。

| 输出 | 用途 |
|---|---|
| `batch.json` / `summary.csv` / `summary.xlsx` | 批量查看样品状态、主要电位、QC、失败和下一步行动。默认生成 JSON 和 CSV。指定 `--format` 后按所选格式输出，可重复指定以同时生成多种格式 |
| `reports/0001.json` 等 | 逐样品完整证据。查看分析条件、单位、文件路径和哈希、原始与校正结果、评分明细及建议 |
| `diagnostics/` | 请求图形后生成。用 `--diagnostics` 生成 PNG，或重复指定 `--plot-format png`、`--plot-format svg`、`--plot-format pdf`。可用 `--plot-style monochrome` 和 `--dpi 300` |
| `analysis.log` | 逐样品的运行和故障日志。遇到导入、计算或导出问题时可按样品编号定位 |

- **ESW** 优先查看 `analysis_status`、`esw_quality_grade`、`esw_first_onset_v` 和 `esw_sustained_onset_v`。首次事件可能是局部峰。持续边界表示所设扫描和阈值下的表观响应。若状态为 `CENSORED`，结合 `esw_censored_limit_v` 和 `esw_censoring_relation` 阅读观测限值。双向窗口查看 `esw_sustained_width_v` 或 `esw_sustained_lower_bound_v`。
- **Fc** 正式内标使用 `fc_e_half_v`，候选中点在 `fc_e_mid_candidate_v`。正式值空白时查看归属评分、内标质量评分、QC 和建议。换算其他电位时使用相容参比标尺和已通过门控的 Fc 结果。
- **状态和退出码** `outcome=completed` 表示分析完成，结果仍可能删失、待复核或拒发正式值。进程退出码 `0` 表示批次与产物写入完成，`1` 表示部分样品或产物失败且批次继续处理，`2` 表示命令或全局配置有误。PowerShell 可用 `$LASTEXITCODE` 查看。结果缺失在 JSON 中为 `null`，在 CSV 和 Excel 中为空白。

| 遇到的问题 | 检查位置 |
|---|---|
| 文件无法读取或无法识别列 | 检查清单相对路径、文件扩展名、文本编码、单位、表头行和工作表名 |
| 双向窗口没有完整宽度 | 在逐样品 JSON 中查看两侧边界、删失关系和条件比较。确认配方、参比、样品状态与扫描条件 |
| Fc 有候选中点而正式值为空 | 查看 `gate_reasons`、评分和诊断图。重点核对空白可比性、两支峰、参比漂移和竞争峰证据 |
| 批次中有错误 | 查看 `batch.json` 的失败统计及对应的 `reports/NNNN.json`、`analysis.log`。修正相关样品后可单独重跑 |

### 在 Python 中运行

以下示例可在完成 [合成数据快速体验](#合成数据快速体验) 后保存为 `demo_api.py`，再用 `uv run --locked python demo_api.py` 执行。它读取合成 CSV、使用各轨迹自己的元数据、运行批量 API，并把一个同参比的示例电位换算到 Fc 标尺。

```python
import json
from pathlib import Path

from electrochem import analyze_esw_batch, analyze_fc_batch, convert_potential_to_fc
from electrochem.core import CVInput, CVTrace, LSVInput, TraceMetadata, read_trace
from electrochem.fc import ReferencedPotential

root = Path("outputs/readme-demo/data/synthetic")


def load_trace(case_id, filename):
    folder = root / case_id
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    spec = next(item for item in manifest["traces"] if item["file"] == filename)
    trace = read_trace(folder / filename, metadata=TraceMetadata(**spec["metadata"]), synthetic=True)
    return trace, spec["experiment"]


lsv, _ = load_trace("esw_clean_anodic", "lsv.csv")
esw = analyze_esw_batch([
    LSVInput(sample_id="ESW-demo", formulation_id="F1", trace=lsv, direction="anodic"),
])[0]
print(esw.result.status.value, esw.result.onset_potential_v)

spike, spike_info = load_trace("fc_ideal", "cv_0.csv")
blank, blank_info = load_trace("fc_ideal", "blank.csv")
fc = analyze_fc_batch([
    CVInput(
        sample_id="Fc-demo",
        formulation_id=spike_info["formulation_id"],
        traces=(CVTrace(trace=spike, **spike_info),),
        blank_cv=CVTrace(trace=blank, **blank_info),
    ),
])[0]
print(fc.result.status.value, fc.result.e_half_v)
print(fc.recommendation.action)

if fc.result.e_half_v is not None:
    potential = ReferencedPotential(
        values_v=0.10,
        reference_electrode=spike.metadata.reference_electrode,
        reference_scale_id=spike.metadata.reference_scale_id,
    )
    converted = convert_potential_to_fc(potential, fc.result)
    print(converted.values_v, converted.reference_electrode)
```

接入真实数据时，`read_trace` 使用实测元数据，批量分析按输入顺序返回记录。集成程序可用 `record.outcome`、`record.failure`、`record.result` 和 `record.recommendation` 驱动后续处理。首次接入某台仪器时，先用少量实测导出、匹配空白和独立复测核验单位、iR、采样、阈值和参比漂移，再用于大批量筛选。 [实测校准步骤](docs/platform.md#实验建议与实测校准) · [合成验收范围](docs/simulation_validation.md)

## 环境与测试

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --python 3.13 --locked
uv run --locked pytest
```

Python 3.10 的独立环境设置见 [安装与启动](#安装与启动)。

## 公共处理示例

```python
from electrochem.core import (
    TraceMetadata,
    continuous_segments,
    load_common_config,
    prepare_trace,
    read_trace,
    smooth_and_differentiate,
)

config = load_common_config("configs/common.yaml")
metadata = TraceMetadata(
    reference_electrode="Li/Li+",
    electrode_area_cm2=0.2,
    scan_rate_v_s=0.05,
    r_u_ohm=30.0,
    ir_compensation_status="none",
)
trace = read_trace("scan.csv", config.import_config, metadata=metadata)
prepared = prepare_trace(trace, config, direction="anodic")
for branch in prepared.branches:
    signal = continuous_segments(branch, "current_density_ma_cm2", config.scan)
    for segment in signal.segments:
        filtered = smooth_and_differentiate(segment.potential_v, segment.values, config.signal)
        print(segment.source_indices, filtered.first_derivative)
```

对 CV 使用 `prepare_trace(trace, config)`。通过 `prepared.cycles` 查看完整和未完成的循环。循环可以共享换向或起始电位交点的采样记录，范围由原始样本索引定位。后续分析输入 `LSVInput`、`CVTrace` 和 `CVInput` 引用同一 `TraceData` 模型。

## 单向表观 ESW

将一次 LSV 或已经分离的单向 CV 扫描交给 `analyze_esw`，沿用前例中的 `trace`。

```python
from electrochem.core import LSVInput, to_json
from electrochem.esw import analyze_esw, load_esw_config

esw_config = load_esw_config("configs/esw.yaml", common=config)
sample = LSVInput(sample_id="S1", formulation_id="F1", trace=trace, direction="anodic")
result = analyze_esw(sample, esw_config)
print(result.status.value, result.first_onset_potential_v, result.onset_potential_v)
report_json = to_json(result)
```

- 起始静默段或 OCP 候选段采用稳健线性背景，从未平滑残差估计 MAD 噪声。方向归一化后高阈值为 `max(绝对阈值, 6 × 噪声)`，默认密度绝对阈值为 0.10 mA/cm²。缺少面积且只有总电流时，使用独立的 0.10 mA 默认值，可用 `absolute_threshold_ma` 覆盖。
- `first_onset_potential_v` 是首个有效正向事件的高阈值交点。`onset_potential_v` 是与扫描末端相连的持续区起点。默认要求持续区宽度至少 50 mV、超阈宽度至少占 95%、每处低阈间断至多 10 mV。可核验的短缺口可解释正向事件为何在缺口后重新开始。平台允许通过，局部峰的末端下降侧若未充分观测则留在截断状态。
- `CENSORED` 输出实测极值及不等式方向。阳极为 `>`，阴极为 `<`。`INSUFFICIENT_TAIL`、`PASSIVATION_LIKE`、`ALREADY_REACTIVE` 与 `REVIEW` 分别表示截断、反应后持续衰减、起始即反应及待复核。候选和中间曲线保存在 `diagnostics`。这些特征对应给定实验条件和阈值下的表观响应。
- `diagnostics.sensitivity` 记录各绝对设定与 MAD 提升后的实际阈值。可另外配置 `raw_threshold_ma_cm2` 或 `raw_threshold_ma`，在未扣背景的方向归一化电流上独立计算阈值交点。
- 双切线与导数结果分别记录在 `tangent_onset_v` 和 `derivative_onset_v`，拟合区间、判据和失败原因在 `diagnostics`。`quality_grade` 独立于检测状态。严重峰壁重叠或未达到质量底线时，持续边界留空，候选与敏感区间保留。
- `ReactionEvent.charge` 记录操作性事件区间、积分数值、单位及积分坐标。明确分离且观测完整的单峰也填入对应峰电荷。有第二圈时，将其 `TraceData` 作为 `LSVInput.cycle2_data`。对条件可比的峰报告峰位变化、峰电流变化及共同电位区间的电荷衰减。

## 双向表观窗口

```python
from electrochem.esw import analyze_esw_window

window = analyze_esw_window(anodic_input, cathodic_input, esw_config)
print(window.first.width_v, window.sustained.width_v)
print(window.sustained.lower_bound_v, window.sustained.lower_bound_inclusive)
```

优先使用独立的阳极和阴极扫描。配方、参比电极、工作电极材料、扫速及 `TraceMetadata.sample_state` 须支持配对。同一配方的独立样品可使用不同样品编号。电位标尺标识、几何面积、温度、电极预处理和 iR 状态也会在可用时核对。精确窗口来自两侧实测的边界差。单侧或双侧有效删失可得到严格下界，观测不足或条件不可比时保留两侧结果供复核。

拟合、峰电荷、质量门控和不确定度的具体定义见 [ESW 科学原理](docs/esw_methods.md)。

## Fc/Fc⁺ 分析

```python
from electrochem.core import CVInput, CVTrace
from electrochem.fc import analyze_fc_peaks, load_fc_config

fc_config = load_fc_config("configs/fc.yaml", common=config)
spiked = CVTrace(
    trace_id="A-spiked", trace=spiked_trace, fc_concentration_mm=1.0,
    formulation_id="A", solvent_id="EC-DMC", dilution_fraction=0.005,
    reference_drift_bound_v=0.001,
)
blank = CVTrace(
    trace_id="A-blank", trace=blank_trace, fc_concentration_mm=0.0,
    formulation_id="A", solvent_id="EC-DMC", dilution_fraction=0.005,
)
fc = analyze_fc_peaks(CVInput(sample_id="S1", formulation_id="A", traces=(spiked,), blank_cv=blank), fc_config)
print(fc.status.value, fc.e_mid_candidate_v, fc.e_half_v)
```

`spiked_trace` 和 `blank_trace` 是分别读取的实测 `TraceData`，各自携带扫速、温度、电极、参比及 iR 元数据。示例中的浓度单位为 mmol/L，稀释分数和漂移上限应按实验记录填写。单条 CV 可获得候选峰对、原始和校正中点及独立质量评分。正式 `e_half_v` 需要合格的空白或双分支浓度响应，以及稳定性、拟合、信噪和歧义检查。

将同扫速的不同剂量放入 `CVInput.concentration_series`。同剂量多扫速及独立复测放入 `CVInput.traces`，独立复测使用不同的 `CVTrace.replicate_id`。指定 `FcConfig.primary_trace_id` 可固定发布内标所依据的轨迹。可选 `CVInput.swv_data` 提供 SWV 净峰位置证据。分析记录每条轨迹的实验条件可比性。

通过质量门控后，可用 `convert_potential_to_fc` 换算带参比标识的标量或数组。同参比标尺须与 Fc 结果一致。使用 LTO 等其他参比时，Li/Li⁺ 跨参比换算需要同体系、带不确定度的 `ReferenceCalibration`。

空白可比条件、基线模型及门控公式见 [Fc 方法说明](docs/fc_methods.md)。

## 合成数据验收

```powershell
uv run --locked python -m electrochem.simulation.validate
```

命令生成参数化与独立物理模型的数据和真值清单，运行噪声与采样分辨率矩阵，写入 JSON 验收报告并分别生成 ESW 和 Fc 诊断图。可用 `--output-root` 指定输出目录，或用 `--no-datasets`、`--no-plots`、`--no-stress` 跳过相应产物。模型、误差定义、结果与适用范围见 [合成数据验收说明](docs/simulation_validation.md)。

## 批量分析与导出

```powershell
uv run --locked electrochem esw sweep.csv --direction anodic --metadata trace.yaml --diagnostics
uv run --locked electrochem dataset experiment.yaml --format json --format csv --format xlsx --plot-format svg
```

批量命令保留每个样品的 JSON 证据、配置、源文件哈希、QC 和补充实验建议，支持选择 JSON、CSV 和 Excel 批量汇总以及 PNG、SVG 和 PDF 诊断图。样品读取或分析失败后，批次继续处理其他样品。数据集清单、Python API、退出码和实测参数校准见 [批量分析与平台集成](docs/platform.md)。

## 导入与追溯

- 支持 CSV、TXT、XLSX。文本可自动识别逗号、分号、制表符、竖线和空白分隔。支持 `Ewe/mV`、`<I>/µA`、`time_s`、`j (mA/cm²)` 和 `Potential (mV vs Li/Li+)` 等表头。无单位表头需要配置单位。多工作表文件需要明确工作表。
- 非标准仪器列名用 `import_config.column_map` 映射，键为 `potential`、`current`、`current_density`、`time` 或 `programmed_potential`。可用 `units`、`header_row`、`sheet_name`、`encoding` 和 `decimal_separator` 声明导出细节。显式映射优先，表头中的单位和电位参比须与显式声明相符。SI 前缀区分大小写。
- `TraceData` 保存只读测量数组，`source` 保存原始数据单元格、文件哈希、工作表和单位换算，`source_rows` 保留原始行号。可通过 `to_serializable` 或 `to_json` 导出模型、中间结果与 QC，缺失数值表示为 `null`。
- iR 补偿使用带符号总电流与剩余未补偿电阻。仪器折算电阻 `instrument_compensation_ohm` 优先于部分补偿百分比。声明 `full` 且提供折算电阻时，两项电阻必须一致。仅有密度时，需要工作电极几何面积才能恢复总电流。明显电位折返、重复电位或扫描跨度畸变会标记并保留导出轴供复核。
- 信号处理使用以 V 定义的窗口。等距区间用 Savitzky–Golay，非等距区间直接在测量坐标拟合局部多项式，导数相对于有符号电位。时间重置、有冲突的时间戳、轴断档和长缺口保留为分段。仅在测量电位明确、邻域支持足够时插补短缺测电流，插补标记与原始记录一起保留。
- `fit_robust_line` 在调用方选定的静默区上估计背景和 MAD 噪声。`detect_peaks` 报告以 V 计的半突出度宽度。`refine_peak` 在原采样点上估计连续峰位，拟合不可靠时返回带 QC 的离散候选。

与 Gemini-CV 的合成输入交叉验证命令与逐用例结果见[交叉验证记录](docs/cross_validation.md)。
