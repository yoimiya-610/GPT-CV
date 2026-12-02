# 电化学数据自主分析引擎

本项目面向锂电池电解液筛选，已实现公共数据处理、表观 ESW 判别和质量控制，以及 Fc/Fc⁺ 峰对归属、交叉验证与内标换算。

## 环境与测试

```powershell
$env:UV_CACHE_DIR = Join-Path $PWD '.uv-cache'
uv sync --python 3.13 --locked
uv run --locked pytest
```

Python 3.10 可通过设置 `UV_PROJECT_ENVIRONMENT=.venv310` 后单独同步。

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
