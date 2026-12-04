# GPT-CV 与 Gemini-CV 的合成交叉验证

## 复现方法

从本仓库运行 `scripts/cross_validate.py`，传入 Gemini-CV `d8fac2872ba4f4339d638edcf67cd2f6a1d96190` 的检出路径。`--check` 逐项验证清单真值和补充用例的预期行为。用 `--gpt` 和 `--gemini` 指向基线检出，并省略 `--check`，即可复现第一轮修复前的观测。第一轮基线为 GPT-CV `2113c0a` 和 Gemini-CV `8e32019`，第二轮 GPT-CV 基线为 `e9d4c11`。报告可用 `--output` 保存为 JSON。

```sh
uv run --locked --python 3.11 python scripts/cross_validate.py --gemini ../Gemini-CV --output cross-validation-311.json --check
uv run --locked --python 3.13 python scripts/cross_validate.py --gemini ../Gemini-CV --output cross-validation-313.json --check
```

测试使用 Gemini-CV 验收清单中的 18 个文件、19 次运行，以及 10 组合成压力输入。先比较两个公开读取器在共同保留行上的时间、电位和电流，再把同一份规范数据按相同方向送入两个分析入口。多圈 CV 另用 GPT-CV 的公开预处理入口直接验证完整圈和方向序列。比较统一了电流阈值、原始 MAD 倍数、平滑物理宽度和多项式阶数，以及 120 mV 的最小持续观察宽度。合成曲线设剩余 iR 为零。各实现沿用自身的背景选择、恢复与滞回规则。带噪声的 Gemini-CV 用例仍应用清单配置的背景范围。

## 数值和复核结果

| 检查 | Gemini-CV | GPT-CV |
|---|---|---|
| 有持续边界真值的清单用例 | 14/14 在指定容差内，最大误差 1.071 mV | 14/14 在指定容差内，最大误差 1.014 mV |
| 5 个具备独立峰及其真值的峰位 | 最大误差 0.011 mV | 最大误差 0.630 mV，ESW 峰位为采样点 |
| 无噪声线性氧化 / 还原 | 1.585 / 0.015 V | 1.585 / 0.015 V |
| 上述线性扫描的事件电荷 | +5.8195 / −5.8195 mC/cm² | 两方向均为 5.8195 mC/cm²，沿扫描方向归一化，标记为部分观测 |
| 双圈 CV | 持续窗口 0.432778 V，局部峰电荷约衰减 61.1% | 识别两圈，持续窗口 0.432778 V，共同区间电荷约衰减 61.5% |
| 单调峰肩 | 持续边界 `REVIEW`，保留候选 | 事件标记 `OVERLAPPED`，质量为 `REVIEW`，保留约 1.501111 V 的阈值结果 |
| 周期平台 | 持续 `PASS` | 持续 `PASS`，周期波动未标记为孤立肩部 |
| 短扫描及末端深度掉流 | 持续 `REVIEW`，掉流案例保留 1.521111 V 的首次边界 | `INSUFFICIENT_TAIL`，均保留首个起点，持续边界留空 |
| 未达阈值的还原扫描 | `OUT_OF_RANGE`，限制 `< −0.5 V` | `CENSORED`，限制 `< −0.5 V` |
| 孤立尖点 | 首次 `REVIEW`，持续 `OUT_OF_RANGE` | `REVIEW`，实测支撑不足，删失留空 |

两个实现的 14 个持续边界真值用例中，结果间最大差为 2.085 mV，出现在噪声最大的用例。GPT-CV 识别仪器表头 `<I>/µA` 后，18 次总电流运行的共同保留行全部与 Gemini-CV 一致。缺测用例的第 57、277 行分别记录为缺测和被丢弃的行。其余一次运行的输入是电流密度列，Gemini-CV 的总电流输入契约返回 `INVALID_UNIT`，GPT-CV 在独立的密度通道读取该列。缺面积时，Gemini-CV 需要显式选择电流模式，GPT-CV 可自动用总电流。显式对齐到 0.037 mA（3.7×10⁻⁵ A）时，两边均给出 1.585 V，事件电荷为 2.153215 mC（0.002153215 C）。

基线对比定位了三项行为变化。GPT-CV 的单调肩部从 `PASS` 变为 `REVIEW`，孤立尖点取消正式删失。Gemini-CV 的末端深度掉流从持续 `PASS` 变为持续 `REVIEW`。短间断可使两个实现的首次边界不同，清单外的短前导反应保留该差异。

## 验证范围

- 跨仓库矩阵比较 ESW。GPT-CV 另用已知中点的合成 Fc/Fc⁺ 数据核对空白、剂量响应、扫速、独立复测、SWV 与参比换算。回归确认同一 XLSX 不同工作表可以作为独立采集，重复读取同一工作表及行范围只计一次。已匹配空白的中点约为 0.012 V。SWV 的 `full`、实测 100 Ω、仪器折算 40 Ω 返回 `UNUSABLE`。
- 批量平台由 `electrochem synthetic` 生成 46 个基准样品及其清单，再由 `electrochem dataset` 读回 CSV 并导出 JSON、CSV、XLSX 和诊断图。集成测试同时覆盖双向窗口两侧图、失败样品隔离、导入设置追溯及两个窗口下界的开闭性。复现命令见 [平台集成](platform.md)。
- Gemini-CV 第一轮文件回归覆盖 JSON、CSV、XLSX，以及默认总览与 10 张分图的 PNG、SVG、PDF 输出。样品生成中途失败时保留旧报告、清理新目录，并在批量错误中记录阶段。

数值误差和拒判行为基于合成曲线。阈值适用性、Fc/Fc⁺ 归属和实验重复性需用实测 CV/LSV、空白及独立复测评估。

第一轮问题记录见 [GPT-CV #1](https://github.com/yoimiya-610/GPT-CV/issues/1) 和 [Gemini-CV #1](https://github.com/yoimiya-610/Gemini-CV/issues/1)。第二轮记录见 [GPT-CV #3](https://github.com/yoimiya-610/GPT-CV/issues/3)、[GPT-CV #4](https://github.com/yoimiya-610/GPT-CV/issues/4) 和 [GPT-CV #5](https://github.com/yoimiya-610/GPT-CV/issues/5)。
