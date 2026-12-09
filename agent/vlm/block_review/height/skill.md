# Skill：高程结构评估步骤

1. **定位目标路面**：先用第 1 张带黄框 RGB 上下文看道路走向、地形与可能遮挡，再在第 2 张局部 RGB 中心附近约 10 m 辨认道路、广场或场院。
2. **核对数据**：检查第 2、3 张关键位置对齐情况及白色无数据覆盖范围，按 Rule 填写 `data_check`（疑似异常须写图像依据）。
3. **同位置比高差**：在第 2 张定位路面并在第 3 张读取路面颜色，对比路侧结构的高低、轮廓与分布写入 `height_comparisons.road_and_surroundings`（路面未必在色带最低端，端点同色可能来自饱和，白色无数据不计作低处）。
4. **沿路区分度与遮挡**：用 RGB 定道路几何，在 DSM 沿路比较至少两处两侧高低轮廓与排列，写入 `height_comparisons.along_road` 和 `longitudinal_comparisons`；在 `height_comparisons.overhead_occlusion` 记录树冠/桥面遮挡线索或写明未见迹象。
5. **输出与核对**：逐图写 `observations`，写 `height_check.evidence` 并按 Rule 填各字段、置信度与 `uncertainty`；最后依次填写 `verdict.evidence_refs`、`verdict.reason`、`verdict.result`。理由只能引用已记录且可定位的证据，不补写未观察到的地物、数值或车端 BEV 内容；证据矛盾或关键项缺失且其余证据不足以独立满足 Rule 时，选「证据不足」并写明缺项。
