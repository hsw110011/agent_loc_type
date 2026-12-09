# Skill：辅助定位方式推荐步骤

按顺序执行，判据见 Rule，格式见 Schema。

## 第一步：界定范围
用黄芯黑边线确认真实融合区域及其中道路；线内作证据，线外仅作上下文。

## 第二步：记录道路与结构密度证据
沿同一路带前、中、后段观察并写入 `visual_evidence`：
- **结构疏密**：查看两侧是否有成片树木/连续树带、灌木树篱、建筑棚屋、院墙围栏、停放车辆、坡坎或弯折；只要沿路存在密集林木或构筑物即属 `dense`（不要求连续建筑立面，也不必数清树冠下单株树干）。仅当沿路为大片开阔农田/广场/草地，或长直单一平行边界且缺乏沿路变化时才属 `sparse_or_repetitive`。
- **路面与接续**：结合路面边缘及暗带两端走向判断道路是否连续可通行；暗带疑为沟渠或非道路时保留不确定。

## 第三步：按顺序评估并推荐
1. **structure_density 与 lio_slam**：结构密集（`dense`）即填 `lidar_inertial_slam=suitable` 并推荐 `lidar_inertial_slam`；树冠遮挡导致地面细节不确定时仅将状态设为 `requires_validation`，切勿改选 `wheel_io`。
2. **wheel_io**：仅在 `sparse_or_repetitive`（`lio_slam` 不适用）且路带连续可通行时考虑短时延续位姿。
3. **GPS**：按沿路天空开阔度及连续树冠、近路建筑、桥面等线索填 GPS 两项；仅前两项均 `unsuitable` 且满足 GPS 条件时选择。
4. **不确定性**：均缺充分依据时按 Rule 给暂定项并标记 `requires_validation`。

## 第四步：完成输出
以 `visual_evidence` 支撑 `assessment` 五项与 `recommended_method`；`reason` 直接描述环境（不提及 Rule、Skill、字段名或“优先级”）；`limitations` 写本区域特有待验证项；按 Rule 填 `recommendation_status`。
