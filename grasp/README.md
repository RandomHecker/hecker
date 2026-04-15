# grasp

這個目錄現在包含一套可直接擴充的自動夾取骨架，重點放在三件事：

1. 先比較 `handeye_result_code.yaml` 與 `handeye_result_hand.yaml`
2. 明確把 `tool_pose`、`ee_link`、`camera`、`object` 與 waypoint 全部畫成 3D
3. 夾取時一律先用 `tool_to_ee` 偏移換算，不直接把 `tool_pose` 撞到物體上

## 建議流程

先只做手眼比對與 waypoint 檢查：

```bash
rosrun grasp preview_handeye_grasp.py \
  --config /home/hsuanhao/hecker_ws/src/grasp/config/auto_grasp_config.yaml \
  --live-d455
```

如果你想先用手動點位驗證數學，不接相機也可以：

```bash
rosrun grasp preview_handeye_grasp.py \
  --config /home/hsuanhao/hecker_ws/src/grasp/config/auto_grasp_config.yaml \
  --tool-pose 0.45 -0.12 0.28 180 0 90 \
  --object-point-camera 0.02 -0.01 0.42
```

確認圖與 JSON 沒問題後，再做 preview-only 的單一手眼抓取規劃：

```bash
rosrun grasp run_auto_grasp.py \
  --config /home/hsuanhao/hecker_ws/src/grasp/config/auto_grasp_config.yaml \
  --live-d455
```

最後才真的執行：

```bash
rosrun grasp run_auto_grasp.py \
  --config /home/hsuanhao/hecker_ws/src/grasp/config/auto_grasp_config.yaml \
  --live-d455 \
  --execute
```

## 目前最重要要調的參數

- `config/auto_grasp_config.yaml` 的 `frames.tool_to_ee`
- `config/auto_grasp_config.yaml` 的 `grasp.surface_offset_local_m`
- `config/auto_grasp_config.yaml` 的 `grasp.descend_along_approach_m`
- `config/auto_grasp_config.yaml` 的 `robot.robot_ip`
- `config/auto_grasp_config.yaml` 的 `gripper.backend`

## 注意

- `pyrealsense2` 與 `ultralytics` 若尚未安裝，D455/YOLO 模式會直接提示缺少套件。
- `tool_to_ee` 目前是保守預設值，請一定先看 `preview` 產生的 3D 圖再執行。
- 這版先以直線 approach / lift 為主，若後續你要改成更完整的避障或 PVT 連續軌跡，我可以再往下接。
