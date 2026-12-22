# VRChat ぽこぽこファーム 自动辅助工具

当前阶段：**第二步 — 后台自动钓鱼 MVP**（使用 `PyQt6` + `numpy` + `pywin32` + 纯标准库 OSC，已验证 `/input/UseRight` 可稳定抛竿与收杆）。

## 文件说明
- `osc_client.py`：轻量 VRChat OSC UDP 客户端（默认发送至 `127.0.0.1:9000`，退出或中断时自动将按键/轴复位为 `0`）。
- `test_osc.py`：第一步交互式测试脚本（用于排查 OSC 连通性）。
- `window_capture.py`：后台窗口捕获模块（基于 `PrintWindow` + `PW_RENDERFULLCONTENT`，窗口可被遮挡但不要最小化）。
- `detector.py`：基于 EMA 背景基准的纯 NumPy 咬钩波动检测器（支持连续确认帧防抖）。
- `fishing_app.py`：PyQt6 后台自动钓鱼界面（拖拽框选 ROI、实时波形调阈值、仅检测不收杆调参模式、超时重抛、参数自动保存至 `fishing_config.json`）。

## 启动自动钓鱼
1. 启动 VRChat 进入 `ぽこぽこファーム`，拿起鱼竿站在钓点，确保游戏内已开启：**Action Menu → Options → OSC → Enabled**。
2. 在本目录运行：
   ```powershell
   python fishing_app.py
   ```
3. 调参建议：
   - 确认下拉框选中了 `VRChat` 窗口（可放在其他窗口后面，但**不要最小化**）。
   - 在预览画面上按住左键拖出**浮漂 / 水花 / 上钩提示**的小框（越紧越抗干扰）。
   - 保持勾选 **「仅检测不收杆（调参模式）」**，点击 **「开始自动钓鱼」**，手动钓一次看波形峰值。
   - 把 **「触发阈值」** 调到“平时波纹之上、咬钩峰值之下”。
   - 取消勾选「仅检测不收杆」，重新点击开始即可后台挂机钓鱼。

## 备注
- 若 `PrintWindow` 截出来是全黑画面，请先把 VRChat 设为无边框窗口模式（Borderless Windowed），或反馈给我切换为 `windows-capture` 捕获后端。
- 如果还想叠加「系统音频检测」来双保险判定咬钩，也可以在下一步加上。
