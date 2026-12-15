# Microduck A7Z Deployment & Hardware Bringup Toolkit

基于 **Radxa Cubie A7Z + 飞特 Feetech HD-1910-C001 总线舵机 + LSM6DSV16X 六轴 IMU** 的 Microduck 真机底层驱动、硬件标定、系统辨识（SysID）与 50 Hz ONNX 闭环部署工具包。

本目录按模块拆分底层硬件驱动（`bus.py`、`imu.py`）与上层策略运行时（`deploy_policy.py`），便于直接查阅、独立在 A7Z 上运行，也便于后续抽离并接入 `rpent` 机器人运行时框架。

---

## 目录结构

```text
toolkits/microduck_a7z/
├── README.md                           # 本说明文档（硬件接线、寄存器契约、参数调优与 rpent 接入指引）
├── bus.py                              # 飞特 STS/HLS 串口半双工总线驱动（2组 SYNC_READ ~4.8ms、SYNC_WRITE、易失 SRAM PD/限扭）
├── imu.py                              # LSM6DSV16X I2C 六轴互补滤波驱动（含体坐标系映射与 I2C 瞬态毛刺自动重试/重连）
├── deploy_policy.py                    # 50 Hz ONNX 闭环部署主程序（站立抗推 + 全向行走 + 实时热调 + 50 Hz 黑匣子录包）
├── calibrate_home.py                   # '<' 鸟腿零位站姿交互标定脚本（绝不写 EEPROM，限扭 450）
├── check_imu_axes.py                   # IMU 三轴极性与 MuJoCo 机体坐标系（X前/Y左/Z上）逐轴核验脚本
├── sysid_probe.py                      # 串口通信延迟、IMU 静态噪声与悬空阶跃响应执行器辨识脚本
├── servo_baud_tool.py                  # 逐 ID 安全将舵机从 1 Mbps 切换至 500 kbps（含回退与 50 Hz 压测）
└── configs/
    ├── microduck_signs.json            # 14 关节极性符号（HD-1910 相对官方 XL330/MJCF 全为 -1）
    └── microduck_home_pose_b.json      # 标定后的 Pose B (57.3° 鸟腿) + tr=+6° 居中零位参考步数
```

---

## 一、硬件架构与接线规范

### 1. 硬件清单与实测规格
- **主控板**：Radxa Cubie A7Z（ARM64 Debian，运行 `onnxruntime` CPU 推理单帧耗时 **`~0.39 ms`**）
- **总线舵机**：15 颗飞特 **Feetech HD-1910-C001**（固件 3.46，STS/HLS 小端序协议，4096 步 = 360°）
  - 左腿 5 颗：`20`=`left_hip_yaw`, `21`=`left_hip_roll`, `22`=`left_hip_pitch`, `23`=`left_knee`, `24`=`left_ankle`
  - 颈/头 4 颗：`30`=`neck_pitch`, `31`=`head_pitch`, `32`=`head_yaw`, `33`=`head_roll`（另含嘴部 `34`，固定锁定 `2048`）
  - 右腿 5 颗：`10`=`right_hip_yaw`, `11`=`right_hip_roll`, `12`=`right_hip_pitch`, `13`=`right_knee`, `14`=`right_ankle`
- **舵机驱动板**：灵影 Lygion.ai `<TTL>` Adapter (A)（跳线帽插在 **`A` (UART)** 档，解决 Type-C 插头顶住头壳的问题）
- **IMU**：GY-601N1-LSM6DSV16X（I2C 120 Hz，地址 `0x6A`，挂载于躯干内部）
- **供电**：7.4 V NP-F550 2S 锂电池（满电 8.4 V，建议高于 7.2 V 使用）直供灵影板，经 5 V UBEC 给 A7Z 供电；整机重约 **987 g**。

### 2. 排针接线（直连，切勿交叉 TX/RX）
- **舵机总线（UART4 `/dev/ttyAS4 @ 500,000 bps`）**：
  - A7Z 40-Pin **Pin 16** (`PJ24 / UART4-TX`) ↔ 灵影板 `TX`
  - A7Z 40-Pin **Pin 18** (`PJ25 / UART4-RX`) ↔ 灵影板 `RX`
  - A7Z 40-Pin **Pin 20** (`GND`) ↔ 灵影板 `GND`
  - *注：A7Z UART4 主频为 24 MHz，`24,000,000 / 16 / 3 = 500,000 bps` 零分频误差（1 Mbps 会超出时钟分频范围）。*
- **IMU（I2C7 `/dev/i2c-7 @ 0x6A`）**：
  - 接至 A7Z I2C7 SDA / SCL / 3.3V / GND。

---

## 二、飞特 HD-1910 寄存器契约与安全铁律

| 寄存器 | 名称 | 区域 | 说明 |
| :--- | :--- | :--- | :--- |
| `Reg 6` (1B) | `Baud_Rate` | EEPROM | `0` = 1 Mbps，`1` = 500 kbps（修改前须解 `Reg 55 = 0`，改完锁 `Reg 55 = 1` 并断电重启） |
| `Reg 40` (1B) | `Torque_Enable` | SRAM | `0` = 松轴，`1` = 锁轴。**严禁写 `128` 校零**（HD-1910 固件 3.46 不支持写 128） |
| `Reg 42..43` (2B) | `Goal_Position` | SRAM | 小端序 `0~4095`，驱动层硬限幅 `[250, 3845]` 防撞限位 |
| `Reg 48..49` (2B) | `Torque_Limit` | SRAM | `0~1000`（千分比）。**UBEC 供电下保持 `<= 550`**，防止瞬态大电流拉低 5 V 导致 A7Z 重启 |
| `Reg 50` / `Reg 51` (1B+1B) | `Kp` / `Kd` | SRAM | 易失性位置环 PD 增益（原厂 `32, 40`）；运行时软调后，程序退出必须恢复原厂 `(32, 40)` |
| `Reg 56..57` (2B) | `Present_Position` | SRAM | 小端序，BIT15 为符号位；2 组 7 颗 `SYNC_READ (0x82)` 实测 **`4.83 ms`、0 丢包** |
| `Reg 62` / `Reg 63` (1B+1B) | `Voltage` / `Temp` | SRAM | 电压 `×0.1 V`，温度 `℃` |

**上力防猛甩铁律**：任何使能 `Reg 40 = 1` 之前，必须先读当前全部舵机位置并写回 `Reg 42`，再用余弦插值平滑过渡到目标站姿（见 `bus.py:ramp_to_pose`）。

---

## 三、完整真机 Bringup 与部署流程

### Step 1：舵机切 500 kbps 并压测总线稳定性（仅首次装机执行）
```bash
# 阶段一：保持 Type-C (/dev/ttyACM0) 将全部在线舵机安全切到 500 kbps（支持 --revert-1m 回退）
sudo python3 toolkits/microduck_a7z/servo_baud_tool.py migrate --port /dev/ttyACM0
# 断电重启并改接 UART4 排针与 A 档跳线帽后，50 Hz 总线压测 10 秒（目标 0 丢包）
sudo python3 toolkits/microduck_a7z/servo_baud_tool.py stress --port /dev/ttyAS4 --baud 500000
```

### Step 2：核对 IMU 三轴方向与 MuJoCo 机体坐标系一致
```bash
sudo python3 toolkits/microduck_a7z/check_imu_axes.py
```
确认低头前倾 `Wy > 0, proj_gx > 0`、向右歪倒 `Wx > 0, proj_gy < 0`、原地左转 `Wz > 0` 全部 `PASS`。

### Step 3：（可选）执行器辨识与零位标定
```bash
# 测 50 Hz 通信耗时与 IMU 静态噪声
sudo python3 toolkits/microduck_a7z/sysid_probe.py static
# 悬空测单关节阶跃响应（拟合真实 kp/kd/delay）
sudo python3 toolkits/microduck_a7z/sysid_probe.py step --id 22
# 交互标定 '<' 鸟腿零位站姿（绝不写 EEPROM）
sudo python3 toolkits/microduck_a7z/calibrate_home.py
```

### Step 4：启动 50 Hz ONNX 闭环部署
将 RLinf 导出的 ONNX 模型（例如 `hd1910_walk_stand.onnx`，建议 `--opset 17`）拷至 A7Z 后运行：
```bash
sudo /home/radxa/microduck_env/bin/python3 toolkits/microduck_a7z/deploy_policy.py \
    --onnx /home/radxa/microduck_policies/hd1910_walk_stand.onnx
```

启动流程：
1. 双手轻托鸭子按回车，3 秒余弦插值进入 `<` 鸟腿站姿；
2. 放上防滑桌面确认独立站稳后按回车，锁定 6 轴滤波 IMU 零点；
3. 按 **`[Space]`** 切入自平衡站立，按 **`[W/S/A/D/Q/E]`** 控制全向行走与转向，随时按 **`[Space]`** 刹停回站立，按 **`[P]` / `Esc` / `Ctrl+C`** 安全卸力并恢复原厂 PD 退出。

---

## 四、部署端核心参数与实时热调说明

### 命令行参数与对应快捷键

| 参数 | 默认值 | 快捷键 | 含义与实测调优经验 |
| :--- | :--- | :--- | :--- |
| `--hw-kp` / `--hw-kd` | `12` / `60` | `1/2` (`±2`) / `3/4` (`±5`) | 仅作用于 10 颗腿部舵机的易失 SRAM PD 增益。原厂 `PD=(32,40)` 在 8 V 下刚度过高（`~6.5 N·m/rad`）会激发 **7 Hz 俯仰自激共振**；调软到 `(12..16, 48..60)` 可彻底消除共振并匹配仿真软刚度动力学。 |
| `--com-trim` | `4.0°` | `U/O` (`±1°`) | 保持膝盖 57.3° 折角与脚掌水平，同步联动双髋与双踝把重心后移（每 `+1°` 约将脚掌前移 `1.8 mm`）。对质心已对齐的策略默认 `+4°` 可将行走俯仰稳定在 `+1.5°~+3°`；**在 `HOME_LOCK` 下即可实时微调**，调平后按 `[I]` 重锁 IMU。 |
| `--gain` | `0.65` | `-/=` (`±0.05`) | 策略输出总幅度缩放（`1.0` 为训练原生）。在软 SRAM `PD=(12,60)` + `ema=0.50` 下，`0.65` 兼顾零颤动站立与稳健迈步/前倾自救。 |
| `--ema` | `0.50` | `[/]` (`±0.05`) | 动作一阶指数平滑系数（`1.0` = 无滤波）。可消除推力恢复后的高频余振；过小会增加相位滞后，建议 `0.50~0.70`。 |
| `--max-slew-deg` | `4.5°` | CLI 参数 | 单步（20 ms）最大指令角增量限幅（`4.5°/step = 225°/s`），专门削掉突发冲击下的单帧猛甩过冲。 |
| `--yaw-kp` / `--yaw-kd` / `--no-yaw-hold` | `0.55` / `0.12` / 开启 | `H` 实时开关 | 基于躯干 Z 轴陀螺仪（低通滤波 `Wz`）的**闭环直线航向锁**：仅在直行（`vyaw=0`）时介入并柔和限幅在 `±0.28 rad/s`，自动抵消左右腿机械/地面摩擦不对称引起的画圈偏航；按 `[A/D]` 转向或 `[Space]` 停下时自动清零。 |
| `--cruise-bias` | `0.35` | CLI 参数 | 巡航行走时的竖直踝偏置抵消比例（站立 100% 归零、起步前 0.85 s 放开至 0%、巡航保持 35% 避免走几步就停住或过度后仰）。 |
| `--action-scale` / `--action-clip` | `0.50` / `1.50` | CLI 参数 | **必须与 RLinf 训练任务 `joint_pos.scale / clip` 严格一致**；切记喂给 `obs[34:48]` 的 `last_action` 必须是缩放和裁剪前的**原始策略输出**。 |
| `--head-gain` | `0.80` | `T/G` (`±0.10`) | 颈/头 4 关节动作缩放。 |
| `--tlim` | `550` | CLI 参数 | 14 颗主体舵机扭矩上限（Reg 48，嘴部固定 `200`）。**切勿轻易超过 `550`**，避免 5 V UBEC 欠压重启。 |
| `--no-ankle-bias-cancel` | 关闭（自动抵消） | CLI 开关 | 启动时探测策略在完全竖直状态下的踝部静态偏置，自动启用「站立 100% 归零 + 起步 0.85 s 放开脉冲 + 巡航 `--cruise-bias` 保持直立」。 |

### 安全保护与黑匣子
- **倾斜启动拦截**：`[Space]` / `[W/S/A/D]` 启动前若 `|proj_g[0]| > 0.12` 或 `|proj_g[1]| > 0.12`（约 `7°`），拒绝切入策略并提示放平按 `[I]` 重锁 IMU；
- **防摔断扭与安全恢复**：倾角超过 `0.62`（约 `38°`）立即全轴卸力并打印失稳前 1.0 秒轨迹；按 **`[R]`** 柔顺回 `HOME_LOCK` 后须放平桌面先按 **`[I]`** 再按 **`[Space]`**；
- **50 Hz 全量黑匣子**：退出自动将最近 1000 帧（20 秒）`t, v, g, w, q, dq, cmd, raw` 写入 `/home/radxa/last_run_trace.json`，可直接用于计算各关节真实追踪误差与闭环滞后（SysID 闭环迭代）。

---

## 五、后续接入 `rpent` 仓库的架构建议

本工具包在整理时已按硬件抽象层（HAL）思路做好解耦，接入 `rpent` 时可直接按如下 4 层对接：

1. **执行器后端（直接复用 `bus.py:FeetechBus`）**
   - 实现 `rpent` 的低层 Actuator/Joint 接口：
     - `read_joint_positions() -> np.ndarray(14)`（封装 2 组 `SYNC_READ` + `signs` + `HOME_STEPS` 偏置换算为相对弧度 `q_rel`）；
     - `write_joint_targets(q_rel: np.ndarray(14))`（换算为步数并执行 `SYNC_WRITE`）；
     - `set_stiffness_damping(kp, kd)`、`set_torque_enable(bool)` 与 `close()` 退出安全钩子（恢复原厂 PD + 卸力）。
2. **IMU 传感器后端（直接复用 `imu.py:TrunkIMU`）**
   - 暴露标准 `read_imu(dt) -> (ang_vel_body[3], projected_gravity[3])` 与 `calibrate()`，保留 I2C 瞬态毛刺重试与连续断联告警机制。
3. **策略推理与观测契约层（抽离 `deploy_policy.py` 中的 61D 组装与动作后处理）**
   - 将观测拼装 `[gyro(3), proj_g(3), q_rel(14), dq(14), last_action_raw(14), cmd_vel(3), head_cmd(4), body_cmd(6)]` 与 `onnxruntime` 推理抽成纯 Python/NumPy 的 `MicroduckPolicyRunner`（不依赖终端按键），确保：
     - `last_action` 严格回填**未缩放、未裁剪**的原始输出；
     - `action_scale=0.50`、`action_clip=1.50`、`slew_rate`、与 `HOME_STEPS + com_trim` 通过配置文件（YAML/JSON）统一管理，与训练端保持单一真相源。
4. **上层遥控与安全状态机（接入 `rpent` 的 Teleop / Safety Supervisor）**
   - 用 `rpent` 的手柄/ROS/RPC 速度话题替换 `get_key_nonblock()` 键盘输入；
   - 保留 `HOME_LOCK ↔ POLICY ↔ FALLEN` 状态机、启动倾角拦截锁、防摔断扭保护与 50 Hz 轨迹录包，方便持续做真机→仿真的 Sim2Real 闭环标定。

---

## 六、致谢（Acknowledgements）

本硬件装机与真机部署工作参考并得益于以下开源社区项目与硬件文档：

- [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)：官方 Microduck 开源机器人本体设计、强化学习环境与观测/动作契约。
- [fanhao375/microduck-replica](https://github.com/fanhao375/microduck-replica) 与 [fanhao375/microduck-replica-cad](https://github.com/fanhao375/microduck-replica-cad)：飞特 HD-1910 + Radxa Cubie A7Z 硬件复刻 BOM、3D 打印 CAD/装配说明书、电控采购清单、散热及踩坑记录。
- [UnitClaw/microduck-WWrobot](https://github.com/UnitClaw/microduck-WWrobot) 与 [tianjin66/microduck-step-3d-models-ai-stl](https://github.com/tianjin66/microduck-step-3d-models-ai-stl)：社区 Microduck 零件选型清单与逆向 3D 结构参考资料。
- [Radxa Cubie A7Z 硬件与 40-Pin 文档](https://docs.radxa.com/en/cubie/a7z/hardware-use/hardware-info) 及 [微雪 Bus Servo Adapter (A) 接线文档](https://docs.waveshare.com/Bus_Servo_Adapter_A/Product-Wiring-Example)：板载 UART4 排针复用、供电与单线半双工总线舵机驱动板接线参考。
