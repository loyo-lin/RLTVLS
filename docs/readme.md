# Dexterous RLTVLS

## 1. 项目简介与总路线

项目目标是让 WA1 和 D6 灵巧手完成带标签盒子的桌面分拣。机器人先抓起盒子，必要时移动或翻转盒子，把标签送进相机视野，再根据识别结果放到对应区域。

总路线是 **MuJoCo 示教第一条成功抓取 → 在 Isaac Lab 复验并训练 RL 教师 → 回放教师策略采集专家轨迹 → 用图像和机器人状态训练视觉策略 → 扩展到标签观察和分类放置**。

## 2. 第一次抓取的思路与插件

先用关键帧教机器人把手伸到盒子旁边、合拢手指、抬起盒子。程序在标记之间平滑插值，并在抬升后留出一段保持时间，检查盒子有没有从手里滑出去。

### 四个阶段

| 阶段 | 怎么做 |
| --- | --- |
| **Approach 靠近** | 手臂从初始位置移动到预抓位置，手指保持初始手型。靠近轨迹要给手掌和手指留出空间，避免碰翻桌上的盒子。 |
| **Grasp 抓取** | 手臂保持预抓位置，五指按抓取标记闭合。以 `f1` 为例，拇指对着其余四指，从两侧夹住盒子。 |
| **Lift 抬升** | 手臂沿抬升标记运动，手指维持抓取结束时的目标角度。 |
| **Hold 保持** | 手臂保持抬升结束时的目标角度，默认保持 2 秒，仿真和记录继续运行。正式回放时，手指维持最后的目标角度。 |

编辑靠近和抓取标记时，盒子由示教夹具固定，方便摆姿态。点 **Play from start** 后，盒子全程自由，手臂和手指通过位置驱动跟踪时间轴上的关节目标。 [回放实现](../test/teach_timeline.py)

### 为第一次抓取开发的插件

| 插件 | 解决的问题 |
| --- | --- |
| **左臂末端拖动与 IK** | 用青色目标块指定左手末端的位置和朝向，由逆运动学求出左臂七个关节的目标角度。提供俯视、正视、侧视、斜视四个视角。 [实现](../test/arm_drag.py) |
| **四阶段时间轴** | 给各阶段设置时长，保存、选择、删除和拖动标记。播放时在普通标记之间插值，编辑时可跳到任意时刻查看姿态。 [实现](../test/teach_timeline.py) |
| **接触力显示** | 绿色箭头从盒子中心指向接触合力方向，左上角显示世界坐标下的合力 XYZ 和左手五指各自的接触法向力。箭头按每牛顿 16 cm 缩放，最长 55 cm。Rendering 中默认显示接触力和接触点。 [受力计算](../test/teach_timeline.py) · [箭头显示](../test/arm_drag.py) |
| **回放与数据导出** | 从初始状态回放关节目标，检查保持段的盒底离桌高度。支持加载已有 JSON 和保存新演示。 [实现](../test/teach_timeline.py) |

## 3. 如何操作完成第一次抓取

### 启动场景

在项目根目录运行以下命令。项目使用 Python 3.12、`uv` 和 MuJoCo
```bash
uv sync --locked
uv run --locked python test/WA1.py
```

启动后会出现 **MuJoCo Viewer** 和 **WA1 Teach**。想先看一遍五指抓取，在 **WA1 Teach** 点 **Load JSON** 打开 [f1.json](../save_json/f1.json)，再点 **Play from start**。

### 从零做一条演示

1. **保存靠近标记。** 点 **Pause / Edit**，在 `Approach` 选一个时刻。在 MuJoCo 窗口左键双击青色目标块，按住 `Ctrl` 右键拖动平移目标，按住 `Ctrl` 左键拖动旋转目标。摆到合适位置后点 **Save mark**，需要绕开盒子上沿时分几次标记。 [MuJoCo 鼠标操作](https://mujoco.readthedocs.io/en/3.12.0/programming/samples.html#mouse)
2. **保存抓取标记。** 把时间轴移到 `Grasp`，在 MuJoCo 的 **Control** 面板调整左手手指，摆出目标抓姿，再点 **Save mark**。
3. **保存抬升标记并设定保持时长。** 在 `Lift` 拖动目标块，把盒子要抬到的位置教给手臂，再点 **Save mark**。用 **Apply times** 应用各阶段时长，保持段可先用默认的 2 秒。
4. **回放并保存。** 点 **Play from start**。确认盒子在自由状态下完成抓取并保持离桌，观察它相对手掌的滑动情况，最后点 **Save JSON**。可从 `hold_min_clearance_m` 查看保持段盒底离桌的最小距离，单位为米。

保存的 JSON 包含时间轴标记 `markers`、盒子参数 `box` 和整段回放 `rollout`。`box` 记录 XYZ 全尺寸（米）、世界坐标下的初始位置（米）和朝向（WXYZ 四元数），以及质量（千克）和三个摩擦参数。重新播放并保存时，`box` 取自本次实际使用的场景。回放中 `ctrl` 是发给驱动器的目标，`qpos` 是仿真实际状态，此外还记录时间、左手五指的接触法向力和盒子锁定状态。Viewer 显示盒子的完整尺寸、实时位置、朝向和接触合力。带 `box_initial_pose` 的回放还会在 JSON 中记录手腕正解。旧演示可以加载，新的回放统一按时间轴的普通标记执行。

## 4. 在 Isaac Lab 复演 MuJoCo 示教

从 RLTVLS 根目录运行 `./scripts/replay_isaac.sh`，Newton 窗口会播放 `save_json/f1.json`。MuJoCo 示教和 Isaac Lab 3.0.0 回放共用项目的 `.venv`。`uv sync --locked` 按项目版本安装依赖，回放脚本启动时也会检查并同步环境，无需手动激活。项目锁定了 CPU 版 PyTorch。

```bash
# 直接播放 f1
./scripts/replay_isaac.sh

# 换一条示教，或只输出 Hold 指标
./scripts/replay_isaac.sh --json save_json/ss1.json
./scripts/replay_isaac.sh --viz none

# 从示教关键帧生成动作
./scripts/replay_isaac.sh --source markers
```

### 改盒子参数

```bash
./scripts/replay_isaac.sh \
  --box-pos 0.72 0.12 --box-size 0.18 0.05 0.09 --box-yaw 30 --box-up=-y
```

| 参数 | 含义 |
| --- | --- |
| `--box-pos X Y [Z]` | 世界坐标下的盒子中心，单位米。省略 Z 时按盒子姿态让盒底贴桌。 |
| `--box-size X Y Z` | 盒子自身三个轴的完整边长，单位米。 |
| `--box-yaw DEG` | 选好朝上面后绕世界 +Z 旋转的角度，正值遵循右手规则。 |
| `--box-up=FACE` | 盒子局部的 `+x`、`-x`、`+y`、`-y`、`+z` 或 `-z` 朝上。白色标签位于局部 `-y` 面。 |

参数会应用到本次加载的场景，可在 Python 中用 `BoxConfig(pos=..., size=..., yaw=..., up_face=...)` 传入 `Wa1ReplayEnv`。沿用旧轨迹时，改盒子可能导致抓取失败。`passed` 表示保持段每个物理步的盒底离桌高度都超过 2 mm。

### 配置和代码入口

1. [固定场景](../models/wa1_d6_replay.xml)包含 WA1、D6、桌子和自由盒子。改动 MuJoCo 源场景后，可用原项目环境执行 `uv run --locked python -m scripts.export_scene` 重新导出。导出时移除示教拖动器和固定夹具，保留手指联动，并把执行器惯量折算到关节。
2. [Isaac Lab 环境](../scripts/isaac_replay_env.py)将 MJCF 导入 Newton。`reset()` 恢复初始状态；`step(targets)` 推进 1 ms 并返回盒子的世界位姿。它是一个单场景回放环境。
3. [JSON 加载器](../scripts/json_replay.py)用 `load_demo(path, env.actuator_names, env.home_ctrl, source="frames")` 读取文件。`demo.sample_action(t)` 输出按环境执行器名称对齐的目标，可直接传给 `env.step()`。`--source frames` 在两条记录之间沿用上一条 `ctrl`；`--source markers` 按示教时间轴生成平滑目标。

例如 `f1.json` 在 4.8 秒内保存了 285 帧，帧间隔约 5–17 ms。每帧 `qpos` 含机器人关节状态和盒子位姿。复验抓取时由 Isaac Lab 计算每一步的实际状态，录制的 `qpos` 可用来对照。
