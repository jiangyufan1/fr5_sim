# FR5 + Aero 五指手 · 触觉标定与七路下层模型

这个目录可独立复制到另一个仿真项目。**先用 [selected.pt](v16b/ckpt/selected.pt) 和 [22 拍样例](v16b/example.npz) 核对接口，再替换成新项目的触觉数据。** 该模型在 40 Hz 下接收外部给定的松紧请求，按五指触觉分配七路驱动。请求时机由调用方决定。

| 需要什么 | 入口 |
|---|---|
| 下层模型与推理 | [最终权重](v16b/ckpt/selected.pt) · [网络定义](v16b/lower/net.py) · [CPU 核对脚本](verify_policy.py) |
| 传感器和标定参数 | [300 点坐标表](v16a/contact/taxel_centers.csv) · [逐点压头测量](v16a/contact/points.csv) · [接触模型](source/FR5_Aero/rl/foundation.py) |
| 机械臂与手 | [Isaac 整臂 USD](source/FR5_Aero/fr5_aero_planar.usd) · [固定腕 MJCF 场景](source/articulated/) · [腱路表](source/FR5_Aero/routing.npz) · [模型说明及第三方来源](MODEL_ASSETS.md) |
| 完整操作说明 | [V16-A 标定](v16a/README.md) · [V16-B 示教、训练与验证](v16b/README.md) |
| 复训 | [48 条拟合输入](v16b/fit_inputs.zip) · [超参数](v16b/lower/config.json) · [训练入口](v16b/refit.py) · [数据完整性清单](SHA256SUMS) |

本目录与仓库原有双指 ROS 2 工程独立。下列命令都从此目录执行。只使用已训练模型时不需要 ROS、Isaac Sim、MuJoCo 或 GPU。

## 1　下载并核对推理

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/jiangyufan1/fr5_sim.git
cd fr5_sim
git sparse-checkout set aero-tactile-calibration
cd aero-tactile-calibration
sha256sum --check --quiet SHA256SUMS
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify_policy.py
```

脚本校验权重 SHA-256，读取归档的微松、保持、微紧连续轨迹，按顺序重建 GRU 隐状态，比较 22 × 7 个输出。通过时打印 `PASS`，允许最大绝对误差为 1e−6。原环境 Python 3.11、NumPy 1.26.0、SciPy 1.15.3、PyTorch 2.7.0+cu126 在 CPU 上的回放误差为 0。这个检查不启动仿真。

## 2　接入另一个项目

把整个子目录加入 Python 导入路径。每个并行环境各持有一个策略实例，每次开始新回合调用一次 `reset()`。以下代码可从本目录直接执行。

```python
from pathlib import Path
import numpy as np
from v16b.lower.net import Policy

root = Path("v16b")
policy = Policy(root / "ckpt/selected.pt")
policy.reset()
with np.load(root / "example.npz", allow_pickle=False) as d:
    for k, u in enumerate(d["request"]):
        action = policy.step(d["obs"][k], d["obs_tip"][k],
                             d["obs_cmd"][k], d["goal"], float(u))
        print(k, u, action)
```

| 每拍字段 | 形状 | 契约 |
|---|---|---|
| `obs` | (5, 10, 6, 3) | 食、中、无名、小、拇指。每指 10 行 × 6 列。使用指垫局部 XYZ 三轴受力，单位 N，Z 受压为正。取最近 12 个 480 Hz 帧的均值 |
| `obs_tip` | (5, 7) | 本拍最后一个物理子步的手指末节世界位姿，位置 xyz 和四元数 wxyz。网络内部应用传感器安装基底 |
| `obs_cmd`、`goal` | 各 (7,) | 上一拍驱动目标、标称闭合目标。腱长用 m，拇指外展用 rad |
| `request` | 标量 | 训练区间 [−0.50, +0.50]。负松、零保持、正紧。数值为归一化速度请求 |
| 返回值 | (7,) | 归一化速度，依次对应四条长指腱、拇指外展、两条拇指腱 |

**接入时不要直接把七个输出当作关节角或力矩。** 依照 [control.increment](source/FR5_Aero/rl/control.py) 和实际机械限位生成 12 个 480 Hz 子目标。零请求保证输出速度为零，接触力仍可能因物理过程波动。这里的冻结下层使用局部三轴力和朝向，不能把上层用的世界剪切阵列直接代入。更改指序、安装朝向、传动路由或指垫几何后，应重新标定并验证适配性。

## 3　标定过程 · V16-A

1. **几何与方向。** 四根长指采用 12 × 18 mm 指垫，拇指 16 × 22 mm。逐点压入，核对索引、符号、力矩和反作用力。局部 XYZ 分别对应末节坐标的 +X、−Z、+Y。300/300 测点及 180/180 个方向与载荷组合通过。[台架记录](v16a/contact/README.md)
2. **接触与重放。** 弹性地基接触积分频率 1920 Hz，每 4 子步合成一个触觉帧。核对切向位移历史与积分时钟。Isaac Sim 直接回写物理状态 4/8 通过，从相同种子重演预抓、抬升和接触历史 8/8 通过，因此采用完整前缀重演进行动作配对。[重放表](v16a/analysis/replay.csv)
3. **微动作可分辨性。** 圆柱、方柱、六棱柱、薄壁杯各两种质量。对同一初态施加 25 ms 的 ±0.25 或 ±0.50 请求，随后保持 525 ms。将末 100 ms 的单侧夹力同时与保持分支和自身动作前窗口比较。两档在 8 个场景均达到双向 10 mN 判别门槛。该值是本轮工程判据。[场景结果](v16a/analysis/criteria.csv)

## 4　下层训练过程 · V16-B

1. **采集示教。** 沿用已标定的接触和传动模型。依据各指压力与接触分布给出七路标签，微紧时为低压力长指分配更多行程，微松时让高压力长指多释放。24 条示教用于第一段训练，8 条独立开发轨迹用于选模。
2. **第一段训练。** 逐指共享 CNN、指别编码、指间注意力、GRU 与分指输出头进行整段序列监督学习。每条 64 拍，每批 8 条，AdamW，学习率从 0.003 余弦衰减。训练 128 轮，选出[第 128 轮初选权重](v16b/ckpt/initial.pt)。
3. **闭环聚合。** 用初选模型执行 16 条新轨迹，按实际到达的触觉状态重新生成示教标签。第二段将 24 条示教与 16 条聚合轨迹联合训练，学习率从 0.001 余弦衰减，再训练 128 轮。损失为七路均方误差、六腱共同量均方误差与 0.5 倍拇指外展均方误差之和。
4. **冻结与验证。** 每 8 轮保存，依据开发集加权误差选中[第二段第 104 轮](v16b/ckpt/selected.json)。训练输入共 48 条、3072 拍，其中 8 条开发轨迹从不参与梯度更新。测试集仅用于冻结后的验证。

![两阶段训练及开发集曲线](v16b/checks/learning.png)

已有 CUDA 版 PyTorch 环境时，可直接按归档输入复训，无需重新采集仿真轨迹。两个命令各自生成新目录。第二段固定从归档的第一段权重开始，保证与闭环采集时的策略对应。若替换初选权重，应重新采集聚合数据。

```bash
python -B v16b/refit.py 1
python -B v16b/refit.py 2
```

## 5　已有验证结果与边界

| 归档验证 | 结果 |
|---|---|
| [Isaac Sim 恒载整臂](v16b/analysis/summary.json) | 8 场景、72 条配对轨迹全部抓稳且五指参与。112 个非零请求均在预设 0.025 误差以内 |
| [单步响应](v16b/analysis/criteria.csv) | 小档微松需要约 50–75 ms 才能从周期均值持续分辨，首拍不足以判定无效 |
| [MuJoCo 固定腕](v16b/mj/review/overall.json) | 16 场景，272 个非零请求达标 |
| [额外竖直扰动](v16b/analysis/stress.csv) | 16 例中 15 例抓稳，14 例同时保持五指参与。松紧时序预先给定 |

结果来自 2026 年 12 月 17 日的仿真档案。配对轨迹共享初态，不能当作独立物体。这里覆盖给定请求的下层执行能力，未训练自主判断松紧时机的上层策略，也未验证实机、任意姿态和主动救险。

复用整臂环境需单独安装 Isaac Sim 和 Isaac Lab，固定腕路径使用 MuJoCo 3.3.7。构建原生接触库及资产来源见 [MODEL_ASSETS.md](MODEL_ASSETS.md)。仓库保留必要模型、训练输入、标定数据、代表性轨迹和统计，省略全量仿真日志和逐轮中间权重。仅重新执行旧版 V15 接触历史完整重放时，需要[另备四条历史原始轨迹](v16a/contact/README.md)。
