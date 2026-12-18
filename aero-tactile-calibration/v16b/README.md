# V16-B · 五指七路条件执行器

[冻结权重](ckpt/selected.pt) · [网络与推理接口](lower/net.py) · [完整训练输入](fit_inputs.zip) · [协议](PROTOCOL.md) · [实现说明](docs/implementation.md) · [分指试验](docs/behavior.md)

这套模型根据当前触觉和外部给定的松紧指令，将一个请求分配成七路驱动增量。训练范围为直立物体、抬升后稳定侧夹。复用时，另一个项目负责确定何时发出请求和请求幅度。这里没有训练上层决策策略。

## 复用权重

使用 [selected.pt](ckpt/selected.pt)，对应第二段第 104 轮。[initial.pt](ckpt/initial.pt) 是第一段第 128 轮的最优模型，供闭环采集和第二段初始化。两个文件均为带有模型、优化器和随机状态的原版 PyTorch 检查点。[选模记录](ckpt/selected.json)保留原轮次文件名。仓库只保存两份选中的权重。

在本目录执行以下检查即可核对文件内容。

```bash
sha256sum ckpt/selected.pt ckpt/initial.pt
```

| 文件 | SHA-256 |
|---|---|
| selected.pt | `ecee936743763719b204d8a831f3d559ea27c8f5530986c727c36c14ecf70334` |
| initial.pt | `75bdfd93f63049993cf4f4278147b6f44c9c06218b9ad3a6d58636bdf5977dd8` |

[example.npz](example.npz) 来自原第 1 个整臂测试场景的 mix 轨迹，含连续 22 拍。按时间顺序调用 `Policy.step(taxel, tip, cmd, goal, u)`，与 `acted` 对比。首次接管调用一次 `Policy.reset()`，同一回合中保留 GRU 状态。每个并行环境使用独立的策略状态。

| 参数 | 每拍形状 | 含义 |
|---|---|---|
| obs | 5 × 10 × 6 × 3 | 最近 12 个 480 Hz 触觉帧的平均力，局部 XYZ，单位 N。指序为食指、中指、无名指、小指、拇指 |
| obs_tip | 5 × 7 | 同期最后子步末节世界位姿，xyz、四元数 wxyz。网络使用朝向及传感器基底 |
| obs_cmd、goal | 各 7 | 上一驱动目标和本回合标称目标。goal 全回合共用，六路腱用 m，外展用 rad |
| request | 标量 | 满速比例，训练范围 −0.50 到 +0.50，负松正紧，零保持目标 |
| acted | 7 | 网络输出的归一化速度，顺序为四长指、拇指外展、两路拇指腱 |

驱动目标需按 [control.increment](../source/FR5_Aero/rl/control.py) 的速度、符号、限幅和时间插值生成。零指令的七路输出由结构保证为零，物理夹力仍可能漂移。

## 标定、示教和选模

1. 沿用 [V16-A](../v16a/README.md) 的阵列方向、接触参数和传动关系。每个整臂场景以相同流程预抓和抬升，第 1248 个 480 Hz 帧结束后接管。下层以 40 Hz 执行。
2. [示教规则](lower/skills.py)根据各指当前压力和触点分布分配六条腱的行程及拇指外展。收紧时给弱指更多行程，放松时让强指多放。24 条示教参与梯度更新，8 条开发轨迹只用于选模。每条 64 拍。
3. [第一段](ckpt/phase1.csv)以完整序列监督学习。按开发集目标选出 initial.pt 后，在 16 个新场景用该模型闭环执行。示教器以实际到达的状态重新给出标签，保存执行动作和示教标签。
4. [第二段](ckpt/phase2.csv)加载 initial.pt，重建优化器，用原 24 条示教加 16 条聚合轨迹共同训练。[配置](lower/config.json)规定两段各 128 轮，每批 8 条轨迹，AdamW，初始学习率分别为 0.003 和 0.001，使用余弦衰减。损失为七路均方误差加六腱共同量均方误差，再加 0.5 倍外展均方误差。每 8 轮保存，按正轮次中开发集加权均方根误差最小者选模，同分取较早轮次。
5. 冻结 selected.pt，进行配对测试。独立开发与测试数据均不作为梯度样本。

![第一段与第二段训练曲线](checks/learning.png)

## 用已归档数据复训

在 v16b 目录运行，需 NumPy、SciPy 和支持 CUDA 的 PyTorch。历史记录使用 PyTorch 2.7.0+cu126。无需启动 Isaac Sim 或 MuJoCo。

```bash
python -B refit.py 1
python -B refit.py 2
```

[refit.py](refit.py)校验数据和初始模型，按阶段读取 [fit_inputs.zip](fit_inputs.zip)，调用原版 [fit.py](lower/fit.py)。打包了 48 条轨迹的训练所需字段，保留原数组及精度，共 3072 个有效周期。完整物理轨迹和子步日志未打包。[第一段数据清单](ckpt/phase1_data.json)与[第二段数据清单](ckpt/phase2_data.json)的散列对应原始完整文件，裁剪后的 NPZ 另由 ZIP 散列保护。

两个命令各自在新目录 refit-phase1、refit-phase2 下保存检查点和曲线，目录已存在时用 `--output 新目录`。第二条命令独立使用归档的 initial.pt，以匹配原闭环采集模型的 SHA-256。不同硬件或库版本产生的复训权重可能不同。如希望第二段沿用自己新训练的模型，应重新采集该模型的闭环数据。

## 从仿真重新采集

以下命令仅供已安装所需仿真依赖、已准备共享模型并同意相应许可的环境。请在单独的仓库副本中运行，在 v16b 目录先将归档 ckpt 移到本副本的其他位置，避免混淆新旧权重。首先核对共享模型和运行环境是否齐全。默认每次启动 1 个 Isaac Sim 实例，可通过 V16B_WORKERS 调整。每个独立任务的日志存于 logs/kit。

```bash
mv ckpt ckpt-archived
bash isaac/launch.sh first second
python -B lower/fit.py 1
bash isaac/launch.sh aggregate
python -B lower/fit.py 2
bash isaac/launch.sh ref,repeat m25,p25 m50,p50 mp,pm mix stress
python -B analysis/measure.py
python -B checks/infer.py aggregate test stress
```

[Isaac 采集脚本](isaac/worker.py)需要完整仿真环境。两个检查脚本要读取刚生成的完整记录，不能用精简训练集代替。若已在同一副本按 V16-A 的 MuJoCo 步骤重新生成 16 组原始状态和审计哈希，可另行执行 `bash mj/run.sh evaluate.py` 与 `bash mj/run.sh audit_b.py`。详见[固定腕协议](mj/PROTOCOL.md)。复核会更新本副本的结果表。

## 归档结果与适用边界

| 场景 | 已有记录 |
|---|---|
| [整臂恒载](analysis/summary.json) | 8 个场景、72 条重演轨迹，全部抓稳且五指参与。112 个非零请求执行误差均不超过 0.025，平均绝对误差 0.000945 |
| [单步双向标定](analysis/criteria.csv) | ±0.25、±0.50 各 8/8 通过 10 mN 末窗标准。小档微松的可辨变化需 50–75 ms |
| [MuJoCo 固定腕](mj/review/overall.json) | 16 个场景中 272 个非零请求均达标。与整臂结果分别统计 |
| [额外竖直扰动](analysis/stress.csv) | 16 例中 15 例抓稳，14 例同时满足五指全程参与。请求时序预先安排 |

上述数字来自已完成的原始仿真。控制器尚未验证实机部署、主动识别载荷、任意姿态及失去接触后的自主救险。

![整臂响应](analysis/response.png)

[逐拍执行](analysis/steps.csv) · [配对重放](analysis/replay.csv) · [连续松紧](analysis/mix.csv) · [分指分配](checks/allocation_summary.csv) · [冻结推理记录](checks/inference_test.csv)
