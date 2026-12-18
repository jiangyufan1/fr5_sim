# FR5 与 Aero Hand Open 仿真模型

## 选择入口

| 用途 | 入口与配套文件 |
|---|---|
| 在 Isaac Lab 复用整臂与平面指垫 | [fr5_aero_planar.usd](source/FR5_Aero/fr5_aero_planar.usd)、[模型配置](source/FR5_Aero/robot_cfg.py)、[环境装载](source/FR5_Aero/rl/environment.py)、[几何报告](source/FR5_Aero/planar_geometry.json) |
| 在其他工程中复用七路传动 | [tendon.py](source/FR5_Aero/tendon.py)、[routing.npz](source/FR5_Aero/routing.npz)、[settings.py](source/FR5_Aero/settings.py)、[trial.json](source/FR5_Aero/trial.json)、[指令积分和限幅](source/FR5_Aero/rl/control.py) |
| 复用触觉接触模型 | [坐标变换](source/FR5_Aero/rl/foundation_world.py)、[接触积分](source/FR5_Aero/rl/surface_foundation.cpp)、[Python 接口](source/FR5_Aero/rl/surface_foundation.py)、[PhysX 双向耦合](source/FR5_Aero/rl/foundation_isaac.py) |
| MuJoCo 固定腕重放 | [圆柱](source/articulated/round.xml)、[方柱](source/articulated/box.xml)、[六棱柱](source/articulated/hex.xml)、[薄壁杯](source/articulated/cup.xml)、[模型载入](source/articulated/runner.py) |
| 从原始几何开始建模 | [FR5 V6 URDF](source/FR5_Aero/source/fairino_description/urdf/fairino5_v6.urdf) 和 [Aero 右手 MJCF](source/FR5_Aero/source/tetheria/right_hand.xml) 及相邻网格目录 |

**仅加载 USD 可查看几何。** 配合 V16 的 [整臂入口](source/FR5_Aero/rl/v15_rig.py) 才能得到本项目使用的触觉回馈、腱传动与控制周期。原始 [fr5_aero.usd](source/FR5_Aero/fr5_aero.usd) 为曲面指垫版本。`robot_cfg.py` 将其作为默认值，V16 环境显式换成平面版本。独立接入新工程时需做同样的选择。禁止将同一指垫与物体的原生接触冲量重复叠加到接触积分产生的力上。

## 接线和单位

- 手掌安装点沿机械臂腕部末节局部 +Z 偏移 111 mm。机械臂 6 个关节，右手 16 个关节。传动包含四条长指主动腱、拇指外展、两条拇指主动腱。腱长以 m 计，外展角以 rad 计。归一化速度请求须经 `control.increment` 转换为目标序列，再由传动模型根据关节状态求力矩。
- 指序为食指、中指、无名指、小指、拇指。原始三轴力数组按 `[5, 10, 6, 3]` 排列，单位 N。传感器 XYZ 轴分别对应末节的 +X、−Z、+Y，压缩为正。末节四元数采用 wxyz 顺序。传感器朝向和触觉样本需要时间对齐。
- 长指敏感区 12 × 18 mm，拇指 16 × 22 mm。测点力由区域积分产生，每个区域使用 16 × 16 个积分子点。重放时接触层的切向历史也是状态的一部分。
- MuJoCo 的四个派生场景使用预定腕部位姿。Python/C++ 包装层施加手部传动力矩和接触作用。独立打开 XML 无法重现整个控制回路。此路径用于固定腕对照，整臂测试使用 Isaac Sim。

## 编译原生层

权重读取及离线网络推理无需编译。仿真和触觉台架在 Linux 下使用支持 C++17 的 GCC。下面命令从仓库根目录执行，第二条包含第一条的构建内容。

```bash
bash source/build.sh
# 若还需要 MuJoCo 路径，在装有 mujoco==3.3.7 的虚拟环境中执行
PYTHON="$(command -v python)" bash source/build.sh --with-mujoco
```

第一条生成 `source/FR5_Aero/rl/libsurface_foundation.so`。第二条另生成 `source/articulated/libstage.so`。后者依赖 MuJoCo 3.3.7 的动态库和状态布局，脚本从指定 Python 的包元数据中查找头文件与动态库。迁移环境后请重编译。本仓库只携带相关原生层源码。

## 输入裁剪与复用边界

V16-A 和 V16-B 的原始仿真源逐文件相同。此处抽取两端调用的模块，合并同一份模型资产。两个 USD 和腱路表均与标定归档逐字节一致。配套 [构建脚本](source/FR5_Aero/build.py)、[平面指垫脚本](source/FR5_Aero/build_planar.py)、[腱路采样脚本](source/FR5_Aero/sample.py) 和 [MuJoCo 场景构建脚本](source/articulated/assemble.py) 供修改几何时参考。已有生成文件可直接使用。若要重新构建，请在副本中执行，脚本会写入相邻文件。整臂资产生成还需可导入 pxr 的独立 OpenUSD 环境、NumPy、SciPy 和 MuJoCo。几何或腱路改变后应重新标定。

[固定腕输入索引](source/articulated/full/results.csv) 包含 16 组实际使用的场景。每个压缩包合并了两份历史记录中必要的初始关节位置和速度、干预前状态、掌部与物体位姿、前三个指尖位姿样本。索引的 `sha256` 针对当前压缩包，最后两列分别记录两份原始记录的摘要。原始长轨迹未附带。适配后的 `runner.py` 只保留 V16 所需的模型载入和位姿插值。XML 通过相对路径访问手部网格。

## 第三方来源及改动

- FR5 V6 的 [FAIR-INNOVATION 原始描述文件](https://github.com/FAIR-INNOVATION/frcobot_ros2/blob/e748582fec1b6e2b46b26536755319337e9a438a/fairino_description/urdf/fairino5_v6.urdf) 与对应网格用于机械臂几何、惯量和关节限制。保留了 URDF 文件头。原始实验副本没有单附该包的许可文本，复用时需核对上游条款。机械臂仿真增益、掌部安装偏移和指垫材料是本项目的设定。
- [Tetheria Aero Hand Open 上游快照](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/tetheria_aero_hand_open) 随附 [Apache-2.0 许可](source/FR5_Aero/source/tetheria/LICENSE) 和 [原始说明](source/FR5_Aero/source/tetheria/README.md)。说明中移除了未打包的示意图引用。手部原始 MJCF 与网格保持原样。整臂 USD 移除演示支架、连接掌根并增设五块指垫。固定腕派生 MJCF 改为预设掌部运动、加入桌面和负载，驱动与接触由外部代码计算。
- 以上资产仅用于仿真。没有实物材料、极限载荷或硬件控制验证。
