# 强化学习通信接口

当前提供C++同步桥接和可选Python扩展。Gymnasium环境、光场连续奖励和官方SAC训练入口已放在[强化学习训练](../../../../强化学习训练/docs/README.md)中。训练侧调用`reset/step`，计算线程通过独立FIFO请求与结果通道执行；原来的`int main()`仍启动手动UI，不会自动进入训练。

## 文件结构

```text
include/communication/           src/communication/
├── Channel.hpp                 ├── OpticalField.cpp
├── OpticalField.hpp            ├── ui/      UI指令及其基类
├── EPCSetting.hpp              ├── cavity/  返回UI的消息及其基类
├── ui/      UIMessage及其子类   └── rl/      强化学习请求的实现
├── cavity/  CavityMessage及其子类
└── rl/      RLRequest、ResetRequest、StepRequest、CloseRequest、RLResult

include/reinforcement_learning/RLBridge.hpp
src/reinforcement_learning/RLBridge.cpp
src/construction/OpticalCavityRL.cpp
bindings/optics_rl.cpp
```

`CavityMessage::apply(UIManager&)`只用于UI。`RLResult`是数值快照，不包含`apply(UIManager&)`，不返回图片、完整复光场或隐藏的双折射参数。`EPCSetting`由UI、原随机搜索和RL共用，原`random_search::EPCSetting`保留为别名。

## 请求与结果

| 请求 | 参数 | 行为 |
| --- | --- | --- |
| `ResetRequest` | `request_id, seed, randomize_birefringence` | 恢复初始光场、配置中的EPC设置、EDF未耗尽增益和各噪声源；按要求随机化双折射；返回初始观测 |
| `StepRequest` | `request_id, phases_deg[4], rounds` | 一次设置四通道绝对相位，精确传播K圈后返回一次数值测量 |
| `CloseRequest` | `request_id` | 停止计算线程，返回确认，关闭结果通道并唤醒等待者 |

相位单位为deg，顺序是CH1到CH4，范围为0到360。原始`StepRequest.rounds`必须大于0；桥接的`step(...,rounds=0)`表示使用JSON中的默认圈数。

结果包含`request_id`、`episode_id`、累计`loop_count`、本次`advanced_rounds`、实际EPC设置、PD数值波形与时间采样信息、成功标志及错误原因。C++返回`shared_ptr<const RLResult>`；Python返回独立NumPy数组，后续传播和reset不会修改已收到的数据。C++通过`success/error`判断失败，Python绑定将失败转换为`RuntimeError`。

`Channel::wait_receive()`通过条件变量等待，不忙轮询；`receive()`仍为原来的非阻塞整批接收。通道关闭时等待者被唤醒，已排队的数据仍可读取。`RLBridge`一次只等待一个请求，结果通过请求编号匹配；关闭后可重复调用`close()`。

每次 `Step` 结束时，`optical_statistics` 提供输出光场的 `energy_pj`、`peak_w`、`concentration` 和 `spectral_kurtosis`。Python 使用能量和双偏振功率谱的 Pearson 峰度计算连续奖励。经验模板仅供 PD 生成模拟电信号。策略观测包含 PD、控制历史及剩余预算。

## 回合语义

普通UI启动时，双折射仍为单位矩阵，首次点击按钮才随机化。训练调用`reset(seed,true)`时主动采样一次双折射，整个回合固定；`reset(seed,false)`恢复单位矩阵。EPC初始设置和响应模型沿用配置，不随机化。

`reset`把圈数置0，初始观测使用尚未传播的初始光场，与腔内缓存的初始化语义一致；不暗中多运行一圈。每个噪声源使用从回合种子导出的独立种子。相同配置、相同reset种子和动作序列应可复现；训练时应逐回合更换seed，评估时固定测试seed。EDF的增益末态和PD观测噪声缓存均重置，SMF引擎、经验PD核和固定网格缓冲区保持加载。

两次动作之间不推进光场。每次动作只执行K圈物理传播，不执行原RandomSearch，不逐圈绘制仪器画面。数值测量显式使用当前圈号，避免训练不绘图时反复使用旧噪声。

训练接管后，UI只能查看、AUTO、缩放和停止；EPC拖动、手动双折射随机化、连续运行和单步指令不能修改训练状态。UI停止会取消尚未完成的训练动作并唤醒调用者。传播在一圈结束后响应停止，未完成动作返回失败及已推进圈数。物理计算失败后需要重新reset。

## 配置

```json
"reinforcement_learning": {
    "instrument": "electrical_output",
    "epc": "epc1",
    "step_rounds": 20,
    "render_ui": false
}
```

仪器必须为虚拟`Oscilloscope`，EPC必须有四个通道。该配置块只给RL桥接读取，不改变原程序的启动模式。`render_ui=false`时训练不绘图；设true则每次reset、每次动作结束刷新一次画面。

## 编译Python扩展

在仓库根目录执行，使用与训练环境一致的Python解释器。示例使用系统Python3.10：

```bash
cmake -S "锁模激光学习/仿真" -B build/workspace \
    -DCMAKE_BUILD_TYPE=Release \
    -DOPTICS_ENABLE_RL_PYTHON=ON \
    -DPython_EXECUTABLE=/usr/bin/python3
cmake --build build/workspace --target AutomaticModeLocked optics_rl -j 8
```

扩展保存到`build/workspace/python/`。Python扩展默认不参与构建；启用时需要pybind11及对应Python的开发文件，不修改原仿真或真机程序的入口。

```bash
PYTHONPATH="$PWD/build/workspace/python" /usr/bin/python3
```

```python
from optics_rl import RLBridge

config = "锁模激光学习/仿真/AutomaticModeLocked/config/config.json"
with RLBridge(config) as environment:
    observation = environment.reset(seed=123, randomize_birefringence=True)
    result = environment.step([325.0, 74.0, 0.0, 0.0])
    signal = result["signal"]
    print(result["loop_count"], result["epc_settings"], signal.shape)
    # 在Python训练环境中计算奖励、整理历史观测和判断terminated/truncated。
```

C++ 接口接收绝对物理相位。OpticsLaser-v3 在 Python 中将 SAC 输出映射到四通道绝对数字控制码，再由当前设备的 EPC 响应转换为相位。`normalized=true`表示经验PD的信号为a.u.，不可当作真实电压。

C++也可以直接使用`RLBridge(config_path).reset/step`。如需在训练时显示现有UI，先构造桥接，再在主线程用`bridge.ui_channel()`和`bridge.cavity_channel()`构造`UIManager`；训练调用放到另一个线程，最后关闭桥接并回收线程。桥接在第一次请求时才启动计算线程，以免丢失UI的初始订阅消息。

绑定使用pybind11官方CMake接口，并在等待计算时释放GIL：[构建说明](https://pybind11.readthedocs.io/en/stable/compiling.html)、[GIL说明](https://pybind11.readthedocs.io/en/stable/advanced/misc.html#global-interpreter-lock-gil)。

