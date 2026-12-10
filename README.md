# 光学研究工作区

根目录的 CMakeLists.txt 统一引入反馈系统、仿真和工具代码，各子项目原有的独立构建方式仍可使用。

## 统一构建

在本目录执行：

~~~bash
cmake -S . -B build/workspace-root -DCMAKE_BUILD_TYPE=Release
cmake --build build/workspace-root --parallel 4
~~~

可执行程序统一输出到 build/workspace-root/bin/，共享库输出到 build/workspace-root/lib/。原有 build/workspace 曾用于单独构建仿真，其缓存绑定的是仿真子目录；现在使用新的构建目录，避免混用。

| 可执行目标 | 用途 |
| --- | --- |
| FeedbackSystem | 真实设备反馈系统 |
| AutomaticModeLocked | 锁模激光仿真 |
| OscilloscopeRecorder | [示波器实时显示与数据记录](工具代码/示波器数据采集/README.md) |
| WaveformAnalyzer | [离线查看和分析采集CSV](工具代码/采集数据分析/README.md) |

临时性能对照程序及其专用参考实现已删除。旧脉冲叠加、FFT演示默认关闭，需要时在配置命令中加入 `-DOPTICS_BUILD_EXAMPLES=ON`，才会出现 `Pluse` 和 `FFT` 两个目标。

只编译某个程序，例如：

~~~bash
cmake --build build/workspace-root --target WaveformAnalyzer --parallel 4
~~~

## VS Code 调试

使用 VS Code 打开本工作区根目录。工作区设置将 CMake 源目录指向 `${workspaceFolder}`，构建目录指向 `build/workspace-root`，并使用其中的编译数据库。

1. 执行 CMake: Configure，选择本机编译器。
2. 在 CMake 的目标列表中选择要调试的可执行目标。
3. 使用 CMake: Debug 启动所选目标，或使用 CMake Tools 的调试按钮。

设置变更后执行一次 `CMake: Configure`，目标列表才会更新。如果仍显示旧列表，可执行 `Developer: Reload Window` 后再次配置。

仿真建议使用 Release，避免大采样窗口下未优化构建造成卡顿。需要断点和源码单步时，可在 `CMake: Select Variant` 中选择 `RelWithDebInfo`（保留优化并生成调试符号）；优化可能使部分变量不可见。旧构建目录中的结果和缓存保留。
