# 光学研究工作区

根目录的 CMakeLists.txt 统一引入反馈系统、仿真和工具代码，各子项目原有的独立构建方式仍可使用。

## 统一构建

在本目录执行：

~~~bash
cmake -S . -B build/workspace -DCMAKE_BUILD_TYPE=Debug
cmake --build build/workspace --parallel 4
~~~

可执行程序统一输出到 build/workspace/bin/，共享库输出到 build/workspace/lib/。使用新的构建目录，避免与原有 build/ 中反馈系统的 CMake 缓存混用。

| 可执行目标 | 用途 |
| --- | --- |
| FeedbackSystem | 真实设备反馈系统 |
| AutomaticModeLocked | 锁模激光仿真 |
| Pluse | 脉冲叠加演示，保留原目标拼写 |
| FFT | 傅里叶变换演示 |
| OscilloscopeRecorder | [示波器实时显示与数据记录](工具代码/示波器数据采集/README.md) |

只编译某个程序，例如：

~~~bash
cmake --build build/workspace --target OscilloscopeRecorder --parallel 4
~~~

## VS Code 调试

使用 VS Code 打开本工作区根目录。工作区设置已将 CMake 源目录指向根目录，构建目录指向 build/workspace，并使用统一的编译数据库。

1. 执行 CMake: Configure，选择本机编译器。
2. 在 CMake 的目标列表中选择要调试的可执行目标。
3. 使用 CMake: Debug 启动所选目标，或使用 CMake Tools 的调试按钮。

默认构建类型为 Debug。原有子目录中的构建结果和缓存保留。
