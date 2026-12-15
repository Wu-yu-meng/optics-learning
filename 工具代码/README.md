# 光学实验工具

- [示波器数据采集](示波器数据采集/README.md)：独立连接示波器，实时显示 CH1，按 A 调整纵轴，通过按钮开始/停止保存波形。无需 EPC。
- [采集数据分析](采集数据分析/README.md)：离线加载CSV文件夹、切换记录、鼠标拖动平移和按钮缩放，查看局部结构及电压统计。无需连接设备。
- [PD经验标定](PD经验标定/README.md)：从200mW锁模和背景数据提取无量纲脉冲模板、连续噪声库，并导出留出验证图和报告。使用Python离线运行。

从项目根目录编译：

~~~bash
cmake -S 工具代码 -B 工具代码/build -DCMAKE_BUILD_TYPE=Release
cmake --build 工具代码/build --parallel 4
~~~

编译目标为 OscilloscopeRecorder 和 WaveformAnalyzer，不影响“反馈系统代码”中的 FeedbackSystem。最外层 CMake 已统一包含这两个工具，VS Code 在工作区根目录配置后可直接选择目标进行调试。上面的命令仍可用于单独构建工具。
