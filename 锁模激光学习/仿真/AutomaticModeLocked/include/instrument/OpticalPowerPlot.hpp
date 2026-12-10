#pragma once
#include <array>

//光功率画面的布局，绘图和UI鼠标坐标使用同一套范围。
namespace optical_power_plot
{
    constexpr int width = 1280, height = 720;
    constexpr int left = 105, right = 1235, top = 125, bottom = 605;
    constexpr int button_top = 90, button_height = 25, button_width = 100, button_stride = 112;
    constexpr std::array<const char*,10> button_labels{{"Time -","Time +","T left","T right","Power -","Power +","Y up","Y down","AUTO","RESET"}};
}
