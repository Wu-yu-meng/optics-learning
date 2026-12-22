#pragma once
#include "communication/Channel.hpp"
#include "communication/ui/UIMessage.hpp"
#include "communication/cavity/CavityMessage.hpp"
#include "algorithm/RandomSearch.hpp"
#include "profiling/TimingRecorder.hpp"
#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

//可视化管理器，负责调用可视化
//分为两个部分，一个是仿真仪器的可视化，一个是虚拟仪器的可视化
class UIManager
{
public:
    UIManager(const std::string &config_path,Channel<UIMessage> &ui_channel,Channel<CavityMessage> &cavity_channel);
    void run();//主线程中处理窗口、滑动条和按键

    void set_image(const std::string &instrument_name,const std::string &window_name,const cv::Mat &image,
                   std::chrono::steady_clock::time_point published_at,
                   std::chrono::steady_clock::time_point calculation_started,size_t loop_count);//由画面消息更新图片
    void report_result(bool success,const std::string &reason);//显示指令执行结果
    void set_epc_settings(const std::vector<random_search::EPCSetting> &epc_settings);//同步计算线程自动调整后的EPC滑动条
    void set_birefringence_settings(const std::string &element_name,double orientation_deg,double delta_phase_deg);//回显实际使用的双折射参数
    void report_feedback(size_t loop_count,bool is_locked,const std::vector<random_search::EPCSetting> &measured_epc_settings);//显示旧设置的判据结果
    void stop();//收到计算线程结束通知后退出UI循环
    void set_feedback_status(int mode,const std::string &status,bool paused=false);
    void set_training(bool active);//训练期间保留观察和停止，关闭手动参数控制
private:
    void update();//接收整批消息，刷新各仪器的最新画面
    void handle_key(int key);//按键转化为指令
    void request_stop();//通知计算线程终止
    void handle_control_mouse(int event,int x,int y);//控制面板按钮转化为指令

    Channel<UIMessage>::Publisher m_publisher;//发布UI指令
    Channel<CavityMessage>::Subscriber m_subscriber;//接收计算结果

    struct Window
    {
        UIManager *manager = nullptr;//鼠标回调只在UI线程使用。
        std::string instrument_name;//发给计算线程的仪器名称。
        bool time_view = false;//光功率仪和示波器启用相同的观察窗交互。
        bool dragging = false;//绘图区内按住左键平移。
        cv::Point previous_mouse;//上一次拖动的位置。
        std::string window_id;//OpenCV内部使用英文窗口标识
        std::string window_name;//显示标题
        cv::Mat image;//保存该仪器最新的一帧
        bool image_dirty = true;
        bool frame_pending = false;//本轮UI收到新画面，等待事件处理结束后计时
        std::chrono::steady_clock::time_point published_at{};
        std::chrono::steady_clock::time_point calculation_started{};
        std::chrono::steady_clock::time_point previous_frame_presented{};
        size_t loop_count = 0;
    };
    void handle_mouse(Window &window,int event,int x,int y,int flags);//按钮和鼠标拖动转化为观察窗指令。
    std::unordered_map<std::string,Window> m_windows;//配置中的仪器名称对应窗口

    struct EPCControl
    {
        std::string element_name;//配置中的EPC名称
        int channel;//通道ID，从0开始
        std::string trackbar_name;//滑动条名称
        int last_phase_deg;//上次发送的滑动条值
    };
    std::vector<EPCControl> m_epc_controls;//各EPC通道的滑动条
    std::vector<std::string> m_epc_names;//控制面板中的EPC名称

    struct BirefringenceControl
    {
        std::string element_name;//配置中的双折射扰动器名称
        bool enabled;//关闭的器件不响应随机化按钮
        cv::Rect button;//控制面板图片中的按钮范围
        std::string settings = "Waiting for settings";//计算线程确认的参数
    };
    std::vector<BirefringenceControl> m_birefringence_controls;//每个扰动器对应一个随机化按钮
    std::string m_control_window = "CavityControls";//控制面板标识
    int m_feedback_mode = 0;
    std::string m_feedback_status;//最近一次随机搜索的判据结果

    bool m_running = false;//UI请求的连续运行状态
    bool m_training = false;//计算线程已经接管参数控制
    bool m_stop_requested = false;//已发送终止指令，等待计算线程结束
    bool m_stopped = false;//计算线程已经结束
    TimingRecorder m_timings{"UI"};//UI线程与帧延迟分开于计算线程统计
};
