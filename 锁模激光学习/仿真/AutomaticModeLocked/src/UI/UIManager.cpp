#include "UI/UIManager.hpp"
#include "json/ReJson.hpp"
#include "communication/ui/SetEPCPhaseMessage.hpp"
#include "communication/ui/RandomizeBirefringenceMessage.hpp"
#include "communication/ui/AutoSizeMessage.hpp"
#include "communication/ui/PowerViewMessage.hpp"
#include "communication/ui/SetRunningMessage.hpp"
#include "communication/ui/SingleStepMessage.hpp"
#include "communication/ui/StopMessage.hpp"
#include "communication/ui/SetFeedbackModeMessage.hpp"
#include "instrument/OpticalPowerPlot.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <utility>

UIManager::UIManager(const std::string &config_path,Channel<UIMessage> &ui_channel,Channel<CavityMessage> &cavity_channel)
    : m_publisher(ui_channel.create_publisher()),m_subscriber(cavity_channel.create_subscriber())
{
    ReJson config(config_path);
    m_timings.configure(config.config_["profiling"]);
    m_feedback_status = static_cast<int>(config.config_["random_search"]["enabled"]) != 0
        ? "Random search: collecting measurements" : "Random search: disabled";

    m_feedback_mode = static_cast<int>(config.config_["random_search"]["enabled"])!=0 ? 1 : 0;
    if (!config.config_["model_feedback"]["enabled"].empty() && static_cast<int>(config.config_["model_feedback"]["enabled"])!=0)
    {m_feedback_mode=2;m_feedback_status="Model: warmup then one action per 2000 rounds";}

    //仪器名称只用于映射，OpenCV窗口和滑动条使用英文标识，避免Qt的Latin-1查找问题。
    size_t window_index = 0;
    for (const cv::FileNode &instrument_config : config.config_["instruments"])
    {
        const std::string instrument_name = static_cast<std::string>(instrument_config["name"]);
        Window window;
        window.manager = this;
        window.instrument_name = instrument_name;
        const std::string type = static_cast<std::string>(instrument_config["type"]);
        window.time_view = type == "VirtualOpticalPowerVisualizer" || type == "Oscilloscope";
        window.window_id = "Instrument" + std::to_string(window_index++);
        window.window_name = instrument_name;
        window.image = cv::Mat(720,1280,CV_8UC3,cv::Scalar(28,28,28));
        cv::putText(window.image,"Waiting for measurement",{80,100},cv::FONT_HERSHEY_SIMPLEX,0.8,cv::Scalar(225,225,225),1,cv::LINE_AA);
        cv::namedWindow(window.window_id,cv::WINDOW_NORMAL);
        cv::resizeWindow(window.window_id,960,540);
        cv::setWindowTitle(window.window_id,window.window_name);
        cv::imshow(window.window_id,window.image);
        Window &created = m_windows.emplace(instrument_name,std::move(window)).first->second;
        if (created.time_view)
        {
            cv::setMouseCallback(created.window_id,[](int event,int x,int y,int flags,void *data)
            {
                Window &target = *static_cast<Window *>(data);
                target.manager->handle_mouse(target,event,x,y,flags);
            },&created);
        }
    }

    cv::namedWindow(m_control_window,cv::WINDOW_NORMAL);
    cv::resizeWindow(m_control_window,800,400);
    cv::setWindowTitle(m_control_window,"Cavity controls | Space: run/pause | D: step | A: AUTO | Q/Esc: quit");
    cv::imshow(m_control_window,cv::Mat(150,800,CV_8UC3,cv::Scalar(28,28,28)));

    //只读取器件的界面配置，不持有器件实例。
    for (const cv::FileNode &element_config : config.config_["elements"])
    {
        const std::string type = static_cast<std::string>(element_config["type"]);
        if (type == "RandomBirefringence")
        {
            BirefringenceControl control;
            control.element_name = static_cast<std::string>(element_config["name"]);
            control.enabled = static_cast<int>(element_config["parameters"]["enabled"]) != 0;
            m_birefringence_controls.push_back(std::move(control));
        }
        if (type != "EPC")
        {
            continue;
        }

        const std::string element_name = static_cast<std::string>(element_config["name"]);
        const std::string control_prefix = "EPC" + std::to_string(m_epc_names.size());
        m_epc_names.push_back(element_name);
        for (const cv::FileNode &retarder_config : element_config["parameters"]["retarders"])
        {
            EPCControl control;
            control.element_name = element_name;
            control.channel = static_cast<int>(retarder_config["ID"]);
            control.trackbar_name = control_prefix + " CH" + std::to_string(control.channel + 1) + " phase (deg)";
            control.last_phase_deg = static_cast<int>(retarder_config["delta_phase_deg"]);
            cv::createTrackbar(control.trackbar_name,m_control_window,nullptr,360);
            cv::setTrackbarPos(control.trackbar_name,m_control_window,control.last_phase_deg);
            m_epc_controls.push_back(std::move(control));
        }
    }

    for (size_t index = 0; index < m_birefringence_controls.size(); ++index)
    {
        m_birefringence_controls[index].button = {25,235 + static_cast<int>(m_epc_names.size()) * 25 + static_cast<int>(index) * 55,300,36};
    }
    cv::setMouseCallback(m_control_window,[](int event,int x,int y,int,void *data)
    {
        static_cast<UIManager *>(data)->handle_control_mouse(event,x,y);
    },this);
}

void UIManager::run()
{
    while (!m_stopped)
    {
        const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
        update();
        const TimingRecorder::Clock::time_point updated = TimingRecorder::Clock::now();
        const int key = cv::waitKey(10);
        const TimingRecorder::Clock::time_point events_processed = TimingRecorder::Clock::now();
        if (!m_stop_requested && !m_stopped)
        {
            handle_key(key);
        }
        m_timings.add("update",started,updated);
        m_timings.add("waitKey_and_events_including_10ms_wait",updated,events_processed);
        const TimingRecorder::Clock::time_point finished = TimingRecorder::Clock::now();
        m_timings.add("key_handling",events_processed,finished);
        m_timings.add("total",started,finished);
        size_t latest_loop = 0;
        if (m_timings.enabled() && !m_stop_requested && !m_stopped)
        {
            for (std::pair<const std::string,Window> &entry : m_windows)
            {
                Window &window = entry.second;
                latest_loop = std::max(latest_loop,window.loop_count);
                if (!m_running)
                {
                    window.previous_frame_presented = {};
                }
                if (!window.frame_pending)
                {
                    continue;
                }
                //waitKey完成本轮事件处理后统计，不将imshow提交时刻当作显示完成时刻。
                const std::string prefix = "frame." + entry.first + ".";
                m_timings.add(prefix + "publish_to_ui_events",window.published_at,events_processed);
                if (window.calculation_started != TimingRecorder::Clock::time_point{})
                {
                    m_timings.add(prefix + "end_to_end",window.calculation_started,events_processed);
                }
                if (m_running && window.previous_frame_presented != TimingRecorder::Clock::time_point{})
                {
                    m_timings.add(prefix + "interval",window.previous_frame_presented,events_processed);
                }
                window.previous_frame_presented = m_running ? events_processed : TimingRecorder::Clock::time_point{};
                window.frame_pending = false;
            }
        }
        m_timings.finish_sample(latest_loop);
    }
    m_timings.flush();
    cv::destroyAllWindows();
}

void UIManager::update()
{
    const TimingRecorder::Clock::time_point started = TimingRecorder::Clock::now();
    const Channel<CavityMessage>::MessageQueue messages = m_subscriber.receive();
    const TimingRecorder::Clock::time_point received = TimingRecorder::Clock::now();
    for (const Channel<CavityMessage>::DataPtr &message : messages)
    {
        message->apply(*this);
    }
    const TimingRecorder::Clock::time_point applied = TimingRecorder::Clock::now();
    m_timings.add("receive",started,received);
    m_timings.add("messages_apply",received,applied);
    if (m_stop_requested || m_stopped)
    {
        return;
    }

    //关闭控制面板或仪器窗口时，通知计算线程结束。
    if (cv::getWindowProperty(m_control_window,cv::WND_PROP_VISIBLE) < 1.0)
    {
        request_stop();
        return;
    }
    for (const std::pair<const std::string,Window> &window : m_windows)
    {
        if (cv::getWindowProperty(window.second.window_id,cv::WND_PROP_VISIBLE) < 1.0)
        {
            request_stop();
            return;
        }
    }

    //只在数值变化时发送指令，UI不直接修改计算线程的EPC。
    for (EPCControl &control : m_epc_controls)
    {
        if (m_training)
        {
            cv::setTrackbarPos(control.trackbar_name,m_control_window,control.last_phase_deg);
            continue;
        }
        const int phase_deg = cv::getTrackbarPos(control.trackbar_name,m_control_window);
        if (phase_deg != control.last_phase_deg)
        {
            m_publisher.publish(std::make_shared<SetEPCPhaseMessage>(control.element_name,control.channel,static_cast<double>(phase_deg)));
            control.last_phase_deg = phase_deg;
        }
    }

    //整批接收后，每台仪器只显示最新的一帧，cv::Mat持有图片缓冲区。
    const TimingRecorder::Clock::time_point submit_started = TimingRecorder::Clock::now();
    m_timings.add("window_and_trackbar_poll",applied,submit_started);
    for (auto &entry : m_windows)
    {
        Window &window=entry.second;
        if (window.image_dirty)
        {
            cv::setWindowTitle(window.window_id,window.window_name);
            cv::imshow(window.window_id,window.image);
            window.image_dirty=false;
        }
    }
    const TimingRecorder::Clock::time_point submitted = TimingRecorder::Clock::now();
    m_timings.add("instruments_submit",submit_started,submitted);

    cv::Mat control_image(235 + static_cast<int>(m_epc_names.size()) * 25 + static_cast<int>(m_birefringence_controls.size()) * 55,800,CV_8UC3,cv::Scalar(28,28,28));
    const cv::Scalar foreground(225,225,225);
    cv::putText(control_image,m_training ? "RL CONTROL" : (m_running ? "RUNNING" : "PAUSED"),{25,35},cv::FONT_HERSHEY_SIMPLEX,0.7,foreground,1,cv::LINE_AA);
    cv::putText(control_image,"Space: run/pause    D: single step",{25,70},cv::FONT_HERSHEY_SIMPLEX,0.55,foreground,1,cv::LINE_AA);
    cv::putText(control_image,"A: AUTO all instruments    Q/Esc: quit",{25,105},cv::FONT_HERSHEY_SIMPLEX,0.55,foreground,1,cv::LINE_AA);
    cv::putText(control_image,m_feedback_status,{25,140},cv::FONT_HERSHEY_SIMPLEX,0.5,foreground,1,cv::LINE_AA);
    const std::array<std::string,3> modes{"Manual","Random search","Model / Restart"};
    for (int mode=0;mode<3;++mode)
    {
        const cv::Rect button(25+mode*235,165,220,36);
        cv::rectangle(control_image,button,mode==m_feedback_mode ? cv::Scalar(85,100,45) : cv::Scalar(65,65,65),cv::FILLED);
        cv::putText(control_image,modes[mode],button.tl()+cv::Point(10,24),cv::FONT_HERSHEY_SIMPLEX,.5,
                    m_training ? cv::Scalar(110,110,110) : foreground,1,cv::LINE_AA);
    }
    for (size_t index = 0; index < m_epc_names.size(); ++index)
    {
        cv::putText(control_image,"EPC" + std::to_string(index) + ": " + m_epc_names[index],
                    {25,225 + static_cast<int>(index) * 25},cv::FONT_HERSHEY_SIMPLEX,0.5,foreground,1,cv::LINE_AA);
    }
    for (const BirefringenceControl &control : m_birefringence_controls)
    {
        const cv::Scalar color = control.enabled && !m_training ? foreground : cv::Scalar(110,110,110);
        cv::rectangle(control_image,control.button,cv::Scalar(65,65,65),cv::FILLED);
        cv::rectangle(control_image,control.button,color,1,cv::LINE_AA);
        cv::putText(control_image,"Randomize " + control.element_name,control.button.tl() + cv::Point(10,24),
                    cv::FONT_HERSHEY_SIMPLEX,0.5,color,1,cv::LINE_AA);
        cv::putText(control_image,control.enabled ? control.settings : "Disabled in config",
                    {340,control.button.y + 24},cv::FONT_HERSHEY_SIMPLEX,0.45,color,1,cv::LINE_AA);
    }
    cv::imshow(m_control_window,control_image);
    m_timings.add("controls_draw_and_submit",submitted,TimingRecorder::Clock::now());
}

void UIManager::set_image(const std::string &instrument_name,const std::string &window_name,const cv::Mat &image,
                          std::chrono::steady_clock::time_point published_at,
                          std::chrono::steady_clock::time_point calculation_started,size_t loop_count)
{
    Window &window = m_windows.at(instrument_name);
    window.window_name = window_name;
    window.image = image;
    window.image_dirty = true;
    if (m_timings.enabled())
    {
        m_timings.add("frame." + instrument_name + ".queue_wait",published_at,TimingRecorder::Clock::now());
        window.published_at = published_at;
        window.calculation_started = calculation_started;
        window.loop_count = loop_count;
        window.frame_pending = true;
    }
}

void UIManager::report_result(bool success,const std::string &reason)
{
    if (!success)
    {
        std::cerr << "[UI]指令执行失败：" << reason << std::endl;
    }
}

void UIManager::set_epc_settings(const std::vector<random_search::EPCSetting> &epc_settings)
{
    for (const random_search::EPCSetting &setting : epc_settings)
    {
        for (EPCControl &control : m_epc_controls)
        {
            if (control.element_name == setting.element_name && control.channel == setting.channel)
            {
                //保留尚未发出的手动拖动；程序同步滑动条时同时更新记录，避免反向发送指令。
                if (m_training || cv::getTrackbarPos(control.trackbar_name,m_control_window) == control.last_phase_deg)
                {
                    control.last_phase_deg = static_cast<int>(std::lround(setting.phase_deg));
                    cv::setTrackbarPos(control.trackbar_name,m_control_window,control.last_phase_deg);
                }
                break;
            }
        }
    }
}

void UIManager::set_birefringence_settings(const std::string &element_name,double orientation_deg,double delta_phase_deg)
{
    for (BirefringenceControl &control : m_birefringence_controls)
    {
        if (control.element_name == element_name)
        {
            control.settings = cv::format("Axis: %.2f deg  Phase: %.2f deg",orientation_deg,delta_phase_deg);
            return;
        }
    }
}

void UIManager::report_feedback(size_t loop_count,bool is_locked,const std::vector<random_search::EPCSetting> &measured_epc_settings)
{
    m_feedback_status = "Search RT " + std::to_string(loop_count) + ": previous settings "
        + (is_locked ? "PASS" : "FAIL") + "; applied new random settings";
    std::cout << "[RandomSearch] loop=" << loop_count << " pulse_criterion=" << (is_locked ? "PASS" : "FAIL")
              << " measured settings:";
    for (const random_search::EPCSetting &setting : measured_epc_settings)
    {
        std::cout << " " << setting.element_name << ".CH" << setting.channel + 1 << "=" << setting.phase_deg;
    }
    std::cout << std::endl;
}

void UIManager::stop()
{
    m_stopped = true;
}

void UIManager::set_feedback_status(int mode,const std::string &status,bool paused)
{
    m_feedback_mode=mode;m_feedback_status=status;
    if (paused) m_running=false;
}

void UIManager::set_training(bool active)
{
    m_training = active;
    m_running = false;
}

void UIManager::request_stop()
{
    m_publisher.publish(std::make_shared<StopMessage>());
    m_stop_requested = true;
}

void UIManager::handle_control_mouse(int event,int x,int y)
{
    if (m_stop_requested || m_stopped || m_training || event != cv::EVENT_LBUTTONDOWN)
    {
        return;
    }

    for (int mode=0;mode<3;++mode)
    {
        if (cv::Rect(25+mode*235,165,220,36).contains({x,y}))
        {
            m_publisher.publish(std::make_shared<SetFeedbackModeMessage>(mode));
            return;
        }
    }

    for (const BirefringenceControl &control : m_birefringence_controls)
    {
        if (control.enabled && control.button.contains({x,y}))
        {
            m_publisher.publish(std::make_shared<RandomizeBirefringenceMessage>(control.element_name));
            return;
        }
    }
}

void UIManager::handle_mouse(Window &window,int event,int x,int y,int flags)
{
    if (m_stop_requested || m_stopped)
    {
        return;
    }
    using namespace optical_power_plot;
    using Operation = PowerViewMessage::Operation;
    if (event == cv::EVENT_LBUTTONUP)
    {
        window.dragging = false;
        return;
    }
    if (event == cv::EVENT_MOUSEMOVE && window.dragging)
    {
        if ((flags & cv::EVENT_FLAG_LBUTTON) == 0)
        {
            window.dragging = false;
            return;
        }
        const double time_fraction = -static_cast<double>(x - window.previous_mouse.x) / (right - left);
        const double power_fraction = static_cast<double>(y - window.previous_mouse.y) / (bottom - top);
        window.previous_mouse = {x,y};
        if (time_fraction != 0.0 || power_fraction != 0.0)
        {
            m_publisher.publish(std::make_shared<PowerViewMessage>(window.instrument_name,Operation::Pan,time_fraction,power_fraction));
        }
        return;
    }
    if (event != cv::EVENT_LBUTTONDOWN)
    {
        return;
    }
    if (x >= left && x <= right && y >= top && y <= bottom)
    {
        window.dragging = true;
        window.previous_mouse = {x,y};
        return;
    }

    //缩放只使用按钮，不绑定滚轮和右键。
    if (y >= button_top && y < button_top + button_height && x >= left)
    {
        const int index = (x - left) / button_stride;
        if (index < static_cast<int>(button_labels.size()) && (x - left) % button_stride < button_width)
        {
            if (index < 4)
            {
                m_publisher.publish(std::make_shared<PowerViewMessage>(window.instrument_name,
                    index < 2 ? Operation::ZoomTime : Operation::ZoomPower,index % 2 == 0 ? 2.0 : 0.5,0.5));
            }
            else if (index == 4)
            {
                m_publisher.publish(std::make_shared<AutoSizeMessage>(window.instrument_name));
            }
            else
            {
                m_publisher.publish(std::make_shared<PowerViewMessage>(window.instrument_name,Operation::Reset));
            }
        }
    }
}

void UIManager::handle_key(int key)
{
    if (key == 'q' || key == 'Q' || key == 27)
    {
        request_stop();
    }
    else if (key == ' ')
    {
        if (m_training) return;
        m_running = !m_running;
        m_publisher.publish(std::make_shared<SetRunningMessage>(m_running));
    }
    else if (key == 'd' || key == 'D')
    {
        if (m_training) return;
        m_running = false;
        m_publisher.publish(std::make_shared<SingleStepMessage>());
    }
    else if (key == 'a' || key == 'A')
    {
        for (const std::pair<const std::string,Window> &window : m_windows)
        {
            m_publisher.publish(std::make_shared<AutoSizeMessage>(window.first));
        }
    }
}
