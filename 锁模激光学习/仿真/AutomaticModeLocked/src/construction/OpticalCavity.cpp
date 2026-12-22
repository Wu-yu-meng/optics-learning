#include "construction/OpticalCavity.hpp"
#include "communication/cavity/CommandResultMessage.hpp"
#include "communication/cavity/InstrumentFrameMessage.hpp"
#include "communication/cavity/CavityStoppedMessage.hpp"
#include "communication/cavity/RandomSearchResultMessage.hpp"
#include "communication/cavity/EPCSettingsMessage.hpp"
#include "communication/cavity/BirefringenceSettingsMessage.hpp"
#include "optical_element/artificial/RandomBirefringence.hpp"
#include <chrono>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>

OpticalCavity::OpticalCavity(Channel<CavityMessage> &cavity_channel, Channel<UIMessage> &ui_channel, const ReJson &config)
    : m_subscriber(ui_channel.create_subscriber()),
      m_publisher(cavity_channel.create_publisher()),
      m_random_search(config),
      m_config(config),
      m_feedback_enabled(static_cast<int>(config.config_["random_search"]["enabled"]) != 0)
{
    m_timings.configure(config.config_["profiling"]);
    m_feedback_mode=m_feedback_enabled ? 1 : 0;
    if (!config.config_["model_feedback"]["enabled"].empty() && static_cast<int>(config.config_["model_feedback"]["enabled"])!=0)
        m_feedback_mode=2;
    if (!config.config_["performance"]["ui_interval_ms"].empty())
        m_ui_interval_ms=std::max(0.0,static_cast<double>(config.config_["performance"]["ui_interval_ms"]));
    m_model_next_loop=m_model_warmup_rounds;
}

void OpticalCavity::run()
{
    publish_element_settings();//UI完成订阅后，返回启动时实际使用的控制参数。
    if (!m_rl_subscriber || m_rl_render_ui)
    {
        publish_observations();//发布已经初始化的观测点画面。
    }
    while (!m_stopped)
    {

        const bool was_running = m_running;
        const std::chrono::steady_clock::time_point command_started = std::chrono::steady_clock::now();
        apply_command();//处理UI的指令
        if (!m_stopped)
        {
            apply_rl_requests();//强化学习请求使用独立通道。
        }
        if (was_running || m_running)
        {
            m_timings.add("commands",command_started,std::chrono::steady_clock::now());
        }
        if (m_stopped)
        {
            break;
        }
        if (m_pending_rl_step)
        {
            advance_rl_step();
        }
        else if (m_running && !m_rl_active)
        {
            run_once();//运行一次计算
        }
        else
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));//暂停时仍接收指令。
        }
    }
    m_publisher.publish(std::make_shared<CavityStoppedMessage>());
    if (m_rl_publisher)
    {
        m_rl_publisher->close();//停止后唤醒等待结果的训练线程。
    }
    m_timings.flush();
}

void OpticalCavity::stop()
{
    if (m_pending_rl_step)
    {
        const PendingRLStep pending = *m_pending_rl_step;
        m_pending_rl_step.reset();
        publish_rl_result(pending.request_id,RLRequestType::Step,false,"计算线程已停止",m_loop - pending.start_loop);
    }
    m_stopped = true;
}

void OpticalCavity::set_running(bool running)
{
    m_previous_round_started = {};//暂停或重新开始时，不把人工等待算入帧间隔。
    if (!running)
    {
        m_timings.flush();
    }
    m_running = running;
}

void OpticalCavity::request_observations()
{
    m_observations_requested = true;
}

void OpticalCavity::publish_observations(std::chrono::steady_clock::time_point calculation_started)
{
    for (Observation &observation : m_observations)
    {
        const std::unordered_map<g_output_port_name,OpticalField>::const_iterator source = m_optical_field_map.find(observation.source);
        //未参与反馈初始化的输出端口，等第一圈传播产生光场后再观测。
        if (source == m_optical_field_map.end())
        {
            continue;
        }

        const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        cv::Mat image = observation.instrument_ptr->measure(m_loop,source->second);
        const std::chrono::steady_clock::time_point measured = std::chrono::steady_clock::now();
        m_publisher.publish(std::make_shared<InstrumentFrameMessage>(observation.my_name,observation.instrument_ptr->name(),observation.source,m_loop,std::move(image),calculation_started));
        if (m_timings.enabled())
        {
            m_timings.add("observation." + observation.my_name + ".render",started,measured);
            m_timings.add("observation." + observation.my_name + ".publish",measured,std::chrono::steady_clock::now());
        }
    }
    m_observations_requested = false;
    m_last_observation=std::chrono::steady_clock::now();
}

OpticalElement &OpticalCavity::get_element(const std::string &element_name)
{
    //只负责按名称查找器件，具体操作由消息实现。
    for (Element &element : m_elements)
    {
        if (element.my_name == element_name)
        {
            return *element.element_ptr;
        }
    }

    throw std::invalid_argument("[OpticalCavity]没有找到器件：" + element_name);
}

Instrument &OpticalCavity::get_instrument(const std::string &instrument_name)
{
    for (Observation &observation : m_observations)
    {
        if (observation.my_name == instrument_name)
        {
            return *observation.instrument_ptr;
        }
    }

    throw std::invalid_argument("[OpticalCavity]没有找到仪器：" + instrument_name);
}

void OpticalCavity::apply_command()
{
    //只处理本次取出的FIFO消息，处理期间新入队的指令留到下一轮。
    const Channel<UIMessage>::MessageQueue messages = m_subscriber.receive();
    for (const Channel<UIMessage>::DataPtr &message : messages)
    {
        bool success = true;
        std::string reason;
        try
        {
            if (m_rl_active && !message->allowed_during_training())
            {
                throw std::runtime_error("[OpticalCavity]训练期间由强化学习控制器件参数");
            }
            message->apply(*this);
        }
        catch (const std::exception &error)
        {
            success = false;
            reason = error.what();
        }

        //单条指令失败后仍继续处理下一条，结果交给UI读取。
        m_publisher.publish(std::make_shared<CommandResultMessage>(success,reason));
        if (m_stopped)
        {
            break;//终止指令之后不再执行本批次剩余操作。
        }
    }

    //返回整批指令处理后的实际设置，避免在途的手动指令与较早的自动反馈使滑动条失去同步。
    if (!messages.empty() && !m_stopped)
    {
        publish_element_settings();
    }

    //刷新请求统一在指令处理后执行，暂停时也可以调整量程。
    if (m_observations_requested && !m_stopped)
    {
        publish_observations();
    }
}

void OpticalCavity::publish_element_settings()
{
    std::vector<random_search::EPCSetting> epc_settings;
    for (const Element &element : m_elements)
    {
        const EPC *epc = dynamic_cast<const EPC *>(element.element_ptr.get());
        if (epc != nullptr)
        {
            for (const EPC::Retarder &retarder : epc->retarders())
            {
                epc_settings.push_back({element.my_name,retarder.ID,retarder.delta_phase_deg});
            }
        }

        const RandomBirefringence *birefringence = dynamic_cast<const RandomBirefringence *>(element.element_ptr.get());
        if (birefringence != nullptr)
        {
            m_publisher.publish(std::make_shared<BirefringenceSettingsMessage>(element.my_name,
                birefringence->orientation_deg(),birefringence->delta_phase_deg()));
        }
    }
    m_publisher.publish(std::make_shared<EPCSettingsMessage>(epc_settings));
}

// 腔内光运行一次
void OpticalCavity::run_once()
{
    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    if (m_previous_round_started != std::chrono::steady_clock::time_point{})
    {
        m_timings.add("round_interval",m_previous_round_started,started);
    }
    m_previous_round_started = started;
    calculate_once();
    const std::chrono::steady_clock::time_point calculated = std::chrono::steady_clock::now();
    if (m_last_observation==std::chrono::steady_clock::time_point{} ||
        std::chrono::duration<double,std::milli>(calculated-m_last_observation).count()>=m_ui_interval_ms)
        publish_observations(started);
    const std::chrono::steady_clock::time_point observed = std::chrono::steady_clock::now();
    apply_feedback();
    const std::chrono::steady_clock::time_point finished = std::chrono::steady_clock::now();
    m_timings.add("calculation",started,calculated);
    m_timings.add("observations",calculated,observed);
    m_timings.add("feedback",observed,finished);
    m_timings.add("total",started,finished);
    m_timings.finish_sample(m_loop);
}

void OpticalCavity::calculate_once()
{

    //按照顺序开始
    for (const auto &element : m_elements)
    {
        const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        //构建输入光场
        OpticalInputs optical_inputs;
        for (const auto &connection : element.connections)
        {
            optical_inputs.emplace(connection.first,std::cref(m_optical_field_map.at(connection.second)));
        }

        //得到输出光场
        const std::chrono::steady_clock::time_point prepared = std::chrono::steady_clock::now();
        OpticalOutputs optical_outputs = element.element_ptr->propagate(optical_inputs);
        const std::chrono::steady_clock::time_point propagated = std::chrono::steady_clock::now();

        //放入m_optical_field_map
        for (OpticalOutputs::value_type &optical_output : optical_outputs)
        {
            m_optical_field_map.insert_or_assign(element.my_name + "-" + optical_output.first,std::move(optical_output.second));
        }
        if (m_timings.enabled())
        {
            m_timings.add("element." + element.my_name + ".inputs",started,prepared);
            m_timings.add("element." + element.my_name + ".propagate",prepared,propagated);
            m_timings.add("element." + element.my_name + ".cache",propagated,std::chrono::steady_clock::now());
        }
    }
    
    m_loop++;
}

void OpticalCavity::apply_feedback()
{
    if (m_feedback_mode==2) {apply_model_feedback();return;}
    if (!m_feedback_enabled)
    {
        return;
    }

    //调用算法获取反馈
    const Eigen::Matrix<double,3,Eigen::Dynamic> measurement = m_feedback_instrument->measure(m_optical_field_map.at(m_feedback_source));
    std::vector<random_search::EPCSetting> epc_settings;
    for (const FeedbackEPC &target : m_feedback_epcs)
    {
        for (const EPC::Retarder &retarder : target.epc->retarders())
        {
            epc_settings.push_back({target.element_name,retarder.ID,retarder.delta_phase_deg});
        }
    }
    const random_search::FeedbackInput feedback_input{measurement,std::move(epc_settings)};
    const std::optional<random_search::FeedbackOutput> feedback_output = m_random_search.feedback(feedback_input);
    if (!feedback_output.has_value())
    {
        return;
    }

    //处理反馈
    //本圈测量完成后统一修改，各通道的新设置从下一圈传播开始生效。
    for (const random_search::EPCSetting &setting : feedback_output->epc_settings)
    {
        EPC &epc = dynamic_cast<EPC &>(get_element(setting.element_name));
        epc.set_retarder(setting.channel,setting.phase_deg);
    }

    //用消息通知UI
    //is_locked属于修改前的测量历史，同时保留旧设置，避免将判据结果归给新随机设置。
    m_publisher.publish(std::make_shared<RandomSearchResultMessage>(m_loop,feedback_input.epc_settings,*feedback_output));
}
