#include "reinforcement_learning/RLBridge.hpp"
#include "construction/Builder.hpp"
#include "communication/rl/ResetRequest.hpp"
#include "communication/rl/StepRequest.hpp"
#include "communication/rl/CloseRequest.hpp"
#include "communication/ui/StopMessage.hpp"
#include "communication/cavity/CavityStoppedMessage.hpp"
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>

RLBridge::RLBridge(const std::string &config_path)
    : m_publisher(m_request_channel.create_publisher()),m_subscriber(m_result_channel.create_subscriber())
{
    ReJson config(config_path);
    const cv::FileNode rounds = config.config_["reinforcement_learning"]["step_rounds"];
    if (!rounds.empty())
    {
        const int value = static_cast<int>(rounds);
        if (value <= 0) throw std::invalid_argument("[RLBridge]step_rounds必须大于0");
        m_step_rounds = static_cast<size_t>(value);
    }
    m_cavity = std::make_unique<OpticalCavity>(Builder(config_path).build(
        m_cavity_channel,m_ui_channel,m_request_channel,m_result_channel));
}

RLBridge::~RLBridge()
{
    try
    {
        close();
    }
    catch (const std::exception &error)
    {
        std::cerr << "[RLBridge]" << error.what() << std::endl;
    }
}

Channel<RLResult>::DataPtr RLBridge::reset(std::uint64_t seed,bool randomize_birefringence)
{
    std::lock_guard<std::mutex> lock(m_call_mutex);
    return exchange(std::make_shared<ResetRequest>(++m_next_request_id,seed,randomize_birefringence));
}

Channel<RLResult>::DataPtr RLBridge::step(const std::array<double,4> &phases_deg,size_t rounds)
{
    std::lock_guard<std::mutex> lock(m_call_mutex);
    return exchange(std::make_shared<StepRequest>(++m_next_request_id,phases_deg,rounds == 0 ? m_step_rounds : rounds));
}

Channel<RLResult>::DataPtr RLBridge::exchange(const Channel<RLRequest>::DataPtr &request)
{
    if (m_closed) throw std::runtime_error("[RLBridge]环境已经关闭");
    m_publisher.publish(request);
    if (!m_thread.joinable())
    {
        //首次请求时启动，便于在此之前创建可选UI订阅者。
        m_thread = std::thread([this]
        {
            try
            {
                m_cavity->run();
            }
            catch (const std::exception &error)
            {
                std::cerr << "[RLBridge]计算线程异常：" << error.what() << std::endl;
                m_cavity_channel.publish(std::make_shared<CavityStoppedMessage>());
                m_result_channel.close();
            }
        });
    }
    while (true)
    {
        const Channel<RLResult>::MessageQueue results = m_subscriber.wait_receive();
        if (results.empty()) throw std::runtime_error("[RLBridge]计算线程已结束，未返回请求结果");
        for (const Channel<RLResult>::DataPtr &result : results)
        {
            if (result->request_id == request->request_id)
            {
                return result;
            }
        }
    }
}

void RLBridge::close()
{
    std::lock_guard<std::mutex> lock(m_call_mutex);
    if (m_closed) return;
    std::exception_ptr failure;
    if (m_thread.joinable())
    {
        try
        {
            exchange(std::make_shared<CloseRequest>(++m_next_request_id));
        }
        catch (...)
        {
            failure = std::current_exception();
            m_ui_channel.publish(std::make_shared<StopMessage>());
        }
        m_thread.join();
    }
    m_closed = true;
    m_request_channel.close();
    m_result_channel.close();
    if (failure) std::rethrow_exception(failure);
}

Channel<UIMessage> &RLBridge::ui_channel()
{
    return m_ui_channel;
}

Channel<CavityMessage> &RLBridge::cavity_channel()
{
    return m_cavity_channel;
}
