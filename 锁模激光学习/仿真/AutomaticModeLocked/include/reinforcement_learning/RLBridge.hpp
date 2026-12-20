#pragma once
#include "communication/Channel.hpp"
#include "communication/ui/UIMessage.hpp"
#include "communication/cavity/CavityMessage.hpp"
#include "communication/rl/RLRequest.hpp"
#include "communication/rl/RLResult.hpp"
#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

class OpticalCavity;

//训练侧的同步接口，内部使用独立通道与计算线程通信
class RLBridge
{
public:
    explicit RLBridge(const std::string &config_path);
    ~RLBridge();
    RLBridge(const RLBridge&) = delete;
    RLBridge& operator=(const RLBridge&) = delete;

    Channel<RLResult>::DataPtr reset(std::uint64_t seed,bool randomize_birefringence = true);
    Channel<RLResult>::DataPtr step(const std::array<double,4> &phases_deg,size_t rounds = 0);//0使用配置中的默认圈数
    void close();//停止并回收计算线程，可重复调用

    Channel<UIMessage> &ui_channel();//可选UI使用，UI仍在主线程运行
    Channel<CavityMessage> &cavity_channel();

private:
    Channel<RLResult>::DataPtr exchange(const Channel<RLRequest>::DataPtr &request);//持有调用锁时执行
    Channel<UIMessage> m_ui_channel;
    Channel<CavityMessage> m_cavity_channel;
    Channel<RLRequest> m_request_channel;
    Channel<RLResult> m_result_channel;
    Channel<RLRequest>::Publisher m_publisher;
    Channel<RLResult>::Subscriber m_subscriber;
    std::unique_ptr<OpticalCavity> m_cavity;
    std::thread m_thread;
    std::mutex m_call_mutex;//同一环境只允许一个正在等待的请求
    std::uint64_t m_next_request_id = 0;
    size_t m_step_rounds = 20;
    bool m_closed = false;
};
