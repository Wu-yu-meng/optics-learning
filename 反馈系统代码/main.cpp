#include "Oscilloscope.hpp"
#include "EPC.hpp"
#include "FeedbackSystem.hpp"
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <ctime>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

//临时性能测试：连续采集100次，每次打印耗时，无绘图或文件写入。
int test_oscilloscope()
{
    try
    {
        using Clock = std::chrono::steady_clock;
        constexpr int repetitions = 100;
        const auto connect_start = Clock::now();
        Oscilloscope oscilloscope;
        const double connect_ms = std::chrono::duration<double, std::milli>(Clock::now() - connect_start).count();
        std::cout << "[ScopeTest] 同一连接连续采集CH1 " << repetitions
                  << "次，不额外添加轮间延时；连接初始化耗时=" << connect_ms << " ms" << std::endl;
        std::vector<double> success_ms;
        success_ms.reserve(repetitions);
        std::vector<std::pair<int, std::string>> errors;
        errors.reserve(repetitions);
        Eigen::Index last_sample_count = 0;
        double last_sample_stride_s = 0;
        const auto loop_start = Clock::now();
        const std::clock_t cpu_start = std::clock();
        for (int iteration = 1; iteration <= repetitions; ++iteration)
        {
            const auto start = Clock::now();
            OscilloscopeData current;
            double elapsed_ms = 0;
            std::string error_message;
            try
            {
                current = oscilloscope.get_data();
                elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                if (current.voltage_v.size() < 2 || !current.voltage_v.allFinite() ||
                    !std::isfinite(current.start_time_s) ||
                    !std::isfinite(current.sample_stride_s) || current.sample_stride_s <= 0)
                {
                    throw std::runtime_error("示波器返回的波形或采样间隔无效");
                }
            }
            catch (const std::exception &error)
            {
                elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                error_message = error.what();
                if (error_message.empty())
                {
                    error_message = "未知采集异常";
                }
            }

            //每轮计时结束后再打印，单次get_data耗时不含这条日志。
            if (error_message.empty())
            {
                success_ms.push_back(elapsed_ms);
                last_sample_count = current.voltage_v.size();
                last_sample_stride_s = current.sample_stride_s;
                std::cout << "[ScopeTest] " << iteration << '/' << repetitions
                          << " 成功，耗时=" << elapsed_ms << " ms，点数="
                          << last_sample_count << std::endl;
            }
            else
            {
                std::cerr << "[ScopeTest] " << iteration << '/' << repetitions
                          << " 失败，耗时=" << elapsed_ms << " ms：" << error_message << std::endl;
                errors.emplace_back(iteration, std::move(error_message));
            }
        }
        const std::clock_t cpu_end = std::clock();
        const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - loop_start).count();
        std::cout << "[ScopeTest] 测试结束：成功=" << success_ms.size() << '/' << repetitions
                  << "，失败=" << errors.size() << "，循环总耗时(含逐轮打印)=" << total_ms << " ms"
                  << "，每次尝试平均耗时=" << total_ms / repetitions << " ms" << std::endl;
        for (const auto &[iteration, message] : errors)
        {
            std::cerr << "[ScopeTest] 第" << iteration << "次失败：" << message << '\n';
        }
        if (cpu_start != static_cast<std::clock_t>(-1) && cpu_end != static_cast<std::clock_t>(-1))
        {
            const double cpu_ms = static_cast<double>(cpu_end - cpu_start) * 1000.0 / CLOCKS_PER_SEC;
            std::cout << "[ScopeTest] 循环期间本进程CPU时间=" << cpu_ms << " ms" << std::endl;
        }
        if (success_ms.empty())
        {
            throw std::runtime_error("100次采集全部失败，详见以上异常汇总");
        }
        const double mean_ms = std::accumulate(success_ms.begin(), success_ms.end(), 0.0) / success_ms.size();
        std::sort(success_ms.begin(), success_ms.end());
        const std::size_t middle = success_ms.size() / 2;
        const double median_ms = success_ms.size() % 2 == 0
                               ? (success_ms[middle - 1] + success_ms[middle]) / 2
                               : success_ms[middle];
        const std::size_t p95_index = static_cast<std::size_t>(std::ceil(success_ms.size() * 0.95)) - 1;
        std::cout << "[ScopeTest] 成功采集耗时(ms)：平均=" << mean_ms
                  << "，中位数=" << median_ms << "，P95=" << success_ms[p95_index]
                  << "，最短=" << success_ms.front() << "，最长=" << success_ms.back() << '\n'
                  << "[ScopeTest] " << (errors.empty() ? "100次采集及数据有效性检查全部通过" : "存在失败，循环稳定性检查未通过")
                  << "；最后成功采集点数=" << last_sample_count
                  << "，采样间隔=" << last_sample_stride_s << " s" << std::endl;
        return errors.empty() ? 0 : 1;
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ScopeTest] 采集失败：" << error.what() << std::endl;
        return 1;
    }
}

int main()
{
    //临时运行示波器连续采集测试
    //return test_oscilloscope();

    //初始化
    EPC epc;
    Oscilloscope oscilloscope;
    FeedbackSystem feedback_system;
    std::vector<Send2EPC> send_data = EPC::initial_data();//初始的发送值
    std::size_t trial_count = 0;//采集判定次数
    std::size_t pass_count = 0;//通过脉冲判据的次数
    std::cout << "[FeedbackSystem]开始四通道随机搜索" << std::endl;

    //主循环
    while (true)
    {
        //设置EPC
        while (!epc.set_EPC(send_data))
        {
            std::cout << "[EPC]设置失败，重新设置\n";
        }

        //EPC全部设置成功后，启动一次新的波形采集
        const OscilloscopeData oscilloscope_data = oscilloscope.get_data();

        //本次波形和采集时生效的EPC设置一起交给反馈算法
        const FeedbackInput feed_back_input{oscilloscope_data,send_data};

        //单次判断脉冲并生成下一轮随机设置
        FeedbackOutput feed_back_output = feedback_system.feedback(feed_back_input);
        ++trial_count;
        if (feed_back_output.is_locked)
        {
            ++pass_count;
        }

        //输出本轮结果和当前设置，未通过时再输出下一轮设置
        std::cout << "[FeedbackSystem] trial=" << trial_count
                  << " pulse_criterion=" << (feed_back_output.is_locked ? "PASS" : "FAIL")
                  << " pass_count=" << pass_count
                  << " samples=" << oscilloscope_data.voltage_v.size()
                  << " sample_stride_s=" << oscilloscope_data.sample_stride_s
                  << " measured settings:";
        for (const Send2EPC &setting : send_data)
        {
            std::cout << ' ' << setting.command << '=' << setting.val;
        }

        //通过锁模判据后退出，保留本轮已生效的EPC设置
        if (feed_back_output.is_locked)
        {
            std::cout << std::endl;
            std::cout << "[FeedbackSystem]已通过锁模判据，停止搜索，保留当前EPC设置" << std::endl;
            break;
        }

        std::cout << " next settings:";
        for (const Send2EPC &setting : feed_back_output.epc_data)
        {
            std::cout << ' ' << setting.command << '=' << setting.val;
        }
        std::cout << std::endl;

        //本轮判定和输出完成后，再更新下一轮需要发送的设置
        send_data = std::move(feed_back_output.epc_data);
    }

    return 0;
}
