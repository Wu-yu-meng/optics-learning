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
            //从设备类读取本轮阶段耗时，打印不计入上面的get_data耗时。
            const auto &timings = oscilloscope.last_timings();
            if (timings.count > 0)
            {
                const auto begin = timings.stages.begin();
                const auto end = begin + timings.count;
                const auto slowest = std::max_element(begin, end, [](const auto &left, const auto &right)
                {
                    return left.milliseconds < right.milliseconds;
                });
                std::cout << "[ScopeTest] 第" << iteration << "轮阶段耗时(ms)：";
                for (auto stage = begin; stage != end; ++stage)
                {
                    std::cout << (stage == begin ? "" : "，") << stage->name << '=' << stage->milliseconds;
                    if (stage->failed) std::cout << "(异常阶段)";
                }
                std::cout << "；最慢=" << slowest->name << '(' << slowest->milliseconds << " ms)" << std::endl;
            }
            const auto print_polling = [](const char *label, const OscilloscopePollingTimings &polling)
            {
                const double accounted_ms = polling.acquisition_query.milliseconds +
                                            polling.trigger_query.milliseconds +
                                            polling.force_command.milliseconds + polling.sleep.milliseconds;
                std::cout << "[ScopeTest] " << label << "轮询细分(ms，已包含在阶段耗时中)："
                          << "采集状态查询=" << polling.acquisition_query.milliseconds
                          << '(' << polling.acquisition_query.calls << "次)，触发状态查询="
                          << polling.trigger_query.milliseconds << '(' << polling.trigger_query.calls
                          << "次)，强制触发发送=" << polling.force_command.milliseconds
                          << '(' << polling.force_command.calls << "次)，实际休眠=" << polling.sleep.milliseconds
                          << '(' << polling.sleep.calls << "次)，其他循环及计时开销="
                          << std::max(0.0, polling.total_ms - accounted_ms)
                          << "，本阶段总耗时=" << polling.total_ms
                          << (polling.started ? "" : "(未进入)") << std::endl;
            };
            print_polling("首次强制触发前", timings.before_force);
            print_polling("首次强制触发后", timings.after_force);
            std::cout << "[ScopeTest] 轮询合计="
                      << timings.before_force.total_ms + timings.after_force.total_ms
                      << " ms，强制触发=" << timings.force_count << "次，曾观察到采集运行="
                      << (timings.saw_running ? "是" : "否")
                      << "，本轮观察到ARMED=" << (timings.saw_armed ? "是" : "否")
                      << "，最后ACQUIRE:STATE=" << timings.last_acquisition_state
                      << "，最后查询到TRIGGER:STATE=" << timings.last_trigger_state << std::endl;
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

int main(int argc, char *argv[])
{

    return test_oscilloscope();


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

        //输出本轮结果、当前设置和下一轮设置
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
