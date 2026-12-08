#include "construction/Builder.hpp"
#include "construction/InitOpticalField.hpp"
#include "instrument/VirtualOpticalPowerVisualizer.hpp"
#include "UI/UIManager.hpp"
#include "communication/messages/InstrumentFrameMessage.hpp"
#include "communication/messages/CavityStoppedMessage.hpp"
#include "communication/messages/SetRunningMessage.hpp"
#include "communication/messages/StopMessage.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>

//直接执行真实的run_once调用链并消费观测消息，不创建UI或连接实验设备。
int main(int argc, char **argv)
{
    const std::filesystem::path project_directory = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    const std::string config_path = argc > 1 ? argv[1] : (project_directory / "config/config.json").string();
    const int rounds = argc > 2 ? std::stoi(argv[2]) : 3;
    Channel<UIMessage> ui_channel;
    Channel<CavityMessage> cavity_channel;
    Channel<CavityMessage>::Subscriber subscriber = cavity_channel.create_subscriber();
    Builder builder(config_path);
    OpticalCavity cavity = builder.build(cavity_channel,ui_channel);

    //可选UI集成测试：只运行虚拟腔，在收到指定圈数的画面后自动退出。
    if (argc > 3 && std::string(argv[3]) == "--ui")
    {
        UIManager ui(config_path,ui_channel,cavity_channel);
        Channel<UIMessage>::Publisher publisher = ui_channel.create_publisher();
        std::thread calculation([&cavity]()
        {
            cavity.set_running(true);
            cavity.run();
        });
        std::thread monitor([&]()
        {
            const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - started < std::chrono::seconds(15))
            {
                const Channel<CavityMessage>::MessageQueue messages = subscriber.receive();
                for (const Channel<CavityMessage>::DataPtr &message : messages)
                {
                    if (dynamic_cast<const CavityStoppedMessage *>(message.get()) != nullptr)
                    {
                        return;
                    }
                    const InstrumentFrameMessage *frame = dynamic_cast<const InstrumentFrameMessage *>(message.get());
                    if (frame != nullptr && frame->loop_count >= static_cast<size_t>(rounds))
                    {
                        publisher.publish(std::make_shared<SetRunningMessage>(false));
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));//留出UI处理最后一帧的时间。
                        publisher.publish(std::make_shared<StopMessage>());
                        return;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            publisher.publish(std::make_shared<StopMessage>());
        });
        ui.run();
        calculation.join();
        monitor.join();
        return 0;
    }

    //首圈用于预热，之后统计真正的逐圈演化；测量、画图和消息发布均保留。
    cavity.run_once();
    subscriber.receive();
    const std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    for (int round = 0; round < rounds; ++round)
    {
        cavity.run_once();
        subscriber.receive();
    }
    const double elapsed_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - started).count();
    std::cout << "[CavityBenchmark] rounds=" << rounds << " total_ms=" << elapsed_ms
              << " average_ms=" << elapsed_ms / rounds << std::endl;

    //绘图压力测试只生成观测数据，不向腔内注入额外光场。
    if (argc > 3 && std::string(argv[3]) == "--render-fixtures")
    {
        ReJson config(config_path);
        const OpticalField gaussian = init_gauss_optical_field(config.config_["basic_config"]);
        OpticalField::Polarization noise(2,gaussian.polarization().cols());
        std::mt19937_64 generator(20261208);
        std::uniform_real_distribution<double> distribution(0.0,0.1);
        for (Eigen::Index column = 0; column < noise.cols(); ++column)
        {
            noise(0,column) = std::sqrt(distribution(generator));
            noise(1,column) = std::sqrt(distribution(generator));
        }
        const OpticalField noisy(std::move(noise),gaussian.basic_info());
        OpticalField::Polarization spike = OpticalField::Polarization::Zero(2,gaussian.polarization().cols());
        const Eigen::Index spike_index = spike.cols() / 3 + 17;
        spike(0,spike_index) = 1.0;
        const OpticalField single_sample_spike(std::move(spike),gaussian.basic_info());
        for (const std::pair<std::string,const OpticalField *> &fixture : {
                 std::pair<std::string,const OpticalField *>{"gaussian",&gaussian},
                 std::pair<std::string,const OpticalField *>{"dense_noise",&noisy},
                 std::pair<std::string,const OpticalField *>{"single_sample_peak",&single_sample_spike}})
        {
            VirtualOpticalPowerVisualizer instrument("render_test");
            instrument.measure(0,*fixture.second);
            std::chrono::steady_clock::time_point before = std::chrono::steady_clock::now();
            const Eigen::Matrix<double,3,Eigen::Dynamic> measurement = instrument.measure(*fixture.second);
            const double measurement_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - before).count();
            before = std::chrono::steady_clock::now();
            const cv::Mat image = instrument.measure(1,*fixture.second);
            const double image_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - before).count();
            std::cout << "[RenderBenchmark] fixture=" << fixture.first << " samples=" << measurement.cols()
                      << " measurement_ms=" << measurement_ms << " image_total_ms=" << image_ms << std::endl;
            if (fixture.first == "single_sample_peak")
            {
                const int x = 105 + static_cast<int>(spike_index * 1130 / (measurement.cols() - 1));
                const int y = 605 - static_cast<int>(480.0 / 1.1);
                const cv::Vec3b pixel = image.at<cv::Vec3b>(y,x);
                if (std::max({pixel[0],pixel[1],pixel[2]}) < 100)
                {
                    throw std::runtime_error("单采样点尖峰没有保留在绘图中");
                }
                std::cout << "[RenderCheck] single_sample_peak=PASS" << std::endl;
            }
        }
    }
    return 0;
}
