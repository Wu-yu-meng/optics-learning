#include "construction/OpticalCavity.hpp"
#include "construction/InitOpticalField.hpp"
#include "communication/rl/ResetRequest.hpp"
#include "communication/rl/StepRequest.hpp"
#include "communication/rl/CloseRequest.hpp"
#include "communication/cavity/TrainingStateMessage.hpp"
#include "instrument/Oscilloscope.hpp"
#include "algorithm/DFT.hpp"
#include <boost/math/statistics/univariate_statistics.hpp>
#include "optical_element/EDF.hpp"
#include "optical_element/artificial/RandomBirefringence.hpp"
#include <cmath>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>

void OpticalCavity::apply_rl_requests()
{
    if (!m_rl_subscriber)
    {
        return;
    }
    const Channel<RLRequest>::MessageQueue requests = m_rl_subscriber->receive();
    for (const Channel<RLRequest>::DataPtr &request : requests)
    {
        try
        {
            if (m_stopped)
            {
                throw std::runtime_error("计算线程已停止");
            }
            request->apply(*this);
        }
        catch (const std::exception &error)
        {
            if (request->type == RLRequestType::Reset) m_rl_ready = false;
            publish_rl_result(request->request_id,request->type,false,error.what());
        }
    }
}

void OpticalCavity::reset_for_rl(const ResetRequest &request)
{
    if (m_pending_rl_step)
    {
        throw std::runtime_error("[RL]当前动作尚未执行完毕");
    }
    m_rl_active = true;
    m_rl_ready = false;
    m_running = false;
    m_publisher.publish(std::make_shared<TrainingStateMessage>(true));

    //同一回合的各噪声源使用独立种子；相同reset种子可复现整段轨迹。
    std::mt19937_64 seeds(request.seed);
    const cv::FileNode basic_config = m_config.config_["basic_config"];
    const std::string initial_field_type = basic_config["initial_field_type"].empty()
        ? "gauss" : static_cast<std::string>(basic_config["initial_field_type"]);
    OpticalField initial_field = initial_field_type == "noise"
        ? init_noise_optical_field(basic_config,seeds()) : init_gauss_optical_field(basic_config);

    //恢复配置中的EPC设置，不随机化EPC的响应模型或初始参数。
    for (const cv::FileNode &element_config : m_config.config_["elements"])
    {
        if (static_cast<std::string>(element_config["type"]) == "EPC")
        {
            EPC &epc = dynamic_cast<EPC &>(get_element(static_cast<std::string>(element_config["name"])));
            for (const cv::FileNode &retarder : element_config["parameters"]["retarders"])
            {
                epc.set_retarder(static_cast<int>(retarder["ID"]),static_cast<double>(retarder["delta_phase_deg"]));
            }
        }
    }
    for (Element &element : m_elements)
    {
        if (EDF *edf = dynamic_cast<EDF *>(element.element_ptr.get()))
        {
            edf->reset(seeds());
        }
        if (RandomBirefringence *birefringence = dynamic_cast<RandomBirefringence *>(element.element_ptr.get()))
        {
            const std::uint64_t seed = seeds();
            birefringence->reset();
            if (request.randomize_birefringence)
            {
                birefringence->randomize(seed);
            }
        }
    }
    for (Observation &observation : m_observations)
    {
        if (Oscilloscope *oscilloscope = dynamic_cast<Oscilloscope *>(observation.instrument_ptr.get()))
        {
            const std::uint64_t seed = seeds();
            oscilloscope->reset_noise(static_cast<unsigned int>(seed ^ (seed >> 32)));
        }
    }

    //清除上一回合所有输出，包括未连接后续器件的观测端口。
    //初始观测与已有缓存初始化方式相同，使用尚未传播的初始光场，不额外演化一圈。
    m_optical_field_map.clear();
    for (const Element &element : m_elements)
    {
        for (const auto &connection : element.connections)
        {
            m_optical_field_map.emplace(connection.second,initial_field);
        }
    }
    for (const Observation &observation : m_observations)
    {
        m_optical_field_map.emplace(observation.source,initial_field);
    }
    m_random_search = random_search::RandomSearch(m_config);
    m_loop = 0;
    m_previous_round_started = {};
    m_observations_requested = false;
    ++m_episode_id;
    m_rl_ready = true;
    publish_element_settings();
    if (m_rl_render_ui)
    {
        publish_observations();
    }
    publish_rl_result(request.request_id,request.type,true);
}

void OpticalCavity::start_rl_step(const StepRequest &request)
{
    if (!m_rl_ready || !m_rl_active)
    {
        throw std::runtime_error("[RL]请先成功执行reset");
    }
    if (m_pending_rl_step)
    {
        throw std::runtime_error("[RL]当前动作尚未执行完毕");
    }
    if (request.rounds == 0)
    {
        throw std::invalid_argument("[RL]动作演化圈数必须大于0");
    }
    //全部检查通过后再修改，避免后面的通道无效而前面的通道已经生效。
    for (double phase : request.phases_deg)
    {
        if (!std::isfinite(phase) || phase < 0.0 || phase > 360.0)
        {
            throw std::invalid_argument("[RL]EPC相位必须为0到360之间的有限数");
        }
    }
    for (int channel = 0; channel < 4; ++channel)
    {
        m_rl_epc->set_retarder(channel,request.phases_deg[channel]);
    }
    m_pending_rl_step.emplace(PendingRLStep{request.request_id,m_loop,request.rounds});
}

void OpticalCavity::advance_rl_step()
{
    const PendingRLStep pending = *m_pending_rl_step;
    try
    {
        //训练只做物理传播，不逐圈绘图、不执行随机搜索反馈。
        calculate_once();
        m_timings.finish_sample(m_loop);
        --m_pending_rl_step->remaining_rounds;
        if (m_pending_rl_step->remaining_rounds == 0)
        {
            if (m_rl_render_ui)
            {
                publish_observations();
            }
            publish_element_settings();
            publish_rl_result(pending.request_id,RLRequestType::Step,true,"",m_loop - pending.start_loop);
            m_pending_rl_step.reset();
        }
    }
    catch (const std::exception &error)
    {
        m_pending_rl_step.reset();
        m_rl_ready = false;
        publish_rl_result(pending.request_id,RLRequestType::Step,false,error.what(),m_loop - pending.start_loop);
    }
}

void OpticalCavity::publish_rl_result(std::uint64_t request_id,RLRequestType type,bool success,
                                     const std::string &error,size_t advanced_rounds)
{
    RLResult result;
    result.request_id = request_id;
    result.episode_id = m_episode_id;
    result.type = type;
    result.loop_count = m_loop;
    result.advanced_rounds = advanced_rounds;
    result.success = success;
    result.error = error;
    for (const Element &element:m_elements)
    {
        if (const auto *birefringence=dynamic_cast<const RandomBirefringence*>(element.element_ptr.get()))
            result.birefringence_settings.push_back({element.my_name,birefringence->orientation_deg(),birefringence->delta_phase_deg()});
    }
    for (const EPC::Retarder &retarder : m_rl_epc->retarders())
    {
        result.epc_settings.push_back({m_rl_epc_name,retarder.ID,retarder.delta_phase_deg});
    }
    if (success && type != RLRequestType::Close)
    {
        const auto &field=m_optical_field_map.at(m_rl_source);
        result.measurement = m_rl_instrument->measure(field,m_loop);
        const auto &p=field.polarization();
        double sum=0.0,squared=0.0;
        for (Eigen::Index i=0;i<p.cols();++i)
        {
            const double power=std::norm(p(0,i))+std::norm(p(1,i));
            sum+=power;squared+=power*power;
            result.optical_peak_w=std::max(result.optical_peak_w,power);
        }
        result.optical_energy_pj=sum*field.basic_info().sample_stride*1e-3;
        // 只在动作请求结束时分析输出光场。等频率网格上两偏振功率相加，
        // 整体 FFT 缩放不改变峰度，故保留原始频点，不做显示用的波长重采样。
        if (type == RLRequestType::Step && sum > 0.0)
        {
            const DFT::Spectrum spectrum = DFT::forward(field);
            const Eigen::RowVectorXd power = spectrum.cwiseAbs2().colwise().sum();
            result.spectral_kurtosis = boost::math::statistics::kurtosis(
                power.data(), power.data() + power.size());
        }
        result.optical_concentration=sum>0 ? static_cast<double>(p.cols())*squared/(sum*sum) : 0.0;
    }
    m_rl_publisher->publish(std::make_shared<RLResult>(std::move(result)));
}

void OpticalCavity::close_rl(const CloseRequest &request)
{
    stop();
    m_rl_active = false;
    m_rl_ready = false;
    m_publisher.publish(std::make_shared<TrainingStateMessage>(false));
    publish_rl_result(request.request_id,request.type,true);
}
