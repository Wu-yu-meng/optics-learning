#include "construction/OpticalCavity.hpp"
#include "communication/cavity/FeedbackStatusMessage.hpp"
#include "instrument/Oscilloscope.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>

void OpticalCavity::set_feedback_mode(int mode)
{
    if (mode<0 || mode>2) throw std::invalid_argument("反馈方式应为Manual、Random或Model");
    if (mode==1 && (!m_feedback_instrument || m_feedback_epcs.empty()))
        throw std::runtime_error("随机搜索尚未配置观测仪器和EPC");
    if (mode==2 && (!m_rl_instrument || !m_rl_epc || m_rl_epc->retarders().size()!=4))
        throw std::runtime_error("模型反馈需要配置虚拟示波器和四通道EPC");
    m_feedback_mode=mode;
    m_feedback_enabled=mode==1;
    if (mode==1) m_random_search=random_search::RandomSearch(m_config);
    if (mode==2)
    {
        if (m_model_feedback) m_model_feedback->reset();
        m_model_next_loop=m_loop+m_model_warmup_rounds;
    }
    m_publisher.publish(std::make_shared<FeedbackStatusMessage>(mode,
        mode==0 ? "Manual feedback" : mode==1 ? "Random search: collecting" : "Model: warming up; Space to run/pause"));
}

void OpticalCavity::reset_feedback_history()
{
    if (m_feedback_mode==2)
    {
        if (m_model_feedback) m_model_feedback->reset();
        m_model_next_loop=m_loop+m_model_warmup_rounds;
        m_publisher.publish(std::make_shared<FeedbackStatusMessage>(2,"Model: memory reset; warming up"));
    }
}

void OpticalCavity::apply_model_feedback()
{
    if (m_loop<m_model_next_loop) return;
    try
    {
        if (!m_model_feedback)
        {
            m_publisher.publish(std::make_shared<FeedbackStatusMessage>(2,"Model: loading checkpoint..."));
            const auto config=m_config.config_["model_feedback"];
            auto text=[&](const char *key,const char *fallback)
            {return config[key].empty() ? std::string(fallback) : static_cast<std::string>(config[key]);};
            std::string path=text("model_path","");
            if (!path.empty()) path=(std::filesystem::path(m_model_config_path).parent_path()/path).lexically_normal().string();
            m_model_feedback=std::make_unique<ModelFeedback>(path,m_model_config_path,text("device","cpu"),
                !config["deterministic"].empty() && static_cast<int>(config["deterministic"])!=0,
                text("python_executable",""),text("worker_script",""));
            std::cout << "[ModelFeedback] loaded=" << m_model_feedback->model_path() << std::endl;
        }
        std::array<double,4> phases{};
        for (const auto &retarder:m_rl_epc->retarders()) phases.at(retarder.ID)=retarder.delta_phase_deg;
        const auto measurement=m_rl_instrument->measure(m_optical_field_map.at(m_rl_source),m_loop);
        cv::Mat signal(1,static_cast<int>(measurement.voltage_v.size()),CV_64F,
                       const_cast<double*>(measurement.voltage_v.data()));
        const auto decision=m_model_feedback->infer(signal,phases);
        if (!decision.done)
            for (int channel=0;channel<4;++channel) m_rl_epc->set_retarder(channel,decision.phases[channel]);
        else set_running(false);
        m_model_next_loop=m_loop+m_model_step_rounds;
        const std::string status=cv::format("Model step %d | PD peak/Sigma=%.2f | candidate=%s | %s",decision.step,decision.peak_snr,
            decision.candidate ? "yes" : "no",decision.done ? "budget complete; click Model to restart" : "running");
        m_publisher.publish(std::make_shared<FeedbackStatusMessage>(2,status,decision.done));
        publish_element_settings();
        std::cout << "[ModelFeedback] loop=" << m_loop << " " << status << std::endl;
    }
    catch (const std::exception &error)
    {
        m_model_feedback.reset();
        m_feedback_mode=0;m_feedback_enabled=false;set_running(false);
        m_publisher.publish(std::make_shared<FeedbackStatusMessage>(0,error.what(),true));
        std::cerr << error.what() << std::endl;
    }
}
