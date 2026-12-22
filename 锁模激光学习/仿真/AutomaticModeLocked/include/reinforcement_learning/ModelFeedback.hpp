#pragma once
#include <array>
#include <string>
#include <opencv2/core.hpp>
#include <sys/types.h>

//常驻 Python 进程维护冻结的 SB3 策略和本回合观测历史。
class ModelFeedback
{
public:
    ModelFeedback(const std::string &model_path,const std::string &config_path,const std::string &device,bool deterministic,
                  const std::string &python = "",const std::string &script = "");
    ~ModelFeedback();
    ModelFeedback(const ModelFeedback&) = delete;
    ModelFeedback& operator=(const ModelFeedback&) = delete;
    void reset();
    struct Decision
    {
        std::array<double,4> phases;
        int step;
        double peak_snr;
        bool candidate;
        bool done;
    };
    Decision infer(const cv::Mat &signal,const std::array<double,4> &phases);
    const std::string &model_path() const {return m_model_path;}
private:
    std::string exchange(const std::string &request);
    pid_t m_pid = -1;
    int m_input = -1,m_output = -1;
    std::string m_model_path;
};
