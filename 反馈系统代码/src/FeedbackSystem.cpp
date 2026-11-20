#include "FeedbackSystem.hpp"
#include <algorithm>

FeedbackSystem::FeedbackSystem()
    : m_downsample_factor(1),
      m_foreground_voltage_ratio(10.0),
      m_min_pulse_peak_voltage_v(0.01),
      m_random_engine(std::random_device{}())
{
}

FeedbackOutput FeedbackSystem::feedback(const FeedbackInput &feedback_input)
{
    //判断本次采集是否存在脉冲，每次反馈都生成新的随机EPC设置
    FeedbackOutput feedback_output;
    feedback_output.is_locked = is_locked(feedback_input.oscilloscope_data);
    feedback_output.epc_data = generate_random_epc_settings(feedback_input.epc_data);

    return feedback_output;
}

bool FeedbackSystem::is_locked(const OscilloscopeData &oscilloscope_data) const
{
    //分组计算电压幅值的峰值和均值，分别保存到第0列和第1列
    const Eigen::VectorXd &voltage_v = oscilloscope_data.voltage_v;
    const Eigen::Index sample_size = voltage_v.size();
    const Eigen::Index group_count = (sample_size + m_downsample_factor - 1) / m_downsample_factor;
    Eigen::Matrix<double,Eigen::Dynamic,2> samples(group_count,2);
    for (Eigen::Index group = 0; group < group_count; ++group)
    {
        const Eigen::Index begin = group * m_downsample_factor;
        const Eigen::Index count = std::min(static_cast<Eigen::Index>(m_downsample_factor),sample_size - begin);
        samples(group,0) = voltage_v.segment(begin,count).cwiseAbs().maxCoeff();
        samples(group,1) = voltage_v.segment(begin,count).cwiseAbs().mean();
    }

    //用分组均值的中位数估计背景，保留原数据的时间顺序
    Eigen::VectorXd average_voltages = samples.col(1);
    const Eigen::Index middle_index = group_count / 2;
    double *middle = average_voltages.data() + middle_index;
    std::nth_element(average_voltages.data(),middle,average_voltages.data() + group_count);
    double background_voltage = *middle;
    if (group_count % 2 == 0)
    {
        background_voltage = (*std::max_element(average_voltages.data(),middle) + *middle) / 2.0;
    }
    const double foreground_threshold = background_voltage * m_foreground_voltage_ratio;

    //连续前景分组构成一个区域，区域峰值超过最低电压时判定存在脉冲
    double region_peak_voltage = 0.0;
    bool in_foreground = false;
    for (Eigen::Index group = 0; group < group_count; ++group)
    {
        if (samples(group,1) > foreground_threshold)
        {
            region_peak_voltage = std::max(region_peak_voltage,samples(group,0));
            in_foreground = true;
        }
        else if (in_foreground)
        {
            if (region_peak_voltage > m_min_pulse_peak_voltage_v)
            {
                return true;
            }
            region_peak_voltage = 0.0;
            in_foreground = false;
        }
    }
    return in_foreground && region_peak_voltage > m_min_pulse_peak_voltage_v;
}

std::vector<Send2EPC> FeedbackSystem::generate_random_epc_settings(const std::vector<Send2EPC> &epc_data)
{
    //四个通道独立生成0~32767的随机DAC值，保留其他指令
    std::vector<Send2EPC> random_settings = epc_data;
    std::uniform_int_distribution<int> value_distribution(0,32767);
    for (Send2EPC &setting : random_settings)
    {
        if (setting.command >= 'A' && setting.command <= 'D')
        {
            setting.val = value_distribution(m_random_engine);
        }
    }
    return random_settings;
}
