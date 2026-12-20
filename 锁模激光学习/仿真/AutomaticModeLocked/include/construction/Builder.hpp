#pragma once
#include "json/ReJson.hpp"
#include "construction/OpticalCavity.hpp"

//读取配置文件构建激光腔
class Builder
{
public:
    Builder() = delete;
    explicit Builder(const std::string &config_path);

    OpticalCavity build(Channel<CavityMessage> &cavity_channel, Channel<UIMessage> &ui_channel);//创建激光腔
    OpticalCavity build(Channel<CavityMessage> &cavity_channel,Channel<UIMessage> &ui_channel,
                        Channel<RLRequest> &request_channel,Channel<RLResult> &result_channel);//增加强化学习端点
private:
    ReJson m_config;
    std::string m_config_path;
};
