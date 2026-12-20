#pragma once
#include <cstdint>

class OpticalCavity;

enum class RLRequestType {Reset,Step,Close};

//强化学习发给计算线程的请求，编号用于匹配返回结果
class RLRequest
{
public:
    RLRequest(std::uint64_t request_id,RLRequestType type);
    virtual ~RLRequest() = default;
    virtual void apply(OpticalCavity &cavity) const = 0;

    const std::uint64_t request_id;
    const RLRequestType type;
};
