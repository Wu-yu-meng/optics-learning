#pragma once
#include "communication/rl/RLRequest.hpp"

//结束当前训练会话和计算线程，唤醒等待结果的调用者
struct CloseRequest : public RLRequest
{
    explicit CloseRequest(std::uint64_t request_id);
    void apply(OpticalCavity &cavity) const override;
};
