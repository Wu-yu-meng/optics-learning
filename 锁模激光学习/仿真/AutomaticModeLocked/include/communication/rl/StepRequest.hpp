#pragma once
#include "communication/rl/RLRequest.hpp"
#include <array>
#include <cstddef>

//一次动作包含全部四通道设置，设置完成后精确推进指定圈数
struct StepRequest : public RLRequest
{
    StepRequest(std::uint64_t request_id,const std::array<double,4> &phases_deg,size_t rounds);
    void apply(OpticalCavity &cavity) const override;

    std::array<double,4> phases_deg;//绝对相位，单位deg，顺序为CH1到CH4
    size_t rounds;
};
