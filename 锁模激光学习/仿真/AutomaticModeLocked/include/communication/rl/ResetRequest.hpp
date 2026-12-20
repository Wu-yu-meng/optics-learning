#pragma once
#include "communication/rl/RLRequest.hpp"

//恢复完整初始状态，双折射是否随机化由每次请求决定
struct ResetRequest : public RLRequest
{
    ResetRequest(std::uint64_t request_id,std::uint64_t seed,bool randomize_birefringence);
    void apply(OpticalCavity &cavity) const override;

    std::uint64_t seed;
    bool randomize_birefringence;
};
