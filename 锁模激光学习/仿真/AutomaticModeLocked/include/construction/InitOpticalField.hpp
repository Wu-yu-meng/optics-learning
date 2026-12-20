#pragma once
#include "communication/OpticalField.hpp"
#include <opencv2/core/persistence.hpp>
#include <cstdint>

OpticalField init_gauss_optical_field(const cv::FileNode &basic_config);//使用指定配置创建一个高斯光场
OpticalField init_noise_optical_field(const cv::FileNode &basic_config);//使用指定配置创建一个随机噪声光场
OpticalField init_noise_optical_field(const cv::FileNode &basic_config,std::uint64_t random_seed);//使用指定种子创建噪声光场
