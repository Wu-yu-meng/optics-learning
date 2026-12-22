#include "construction/Builder.hpp"
#include "construction/InitOpticalField.hpp"
#include "optical_element/SMF.hpp"
#include "optical_element/SMFOpenVINO.hpp"
#ifdef SMF_ENABLE_TENSORRT
#include "optical_element/SMFTensorRT.hpp"
#endif
#include "optical_element/EDF.hpp"
#ifdef EDF_ENABLE_TENSORRT
#include "optical_element/EDFTensorRT.hpp"
#endif
#include "optical_element/EPC.hpp"
#include "optical_element/OC.hpp"
#include "optical_element/PDISO.hpp"
#include "optical_element/artificial/CircularGainBalancer.hpp"
#include "optical_element/artificial/RandomBirefringence.hpp"
#include "instrument/VirtualOpticalPowerVisualizer.hpp"
#include "instrument/OpticalSpectrumAnalyzer.hpp"
#include "instrument/Oscilloscope.hpp"
#include <algorithm>
#include <functional>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <utility>

Builder::Builder(const std::string &config_path)
    : m_config(config_path),
      m_config_path(config_path)
{
}

OpticalCavity Builder::build(Channel<CavityMessage> &cavity_channel, Channel<UIMessage> &ui_channel)
{
    //读取配置文件中的参数。构建element
    const cv::FileNode elements_config = m_config.config_["elements"];
    const cv::FileNode basic_config = m_config.config_["basic_config"];
    const cv::FileNode performance = m_config.config_["performance"];
    const bool noise_prefetch = performance["edf_noise_prefetch"].empty() || static_cast<int>(performance["edf_noise_prefetch"]) != 0;
    const bool cuda_graph = performance["smf_cuda_graph"].empty() || static_cast<int>(performance["smf_cuda_graph"]) != 0;
    const cv::FileNode profiling = m_config.config_["profiling"];
    const bool profiling_enabled = !profiling.empty() && static_cast<int>(profiling["enabled"]) != 0;
    const double report_interval_ms = profiling.empty() || profiling["report_interval_ms"].empty()
        ? 2000.0 : static_cast<double>(profiling["report_interval_ms"]);
    const std::string start_element = static_cast<std::string>(m_config.config_["start_element"]);
    std::vector<OpticalCavity::Element> elements;
    std::unordered_map<std::string,size_t> element_indices;//器件名称对应的编号
    std::unordered_map<std::string,size_t> output_indices;//完整输出端口名对应的器件编号

    //模型参数和采样网格随配置变化，启动时自动准备，传播过程中只执行推理。
    if (static_cast<std::string>(basic_config["SMF"]["backend"]) == "openvino")
    {
        SMFOpenVINO::prepare_models(m_config_path);
    }
    else if (static_cast<std::string>(basic_config["SMF"]["backend"]) == "tensorrt")
    {
#ifdef SMF_ENABLE_TENSORRT
        SMFTensorRT::prepare_models(m_config_path);
#else
        throw std::runtime_error("[Builder]当前构建未启用TensorRT，请安装依赖后重新配置CMake");
#endif
    }
    
    bool prepare_edf=false;
    for (const cv::FileNode &entry:elements_config)
    {
        if (static_cast<std::string>(entry["type"])!="EDF") continue;
        const cv::FileNode parameters=entry["parameters"];
        const cv::FileNode backend=parameters["backend"].empty() ? basic_config["EDF"]["backend"] : parameters["backend"];
        if (!backend.empty() && static_cast<std::string>(backend)=="tensorrt") prepare_edf=true;
    }
    if (prepare_edf)
    {
#ifdef EDF_ENABLE_TENSORRT
        EDFTensorRT::prepare_models(m_config_path);
#else
        throw std::runtime_error("[Builder]当前构建未启用 EDF TensorRT，请先安装 tools/edf_tensorrt 中的依赖并重新配置 CMake");
#endif
    }

    //构造器件
    for (const cv::FileNode &element_config : elements_config)
    {
        OpticalCavity::Element element;
        element.my_name = static_cast<std::string>(element_config["name"]);
        const std::string type = static_cast<std::string>(element_config["type"]);
        const cv::FileNode parameters = element_config["parameters"];
        const size_t element_index = elements.size();
        if (!element_indices.emplace(element.my_name,element_index).second)
        {
            throw std::invalid_argument("[Builder]器件名称重复：" + element.my_name);
        }

        //根据器件类型读取各自的构造参数
        if (type == "SMF")
        {
            const cv::FileNode smf_config = basic_config["SMF"];
            const std::string backend = smf_config["backend"].empty() ? "fft" : static_cast<std::string>(smf_config["backend"]);
            if (backend == "openvino")
            {
                //模型目录相对于配置文件，每个SMF器件对应一个同名模型。
                const std::filesystem::path model_directory = std::filesystem::path(m_config_path).parent_path() /
                    static_cast<std::string>(smf_config["openvino_model_directory"]);
                element.element_ptr = std::make_unique<SMFOpenVINO>(
                    static_cast<double>(parameters["gamma_per_w_m"]),
                    static_cast<double>(parameters["length_m"]),
                    static_cast<double>(parameters["beta2_ps2_per_km"]),
                    static_cast<double>(smf_config["step_length_m"]),
                    (model_directory / (element.my_name + ".xml")).string(),
                    static_cast<std::string>(smf_config["openvino_device"]),
                    profiling_enabled,report_interval_ms);
            }
            else if (backend == "tensorrt")
            {
#ifdef SMF_ENABLE_TENSORRT
                const std::string directory = smf_config["tensorrt_model_directory"].empty()
                    ? "../models/smf_tensorrt" : static_cast<std::string>(smf_config["tensorrt_model_directory"]);
                const std::filesystem::path model_directory = std::filesystem::path(m_config_path).parent_path() /
                    directory;
                element.element_ptr = std::make_unique<SMFTensorRT>(
                    static_cast<double>(parameters["gamma_per_w_m"]),
                    static_cast<double>(parameters["length_m"]),
                    static_cast<double>(parameters["beta2_ps2_per_km"]),
                    static_cast<double>(smf_config["step_length_m"]),
                    (model_directory / (element.my_name + ".engine")).string(),
                    profiling_enabled,report_interval_ms,cuda_graph);
#else
                throw std::runtime_error("[Builder]当前构建未启用TensorRT");
#endif
            }
            else if (backend == "fft")
            {
                element.element_ptr = std::make_unique<SMF>(
                    static_cast<double>(parameters["gamma_per_w_m"]),
                    static_cast<double>(parameters["length_m"]),
                    static_cast<double>(parameters["beta2_ps2_per_km"]),
                    static_cast<double>(smf_config["step_length_m"]));
            }
            else
            {
                throw std::invalid_argument("[Builder]未知的SMF计算后端：" + backend);
            }
        }
        else if (type == "EDF")
        {
            const cv::FileNode settings=basic_config["EDF"];
            const cv::FileNode selected=parameters["backend"].empty() ? settings["backend"] : parameters["backend"];
            const std::string backend=selected.empty() ? "cpu" : static_cast<std::string>(selected);
            if (backend!="cpu" && backend!="tensorrt") throw std::invalid_argument("[Builder]未知 EDF 后端："+backend);
            const std::string directory=settings["tensorrt_model_directory"].empty()
                ? "../models/edf_tensorrt" : static_cast<std::string>(settings["tensorrt_model_directory"]);
            const std::string model_path=backend=="tensorrt"
                ? (std::filesystem::path(m_config_path).parent_path()/directory/(element.my_name+".engine")).string() : "";
            const cv::FileNode gpu_noise=parameters["gpu_noise"].empty() ? settings["gpu_noise"] : parameters["gpu_noise"];
            element.element_ptr = std::make_unique<EDF>(
                static_cast<double>(parameters["g_0_per_m"]),
                static_cast<double>(parameters["saturation_energy_pj"]),
                static_cast<double>(parameters["length_m"]),
                static_cast<double>(parameters["gain_bandwidth_thz"]),
                static_cast<double>(parameters["noise_energy_pj_per_pass"]),
                static_cast<std::uint64_t>(static_cast<double>(parameters["random_seed"])),
                static_cast<double>(parameters["noise_bandwidth_thz"]),
                parameters["gain_recovery_time_s"].empty() ? 0.0 : static_cast<double>(parameters["gain_recovery_time_s"]),
                parameters["time_dependent_gain_per_m"].empty() ? 0.0 : static_cast<double>(parameters["time_dependent_gain_per_m"]),
                profiling_enabled,report_interval_ms,element.my_name,noise_prefetch,model_path,cuda_graph,
                gpu_noise.empty() || static_cast<int>(gpu_noise)!=0);
        }
        else if (type == "EPC")
        {
            std::vector<EPC::Retarder> retarders;
            for (const cv::FileNode &retarder_config : parameters["retarders"])
            {
                retarders.push_back({
                    static_cast<int>(retarder_config["ID"]),
                    static_cast<double>(retarder_config["orientation_deg"]),
                    static_cast<double>(retarder_config["delta_phase_deg"])
                });
            }
            element.element_ptr = std::make_unique<EPC>(retarders);
        }
        else if (type == "OC")
        {
            element.element_ptr = std::make_unique<OC>(
                static_cast<double>(parameters["cavity_ratio"]),
                static_cast<double>(parameters["power_transmittance"]));
        }
        else if (type == "PDISO")
        {
            element.element_ptr = std::make_unique<PDISO>(static_cast<double>(parameters["transmission_axis_angle_deg"]));
        }
        else if (type == "CircularGainBalancer")
        {
            element.element_ptr = std::make_unique<CircularGainBalancer>(
                static_cast<double>(parameters["strength"]),
                static_cast<int>(parameters["enabled"]) != 0);
        }
        else if (type == "RandomBirefringence")
        {
            element.element_ptr = std::make_unique<RandomBirefringence>(
                static_cast<double>(parameters["orientation_min_deg"]),
                static_cast<double>(parameters["orientation_max_deg"]),
                static_cast<double>(parameters["delta_phase_min_deg"]),
                static_cast<double>(parameters["delta_phase_max_deg"]),
                static_cast<std::uint64_t>(static_cast<double>(parameters["random_seed"])),
                static_cast<int>(parameters["enabled"]) != 0);
        }
        else
        {
            throw std::invalid_argument("[Builder]未知的器件类型：" + type);
        }

        //保存全部连接，反馈连接也保留在其中
        for (const cv::FileNode &connection : element_config["connections"])
        {
            element.connections.emplace(connection.name(),static_cast<std::string>(connection));
        }

        //记录器件实际提供的输出端口，OC有腔内和提取两个输出
        if (type == "OC")
        {
            output_indices.emplace(element.my_name + "-cavity",element_index);
            output_indices.emplace(element.my_name + "-extracted",element_index);
        }
        else
        {
            output_indices.emplace(element.my_name + "-out",element_index);
        }
        elements.push_back(std::move(element));
    }

    //判断连接顺序是否正确
    //先读取全部器件，再检查连接；允许前面的器件引用后面的器件输出
    std::vector<std::vector<size_t>> next_elements(elements.size());
    for (size_t index = 0; index < elements.size(); ++index)
    {
        const OpticalCavity::Element &element = elements[index];
        if (element.connections.size() != 1 || !element.connections.contains("in"))
        {
            throw std::invalid_argument("[Builder]当前器件需要一个in输入端口：" + element.my_name);
        }
        for (const std::pair<const std::string,std::string> &connection : element.connections)
        {
            const std::unordered_map<std::string,size_t>::const_iterator source = output_indices.find(connection.second);
            if (source == output_indices.end())
            {
                throw std::invalid_argument("[Builder]连接引用了不存在的输出端口：" + connection.second);
            }
            next_elements[source->second].push_back(index);
        }
    }

    //判断顺序，放入OpticalCavity
    //按名称固定分支遍历顺序，避免配置数组重新排列后改变反馈边的选择
    std::vector<size_t> traversal_order;
    for (size_t index = 0; index < elements.size(); ++index)
    {
        traversal_order.push_back(index);
        std::sort(next_elements[index].begin(),next_elements[index].end(),
                  [&elements](size_t left, size_t right)
                  {
                      return elements[left].my_name < elements[right].my_name;
                  });
    }
    std::sort(traversal_order.begin(),traversal_order.end(),
              [&elements](size_t left, size_t right)
              {
                  return elements[left].my_name < elements[right].my_name;
              });

    //0表示未访问，1表示正在当前路径中访问，2表示访问完成
    std::vector<int> visit_states(elements.size(),0);
    std::vector<size_t> post_order;
    const std::function<void(size_t)> visit = [&](size_t index)
    {
        visit_states[index] = 1;
        for (size_t next_index : next_elements[index])
        {
            //回到当前路径的边是反馈边：排序时跳过，运行时读取上一圈缓存
            if (visit_states[next_index] == 1)
            {
                continue;
            }
            if (visit_states[next_index] == 0)
            {
                visit(next_index);
            }
        }
        visit_states[index] = 2;
        post_order.push_back(index);
    };
    visit(element_indices.at(start_element));
    for (size_t index : traversal_order)
    {
        if (visit_states[index] == 0)
        {
            visit(index);
        }
    }

    //逆后序是忽略反馈边后的拓扑顺序，单环从start_element开始执行
    OpticalCavity cavity(cavity_channel,ui_channel,m_config);
    cavity.m_model_config_path=std::filesystem::absolute(m_config_path).string();
    for (std::vector<size_t>::const_reverse_iterator index = post_order.rbegin(); index != post_order.rend(); ++index)
    {
        cavity.m_elements.push_back(std::move(elements[*index]));
    }

    //默认一开始均为初始光场，使用本次配置中的basic_config
    const std::string initial_field_type = basic_config["initial_field_type"].empty()
        ? "gauss" : static_cast<std::string>(basic_config["initial_field_type"]);
    if (initial_field_type != "gauss" && initial_field_type != "noise")
    {
        throw std::invalid_argument("[Builder]未知的初始光场类型：" + initial_field_type);
    }
    OpticalField initial_optical_field = initial_field_type == "noise"
        ? init_noise_optical_field(basic_config) : init_gauss_optical_field(basic_config);
    for (const OpticalCavity::Element &element : cavity.m_elements)
    {
        for (const std::pair<const std::string,std::string> &connection : element.connections)
        {
            cavity.m_optical_field_map.emplace(connection.second,initial_optical_field);
        }
    }

    //构造仪器并绑定观测端口，观测关系不参与光路排序。
    const cv::FileNode instruments_config = m_config.config_["instruments"];
    if (!instruments_config.empty() && !instruments_config.isSeq())
    {
        throw std::invalid_argument("[Builder]instruments必须是数组");
    }
    std::unordered_set<std::string> instrument_names;
    for (const cv::FileNode &instrument_config : instruments_config)
    {
        OpticalCavity::Observation observation;
        observation.my_name = static_cast<std::string>(instrument_config["name"]);
        observation.source = static_cast<std::string>(instrument_config["source"]);
        const std::string type = static_cast<std::string>(instrument_config["type"]);
        if (observation.my_name.empty() || !instrument_names.emplace(observation.my_name).second)
        {
            throw std::invalid_argument("[Builder]仪器名称为空或重复：" + observation.my_name);
        }
        //使用实际输出端口列表检查，允许观测未连接后续器件的OC提取端。
        if (!output_indices.contains(observation.source))
        {
            throw std::invalid_argument("[Builder]仪器引用了不存在的输出端口：" + observation.source);
        }

        if (type == "VirtualOpticalPowerVisualizer")
        {
            //当前光功率仪只有名称参数，parameters保留为空对象。
            if (instrument_config["parameters"].size() != 0)
            {
                throw std::invalid_argument("[Builder]光功率仪当前不支持额外参数：" + observation.my_name);
            }
            observation.instrument_ptr = std::make_unique<VirtualOpticalPowerVisualizer>(observation.my_name,profiling_enabled,report_interval_ms);
        }
        else if (type == "OpticalSpectrumAnalyzer")
        {
            const cv::FileNode parameters = instrument_config["parameters"];
            const double center_wavelength_nm = static_cast<double>(basic_config["init_gauss_optical_field"]["wave_length_nm"]);
            const double minimum = parameters["wavelength_min_nm"].empty() ? center_wavelength_nm - 50.0 : static_cast<double>(parameters["wavelength_min_nm"]);
            const double maximum = parameters["wavelength_max_nm"].empty() ? center_wavelength_nm + 50.0 : static_cast<double>(parameters["wavelength_max_nm"]);
            const bool normalize = parameters["normalize"].empty() || static_cast<int>(parameters["normalize"]) != 0;
            observation.instrument_ptr = std::make_unique<OpticalSpectrumAnalyzer>(observation.my_name,minimum,maximum,normalize,profiling_enabled,report_interval_ms);
        }
        else if (type == "Oscilloscope")
        {
            const cv::FileNode parameters = instrument_config["parameters"];
            Photodetector::Parameters photodetector;
            if (!parameters["responsivity_a_per_w"].empty())
            {
                photodetector.responsivity_a_per_w = static_cast<double>(parameters["responsivity_a_per_w"]);
            }
            if (!parameters["load_resistance_ohm"].empty())
            {
                photodetector.load_resistance_ohm = static_cast<double>(parameters["load_resistance_ohm"]);
            }
            if (!parameters["junction_capacitance_f"].empty())
            {
                photodetector.junction_capacitance_f = static_cast<double>(parameters["junction_capacitance_f"]);
            }
            if (!parameters["response_time_scale"].empty())
            {
                photodetector.response_time_scale = static_cast<double>(parameters["response_time_scale"]);
            }
            if (!parameters["backend"].empty())
            {
                photodetector.backend = static_cast<std::string>(parameters["backend"]);
            }
            if (photodetector.backend == "empirical")
            {
                photodetector.empirical_model_path = (std::filesystem::path(m_config_path).parent_path() /
                    static_cast<std::string>(parameters["empirical_model_path"])).lexically_normal().string();
                if (!parameters["empirical_fwhm_fs"].empty())
                {
                    photodetector.empirical_fwhm_fs = static_cast<double>(parameters["empirical_fwhm_fs"]);
                }
                if (!parameters["energy_reference_pj"].empty())
                {
                    photodetector.energy_reference_pj = static_cast<double>(parameters["energy_reference_pj"]);
                }
                if (!parameters["noise_bank"].empty())
                {
                    photodetector.noise_bank = static_cast<int>(parameters["noise_bank"]);
                }
                if (!parameters["noise_multiplier"].empty())
                {
                    photodetector.noise_multiplier = static_cast<double>(parameters["noise_multiplier"]);
                }
                if (!parameters["noise_seed"].empty())
                {
                    photodetector.noise_seed = static_cast<int>(parameters["noise_seed"]);
                }
                if (!parameters["noise_block_samples"].empty())
                {
                    photodetector.noise_block_samples = static_cast<int>(parameters["noise_block_samples"]);
                }
                if (!parameters["quantize"].empty())
                {
                    photodetector.quantize = static_cast<int>(parameters["quantize"]) != 0;
                }
            }
            observation.instrument_ptr = std::make_unique<Oscilloscope>(observation.my_name,photodetector,profiling_enabled,report_interval_ms);
        }
        else
        {
            throw std::invalid_argument("[Builder]未知的仪器类型：" + type);
        }
        cavity.m_observations.push_back(std::move(observation));
    }

    //按名称绑定反馈的测量仪器和EPC，不依赖光路中的排列位置。
    if (!m_config.config_["random_search"]["instrument"].empty())
    {
        const cv::FileNode feedback_config = m_config.config_["random_search"];
        const std::string instrument_name = static_cast<std::string>(feedback_config["instrument"]);
        cavity.m_feedback_instrument = dynamic_cast<VirtualOpticalPowerVisualizer *>(&cavity.get_instrument(instrument_name));
        if (cavity.m_feedback_instrument == nullptr)
        {
            throw std::invalid_argument("[Builder]随机搜索需要光功率测量仪器：" + instrument_name);
        }
        for (const OpticalCavity::Observation &observation : cavity.m_observations)
        {
            if (observation.my_name == instrument_name)
            {
                cavity.m_feedback_source = observation.source;
                break;
            }
        }

        std::unordered_set<std::string> feedback_epc_names;
        for (const cv::FileNode &epc_config : feedback_config["epcs"])
        {
            const std::string element_name = static_cast<std::string>(epc_config);
            EPC *epc = dynamic_cast<EPC *>(&cavity.get_element(element_name));
            if (epc == nullptr || !feedback_epc_names.emplace(element_name).second)
            {
                throw std::invalid_argument("[Builder]随机搜索的目标不是EPC或名称重复：" + element_name);
            }
            cavity.m_feedback_epcs.push_back({element_name,epc});
        }
        if (cavity.m_feedback_epcs.empty())
        {
            throw std::invalid_argument("[Builder]随机搜索未指定EPC");
        }
    }

    const cv::FileNode config = m_config.config_["reinforcement_learning"];
    const std::string instrument_name = config["instrument"].empty()
        ? "electrical_output" : static_cast<std::string>(config["instrument"]);
    cavity.m_rl_epc_name = config["epc"].empty() ? "epc1" : static_cast<std::string>(config["epc"]);
    cavity.m_rl_render_ui = !config["render_ui"].empty() && static_cast<int>(config["render_ui"]) != 0;
    for (auto &observation:cavity.m_observations)
        if (observation.my_name==instrument_name) cavity.m_rl_instrument=dynamic_cast<Oscilloscope *>(observation.instrument_ptr.get());
    for (auto &element:cavity.m_elements)
        if (element.my_name==cavity.m_rl_epc_name) cavity.m_rl_epc=dynamic_cast<EPC *>(element.element_ptr.get());
    for (const OpticalCavity::Observation &observation : cavity.m_observations)
    {
        if (observation.my_name == instrument_name)
        {
            cavity.m_rl_source = observation.source;
            break;
        }
    }

    return cavity;
}

OpticalCavity Builder::build(Channel<CavityMessage> &cavity_channel,Channel<UIMessage> &ui_channel,
                            Channel<RLRequest> &request_channel,Channel<RLResult> &result_channel)
{
    OpticalCavity cavity = build(cavity_channel,ui_channel);
    cavity.m_rl_subscriber.emplace(request_channel.create_subscriber());
    cavity.m_rl_publisher.emplace(result_channel.create_publisher());

    if (cavity.m_rl_instrument == nullptr || cavity.m_rl_epc == nullptr || cavity.m_rl_epc->retarders().size() != 4)
    {
        throw std::invalid_argument("[Builder]强化学习需要一个虚拟示波器和一个四通道EPC");
    }
    return cavity;
}
