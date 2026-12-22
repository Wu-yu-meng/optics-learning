#include "reinforcement_learning/RLBridge.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstring>
#include <stdexcept>
#include <opencv2/core.hpp>

namespace py = pybind11;

namespace
{
py::dict result_dict(const Channel<RLResult>::DataPtr &result)
{
    if (!result->success) throw std::runtime_error(result->error);
    py::dict output;
    output["request_id"] = result->request_id;
    output["episode_id"] = result->episode_id;
    output["loop_count"] = result->loop_count;
    output["advanced_rounds"] = result->advanced_rounds;
    py::dict optical;
    optical["energy_pj"]=result->optical_energy_pj;
    optical["peak_w"]=result->optical_peak_w;
    optical["concentration"]=result->optical_concentration;
    optical["spectral_kurtosis"]=result->spectral_kurtosis;
    output["optical_statistics"]=optical;
    const Photodetector::Measurement &measurement = result->measurement;
    py::array_t<double> signal(measurement.voltage_v.size());
    if (measurement.voltage_v.size() != 0)
    {
        std::memcpy(signal.mutable_data(),measurement.voltage_v.data(),measurement.voltage_v.size() * sizeof(double));
    }
    output["signal"] = std::move(signal);//NumPy独立持有快照，后续reset不会修改旧观测。
    output["sample_stride_s"] = measurement.sample_stride_s;
    output["start_time_s"] = measurement.start_time_s;
    output["normalized"] = measurement.normalized;
    py::list settings;
    for (const EPCSetting &setting : result->epc_settings)
    {
        py::dict entry;
        entry["element_name"] = setting.element_name;
        entry["channel"] = setting.channel;
        entry["phase_deg"] = setting.phase_deg;
        settings.append(entry);
    }
    output["epc_settings"] = std::move(settings);
    py::list birefringence;
    for (const auto &setting:result->birefringence_settings)
    {
        py::dict value;
        value["element_name"]=setting.element_name;
        value["orientation_deg"]=setting.orientation_deg;
        value["delta_phase_deg"]=setting.delta_phase_deg;
        birefringence.append(std::move(value));
    }
    output["birefringence_settings"]=std::move(birefringence);
    return output;
}
}

PYBIND11_MODULE(optics_rl,module)
{
    module.def("set_num_threads",[](int threads){cv::setNumThreads(threads);},py::arg("threads"));
    py::class_<RLBridge>(module,"RLBridge")
        .def(py::init<const std::string &>(),py::arg("config_path"))
        .def("reset",[](RLBridge &bridge,std::uint64_t seed,bool randomize)
        {
            Channel<RLResult>::DataPtr result;
            {
                py::gil_scoped_release release;
                result = bridge.reset(seed,randomize);
            }
            return result_dict(result);
        },py::arg("seed"),py::arg("randomize_birefringence") = true)
        .def("step",[](RLBridge &bridge,const std::array<double,4> &phases,size_t rounds)
        {
            Channel<RLResult>::DataPtr result;
            {
                py::gil_scoped_release release;
                result = bridge.step(phases,rounds);
            }
            return result_dict(result);
        },py::arg("phases_deg"),py::arg("rounds") = 0)
        .def("close",&RLBridge::close,py::call_guard<py::gil_scoped_release>())
        .def("__enter__",[](RLBridge &bridge) -> RLBridge & { return bridge; },py::return_value_policy::reference_internal)
        .def("__exit__",[](RLBridge &bridge,py::object,py::object,py::object)
        {
            py::gil_scoped_release release;
            bridge.close();
        });
}
