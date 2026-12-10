#include "WaveformData.hpp"
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonDocument>
#include <QStringList>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace
{
QStringList columns(const QByteArray &line)
{
    QString header = QString::fromUtf8(line).trimmed();
    header.remove(QChar(0xfeff));
    QStringList names = header.split(',');
    for (QString &name : names)
    {
        name = name.trimmed().remove('"').toLower();
    }
    return names;
}

double number(std::string_view text,std::size_t line)
{
    const std::size_t first = text.find_first_not_of(" \t\r\"");
    const std::size_t last = text.find_last_not_of(" \t\r\"");
    if (first == std::string_view::npos)
    {
        throw std::runtime_error("第" + std::to_string(line) + "行有空的采样值");
    }
    text = text.substr(first,last - first + 1);
    if (text.front() == '+') { text.remove_prefix(1); }
    double value = 0.0;
    const auto result = std::from_chars(text.data(),text.data() + text.size(),value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || !std::isfinite(value))
    {
        throw std::runtime_error("第" + std::to_string(line) + "行不是有效的采样数值");
    }
    return value;
}

QJsonObject read_json(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) { return {}; }
    return QJsonDocument::fromJson(file.readAll()).object();
}
}

bool WaveformData::is_waveform_csv(const QString &path)
{
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) { return false; }
    const QStringList names = columns(file.readLine());
    return names.contains("time_s") && names.contains("voltage_v");
}

std::shared_ptr<const WaveformData> WaveformData::load(const QString &path)
{
    std::ifstream input(QFile::encodeName(path).constData());
    std::string line;
    if (!input || !std::getline(input,line)) { throw std::runtime_error("无法读取CSV文件"); }
    const QStringList names = columns(QByteArray::fromStdString(line));
    const int time_column = names.indexOf("time_s"), voltage_column = names.indexOf("voltage_v");
    if (time_column < 0 || voltage_column < 0)
    {
        throw std::runtime_error("CSV需要包含time_s和voltage_v列");
    }

    std::vector<double> times, voltages;
    times.reserve(100000);
    voltages.reserve(100000);
    std::size_t line_number = 1;
    while (std::getline(input,line))
    {
        ++line_number;
        if (line.find_first_not_of(" \t\r") == std::string::npos) { continue; }
        std::string_view remaining(line);
        double time = 0.0, voltage = 0.0;
        int found = 0;
        for (int column = 0; column <= std::max(time_column,voltage_column); ++column)
        {
            const std::size_t comma = remaining.find(',');
            const std::string_view field = remaining.substr(0,comma);
            if (column == time_column) { time = number(field,line_number); ++found; }
            if (column == voltage_column) { voltage = number(field,line_number); ++found; }
            if (comma == std::string_view::npos) { break; }
            remaining.remove_prefix(comma + 1);
        }
        if (found != 2) { throw std::runtime_error("第" + std::to_string(line_number) + "行的采样列不完整"); }
        if (!times.empty() && time <= times.back())
        {
            throw std::runtime_error("时间列需要严格递增，第" + std::to_string(line_number) + "行不符合要求");
        }
        times.push_back(time);
        voltages.push_back(voltage);
    }
    if (input.bad()) { throw std::runtime_error("读取CSV时发生I/O错误"); }
    if (times.size() < 2) { throw std::runtime_error("波形至少需要两个采样点"); }

    std::shared_ptr<WaveformData> data = std::make_shared<WaveformData>();
    data->file_path = QFileInfo(path).absoluteFilePath();
    data->time_s = Eigen::Map<const Eigen::VectorXd>(times.data(),static_cast<Eigen::Index>(times.size()));
    data->voltage_v = Eigen::Map<const Eigen::VectorXd>(voltages.data(),static_cast<Eigen::Index>(voltages.size()));
    std::vector<double> strides(times.size() - 1);
    for (std::size_t index = 1; index < times.size(); ++index)
    {
        strides[index - 1] = times[index] - times[index - 1];
    }
    data->min_sample_stride_s = *std::min_element(strides.begin(),strides.end());
    std::nth_element(strides.begin(),strides.begin() + strides.size() / 2,strides.end());
    data->sample_stride_s = strides[strides.size() / 2];
    const QFileInfo info(path);
    data->metadata = read_json(info.dir().filePath(info.completeBaseName() + ".json"));
    data->session = read_json(info.dir().filePath("session.json"));
    return data;
}
