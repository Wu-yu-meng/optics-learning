#include "Oscilloscope.hpp"
#include "WaveformRecorder.hpp"
#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QShortcut>
#include <QTimer>
#include <QVBoxLayout>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>

namespace
{
struct Frame
{
    std::size_t id = 0;
    OscilloscopeData data;
};

enum class CommandType
{
    StartRecording,
    StopRecording
};

struct Command
{
    CommandType type;
    std::size_t id;
};

//界面只读最新一条波形，记录指令由采集线程在波形边界处理
struct SharedState
{
    std::mutex mutex;
    std::queue<Command> commands;
    std::shared_ptr<const Frame> latest;
    QString identity;
    QString directory;
    QString error;
    bool connected = false;
    bool recording = false;
    std::size_t recorded_count = 0;
    std::size_t applied_command_id = 0;
};

class WaveformPlot : public QWidget
{
public:
    explicit WaveformPlot(QWidget *parent = nullptr) : QWidget(parent)
    {
        setMinimumSize(700,400);
    }

    void set_frame(std::shared_ptr<const Frame> frame)
    {
        m_frame = std::move(frame);
        if (m_auto_size)
        {
            auto_size();
        }
        update();
    }

    void auto_size()
    {
        if (!m_frame)
        {
            m_auto_size = true;
            return;
        }
        const Eigen::VectorXd &voltage = m_frame->data.voltage_v;
        const double minimum = voltage.minCoeff();
        const double maximum = voltage.maxCoeff();
        const double margin = std::max((maximum - minimum) * 0.1,
            std::max(std::abs(minimum),std::abs(maximum)) * 0.01 + 1.0e-6);
        m_y_min = minimum - margin;
        m_y_max = maximum + margin;
        m_auto_size = false;//只调整一次，后续波形沿用当前纵轴
        update();
    }

protected:
    void paintEvent(QPaintEvent *) override
    {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.fillRect(rect(),QColor(18,24,21));
        const QRectF plot(90,40,width() - 115,height() - 105);
        painter.setPen(QColor(220,230,224));
        painter.drawText(QRectF(12,8,150,25),Qt::AlignLeft,"电压 (V)");

        if (!m_frame)
        {
            painter.drawText(plot,Qt::AlignCenter,"正在连接示波器，等待第一条波形……");
            return;
        }
        const OscilloscopeData &data = m_frame->data;
        const Eigen::Index count = data.voltage_v.size();
        const double span = static_cast<double>(count - 1) * data.sample_stride_s;
        double time_unit = 1;
        QString time_label = "s";
        if (span < 1.0e-9) { time_unit = 1.0e-12; time_label = "ps"; }
        else if (span < 1.0e-6) { time_unit = 1.0e-9; time_label = "ns"; }
        else if (span < 1.0e-3) { time_unit = 1.0e-6; time_label = "µs"; }
        else if (span < 1) { time_unit = 1.0e-3; time_label = "ms"; }

        for (int index = 0; index <= 5; ++index)
        {
            const double ratio = static_cast<double>(index) / 5;
            const double x = plot.left() + ratio * plot.width();
            const double y = plot.bottom() - ratio * plot.height();
            painter.setPen(QColor(43,63,51));
            painter.drawLine(QPointF(x,plot.top()),QPointF(x,plot.bottom()));
            painter.drawLine(QPointF(plot.left(),y),QPointF(plot.right(),y));
            painter.setPen(QColor(190,207,196));
            painter.drawText(QRectF(2,y - 12,78,24),Qt::AlignRight | Qt::AlignVCenter,
                QString::number(m_y_min + ratio * (m_y_max - m_y_min),'g',5));
            painter.drawText(QRectF(x - 65,plot.bottom() + 10,130,25),Qt::AlignCenter,
                QString::number((data.start_time_s + ratio * span) / time_unit,'g',5));
        }
        painter.setPen(QColor(145,168,153));
        painter.drawRect(plot);
        painter.drawText(QRectF(plot.left(),height() - 30,plot.width(),25),Qt::AlignCenter,
            "相对触发时间 (" + time_label + ")");
        painter.drawText(QRectF(plot.left(),8,plot.width(),25),Qt::AlignRight,
            QString("CH1  |  固定纵轴 [%1, %2] V  |  A：AUTO")
                .arg(m_y_min,0,'g',5).arg(m_y_max,0,'g',5));

        const auto y_position = [&](double voltage)
        {
            const double ratio = std::clamp((voltage - m_y_min) / (m_y_max - m_y_min),-1.0,2.0);
            return plot.bottom() - ratio * plot.height();
        };

        //只对显示进行合并，保存的CSV保留全部采样点
        painter.save();
        painter.setClipRect(plot);
        painter.setPen(QPen(QColor(134,245,91),1.2));
        const Eigen::Index pixels = std::max(1,static_cast<int>(plot.width()));
        if (count <= pixels)
        {
            QPainterPath path;
            for (Eigen::Index index = 0; index < count; ++index)
            {
                const double ratio = count == 1 ? 0.5 : static_cast<double>(index) / (count - 1);
                const QPointF point(plot.left() + ratio * plot.width(),y_position(data.voltage_v(index)));
                if (index == 0) { path.moveTo(point); }
                else { path.lineTo(point); }
            }
            painter.drawPath(path);
            if (count == 1)
            {
                painter.drawEllipse(QPointF(plot.center().x(),y_position(data.voltage_v(0))),2,2);
            }
        }
        else
        {
            //每个像素列保留最小值和最大值，避免漏画窄脉冲
            for (Eigen::Index pixel = 0; pixel < pixels; ++pixel)
            {
                const Eigen::Index first = pixel * count / pixels;
                const Eigen::Index last = (pixel + 1) * count / pixels;
                const auto values = data.voltage_v.segment(first,last - first);
                const double x = plot.left() + (pixel + 0.5) * plot.width() / pixels;
                painter.drawLine(QPointF(x,y_position(values.minCoeff())),
                    QPointF(x,y_position(values.maxCoeff())));
            }
        }
        painter.restore();
    }

private:
    std::shared_ptr<const Frame> m_frame;
    bool m_auto_size = true;
    double m_y_min = -1;
    double m_y_max = 1;
};

void acquire(SharedState &state,std::atomic<bool> &stop,const QString &address,
    std::size_t sample_limit,const QString &output,const QString &note)
{
    WaveformRecorder recorder(output,address,sample_limit);
    QString stop_reason = "窗口关闭";
    try
    {
        Oscilloscope scope(address.toStdString(),sample_limit,stop);
        const QString identity = QString::fromStdString(scope.identity());
        std::cout << "[ScopeRecorder] " << scope.identity() << std::endl;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            state.identity = identity;
            state.connected = true;
        }

        const auto publish_recording_state = [&]()
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            state.recording = recorder.recording();
            state.recorded_count = recorder.count();
            state.directory = recorder.directory();
        };
        const auto apply_commands = [&]()
        {
            std::queue<Command> commands;
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                commands.swap(state.commands);
            }
            while (!commands.empty())
            {
                const Command command = commands.front();
                commands.pop();
                if (command.type == CommandType::StartRecording)
                {
                    recorder.start(identity,note);
                    std::cout << "[ScopeRecorder] 开始记录：" << recorder.directory().toStdString() << std::endl;
                }
                else
                {
                    recorder.stop("点击停止记录");
                    std::cout << "[ScopeRecorder] 停止记录，已保存" << recorder.count() << "条波形" << std::endl;
                }
                publish_recording_state();
                std::lock_guard<std::mutex> lock(state.mutex);
                state.applied_command_id = command.id;
            }
        };

        std::size_t frame_id = 0;
        while (!stop.load())
        {
            apply_commands();
            const bool was_recording = recorder.recording();
            const QString directory = recorder.directory();
            std::shared_ptr<Frame> frame = std::make_shared<Frame>();
            frame->id = ++frame_id;
            frame->data = scope.get_data();

            //开始前已经在途的波形不写入；停止指令生效后不再写入
            apply_commands();
            if (stop.load()) { break; }
            if (was_recording && recorder.recording() && directory == recorder.directory())
            {
                recorder.save(frame->data,frame->id);
                publish_recording_state();
            }
            {
                std::lock_guard<std::mutex> lock(state.mutex);
                state.latest = std::move(frame);//发布后不再修改波形
            }
        }
    }
    catch (const std::exception &error)
    {
        if (!stop.load())
        {
            stop_reason = QString::fromUtf8(error.what());
            std::cerr << "[ScopeRecorder] " << error.what() << std::endl;
            std::lock_guard<std::mutex> lock(state.mutex);
            state.error = stop_reason;
        }
    }
    try
    {
        recorder.stop(stop_reason);
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ScopeRecorder] " << error.what() << std::endl;
        std::lock_guard<std::mutex> lock(state.mutex);
        state.error += "\n" + QString::fromUtf8(error.what());
    }
    std::lock_guard<std::mutex> lock(state.mutex);
    state.connected = false;
    state.recording = false;
    state.recorded_count = recorder.count();
}
}

int main(int argc,char *argv[])
{
    QApplication application(argc,argv);
    QApplication::setApplicationName("OscilloscopeRecorder");
    QCommandLineParser parser;
    parser.setApplicationDescription("示波器CH1实时显示与CSV记录工具，不连接EPC");
    parser.addHelpOption();
    parser.addOption({{"i","address"},"示波器IP地址","address","192.168.1.3"});
    parser.addOption({{"p","points"},"每条波形读取的点数上限，0表示整条硬件记录","count","100000"});
    parser.addOption({{"o","output"},"记录保存目录","directory",RECORDER_DEFAULT_OUTPUT_DIR});
    parser.addOption({"note","写入每段记录的实验备注","text",""});
    parser.process(application);

    bool valid_points = false;
    const qulonglong points = parser.value("points").toULongLong(&valid_points);
    if (!valid_points || points > 100000000)
    {
        std::cerr << "--points需要为0到100000000之间的整数" << std::endl;
        return 1;
    }
    const QString address = parser.value("address");
    const QString output = QDir(parser.value("output")).absolutePath();
    const QString note = parser.value("note");
    SharedState state;
    std::atomic<bool> stop = false;

    QWidget window;
    window.setWindowTitle("示波器数据采集 · CH1");
    window.resize(1280,800);
    QVBoxLayout *layout = new QVBoxLayout(&window);
    QHBoxLayout *toolbar = new QHBoxLayout();
    QPushButton *start_button = new QPushButton("开始记录");
    QPushButton *stop_button = new QPushButton("停止记录");
    QPushButton *auto_button = new QPushButton("AUTO（A）");
    QLabel *recording_label = new QLabel("等待连接");
    start_button->setEnabled(false);
    stop_button->setEnabled(false);
    start_button->setMinimumHeight(36);
    stop_button->setMinimumHeight(36);
    auto_button->setMinimumHeight(36);
    toolbar->addWidget(start_button);
    toolbar->addWidget(stop_button);
    toolbar->addWidget(auto_button);
    toolbar->addSpacing(20);
    toolbar->addWidget(recording_label);
    toolbar->addStretch();
    layout->addLayout(toolbar);
    QLabel *identity_label = new QLabel("连接 " + address + " · VXI-11 · CH1");
    layout->addWidget(identity_label);
    WaveformPlot *plot = new WaveformPlot();
    layout->addWidget(plot,1);
    QLabel *measurement_label = new QLabel("首次接收后自动调整纵轴；之后仅按A或点击AUTO调整。");
    layout->addWidget(measurement_label);
    QLabel *directory_label = new QLabel("保存根目录：" + output);
    directory_label->setTextFormat(Qt::PlainText);
    directory_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    directory_label->setWordWrap(true);
    layout->addWidget(directory_label);
    QLabel *error_label = new QLabel();
    error_label->setTextFormat(Qt::PlainText);
    error_label->setStyleSheet("color: #c0392b;");
    error_label->setWordWrap(true);
    layout->addWidget(error_label);

    std::size_t command_id = 0;
    const auto submit = [&](CommandType type)
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.commands.push({type,++command_id});
        start_button->setEnabled(false);
        stop_button->setEnabled(false);
        recording_label->setText(type == CommandType::StartRecording ? "正在开始记录……" : "正在停止记录……");
    };
    QObject::connect(start_button,&QPushButton::clicked,[&]() { submit(CommandType::StartRecording); });
    QObject::connect(stop_button,&QPushButton::clicked,[&]() { submit(CommandType::StopRecording); });
    QObject::connect(auto_button,&QPushButton::clicked,[&]() { plot->auto_size(); });
    QShortcut *auto_shortcut = new QShortcut(QKeySequence(Qt::Key_A),&window);
    QObject::connect(auto_shortcut,&QShortcut::activated,[&]() { plot->auto_size(); });
    QShortcut *quit_shortcut = new QShortcut(QKeySequence(Qt::Key_Escape),&window);
    QObject::connect(quit_shortcut,&QShortcut::activated,&window,&QWidget::close);

    //采集和写文件由同一后台线程顺序完成，所有界面调用留在主线程
    std::thread worker(acquire,std::ref(state),std::ref(stop),address,
        static_cast<std::size_t>(points),output,note);
    std::shared_ptr<const Frame> displayed;
    QTimer timer;
    timer.setInterval(33);
    QObject::connect(&timer,&QTimer::timeout,[&]()
    {
        std::shared_ptr<const Frame> latest;
        QString identity,directory,error;
        bool connected,recording,pending;
        std::size_t recorded_count;
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            latest = state.latest;
            identity = state.identity;
            directory = state.directory;
            error = state.error;
            connected = state.connected;
            recording = state.recording;
            recorded_count = state.recorded_count;
            pending = state.applied_command_id != command_id && connected && error.isEmpty();
        }
        if (!identity.isEmpty()) { identity_label->setText(identity + " · " + address + " · CH1"); }
        error_label->setText(error);
        start_button->setEnabled(connected && !recording && !pending);
        stop_button->setEnabled(connected && recording && !pending);
        if (!pending)
        {
            recording_label->setText(QString("%1 · 本段已保存 %2 条")
                .arg(recording ? "● 记录中" : (connected ? "预览中" : "采集已停止"))
                .arg(static_cast<qulonglong>(recorded_count)));
            recording_label->setStyleSheet(recording ? "color: #c0392b;" : "");
        }
        if (!directory.isEmpty()) { directory_label->setText("当前/最近记录目录：" + directory); }
        if (latest && latest != displayed)
        {
            displayed = latest;
            plot->set_frame(latest);
            const OscilloscopeData &data = latest->data;
            measurement_label->setText(
                QString("波形 #%1   点数 %2 / 硬件记录 %3   采样间隔 %4 s   单次读取 %5 ms   电压 [%6, %7] V")
                .arg(static_cast<qulonglong>(latest->id))
                .arg(static_cast<qlonglong>(data.voltage_v.size()))
                .arg(QString::fromStdString(data.settings.at("record_length")))
                .arg(data.sample_stride_s,0,'g',6).arg(data.capture_duration_ms,0,'f',1)
                .arg(data.voltage_v.minCoeff(),0,'g',5).arg(data.voltage_v.maxCoeff(),0,'g',5));
        }
    });
    QObject::connect(&application,&QApplication::aboutToQuit,[&]() { stop.store(true); });
    timer.start();
    window.show();
    const int result = application.exec();
    stop.store(true);
    worker.join();
    return result;
}
