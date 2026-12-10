#include "WaveformAnalyzer.hpp"
#include "WaveformPlot.hpp"
#include <QCheckBox>
#include <QDir>
#include <QDirIterator>
#include <QDoubleSpinBox>
#include <QGuiApplication>
#include <QGridLayout>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSignalBlocker>
#include <QScreen>
#include <QSplitter>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>

WaveformAnalyzer::WaveformAnalyzer(const QString &directory,QWidget *parent) : QWidget(parent)
{
    setWindowTitle("采集数据分析 · CSV波形查看器");
    setAutoFillBackground(true);
    QVBoxLayout *layout = new QVBoxLayout(this);
    QHBoxLayout *folder_row = new QHBoxLayout;
    QPushButton *choose = new QPushButton("选择文件夹…");
    choose->setObjectName("chooseDirectory");
    QPushButton *refresh = new QPushButton("刷新列表");
    m_directory_label = new QLabel;
    m_directory_label->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);
    m_directory_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    m_recursive = new QCheckBox("包含子文件夹");
    m_recursive->setChecked(true);
    folder_row->addWidget(choose);
    folder_row->addWidget(refresh);
    folder_row->addWidget(m_directory_label,1);
    folder_row->addWidget(m_recursive);
    layout->addLayout(folder_row);

    QSplitter *splitter = new QSplitter;
    splitter->setChildrenCollapsible(false);
    QWidget *sidebar = new QWidget;
    QVBoxLayout *sidebar_layout = new QVBoxLayout(sidebar);
    sidebar_layout->setContentsMargins(0,0,6,0);
    m_filter = new QLineEdit;
    m_filter->setObjectName("fileFilter");
    m_filter->setPlaceholderText("筛选文件名或分组，如：锁模");
    m_count_label = new QLabel;
    m_files = new QListWidget;
    m_files->setObjectName("waveformFiles");
    m_files->setMinimumWidth(230);
    m_files->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    QHBoxLayout *navigation = new QHBoxLayout;
    QPushButton *previous = new QPushButton("上一条");
    QPushButton *next = new QPushButton("下一条");
    previous->setObjectName("previousRecord");
    next->setObjectName("nextRecord");
    navigation->addWidget(previous);
    navigation->addWidget(next);
    m_keep_view = new QCheckBox("切换记录保持观察范围");
    m_keep_view->setObjectName("keepView");
    m_keep_view->setChecked(true);
    sidebar_layout->addWidget(m_filter);
    sidebar_layout->addWidget(m_count_label);
    sidebar_layout->addWidget(m_files,1);
    sidebar_layout->addLayout(navigation);
    sidebar_layout->addWidget(m_keep_view);

    QWidget *content = new QWidget;
    QVBoxLayout *content_layout = new QVBoxLayout(content);
    content_layout->setContentsMargins(6,0,0,0);
    m_file_label = new QLabel("尚未选择记录");
    m_file_label->setWordWrap(true);
    m_file_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    m_file_label->setObjectName("fileInformation");
    content_layout->addWidget(m_file_label);
    QGridLayout *buttons = new QGridLayout;
    int button_index = 0;
    const auto button = [&](const QString &text,const QString &name,const QString &tip,const auto &action)
    {
        QPushButton *control = new QPushButton(text);
        control->setObjectName(name);
        control->setToolTip(tip);
        buttons->addWidget(control,button_index / 4,button_index % 4);
        ++button_index;
        connect(control,&QPushButton::clicked,this,action);
        return control;
    };
    m_plot = new WaveformPlot;
    button("时间 −","timeOut","扩大观察的时间范围，最多显示整条记录",[this] { m_plot->zoom_time(2.0); });
    button("时间 +","timeIn","缩小观察的时间范围，查看局部",[this] { m_plot->zoom_time(0.5); });
    button("电压 −","voltageOut","扩大纵轴范围",[this] { m_plot->zoom_voltage(2.0); });
    button("电压 +","voltageIn","缩小纵轴范围，查看细微起伏",[this] { m_plot->zoom_voltage(0.5); });
    button("AUTO (A)","autoSize","只按当前时间范围调整一次纵轴",[this] { m_plot->auto_size(); });
    button("RESET","resetView","恢复整条记录并调整纵轴",[this] { m_plot->reset_view(); });
    button("导出图片…","exportImage","保存当前绘图区为PNG",[this] { export_image(); });
    button("游标置中","centerCursors","把T1/T2和V1/V2放回当前观察范围",[this] { m_plot->center_cursors(); });
    content_layout->addLayout(buttons);
    content_layout->addWidget(m_plot,1);

    QGridLayout *ranges = new QGridLayout;
    int editor_index = 0;
    const auto editor = [&](const QString &title,const QString &name,double minimum)
    {
        const int row = editor_index / 2, column = editor_index % 2 * 2;
        ++editor_index;
        ranges->addWidget(new QLabel(title),row,column);
        QDoubleSpinBox *value = new QDoubleSpinBox;
        value->setObjectName(name);
        value->setDecimals(6);
        value->setRange(minimum,1.0e15);
        value->setKeyboardTracking(false);
        value->setMinimumWidth(value->fontMetrics().horizontalAdvance("-2000000.000000") + value->fontMetrics().height() * 2);
        value->setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Fixed);
        ranges->addWidget(value,row,column + 1);
        return value;
    };
    m_time_start = editor("起点(ns)","timeStart",-1.0e15);
    m_time_span = editor("时宽(ns)","timeSpan",1.0e-6);
    m_voltage_min = editor("下限(mV)","voltageMin",-1.0e15);
    m_voltage_span = editor("幅宽(mV)","voltageSpan",1.0e-6);
    QPushButton *apply = new QPushButton("应用范围");
    apply->setObjectName("applyView");
    ranges->addWidget(apply,0,4,2,1);
    ranges->setColumnStretch(1,1);
    ranges->setColumnStretch(3,1);
    content_layout->addLayout(ranges);
    m_relative_time = new QCheckBox("相对时间（记录起点为0）");
    m_relative_time->setToolTip("取消后显示CSV中的原始时间坐标");
    m_relative_time->setObjectName("relativeTime");
    m_relative_time->setChecked(true);
    QHBoxLayout *cursor_controls = new QHBoxLayout;
    QCheckBox *time_cursors = new QCheckBox("时间游标 T1/T2");
    time_cursors->setObjectName("timeCursors");
    time_cursors->setToolTip("两条竖线：靠近线条后按住左键左右拖动，测量时间差");
    QCheckBox *voltage_cursors = new QCheckBox("电压游标 V1/V2");
    voltage_cursors->setObjectName("voltageCursors");
    voltage_cursors->setToolTip("两条横线：靠近线条后按住左键上下拖动，测量电压差");
    cursor_controls->addWidget(m_relative_time);
    cursor_controls->addWidget(time_cursors);
    cursor_controls->addWidget(voltage_cursors);
    cursor_controls->addStretch();
    content_layout->addLayout(cursor_controls);
    m_cursor_label = new QLabel;
    m_cursor_label->setObjectName("cursorReadings");
    m_cursor_label->setWordWrap(true);
    m_cursor_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    m_cursor_label->setFixedHeight(fontMetrics().height() * 3);
    m_cursor_label->hide();
    content_layout->addWidget(m_cursor_label);
    m_stats_label = new QLabel;
    m_stats_label->setObjectName("visibleStatistics");
    m_stats_label->setWordWrap(true);
    m_stats_label->setTextInteractionFlags(Qt::TextSelectableByMouse);
    content_layout->addWidget(m_stats_label);
    QCheckBox *show_details = new QCheckBox("显示采集信息（同名JSON / session.json）");
    m_details = new QPlainTextEdit;
    m_details->setObjectName("captureInformation");
    m_details->setReadOnly(true);
    m_details->setMaximumHeight(160);
    m_details->hide();
    content_layout->addWidget(show_details);
    content_layout->addWidget(m_details);
    splitter->addWidget(sidebar);
    splitter->addWidget(content);
    splitter->setStretchFactor(0,0);
    splitter->setStretchFactor(1,1);
    splitter->setSizes({300,1100});
    layout->addWidget(splitter,1);
    m_status_label = new QLabel("只读本地CSV；每条记录单独查看，不跨记录拼接。");
    m_status_label->setObjectName("status");
    m_status_label->setWordWrap(true);
    layout->addWidget(m_status_label);

    connect(choose,&QPushButton::clicked,this,[this] { choose_directory(); });
    connect(refresh,&QPushButton::clicked,this,[this] { load_directory(m_directory); });
    connect(m_recursive,&QCheckBox::toggled,this,[this] { load_directory(m_directory); });
    connect(m_filter,&QLineEdit::textChanged,this,[this] { filter_files(); });
    connect(m_files,&QListWidget::currentRowChanged,this,[this](int row)
    {
        if (row >= 0) { load_file(m_files->item(row)->data(Qt::UserRole).toString()); }
    });
    connect(previous,&QPushButton::clicked,this,[this] { move_file(-1); });
    connect(next,&QPushButton::clicked,this,[this] { move_file(1); });
    connect(m_plot,&WaveformPlot::view_changed,this,[this] { update_view(); update_cursors(); });
    connect(m_plot,&WaveformPlot::cursors_changed,this,[this] { update_cursors(); });
    connect(time_cursors,&QCheckBox::toggled,m_plot,&WaveformPlot::enable_time_cursors);
    connect(voltage_cursors,&QCheckBox::toggled,m_plot,&WaveformPlot::enable_voltage_cursors);
    connect(apply,&QPushButton::clicked,this,[this] { apply_view(); });
    connect(m_relative_time,&QCheckBox::toggled,this,[this](bool relative) { m_plot->set_relative_time(relative); });
    connect(show_details,&QCheckBox::toggled,m_details,&QWidget::setVisible);
    load_directory(directory);
    const QRect available = QGuiApplication::primaryScreen()->availableGeometry();
    resize(std::min(1440,available.width() * 9 / 10),std::min(880,available.height() * 9 / 10));
}

void WaveformAnalyzer::keyPressEvent(QKeyEvent *event)
{
    //文本输入框先处理自己的按键，避免筛选文件名时被AUTO抢走字母A。
    if (event->key() == Qt::Key_A && event->modifiers() == Qt::NoModifier)
    {
        m_plot->auto_size();
        event->accept();
        return;
    }
    QWidget::keyPressEvent(event);
}

void WaveformAnalyzer::choose_directory()
{
    const QString path = QFileDialog::getExistingDirectory(this,"选择采集数据文件夹",m_directory);
    if (!path.isEmpty()) { load_directory(path); }
}

void WaveformAnalyzer::load_directory(const QString &directory)
{
    //先读取表头，只把包含时间和电压列的CSV放入列表。
    m_directory = QDir(directory).absolutePath();
    m_directory_label->setText(QDir::toNativeSeparators(m_directory));
    m_directory_label->setToolTip(m_directory);
    QStringList paths;
    QDirIterator files(m_directory,QDir::Files,m_recursive->isChecked() ? QDirIterator::Subdirectories : QDirIterator::NoIteratorFlags);
    while (files.hasNext())
    {
        const QString path = files.next();
        if (QFileInfo(path).suffix().compare("csv",Qt::CaseInsensitive) == 0 && WaveformData::is_waveform_csv(path))
        {
            paths.push_back(path);
        }
    }
    std::sort(paths.begin(),paths.end());
    const QSignalBlocker block(m_files);
    m_files->clear();
    for (const QString &path : paths)
    {
        QListWidgetItem *item = new QListWidgetItem(QDir(m_directory).relativeFilePath(path),m_files);
        item->setData(Qt::UserRole,path);
        item->setToolTip(path);
    }
    filter_files();
    int first = -1;
    for (int row = 0; row < m_files->count(); ++row)
    {
        if (!m_files->item(row)->isHidden()) { first = row; break; }
    }
    //切换文件夹后从完整记录开始，保持范围只应用于同一列表中的记录切换。
    m_plot->set_data(nullptr,false);
    m_files->setCurrentRow(first);
    if (first >= 0) { load_file(m_files->item(first)->data(Qt::UserRole).toString()); }
    else
    {
        m_file_label->setText("没有匹配的波形CSV");
        m_details->clear();
        m_status_label->setText("需要含有 time_s 和 voltage_v 列的CSV。可开启“包含子文件夹”或清除文件名筛选。");
    }
}

void WaveformAnalyzer::load_file(const QString &path)
{
    try
    {
        const auto data = WaveformData::load(path);
        m_stats_first = -1;
        m_plot->set_data(data,m_keep_view->isChecked());
        m_file_label->setText(QString("%1\n%2 点  ·  采样间隔 %3 ns  ·  记录时长 %4 ns  ·  CSV起点 %5 s")
            .arg(QDir(m_directory).relativeFilePath(path)).arg(data->time_s.size())
            .arg(data->sample_stride_s * 1.0e9,0,'g',7)
            .arg((data->time_s.tail(1)(0) - data->time_s(0)) * 1.0e9,0,'g',10)
            .arg(data->time_s(0),0,'g',12));
        QJsonObject details;
        details.insert("waveform",data->metadata);
        details.insert("session",data->session);
        m_details->setPlainText(QString::fromUtf8(QJsonDocument(details).toJson(QJsonDocument::Indented)));
        m_status_label->setText("已加载：" + path + "  |  拖动平移；AUTO只调整一次纵轴。数据不做滤波或归一化。");
    }
    catch (const std::exception &error)
    {
        m_status_label->setText("加载失败：" + path + "：" + QString::fromUtf8(error.what()) + "。绘图区保留上一条成功加载的记录。");
    }
}

void WaveformAnalyzer::filter_files()
{
    int count = 0;
    for (int row = 0; row < m_files->count(); ++row)
    {
        QListWidgetItem *item = m_files->item(row);
        item->setHidden(!item->text().contains(m_filter->text(),Qt::CaseInsensitive));
        if (!item->isHidden()) { ++count; }
    }
    m_count_label->setText(QString("波形记录：%1 / %2").arg(count).arg(m_files->count()));
}

void WaveformAnalyzer::move_file(int direction)
{
    for (int row = m_files->currentRow() + direction; row >= 0 && row < m_files->count(); row += direction)
    {
        if (!m_files->item(row)->isHidden()) { m_files->setCurrentRow(row); return; }
    }
}

void WaveformAnalyzer::update_view()
{
    const auto &data = m_plot->data();
    for (QDoubleSpinBox *editor : {m_time_start,m_time_span,m_voltage_min,m_voltage_span}) { editor->setEnabled(static_cast<bool>(data)); }
    if (!data) { m_stats_label->clear(); m_stats_first = -1; return; }
    const WaveformPlot::View &view = m_plot->view();
    const double offset = m_relative_time->isChecked() ? 0.0 : data->time_s(0);
    m_time_start->setValue((view.time_start_s + offset) * 1.0e9);
    m_time_span->setValue(view.time_span_s * 1.0e9);
    m_voltage_min->setValue(view.voltage_min_v * 1.0e3);
    m_voltage_span->setValue(view.voltage_span_v * 1.0e3);
    m_time_start->setSingleStep(view.time_span_s * 1.0e8);
    m_time_span->setSingleStep(view.time_span_s * 1.0e8);
    m_voltage_min->setSingleStep(view.voltage_span_v * 100.0);
    m_voltage_span->setSingleStep(view.voltage_span_v * 100.0);
    const auto [first,end] = m_plot->visible_indices();
    if (first == m_stats_first && end == m_stats_end) { return; }//仅上下平移时复用统计。
    m_stats_first = first;
    m_stats_end = end;
    if (end == first) { m_stats_label->setText("当前时间范围内没有采样点"); return; }
    const auto values = data->voltage_v.segment(first,end - first);
    m_stats_label->setText(QString("当前时间范围（全部电压采样）：%1 点  |  最小 %2 mV  |  最大 %3 mV  |  峰峰值 %4 mV\n均值 %5 mV  |  RMS %6 mV")
        .arg(end - first).arg(values.minCoeff() * 1.0e3,0,'g',7).arg(values.maxCoeff() * 1.0e3,0,'g',7)
        .arg((values.maxCoeff() - values.minCoeff()) * 1.0e3,0,'g',7).arg(values.mean() * 1.0e3,0,'g',7)
        .arg(std::sqrt(values.squaredNorm() / values.size()) * 1.0e3,0,'g',7));
}

void WaveformAnalyzer::apply_view()
{
    if (!m_plot->data()) { return; }
    const double offset = m_relative_time->isChecked() ? 0.0 : m_plot->data()->time_s(0);
    m_plot->set_view({m_time_start->value() * 1.0e-9 - offset,m_time_span->value() * 1.0e-9,
        m_voltage_min->value() * 1.0e-3,m_voltage_span->value() * 1.0e-3});
}

void WaveformAnalyzer::update_cursors()
{
    const auto &data = m_plot->data();
    const WaveformPlot::Cursors &cursors = m_plot->cursors();
    m_cursor_label->setVisible(data && (cursors.time_enabled || cursors.voltage_enabled));
    if (!data) { return; }
    const WaveformPlot::View &view = m_plot->view();
    QStringList readings;
    if (cursors.time_enabled)
    {
        const double offset = m_relative_time->isChecked() ? 0.0 : data->time_s(0);
        const double delta = cursors.time_s[1] - cursors.time_s[0];
        const double epsilon = std::numeric_limits<double>::epsilon() *
            std::max({std::abs(cursors.time_s[0]),std::abs(cursors.time_s[1]),view.time_span_s}) * 8;
        QString frequency = "—";
        if (std::abs(delta) > epsilon)
        {
            const double hz = 1.0 / std::abs(delta);
            const double scale = hz >= 1.0e9 ? 1.0e9 : hz >= 1.0e6 ? 1.0e6 : hz >= 1.0e3 ? 1.0e3 : 1.0;
            const QString unit = hz >= 1.0e9 ? "GHz" : hz >= 1.0e6 ? "MHz" : hz >= 1.0e3 ? "kHz" : "Hz";
            frequency = QString::number(hz / scale,'g',8) + " " + unit;
        }
        readings << QString("T1 = %1 ns  |  T2 = %2 ns  |  Δt = %3 ns  |  1/|Δt| = %4")
            .arg((cursors.time_s[0] + offset) * 1.0e9,0,'g',12)
            .arg((cursors.time_s[1] + offset) * 1.0e9,0,'g',12)
            .arg(delta * 1.0e9,0,'g',8).arg(frequency);
    }
    if (cursors.voltage_enabled)
    {
        readings << QString("V1 = %1 mV  |  V2 = %2 mV  |  ΔV = %3 mV")
            .arg(cursors.voltage_v[0] * 1.0e3,0,'g',10).arg(cursors.voltage_v[1] * 1.0e3,0,'g',10)
            .arg((cursors.voltage_v[1] - cursors.voltage_v[0]) * 1.0e3,0,'g',8);
    }
    m_cursor_label->setText(readings.join('\n'));
}

void WaveformAnalyzer::export_image()
{
    if (!m_plot->data()) { return; }
    const QString name = QFileInfo(m_plot->data()->file_path).completeBaseName() + "_view.png";
    QString path = QFileDialog::getSaveFileName(this,"导出当前波形图",QDir(m_directory).filePath(name),"PNG (*.png)");
    if (path.isEmpty()) { return; }
    if (!path.endsWith(".png",Qt::CaseInsensitive)) { path += ".png"; }
    m_status_label->setText(m_plot->grab().save(path,"PNG") ? "图片已保存：" + path : "图片保存失败：" + path);
}
