#include "WaveformPlot.hpp"
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QTimer>
#include <QWheelEvent>
#include <algorithm>
#include <array>
#include <cmath>

namespace
{
struct Unit
{
    double scale;
    QString name;
};

Unit time_unit(double span)
{
    if (span < 1.0e-9) { return {1.0e-12,"ps"}; }
    if (span < 1.0e-6) { return {1.0e-9,"ns"}; }
    if (span < 1.0e-3) { return {1.0e-6,"µs"}; }
    if (span < 1.0) { return {1.0e-3,"ms"}; }
    return {1.0,"s"};
}

Unit voltage_unit(double magnitude)
{
    if (magnitude < 1.0e-6) { return {1.0e-9,"nV"}; }
    if (magnitude < 1.0e-3) { return {1.0e-6,"µV"}; }
    if (magnitude < 1.0) { return {1.0e-3,"mV"}; }
    return {1.0,"V"};
}

int precision(double minimum,double span)
{
    const double ratio = std::max(std::abs(minimum),std::abs(minimum + span)) / span;
    return std::clamp(static_cast<int>(std::ceil(std::log10(std::max(ratio,1.0)))) + 3,4,12);
}

//先在归一化坐标中裁剪线段，纵轴放大后也不会把很远的点交给绘图引擎。
bool clip_segment(const QPointF &first,const QPointF &second,QPointF &begin,QPointF &end)
{
    double low = 0.0, high = 1.0;
    const auto clip = [&](double position,double difference)
    {
        if (difference == 0.0) { return position >= 0.0 && position <= 1.0; }
        const double a = -position / difference, b = (1.0 - position) / difference;
        low = std::max(low,std::min(a,b));
        high = std::min(high,std::max(a,b));
        return low <= high;
    };
    const QPointF difference = second - first;
    if (!clip(first.x(),difference.x()) || !clip(first.y(),difference.y())) { return false; }
    begin = first + difference * low;
    end = first + difference * high;
    begin = {std::clamp(begin.x(),0.0,1.0),std::clamp(begin.y(),0.0,1.0)};
    end = {std::clamp(end.x(),0.0,1.0),std::clamp(end.y(),0.0,1.0)};
    return true;
}
}

WaveformPlot::WaveformPlot(QWidget *parent) : QWidget(parent)
{
    setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
    setAttribute(Qt::WA_OpaquePaintEvent);
    setFocusPolicy(Qt::StrongFocus);
    setMouseTracking(true);
    setCursor(Qt::OpenHandCursor);
    setObjectName("waveformPlot");
    m_view_timer = new QTimer(this);
    m_view_timer->setSingleShot(true);
    m_view_timer->setInterval(16);
    connect(m_view_timer,&QTimer::timeout,this,[this]
    {
        if (m_dragged_cursor != CursorTarget::None) { notify_cursors(); }
        else { notify_view(); }
    });
}

QSize WaveformPlot::minimumSizeHint() const
{
    return {420,std::max(220,fontMetrics().height() * 9)};
}

void WaveformPlot::set_data(std::shared_ptr<const WaveformData> data,bool keep_view)
{
    const bool keep = keep_view && m_data && data;
    m_data = std::move(data);
    m_dragging = false;
    m_dragged_cursor = CursorTarget::None;
    setCursor(Qt::OpenHandCursor);
    if (keep) { constrain_time(); notify_view(); }
    else { reset_view(); center_cursors(); }
}

const std::shared_ptr<const WaveformData>& WaveformPlot::data() const { return m_data; }
const WaveformPlot::View& WaveformPlot::view() const { return m_view; }
const WaveformPlot::Cursors& WaveformPlot::cursors() const { return m_cursors; }

void WaveformPlot::enable_time_cursors(bool enabled)
{
    if (enabled && std::any_of(m_cursors.time_s.begin(),m_cursors.time_s.end(),[this](double value)
        { return value < m_view.time_start_s || value > m_view.time_start_s + m_view.time_span_s; }))
    {
        for (std::size_t index = 0; index < 2; ++index)
        {
            m_cursors.time_s[index] = m_view.time_start_s + (index + 1) / 3.0 * m_view.time_span_s;
        }
    }
    m_cursors.time_enabled = enabled;
    notify_cursors();
}

void WaveformPlot::enable_voltage_cursors(bool enabled)
{
    if (enabled && std::any_of(m_cursors.voltage_v.begin(),m_cursors.voltage_v.end(),[this](double value)
        { return value < m_view.voltage_min_v || value > m_view.voltage_min_v + m_view.voltage_span_v; }))
    {
        for (std::size_t index = 0; index < 2; ++index)
        {
            m_cursors.voltage_v[index] = m_view.voltage_min_v + (index + 1) / 3.0 * m_view.voltage_span_v;
        }
    }
    m_cursors.voltage_enabled = enabled;
    notify_cursors();
}

void WaveformPlot::center_cursors()
{
    for (std::size_t index = 0; index < 2; ++index)
    {
        const double ratio = (index + 1) / 3.0;
        m_cursors.time_s[index] = m_view.time_start_s + ratio * m_view.time_span_s;
        m_cursors.voltage_v[index] = m_view.voltage_min_v + ratio * m_view.voltage_span_v;
    }
    notify_cursors();
}

void WaveformPlot::notify_cursors()
{
    m_view_timer->stop();
    emit cursors_changed();
    update();
}

void WaveformPlot::constrain_time()
{
    if (!m_data) { return; }
    const double duration = m_data->time_s.tail(1)(0) - m_data->time_s(0);
    const double minimum = std::min(duration,2.0 * m_data->min_sample_stride_s);
    m_view.time_span_s = std::clamp(m_view.time_span_s,minimum,duration);
    m_view.time_start_s = std::clamp(m_view.time_start_s,0.0,duration - m_view.time_span_s);
}

void WaveformPlot::set_view(const View &view)
{
    m_view = view;
    constrain_time();
    m_view.voltage_span_v = std::clamp(m_view.voltage_span_v,1.0e-12,1.0e12);
    notify_view();
}

void WaveformPlot::set_relative_time(bool relative)
{
    m_relative_time = relative;
    notify_view();
}

void WaveformPlot::notify_view()
{
    m_view_timer->stop();
    emit view_changed();
    update();
}

void WaveformPlot::zoom_time(double factor)
{
    if (!m_data) { return; }
    const double center = m_view.time_start_s + m_view.time_span_s / 2.0;
    m_view.time_span_s *= factor;
    constrain_time();
    m_view.time_start_s = center - m_view.time_span_s / 2.0;
    constrain_time();
    notify_view();
}

void WaveformPlot::zoom_voltage(double factor)
{
    const double span = std::clamp(m_view.voltage_span_v * factor,1.0e-12,1.0e12);
    m_view.voltage_min_v += (m_view.voltage_span_v - span) / 2.0;
    m_view.voltage_span_v = span;
    notify_view();
}

std::pair<Eigen::Index,Eigen::Index> WaveformPlot::visible_indices() const
{
    if (!m_data) { return {0,0}; }
    const double *begin = m_data->time_s.data(), *end = begin + m_data->time_s.size();
    const double first = m_data->time_s(0) + m_view.time_start_s;
    return {std::lower_bound(begin,end,first) - begin,
        std::upper_bound(begin,end,first + m_view.time_span_s) - begin};
}

void WaveformPlot::auto_size()
{
    if (!m_data) { return; }
    const auto [first,end] = visible_indices();
    const auto interpolate = [&](double time)
    {
        const double absolute = m_data->time_s(0) + time;
        const double *begin = m_data->time_s.data();
        const Eigen::Index index = std::clamp<Eigen::Index>(
            std::upper_bound(begin,begin + m_data->time_s.size(),absolute) - begin - 1,0,m_data->time_s.size() - 2);
        const double ratio = (absolute - m_data->time_s(index)) / (m_data->time_s(index + 1) - m_data->time_s(index));
        return m_data->voltage_v(index) + ratio * (m_data->voltage_v(index + 1) - m_data->voltage_v(index));
    };
    const double left = interpolate(m_view.time_start_s), right = interpolate(m_view.time_start_s + m_view.time_span_s);
    double low = std::min(left,right), high = std::max(left,right);
    if (end > first)
    {
        const auto values = m_data->voltage_v.segment(first,end - first);
        low = std::min(low,values.minCoeff());
        high = std::max(high,values.maxCoeff());
    }
    const double margin = std::max((high - low) * 0.1,std::max(std::abs(low),std::abs(high)) * 0.01 + 1.0e-6);
    m_view.voltage_min_v = low - margin;
    m_view.voltage_span_v = high - low + 2.0 * margin;
    notify_view();
}

void WaveformPlot::reset_view()
{
    if (!m_data) { notify_view(); return; }
    m_view.time_start_s = 0.0;
    m_view.time_span_s = m_data->time_s.tail(1)(0) - m_data->time_s(0);
    auto_size();
}

QRectF WaveformPlot::plot_rect() const
{
    const QFontMetricsF metrics(font());
    const double line = std::ceil(metrics.height());
    const double gap = std::ceil(line * 0.4);
    double label_width = metrics.horizontalAdvance("−0.0000");
    double edge_width = label_width;
    if (m_data)
    {
        const Unit y_unit = voltage_unit(std::max(std::abs(m_view.voltage_min_v),std::abs(m_view.voltage_min_v + m_view.voltage_span_v)));
        const int digits = precision(m_view.voltage_min_v,m_view.voltage_span_v);
        for (int index = 0; index <= 5; ++index)
        {
            label_width = std::max(label_width,metrics.horizontalAdvance(QString::number(
                (m_view.voltage_min_v + index / 5.0 * m_view.voltage_span_v) / y_unit.scale,'g',digits)));
        }
        const Unit x_unit = time_unit(m_view.time_span_s);
        const double start = m_view.time_start_s + (m_relative_time ? 0.0 : m_data->time_s(0));
        const int x_digits = precision(start,m_view.time_span_s);
        edge_width = std::max(metrics.horizontalAdvance(QString::number(start / x_unit.scale,'g',x_digits)),
            metrics.horizontalAdvance(QString::number((start + m_view.time_span_s) / x_unit.scale,'g',x_digits)));
    }
    const double left = std::max(label_width + 3 * gap,edge_width / 2 + gap);
    const double right = std::max(2 * gap,edge_width / 2 + gap);
    const double top = 2 * gap + 1.5 * line;
    const double bottom = 3 * gap + 2 * line;
    return {left,top,std::max(1.0,width() - left - right),std::max(1.0,height() - top - bottom)};
}

void WaveformPlot::paintEvent(QPaintEvent *)
{
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.fillRect(rect(),QColor(23,29,34));
    const QRectF plot = plot_rect();
    const QFontMetricsF metrics(font());
    const double line = std::ceil(metrics.height());
    const double gap = std::ceil(line * 0.4);
    const QColor foreground(218,226,233);
    painter.setPen(foreground);
    if (!m_data)
    {
        painter.drawText(plot,Qt::AlignCenter,"选择包含波形CSV的文件夹，然后在左侧选择一条记录");
        return;
    }
    const Unit x_unit = time_unit(m_view.time_span_s);
    const Unit y_unit = voltage_unit(std::max(std::abs(m_view.voltage_min_v),std::abs(m_view.voltage_min_v + m_view.voltage_span_v)));
    const double offset = m_relative_time ? 0.0 : m_data->time_s(0);
    const int x_precision = precision(offset + m_view.time_start_s,m_view.time_span_s);
    const int y_precision = precision(m_view.voltage_min_v,m_view.voltage_span_v);
    painter.drawText(QRectF(gap,gap,width() / 2.0 - gap,line),Qt::AlignLeft | Qt::AlignVCenter,"电压 (" + y_unit.name + ")");
    const QString help = m_cursors.time_enabled || m_cursors.voltage_enabled ? "拖动游标测量 · 空白处平移" : "左键拖动平移";
    painter.drawText(QRectF(width() / 2.0,gap,width() / 2.0 - gap,line),Qt::AlignRight | Qt::AlignVCenter,
        metrics.elidedText(help,Qt::ElideLeft,static_cast<int>(width() / 2.0 - gap)));
    double x_label_width = 0.0;
    for (int index = 0; index <= 5; ++index)
    {
        x_label_width = std::max(x_label_width,metrics.horizontalAdvance(QString::number(
            (offset + m_view.time_start_s + index / 5.0 * m_view.time_span_s) / x_unit.scale,'g',x_precision)));
    }
    const int divisions = std::clamp(static_cast<int>(std::min(plot.width() / (x_label_width + 2 * gap),plot.height() / (1.6 * line))),1,5);
    for (int index = 0; index <= divisions; ++index)
    {
        const double ratio = static_cast<double>(index) / divisions;
        const double x = plot.left() + ratio * plot.width();
        const double y = plot.bottom() - ratio * plot.height();
        painter.setPen(QColor(49,61,72));
        painter.drawLine(QPointF(x,plot.top()),QPointF(x,plot.bottom()));
        painter.drawLine(QPointF(plot.left(),y),QPointF(plot.right(),y));
        painter.setPen(foreground);
        painter.drawText(QRectF(gap,y - line / 2,plot.left() - 2 * gap,line),Qt::AlignRight | Qt::AlignVCenter,
            QString::number((m_view.voltage_min_v + ratio * m_view.voltage_span_v) / y_unit.scale,'g',y_precision));
        const QString label = QString::number((offset + m_view.time_start_s + ratio * m_view.time_span_s) / x_unit.scale,'g',x_precision);
        const double label_width = metrics.horizontalAdvance(label) + 2;
        const double label_x = std::clamp(x - label_width / 2,gap,std::max(gap,width() - gap - label_width));
        painter.drawText(QRectF(label_x,plot.bottom() + gap,label_width,line),Qt::AlignCenter,label);
    }
    painter.setPen(QColor(128,148,164));
    painter.drawRect(plot);
    painter.drawText(QRectF(plot.left(),plot.bottom() + 2 * gap + line,plot.width(),line),Qt::AlignCenter,
        QString("时间 (%1) · %2").arg(x_unit.name,m_relative_time ? "记录起点为0" : "CSV原始时间坐标"));

    //同一像素列保留首尾和极值点，只压缩绘图，不改变原始数据或统计结果。
    const auto [visible_first,visible_end] = visible_indices();
    const Eigen::Index first = std::max<Eigen::Index>(0,visible_first - 1);
    const Eigen::Index end = std::min(m_data->time_s.size(),visible_end + 1);
    const double *times = m_data->time_s.data();
    const double absolute_start = times[0] + m_view.time_start_s;
    QPainterPath path;
    QPointF previous, last_drawn;
    bool has_previous = false, has_path = false;
    const auto append = [&](Eigen::Index index)
    {
        const QPointF point((times[index] - absolute_start) / m_view.time_span_s,
            (m_data->voltage_v(index) - m_view.voltage_min_v) / m_view.voltage_span_v);
        if (has_previous)
        {
            QPointF clipped_first,clipped_second;
            if (clip_segment(previous,point,clipped_first,clipped_second))
            {
                const auto pixel = [&](const QPointF &value)
                {
                    return QPointF(plot.left() + value.x() * plot.width(),plot.bottom() - value.y() * plot.height());
                };
                const QPointF start = pixel(clipped_first), stop = pixel(clipped_second);
                if (!has_path || start != last_drawn) { path.moveTo(start); }
                path.lineTo(stop);
                last_drawn = stop;
                has_path = true;
            }
        }
        previous = point;
        has_previous = true;
    };
    for (Eigen::Index index = first; index < end;)
    {
        const double pixel = std::max(0.0,std::floor((times[index] - absolute_start) / m_view.time_span_s * plot.width()));
        const double next_time = absolute_start + (pixel + 1.0) / plot.width() * m_view.time_span_s;
        const Eigen::Index next = std::max(index + 1,static_cast<Eigen::Index>(std::lower_bound(times + index,times + end,next_time) - times));
        Eigen::Index minimum, maximum;
        m_data->voltage_v.segment(index,next - index).minCoeff(&minimum);
        m_data->voltage_v.segment(index,next - index).maxCoeff(&maximum);
        std::array<Eigen::Index,4> indices{{index,index + minimum,index + maximum,next - 1}};
        std::sort(indices.begin(),indices.end());
        Eigen::Index last = -1;
        for (Eigen::Index column : indices)
        {
            if (column != last) { append(column); }
            last = column;
        }
        index = next;
    }
    painter.save();
    painter.setClipRect(plot);
    //密集波形不做抗锯齿描边，避免大量交叠线段拖慢整个UI线程。
    painter.setRenderHint(QPainter::Antialiasing,false);
    //零宽cosmetic画笔固定为一个设备像素，150%/200%缩放时也走快速细线绘制。
    QPen waveform_pen(QColor(255,214,93),0.0,Qt::SolidLine,Qt::FlatCap,Qt::BevelJoin);
    waveform_pen.setCosmetic(true);
    painter.setPen(waveform_pen);
    painter.drawPath(path);
    if (visible_end - visible_first <= 200)
    {
        painter.setBrush(QColor(255,214,93));
        for (Eigen::Index index = visible_first; index < visible_end; ++index)
        {
            const QPointF point(plot.left() + (times[index] - absolute_start) / m_view.time_span_s * plot.width(),
                plot.bottom() - (m_data->voltage_v(index) - m_view.voltage_min_v) / m_view.voltage_span_v * plot.height());
            if (plot.contains(point)) { painter.drawEllipse(point,2.0,2.0); }
        }
    }
    painter.restore();
    draw_cursors(painter,plot);
}

void WaveformPlot::draw_cursors(QPainter &painter,const QRectF &plot) const
{
    painter.save();
    painter.setClipRect(plot);
    painter.setRenderHint(QPainter::Antialiasing,false);
    const double gap = std::ceil(fontMetrics().height() * 0.3);
    const double tag_width = fontMetrics().horizontalAdvance("T1") + 2 * gap;
    const double tag_height = fontMetrics().height() + gap;
    for (std::size_t index = 0; index < 2; ++index)
    {
        const QColor color = index == 0 ? QColor(79,212,242) : QColor(245,139,219);
        QPen pen(color,0.0,Qt::DashLine);
        pen.setCosmetic(true);
        const auto tag = [&](const QString &text,double x,double y)
        {
            const QRectF box(std::clamp(x,plot.left() + 1,plot.right() - tag_width - 1),
                std::clamp(y,plot.top() + 1,plot.bottom() - tag_height - 1),tag_width,tag_height);
            painter.fillRect(box,QColor(23,29,34));
            painter.setPen(color);
            painter.drawText(box,Qt::AlignCenter,text);
        };
        const double time = m_cursors.time_s[index];
        if (m_cursors.time_enabled && time >= m_view.time_start_s && time <= m_view.time_start_s + m_view.time_span_s)
        {
            const double x = plot.left() + (time - m_view.time_start_s) / m_view.time_span_s * plot.width();
            painter.setPen(pen);
            painter.drawLine(QPointF(x,plot.top()),QPointF(x,plot.bottom()));
            tag("T" + QString::number(index + 1),x + gap,index == 0 ? plot.top() + gap : plot.bottom() - tag_height - gap);
        }
        const double voltage = m_cursors.voltage_v[index];
        if (m_cursors.voltage_enabled && voltage >= m_view.voltage_min_v && voltage <= m_view.voltage_min_v + m_view.voltage_span_v)
        {
            const double y = plot.bottom() - (voltage - m_view.voltage_min_v) / m_view.voltage_span_v * plot.height();
            painter.setPen(pen);
            painter.drawLine(QPointF(plot.left(),y),QPointF(plot.right(),y));
            tag("V" + QString::number(index + 1),index == 0 ? plot.left() + gap : plot.right() - tag_width - gap,y + gap);
        }
    }
    painter.restore();
}

WaveformPlot::CursorTarget WaveformPlot::cursor_at(const QPointF &position) const
{
    const QRectF plot = plot_rect();
    if (!m_data || !plot.contains(position)) { return CursorTarget::None; }
    CursorTarget target = CursorTarget::None;
    double nearest = std::max(6.0,fontMetrics().height() * 0.35);
    const auto consider = [&](double distance,CursorTarget candidate)
    {
        if (distance <= nearest) { nearest = distance; target = candidate; }
    };
    for (std::size_t index = 0; index < 2; ++index)
    {
        const double time = m_cursors.time_s[index];
        if (m_cursors.time_enabled && time >= m_view.time_start_s && time <= m_view.time_start_s + m_view.time_span_s)
        {
            const double x = plot.left() + (time - m_view.time_start_s) / m_view.time_span_s * plot.width();
            consider(std::abs(position.x() - x),index == 0 ? CursorTarget::T1 : CursorTarget::T2);
        }
        const double voltage = m_cursors.voltage_v[index];
        if (m_cursors.voltage_enabled && voltage >= m_view.voltage_min_v && voltage <= m_view.voltage_min_v + m_view.voltage_span_v)
        {
            const double y = plot.bottom() - (voltage - m_view.voltage_min_v) / m_view.voltage_span_v * plot.height();
            consider(std::abs(position.y() - y),index == 0 ? CursorTarget::V1 : CursorTarget::V2);
        }
    }
    return target;
}

void WaveformPlot::update_pointer(const QPointF &position)
{
    const CursorTarget target = cursor_at(position);
    if (target == CursorTarget::T1 || target == CursorTarget::T2) { setCursor(Qt::SizeHorCursor); }
    else if (target == CursorTarget::V1 || target == CursorTarget::V2) { setCursor(Qt::SizeVerCursor); }
    else { setCursor(Qt::OpenHandCursor); }
}

void WaveformPlot::mousePressEvent(QMouseEvent *event)
{
    if (m_data && event->button() == Qt::LeftButton && plot_rect().contains(event->pos()))
    {
        setFocus();
        m_dragged_cursor = cursor_at(event->pos());
        m_dragging = m_dragged_cursor == CursorTarget::None;
        m_previous_mouse = event->pos();
        if (m_dragging) { setCursor(Qt::ClosedHandCursor); }
        else { update_pointer(event->pos()); }
        event->accept();
    }
}

void WaveformPlot::mouseMoveEvent(QMouseEvent *event)
{
    if (!m_data) { return; }
    if (!m_dragging && m_dragged_cursor == CursorTarget::None) { update_pointer(event->pos()); return; }
    if (!(event->buttons() & Qt::LeftButton))
    {
        const bool cursor_drag = m_dragged_cursor != CursorTarget::None;
        m_dragging = false;
        m_dragged_cursor = CursorTarget::None;
        if (cursor_drag) { notify_cursors(); }
        else { notify_view(); }
        update_pointer(event->pos());
        return;
    }
    const QPointF movement = QPointF(event->pos()) - m_previous_mouse;
    m_previous_mouse = event->pos();
    const QRectF plot = plot_rect();
    if (m_dragged_cursor == CursorTarget::T1 || m_dragged_cursor == CursorTarget::T2)
    {
        const std::size_t index = m_dragged_cursor == CursorTarget::T1 ? 0 : 1;
        m_cursors.time_s[index] = std::clamp(m_cursors.time_s[index] + movement.x() / plot.width() * m_view.time_span_s,
            m_view.time_start_s,m_view.time_start_s + m_view.time_span_s);
    }
    else if (m_dragged_cursor == CursorTarget::V1 || m_dragged_cursor == CursorTarget::V2)
    {
        const std::size_t index = m_dragged_cursor == CursorTarget::V1 ? 0 : 1;
        m_cursors.voltage_v[index] = std::clamp(m_cursors.voltage_v[index] - movement.y() / plot.height() * m_view.voltage_span_v,
            m_view.voltage_min_v,m_view.voltage_min_v + m_view.voltage_span_v);
    }
    else
    {
        m_view.time_start_s -= movement.x() / plot.width() * m_view.time_span_s;
        m_view.voltage_min_v += movement.y() / plot.height() * m_view.voltage_span_v;
        constrain_time();
    }
    if (!m_view_timer->isActive()) { m_view_timer->start(); }
}

void WaveformPlot::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::LeftButton)
    {
        const bool cursor_drag = m_dragged_cursor != CursorTarget::None;
        m_dragging = false;
        m_dragged_cursor = CursorTarget::None;
        if (cursor_drag) { notify_cursors(); }
        else { notify_view(); }
        update_pointer(event->pos());//释放时立即同步最终读数。
    }
}

void WaveformPlot::wheelEvent(QWheelEvent *event)
{
    event->ignore();//观察范围使用按钮和拖动，不绑定滚轮。
}
