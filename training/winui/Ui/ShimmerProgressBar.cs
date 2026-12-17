using System.Diagnostics;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.UI;

namespace CausalVC.Training.Ui;

/// Training progress bar with an animated translucent sheen while training
/// and an emerald completion state when finished.
public sealed class ShimmerProgressBar : Grid
{
    const double BarHeight = 6;
    const double ShimmerCycleS = 1.8;
    static readonly Color FinishedColor = Color.FromArgb(255, 51, 212, 140);

    readonly Border _fillClip;
    readonly RectangleGeometry _fillClipGeo = new() { Rect = new Rect(0, 0, 0, BarHeight) };
    readonly SolidColorBrush _fillBrush = new(FinishedColor);
    readonly Rectangle _sheen;
    readonly TranslateTransform _sheenTransform = new();
    readonly DispatcherQueueTimer _timer;

    double _progress;
    double _phase;
    bool _shimmering;
    bool _finished;
    long _lastTick;

    public ShimmerProgressBar()
    {
        Height = BarHeight;
        HorizontalAlignment = HorizontalAlignment.Stretch;
        VerticalAlignment = VerticalAlignment.Center;

        var track = new Border
        {
            CornerRadius = new CornerRadius(BarHeight * 0.5),
            Background = new SolidColorBrush(Color.FromArgb(36, 128, 128, 128)),
        };

        var sheenBrush = new LinearGradientBrush
        {
            StartPoint = new Point(0, 0.5),
            EndPoint = new Point(1, 0.5),
            GradientStops =
            {
                new GradientStop { Color = Color.FromArgb(0, 255, 255, 255), Offset = 0.0 },
                new GradientStop { Color = Color.FromArgb(105, 255, 255, 255), Offset = 0.5 },
                new GradientStop { Color = Color.FromArgb(0, 255, 255, 255), Offset = 1.0 },
            },
        };

        _sheen = new Rectangle
        {
            Width = 80,
            Height = BarHeight,
            HorizontalAlignment = HorizontalAlignment.Left,
            Fill = sheenBrush,
            RenderTransform = _sheenTransform,
            Visibility = Visibility.Collapsed,
        };

        _fillClip = new Border
        {
            HorizontalAlignment = HorizontalAlignment.Left,
            Width = 0,
            Height = BarHeight,
            CornerRadius = new CornerRadius(BarHeight * 0.5),
            Background = _fillBrush,
            Clip = _fillClipGeo,
            Child = _sheen,
        };

        Children.Add(track);
        Children.Add(_fillClip);

        SizeChanged += (_, _) => Render();
        Unloaded += (_, _) => _timer.Stop();

        _timer = DispatcherQueue.CreateTimer();
        _timer.Interval = TimeSpan.FromMilliseconds(33);
        _timer.Tick += (_, _) => OnTick();
    }

    public void Update(double progress, bool shimmering, bool finished)
    {
        _progress = Math.Clamp(progress, 0.0, 1.0);
        _shimmering = shimmering;
        _finished = finished;
        _fillBrush.Color = finished ? FinishedColor : ResolveAccentColor();

        if (_shimmering && !_timer.IsRunning)
        {
            _lastTick = Stopwatch.GetTimestamp();
            _timer.Start();
        }
        else if (!_shimmering && _timer.IsRunning)
        {
            _timer.Stop();
        }

        Render();
    }

    void OnTick()
    {
        long now = Stopwatch.GetTimestamp();
        double dt = _lastTick == 0 ? 0.033 : (double)(now - _lastTick) / Stopwatch.Frequency;
        _lastTick = now;
        _phase = (_phase + Math.Clamp(dt, 0.001, 0.1) / ShimmerCycleS) % 1.0;
        Render();
    }

    void Render()
    {
        double w = ActualWidth;
        if (w <= 0) return;

        double fillW = _progress * w;
        _fillClip.Width = fillW;
        _fillClipGeo.Rect = new Rect(0, 0, fillW, BarHeight);

        if (_shimmering && fillW > 10)
        {
            double sheenW = Math.Min(Math.Clamp(w * 0.24, 36, 120), fillW * 0.85);
            _sheen.Width = sheenW;
            _sheen.Visibility = Visibility.Visible;
            double travel = fillW + sheenW;
            _sheenTransform.X = -sheenW + _phase * travel;
        }
        else
        {
            _sheen.Visibility = Visibility.Collapsed;
        }
    }

    static Color ResolveAccentColor()
    {
        if (Application.Current.Resources.TryGetValue("SystemAccentColorLight1", out var res) && res is Color c1)
            return c1;
        if (Application.Current.Resources.TryGetValue("SystemAccentColor", out var res2) && res2 is Color c2)
            return c2;
        return Color.FromArgb(255, 96, 165, 250);
    }
}
