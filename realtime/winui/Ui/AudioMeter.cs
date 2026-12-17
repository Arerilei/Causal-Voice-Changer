using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.UI;

namespace CausalVC.Realtime.Ui;

/// Ballistic audio meter with color-graded zones (green → amber → red), peak-hold tick,
/// clip flash cap, and an optional noise-gate threshold notch.
public sealed class AudioMeter : Grid
{
    const double DecayTauS = 0.14;
    const double PeakHoldS = 0.60;
    const double PeakFallPerS = 0.75;
    const double ClipHoldS = 1.20;
    const double ClipFadeS = 0.40;
    const double SettleEps = 0.002;
    const double ZoneAmber = 0.72;
    const double ZoneRed = 0.90;
    const double BarHeight = 8;

    static readonly Color ColGreen = Color.FromArgb(255, 51, 212, 140);
    static readonly Color ColAmber = Color.FromArgb(255, 250, 191, 36);
    static readonly Color ColRed = Color.FromArgb(255, 247, 112, 112);
    static readonly Color ColClip = Color.FromArgb(255, 255, 72, 72);

    readonly double _meterWidth;
    readonly Border _fillBar;
    readonly RectangleGeometry _fillClipGeo = new() { Rect = new Rect(0, 0, 0, BarHeight) };
    readonly Border _peakTick;
    readonly SolidColorBrush _peakBrush = new(ColGreen);
    readonly TranslateTransform _peakTransform = new();
    readonly Border _gateTick;
    readonly TranslateTransform _gateTransform = new();
    readonly Border _clipCap;

    double _target;
    bool _clipped;
    double? _gateNorm;
    double _peakHoldS;
    double _clipHoldS;

    public double Level { get; private set; }
    public double Peak { get; private set; }
    public bool IsActive => Level > SettleEps || Peak > SettleEps || _clipHoldS > 0;

    public AudioMeter(double width = 90)
    {
        _meterWidth = width;
        Width = width;
        Height = BarHeight;
        VerticalAlignment = VerticalAlignment.Center;

        var track = new Border
        {
            CornerRadius = new CornerRadius(BarHeight * 0.5),
            Background = new SolidColorBrush(Color.FromArgb(36, 128, 128, 128)),
        };

        var gradient = new LinearGradientBrush
        {
            StartPoint = new Point(0, 0.5),
            EndPoint = new Point(1, 0.5),
            GradientStops =
            {
                new GradientStop { Color = ColGreen, Offset = 0.0 },
                new GradientStop { Color = ColGreen, Offset = ZoneAmber - 0.02 },
                new GradientStop { Color = ColAmber, Offset = ZoneAmber + 0.02 },
                new GradientStop { Color = ColAmber, Offset = ZoneRed - 0.02 },
                new GradientStop { Color = ColRed, Offset = ZoneRed + 0.02 },
                new GradientStop { Color = ColRed, Offset = 1.0 },
            },
        };

        _fillBar = new Border
        {
            HorizontalAlignment = HorizontalAlignment.Left,
            Width = width,
            Height = BarHeight,
            CornerRadius = new CornerRadius(BarHeight * 0.5),
            Background = gradient,
            Clip = _fillClipGeo,
        };

        _peakTick = new Border
        {
            Width = 2,
            Height = BarHeight - 1,
            CornerRadius = new CornerRadius(1),
            HorizontalAlignment = HorizontalAlignment.Left,
            VerticalAlignment = VerticalAlignment.Center,
            Background = _peakBrush,
            RenderTransform = _peakTransform,
            Visibility = Visibility.Collapsed,
        };

        var gateBrush = Application.Current.Resources.TryGetValue("TextFillColorSecondaryBrush", out var b) && b is Brush found
            ? found
            : new SolidColorBrush(Color.FromArgb(190, 220, 220, 220));
        _gateTick = new Border
        {
            Width = 1.5,
            Height = BarHeight,
            HorizontalAlignment = HorizontalAlignment.Left,
            Background = gateBrush,
            RenderTransform = _gateTransform,
            Visibility = Visibility.Collapsed,
        };

        _clipCap = new Border
        {
            Width = 4,
            Height = BarHeight,
            CornerRadius = new CornerRadius(3),
            HorizontalAlignment = HorizontalAlignment.Right,
            Background = new SolidColorBrush(ColClip),
            Opacity = 0,
            Visibility = Visibility.Collapsed,
        };

        Children.Add(track);
        Children.Add(_fillBar);
        Children.Add(_peakTick);
        Children.Add(_gateTick);
        Children.Add(_clipCap);
    }

    public void SetTarget(double target, bool clipped, double? gateNorm = null)
    {
        _target = Math.Clamp(target, 0.0, 1.0);
        _clipped = clipped;
        _gateNorm = gateNorm;
    }

    public bool Step(double dt)
    {
        dt = Math.Clamp(dt, 0.001, 0.1);

        if (_target >= Level)
        {
            Level = _target;
        }
        else
        {
            Level *= Math.Exp(-dt / DecayTauS);
            if (Level < SettleEps) Level = 0;
        }

        if (_target >= Peak && _target > 0.01)
        {
            Peak = _target;
            _peakHoldS = PeakHoldS;
        }
        else if (_peakHoldS > 0)
        {
            _peakHoldS = Math.Max(0, _peakHoldS - dt);
        }
        else
        {
            Peak = Math.Max(Level, Peak - PeakFallPerS * dt);
            if (Peak < SettleEps) Peak = 0;
        }

        if (_target >= 0.98 || _clipped)
        {
            _clipHoldS = ClipHoldS;
            _clipped = false;
        }
        else if (_clipHoldS > 0)
        {
            _clipHoldS = Math.Max(0, _clipHoldS - dt);
        }

        Render();
        return IsActive;
    }

    void Render()
    {
        _fillClipGeo.Rect = new Rect(0, 0, Level * _meterWidth, BarHeight);
        bool gated = _gateNorm is double g && Level < g;
        _fillBar.Opacity = gated ? 0.38 : 0.94;

        if (Peak > 0.015)
        {
            _peakTick.Visibility = Visibility.Visible;
            _peakTransform.X = Math.Clamp(Peak * _meterWidth - 1.0, 0, Math.Max(0, _meterWidth - 2.0));
            _peakBrush.Color = Peak >= ZoneRed ? ColRed : Peak >= ZoneAmber ? ColAmber : ColGreen;
        }
        else
        {
            _peakTick.Visibility = Visibility.Collapsed;
        }

        if (_gateNorm is double gate)
        {
            _gateTick.Visibility = Visibility.Visible;
            _gateTransform.X = Math.Clamp(gate * _meterWidth - 0.75, 1.0, Math.Max(1.0, _meterWidth - 2.0));
        }
        else
        {
            _gateTick.Visibility = Visibility.Collapsed;
        }

        if (_clipHoldS > 0)
        {
            _clipCap.Visibility = Visibility.Visible;
            _clipCap.Opacity = Math.Clamp(_clipHoldS / ClipFadeS, 0.0, 1.0);
        }
        else
        {
            _clipCap.Visibility = Visibility.Collapsed;
        }
    }
}
