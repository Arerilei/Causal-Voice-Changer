using System.Diagnostics;
using CausalVC.Realtime.Engine;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace CausalVC.Realtime.Ui;

/// Start/stop, status, ballistic meters, live glow and timings, along the bottom (pages.rs: control_bar).
public sealed class ControlBar : Grid
{
    const double MeterWidth = 90;
    static readonly Color PassthroughColor = Color.FromArgb(255, 245, 173, 38);

    readonly Button _start;
    readonly Button _converting;
    readonly Button _passthrough;
    readonly Button _passthroughActive;
    readonly TextBlock _status = Build.Text("");
    readonly AudioMeter _in = new(MeterWidth), _out = new(MeterWidth), _mon = new(MeterWidth);
    readonly TextBlock _latency = Build.Caption("");
    readonly TextBlock _inference = Build.Caption("");
    readonly StackPanel _level;
    readonly FontIcon _levelIcon = new() { FontSize = 12 };
    readonly TextBlock _levelText = Build.Caption("");
    /// Listening on the monitor (checked) or muted; shown while a monitor device is chosen.
    readonly ToggleButton _monitor = new() { Padding = new Thickness(8), VerticalAlignment = VerticalAlignment.Center };
    readonly FontIcon _monitorIcon = new() { FontSize = 16 };

    // Live audio-reactive top glow strip + host border tint
    readonly Grid _glowBar;
    readonly Border _glowRail;
    readonly Border _glowCore;
    readonly SolidColorBrush _glowRailBrush = new(PassthroughColor);
    readonly SolidColorBrush _glowCoreBrush = new(PassthroughColor);
    readonly SolidColorBrush _hostBorderBrush = new(PassthroughColor);
    Border? _hostBorder;
    Brush? _idleBorderBrush;

    readonly DispatcherQueueTimer _animTimer;
    long _lastTickTimestamp;
    bool _running;
    bool _passthroughMode;

    /// <param name="run">Called with "vc" or "passthrough": starts it, or stops it if running.</param>
    /// <param name="toggleMonitor">Mutes the monitor, or listens on it again.</param>
    public ControlBar(Action<string> run, Action toggleMonitor)
    {
        RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        _glowRail = new Border
        {
            Height = 2.5,
            CornerRadius = new CornerRadius(1.25),
            Background = _glowRailBrush,
            Opacity = 0.25,
        };
        _glowCore = new Border
        {
            Height = 2.5,
            CornerRadius = new CornerRadius(1.25),
            HorizontalAlignment = HorizontalAlignment.Center,
            Background = _glowCoreBrush,
            Opacity = 0.50,
            Width = 120,
        };
        _glowBar = new Grid
        {
            Margin = new Thickness(8, 0, 8, 0),
            Visibility = Visibility.Collapsed,
            Children = { _glowRail, _glowCore },
        };
        _glowBar.SizeChanged += (_, _) => UpdateGlow();

        var content = new Grid { ColumnSpacing = 12, Padding = new Thickness(12) };
        foreach (var width in new[] { GridLength.Auto, GridLength.Auto, new GridLength(1, GridUnitType.Star), GridLength.Auto, GridLength.Auto, new GridLength(150) })
            content.ColumnDefinitions.Add(new ColumnDefinition { Width = width });

        _start = Build.Button(S.Start, (_, _) => run("vc"), "\uE768", "AccentButtonStyle");
        _converting = Build.CriticalButton(S.Converting, (_, _) => run("vc"), "\uE71A");
        _passthrough = Build.Button(S.Passthrough, (_, _) => run("passthrough"));
        _passthroughActive = Build.CriticalButton(S.PassthroughActive, (_, _) => run("passthrough"));
        var startHost = new Grid { VerticalAlignment = VerticalAlignment.Center, Children = { _start, _converting } };
        var passthroughHost = new Grid { VerticalAlignment = VerticalAlignment.Center, Children = { _passthrough, _passthroughActive } };
        SetColumn(passthroughHost, 1);

        _status.VerticalAlignment = VerticalAlignment.Center;
        _status.MaxLines = 3;
        _status.TextTrimming = TextTrimming.CharacterEllipsis;
        SetColumn(_status, 2);

        var meters = new StackPanel { Spacing = 3, VerticalAlignment = VerticalAlignment.Center };
        foreach (var (label, bar) in new[] { (S.MeterIn, _in), (S.MeterOut, _out), (S.MeterMon, _mon) })
        {
            var caption = Build.Caption(label);
            caption.Width = 32;
            meters.Children.Add(new StackPanel { Orientation = Orientation.Horizontal, Spacing = 4, Children = { caption, bar } });
        }
        SetColumn(meters, 4);

        _monitor.Content = _monitorIcon;
        _monitor.Click += (_, _) => toggleMonitor(); // not raised by setting IsChecked below
        SetColumn(_monitor, 3);

        ToolTipService.SetToolTip(_latency, S.LatencyDetail);
        ToolTipService.SetToolTip(_inference, S.InferenceDetail);
        _level = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 4, Children = { _levelIcon, _levelText } };
        var stats = new StackPanel { Spacing = 2, VerticalAlignment = VerticalAlignment.Center, Children = { _latency, _inference, _level } };
        SetColumn(stats, 5);

        content.Children.Add(startHost);
        content.Children.Add(passthroughHost);
        content.Children.Add(_status);
        content.Children.Add(_monitor);
        content.Children.Add(meters);
        content.Children.Add(stats);

        SetRow(_glowBar, 0);
        SetRow(content, 1);
        Children.Add(_glowBar);
        Children.Add(content);

        _animTimer = DispatcherQueue.CreateTimer();
        _animTimer.Interval = TimeSpan.FromMilliseconds(33);
        _animTimer.Tick += (_, _) => StepAnimation();
        Unloaded += (_, _) => _animTimer.Stop();
    }

    /// Attach the outer floating Border so its stroke glows softly while running.
    public void AttachHost(Border host)
    {
        _hostBorder = host;
        _idleBorderBrush = host.BorderBrush;
        UpdateGlow();
    }

    public string Status { set => _status.Text = value; }

    /// <param name="hotkey">The monitor shortcut, for the button's tooltip; null for none.</param>
    public void Update(EngineState state, bool starting, string? hotkey = null)
    {
        bool converting = state.Running && state.Function == "vc";
        bool passthrough = state.Running && state.Function == "passthrough";
        _running = state.Running;
        _passthroughMode = passthrough;

        _start.Visibility = converting ? Visibility.Collapsed : Visibility.Visible;
        _converting.Visibility = converting ? Visibility.Visible : Visibility.Collapsed;
        _passthrough.Visibility = passthrough ? Visibility.Collapsed : Visibility.Visible;
        _passthroughActive.Visibility = passthrough ? Visibility.Visible : Visibility.Collapsed;
        ((TextBlock)((StackPanel)_start.Content).Children[1]).Text = starting ? S.Starting : S.Start;
        foreach (var button in new[] { _start, _converting, _passthrough, _passthroughActive })
            button.IsEnabled = !starting;

        bool listening = !state.Settings.MonitorMuted;
        _monitor.Visibility = state.Settings.MonitorDevice is null ? Visibility.Collapsed : Visibility.Visible;
        _monitor.IsChecked = listening;
        _monitorIcon.Glyph = listening ? "\uE7F6" : "\uE74F"; // headphones; muted speaker
        ToolTipService.SetToolTip(_monitor, S.MonitorToggleTip(listening, hotkey));

        if (!_running)
        {
            _in.SetTarget(0, false, GateNorm(state));
            _out.SetTarget(0, false);
            _mon.SetTarget(0, false);
        }
        UpdateGlow();
        EnsureAnimating();
    }

    public void UpdateMeters(EngineState state, Meters meters)
    {
        _running = state.Running;
        double? gateNorm = GateNorm(state);
        bool outClip = state.Running && meters.Loudness?.OverPercent > 0.5;
        _in.SetTarget(state.Running ? meters.Input : 0, false, gateNorm);
        _out.SetTarget(state.Running ? meters.Output : 0, outClip);
        _mon.SetTarget(state.Running ? meters.Monitor : 0, false);
        StepAnimation();
        EnsureAnimating();

        _latency.Text = S.Latency(state.DelayMs is long ms ? (ms + (long)(meters.QueuedMs ?? 0)).ToString() : "—");
        _inference.Text = S.Inference(meters.InferMs is double infer ? Math.Round(infer).ToString() : "—");

        var (text, glyph) = meters.Loudness?.Verdict switch
        {
            "good" => (S.LevelGood, "\uE73E"),
            "quiet" => (S.LevelQuiet, "\uE993"),
            "loud" => (S.LevelLoud, "\uE7BA"),
            _ => (S.LevelMeasuring, "\uE994"),
        };
        bool showLevel = state.Running && meters.Loudness is not null;
        _level.Visibility = showLevel ? Visibility.Visible : Visibility.Collapsed;
        _levelText.Text = text;
        _levelIcon.Glyph = glyph;
    }

    static double? GateNorm(EngineState state) =>
        state.Settings.NoiseGateDb > -60.0
            ? Math.Clamp((state.Settings.NoiseGateDb + 60.0) / 60.0, 0.0, 1.0)
            : null;

    void EnsureAnimating()
    {
        bool active = _running || _in.IsActive || _out.IsActive || _mon.IsActive;
        if (active && !_animTimer.IsRunning)
        {
            _lastTickTimestamp = Stopwatch.GetTimestamp();
            _animTimer.Start();
        }
        else if (!active && _animTimer.IsRunning)
        {
            _animTimer.Stop();
        }
    }

    void StepAnimation()
    {
        long now = Stopwatch.GetTimestamp();
        double dt = _lastTickTimestamp == 0 ? 0.033 : (double)(now - _lastTickTimestamp) / Stopwatch.Frequency;
        _lastTickTimestamp = now;

        bool a = _in.Step(dt);
        bool b = _out.Step(dt);
        bool c = _mon.Step(dt);
        UpdateGlow();

        if (!_running && !a && !b && !c && _animTimer.IsRunning)
            _animTimer.Stop();
    }

    void UpdateGlow()
    {
        if (!_running)
        {
            _glowBar.Visibility = Visibility.Collapsed;
            if (_hostBorder is not null)
            {
                _hostBorder.BorderBrush = _idleBorderBrush
                    ?? (Application.Current.Resources.TryGetValue("SurfaceStrokeColorFlyoutBrush", out var brush) ? brush as Brush : null);
                _hostBorder.BorderThickness = new Thickness(1);
            }
            return;
        }

        Color baseColor = _passthroughMode ? PassthroughColor : ResolveAccentColor();
        double level = _passthroughMode ? Math.Max(_in.Level, _out.Level) : _out.Level;

        _glowBar.Visibility = Visibility.Visible;
        _glowRailBrush.Color = baseColor;
        _glowCoreBrush.Color = baseColor;
        _glowRail.Opacity = 0.24 + 0.26 * level;
        _glowCore.Opacity = 0.45 + 0.50 * level;

        double barWidth = _glowBar.ActualWidth;
        if (barWidth > 16)
            _glowCore.Width = Math.Clamp(barWidth * (0.28 + 0.68 * level), 16, barWidth);

        if (_hostBorder is not null)
        {
            byte alpha = (byte)Math.Clamp((0.40 + 0.35 * level) * 255.0, 90, 210);
            _hostBorderBrush.Color = Color.FromArgb(alpha, baseColor.R, baseColor.G, baseColor.B);
            _hostBorder.BorderBrush = _hostBorderBrush;
            _hostBorder.BorderThickness = new Thickness(1.25);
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
