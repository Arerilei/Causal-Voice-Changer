using CausalVC.Training.Trainer;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Windows.UI;

namespace CausalVC.Training.Ui;

/// Start or stop, queue, and the progress of the build, along the bottom (../ui/src/pages.rs:
/// control_bar). Floats over the page in in-app acrylic.
public sealed class ControlBar : Grid
{
    readonly Button _start;
    readonly Button _stop;
    readonly TextBlock _stopLabel;
    readonly Button _resume;
    readonly TextBlock _resumeLabel;
    readonly FontIcon _doneIcon = new()
    {
        Glyph = "\uE73E",
        FontSize = 13,
        Foreground = new SolidColorBrush(Color.FromArgb(255, 51, 212, 140)),
        Visibility = Visibility.Collapsed,
        VerticalAlignment = VerticalAlignment.Center,
    };
    readonly TextBlock _status = Build.Text("");
    readonly ShimmerProgressBar _progress = new() { Visibility = Visibility.Collapsed };
    readonly ProgressBar _indeterminate = new() { IsIndeterminate = true, Height = 6, MinHeight = 6, Visibility = Visibility.Collapsed };
    readonly TextBlock _times = Build.Caption("");

    public ControlBar(Action start, Action queue, Action stop, Action resume)
    {
        ColumnSpacing = 12;
        foreach (var width in new[] { GridLength.Auto, GridLength.Auto, GridLength.Auto, new GridLength(1, GridUnitType.Star) })
            ColumnDefinitions.Add(new ColumnDefinition { Width = width });

        _start = Build.Button(S.Start, (_, _) => start(), "\uE768", "AccentButtonStyle");
        _stop = Build.CriticalButton(S.Stop, (_, _) => stop(), "\uE71A");
        _stopLabel = (TextBlock)((StackPanel)_stop.Content).Children[1];
        ToolTipService.SetToolTip(_stop, S.StopDetail);
        var primary = new Grid { VerticalAlignment = VerticalAlignment.Center, Children = { _start, _stop } };
        var queueButton = Build.Button(S.QueueBuild, (_, _) => queue(), "\uE710");
        queueButton.VerticalAlignment = VerticalAlignment.Center;
        SetColumn(queueButton, 1);
        // Shown only while builds saved from the last time the window closed are waiting.
        _resume = Build.Button(S.ResumeQueue, (_, _) => resume(), "\uE72C");
        _resumeLabel = (TextBlock)((StackPanel)_resume.Content).Children[1];
        _resume.VerticalAlignment = VerticalAlignment.Center;
        _resume.Visibility = Visibility.Collapsed;
        SetColumn(_resume, 2);

        _status.MaxLines = 2;
        _status.TextTrimming = TextTrimming.CharacterEllipsis;
        var heading = new StackPanel
        {
            Orientation = Orientation.Horizontal,
            Spacing = 6,
            Children = { _doneIcon, _status },
        };
        var barHost = new Grid { Children = { _progress, _indeterminate } };
        var status = new StackPanel { Spacing = 4, VerticalAlignment = VerticalAlignment.Center, Children = { heading, barHost, _times } };
        SetColumn(status, 3);

        Children.Add(primary);
        Children.Add(queueButton);
        Children.Add(_resume);
        Children.Add(status);
    }

    public void Update(TrainerState state)
    {
        _start.Visibility = state.Running ? Visibility.Collapsed : Visibility.Visible;
        _stop.Visibility = state.Running ? Visibility.Visible : Visibility.Collapsed;
        _stopLabel.Text = state.Phase == "stopping" ? S.EndNow : S.Stop;
        _status.Text = S.Phase(state);
        _resume.Visibility = state.Saved.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        _resumeLabel.Text = S.ResumeQueueCount(state.Saved.Count);

        var progress = state.Running ? state.Progress : null;
        bool starting = state.Phase == "starting" && progress is null;
        bool finished = state.Phase == "finished";
        _doneIcon.Visibility = finished ? Visibility.Visible : Visibility.Collapsed;

        _indeterminate.Visibility = starting ? Visibility.Visible : Visibility.Collapsed;
        bool showBar = progress is not null || finished;
        _progress.Visibility = showBar ? Visibility.Visible : Visibility.Collapsed;
        if (progress is not null)
        {
            double frac = progress.Total > 0 ? (double)progress.Step / progress.Total : 0;
            _progress.Update(frac, shimmering: state.Phase == "training", finished: false);
        }
        else if (finished)
        {
            _progress.Update(1.0, shimmering: false, finished: true);
        }
        else
        {
            _progress.Update(0.0, shimmering: false, finished: false);
        }

        _times.Visibility = progress is null ? Visibility.Collapsed : Visibility.Visible;
        if (progress is not null)
            _times.Text = $"{S.Progress(progress.Step, progress.Total)} · {S.ProgressTimes(progress.Elapsed, progress.Remaining, progress.Rate)}";
    }
}
