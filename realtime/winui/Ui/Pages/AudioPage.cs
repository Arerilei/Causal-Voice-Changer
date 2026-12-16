using System.Text.Json.Nodes;
using CausalVC.Realtime.Engine;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Controls.Primitives;
using Microsoft.UI.Xaml.Input;
using Windows.Storage.Pickers;

namespace CausalVC.Realtime.Ui.Pages;

/// Input source, devices, file playback and sound cleanup (pages.rs: audio_page).
public sealed class AudioPage : PageBase
{
    public static readonly string[] InputSources = ["microphone", "file"];
    /// engine/settings.py ASIO_BUFFER_SIZES; 0 keeps the driver's own setting.
    public static readonly int[] AsioBuffers = [0, 32, 64, 96, 128, 192, 256, 512, 1024, 2048];
    public static readonly string[] DenoiseMethods = ["hushwire", "rnnoise"];
    /// Hushwire's model sizes, lightest first (engine/settings.py HUSHWIRE_MODELS).
    public static readonly string[] HushwireModels = ["c10", "c20", "c50", "c100"];

    readonly SettingsSection _input = new(S.SectionInput);
    readonly SettingRow _sourceRow;
    readonly Action<IReadOnlyList<string>, int> _setSource;
    readonly TextBlock _ffmpegMissing = Build.Text("");
    readonly SettingRow _fileRow;
    readonly TextBlock _fileName = Build.Text(S.NoFile);
    readonly Grid _player = new() { ColumnSpacing = 8 };
    readonly Button _playPause;
    readonly Button _stop;
    readonly Slider _seek = new() { Minimum = 0, Maximum = 1, StepFrequency = 0.1, IsThumbToolTipEnabled = false };
    readonly TextBlock _time = Build.Text("00:00 / 00:00");
    readonly SliderSetting _fileVolume;
    readonly SliderSetting _inputGain;
    readonly ToggleSwitch _smoothing = new() { OnContent = "", OffContent = "", MinWidth = 0 };
    readonly ToggleSwitch _creak = new() { OnContent = "", OffContent = "", MinWidth = 0 };
    readonly SliderSetting _noiseGate;
    readonly SettingRow _inputRow;
    readonly DevicePicker _inputPicker;
    readonly DevicePicker _outputPicker;
    readonly DevicePicker _monitorPicker;
    readonly SettingRow _listenRow;
    readonly ToggleSwitch _listen = new() { OnContent = "", OffContent = "", MinWidth = 0 };
    readonly SettingRow _hotkeyRow;
    readonly Button _hotkey;
    bool _updatingListen;
    readonly TextBlock _rate = Build.Caption("");
    readonly SettingsSection _asio = new(S.SectionAsio);
    readonly Action<IReadOnlyList<string>, int> _setAsioBuffer;
    readonly TextBlock _asioInfo = Build.Caption("");
    readonly Button _asioPanel;
    readonly ToggleSwitch _denoise = new() { OnContent = "", OffContent = "", MinWidth = 0 };
    readonly ToggleSwitch _treble = new() { OnContent = "", OffContent = "", MinWidth = 0 };
    readonly SettingRow _methodRow;
    readonly Action<IReadOnlyList<string>, int> _setMethod;
    readonly SettingRow _hushwireModelRow;
    readonly Action<IReadOnlyList<string>, int> _setHushwireModel;
    readonly Button _download;
    bool _updatingCleanup;
    List<int> _asioBuffers = [];
    string _layout = "";
    bool _seeking;
    bool _updatingSeek;

    public AudioPage(IHost host) : base(host)
    {
        _sourceRow = new SettingRow(S.InputSource, S.InputSourceDetail,
            Choice(index => Host.SendSetting("input_source", InputSources[index]), out _setSource));
        _fileRow = new SettingRow(S.AudioFile, control: Build.Row(_fileName, Build.Button(S.Browse, async (_, _) => await PickFile())));

        _playPause = Build.IconButton("\uE768", "", (_, _) =>
            Host.Send(Host.State?.FilePlaying == true ? "file_pause" : "file_play"));
        _stop = Build.IconButton("\uE71A", "", (_, _) => Host.Send("file_stop"));
        ToolTipService.SetToolTip(_playPause, null);
        ToolTipService.SetToolTip(_stop, null);
        foreach (var column in new[] { GridLength.Auto, GridLength.Auto, new GridLength(1, GridUnitType.Star), GridLength.Auto })
            _player.ColumnDefinitions.Add(new ColumnDefinition { Width = column });
        _player.Children.Add(_playPause);
        Grid.SetColumn(_stop, 1);
        _player.Children.Add(_stop);
        _seek.VerticalAlignment = VerticalAlignment.Center;
        Grid.SetColumn(_seek, 2);
        _player.Children.Add(_seek);
        _time.VerticalAlignment = VerticalAlignment.Center;
        Grid.SetColumn(_time, 3);
        _player.Children.Add(_time);
        _seek.AddHandler(PointerPressedEvent, new PointerEventHandler((_, _) => _seeking = true), true);
        _seek.AddHandler(PointerCaptureLostEvent, new PointerEventHandler((_, _) => EndSeek()), true);
        _seek.AddHandler(PointerReleasedEvent, new PointerEventHandler((_, _) => EndSeek()), true);
        _seek.ValueChanged += OnSeekChanged;
        _fileVolume = new SliderSetting(S.FileVolume, Num.FileVolume, SendNum);
        _inputGain = new SliderSetting(S.InputGain, Num.InputGain, SendNum);
        _noiseGate = new SliderSetting(S.NoiseGate, Num.NoiseGate, SendNum);

        // Each device is picked by driver, then device, then channels (Ui/DevicePicker.cs).
        _inputPicker = new DevicePicker(label =>
        {
            if (label is not null) Host.SendSetting("input_device", label);
        });
        _inputRow = new SettingRow(S.InputDevice, S.InputDeviceDetail, _inputPicker, stacked: true);
        _outputPicker = new DevicePicker(label =>
        {
            if (label is not null) Host.SendSetting("output_device", label);
        });
        // The monitor's first driver entry is "Disabled".
        _monitorPicker = new DevicePicker(label => Host.SendSetting("monitor_device", label), S.MonitorDisabled);

        // Listening on the monitor: muted live, also by the monitor shortcut from any app.
        _listen.Toggled += (_, _) =>
        {
            if (!_updatingListen) Host.SetMonitorListening(_listen.IsOn);
        };
        _listenRow = new SettingRow(S.MonitorListen, S.MonitorListenDetail, _listen);
        _hotkey = Build.Button(S.HotkeyNotSet, async (_, _) => await ChangeHotkey(), "\uE765");
        _hotkeyRow = new SettingRow(S.MonitorHotkey, S.MonitorHotkeyDetail, _hotkey);
        var output = new SettingsSection(S.SectionOutput)
            .Add(new SettingRow(S.OutputDevice, S.OutputDeviceDetail, _outputPicker, stacked: true))
            .Add(new SettingRow(S.MonitorDevice, S.MonitorDeviceDetail, _monitorPicker, stacked: true))
            .Add(_listenRow)
            .Add(_hotkeyRow);

        // Shown when the route uses an ASIO device (Update).
        _asioInfo.TextWrapping = TextWrapping.Wrap;
        _asioPanel = Build.Button(S.AsioPanelOpen, (_, _) => Host.Send("asio_control_panel"));
        var buffer = new SettingRow(S.AsioBuffer, S.AsioBufferDetail,
            Choice(index => Host.SendSetting("asio_buffer", _asioBuffers[index]), out _setAsioBuffer));
        _asio.Add(buffer).Add(_asioInfo).Add(new SettingRow(S.AsioPanel, S.AsioPanelDetail, _asioPanel));

        Column.Children.Add(_input);
        Column.Children.Add(output);
        Column.Children.Add(_asio);
        Column.Children.Add(Build.Bar(_rate, Build.Button(S.ReloadDevices, (_, _) => Host.Send("reload_devices"), "\uE72C")));

        // Sound cleanup: noise reduction on the mic, treble softening on the voice.
        _denoise.Toggled += (_, _) =>
        {
            if (!_updatingCleanup) Host.SendSetting("input_denoise", _denoise.IsOn);
        };
        _treble.Toggled += (_, _) =>
        {
            if (!_updatingCleanup) Host.SendSetting("soften_treble", _treble.IsOn);
        };
        _smoothing.Toggled += (_, _) =>
        {
            if (!_updatingCleanup) Host.SendSetting("vowel_smoothing", _smoothing.IsOn);
        };
        _creak.Toggled += (_, _) =>
        {
            if (!_updatingCleanup) Host.SendSetting("creak_repair", _creak.IsOn);
        };
        var method = Choice(index => Host.SendSetting("input_denoise_method", DenoiseMethods[index]), out _setMethod);
        method.MinWidth = 220;
        _download = Build.Button(S.DenoiseHushwireDownload, async (_, _) => await ConfirmHushwireDownload(), "", "AccentButtonStyle");
        _methodRow = new SettingRow(S.DenoiseMethod, S.DenoiseHushwireReady, Build.Row(_download, method));
        var hushwireModel = Choice(index => Host.SendSetting("hushwire_model", HushwireModels[index]), out _setHushwireModel);
        hushwireModel.MinWidth = 220;
        _hushwireModelRow = new SettingRow(S.HushwireModel, S.HushwireModelDetail, hushwireModel);
        Column.Children.Add(new SettingsSection(S.SectionCleanup)
            .Add(_noiseGate.Row)
            .Add(new SettingRow(S.InputDenoise, S.InputDenoiseDetail, _denoise))
            .Add(_methodRow)
            .Add(_hushwireModelRow)
            .Add(new SettingRow(S.SoftenTreble, S.SoftenTrebleDetail, _treble))
            .Add(new SettingRow(S.VowelSmoothing, S.VowelSmoothingDetail, _smoothing))
            .Add(new SettingRow(S.CreakRepair, S.CreakRepairDetail, _creak)));
        Column.Children.Add(ResetRow(S.ResetCleanup, "cleanup"));
    }

    public override void Update(EngineState state)
    {
        var settings = state.Settings;
        bool fileSource = settings.InputSource == "file";
        string layout = $"{fileSource}/{state.Ffmpeg}";
        if (layout != _layout)
        {
            // Rows come and go with the source; the section is rebuilt so dividers stay right.
            _layout = layout;
            _input.Clear();
            _input.Add(_sourceRow);
            if (fileSource && !state.Ffmpeg)
            {
                _ffmpegMissing.Text = S.ErrorText(new ErrorInfo("ffmpeg_missing", "", new JsonObject()));
                _input.Add(_ffmpegMissing);
            }
            if (fileSource)
            {
                _input.Add(_fileRow);
                _input.Add(_player);
                _input.Add(_fileVolume.Row);
            }
            else
            {
                _input.Add(_inputRow);
            }
            _input.Add(_inputGain.Row);
        }
        _setSource([S.SourceMicrophone, S.SourceFile], Array.IndexOf(InputSources, settings.InputSource));
        _fileName.Text = state.FilePath is null ? S.NoFile : Path.GetFileName(state.FilePath);
        _fileVolume.Update(settings.FileInputVolume);
        _inputGain.Update(settings.InputGainDb);
        _noiseGate.Update(settings.NoiseGateDb);

        _inputPicker.Update(state.InputDevices, NullIfEmpty(settings.InputDevice));
        _outputPicker.Update(state.OutputDevices, NullIfEmpty(settings.OutputDevice));
        _monitorPicker.Update(state.OutputDevices, settings.MonitorDevice);
        UpdateMonitor(state);

        UpdateAsio(state);
        UpdateCleanup(state);
        _rate.Text = (state.SampleRate is int rate ? S.SampleRateValue(rate) : S.SampleRateIdle) + "\n" + S.DeviceHint;
        UpdateMeters(state, Host.Meters);
    }

    static string? NullIfEmpty(string text) => string.IsNullOrEmpty(text) ? null : text;

    void UpdateMonitor(EngineState state)
    {
        var settings = state.Settings;
        bool hasMonitor = settings.MonitorDevice is not null;
        _updatingListen = true;
        _listen.IsOn = !settings.MonitorMuted;
        _updatingListen = false;
        _listen.IsEnabled = hasMonitor;
        _listenRow.Description = hasMonitor ? S.MonitorListenDetail : S.MonitorListenNoDevice;
        var hotkey = Hotkey.Parse(settings.MonitorHotkey);
        ((TextBlock)((StackPanel)_hotkey.Content).Children[1]).Text = hotkey?.Display ?? S.HotkeyNotSet;
        _hotkeyRow.Description = Host.HotkeyTaken && hotkey is { } taken
            ? S.MonitorHotkeyTaken(taken.Display)
            : S.MonitorHotkeyDetail;
    }

    async Task ChangeHotkey()
    {
        if (Host.XamlRoot is not { } root || Host.State is not { } state) return;
        // Let go of the current shortcut while the dialog is open, so pressing it again records it.
        Host.PauseHotkey(true);
        try
        {
            var (changed, hotkey) = await HotkeyDialog.ShowAsync(root, Hotkey.Parse(state.Settings.MonitorHotkey));
            if (changed)
            {
                string text = hotkey?.ToString() ?? "";
                // Registered at once below; the engine saves it.
                if (Host.State is { } now) now.Settings.MonitorHotkey = text;
                Host.SendSetting("monitor_hotkey", text);
            }
        }
        finally
        {
            Host.PauseHotkey(false);
            if (Host.State is { } latest) UpdateMonitor(latest);
        }
    }

    void UpdateCleanup(EngineState state)
    {
        var settings = state.Settings;
        _setMethod([S.DenoiseMethodHushwire, S.DenoiseMethodRnnoise], Array.IndexOf(DenoiseMethods, settings.InputDenoiseMethod));
        var (description, download) = (settings.InputDenoiseMethod, state.Hushwire) switch
        {
            ("rnnoise", _) when state.RnNoise => (S.DenoiseRnnoiseReady, false),
            ("rnnoise", _) => (S.InputDenoiseMissing, false),
            (_, "ready") => (S.DenoiseHushwireReady, false),
            (_, "downloading") => (S.DenoiseHushwireDownloading, false),
            (_, "failed") => (S.DenoiseHushwireFailed, true),
            (_, "unavailable") => (S.DenoiseHushwireUnavailable, false),
            _ => (S.DenoiseHushwireNeedsDownload, true),
        };
        _methodRow.Description = description;
        _setHushwireModel(S.HushwireModelLabels, Array.IndexOf(HushwireModels, settings.HushwireModel));
        // Only Hushwire has models to pick; the divider SettingsSection put before the row goes with it.
        var shown = settings.InputDenoiseMethod == "hushwire" ? Visibility.Visible : Visibility.Collapsed;
        _hushwireModelRow.Visibility = shown;
        if (_hushwireModelRow.Parent is Panel rows && rows.Children.IndexOf(_hushwireModelRow) is > 0 and var at)
            rows.Children[at - 1].Visibility = shown;
        _download.Visibility = download ? Visibility.Visible : Visibility.Collapsed;
        _updatingCleanup = true;
        _denoise.IsOn = settings.InputDenoise;
        _treble.IsOn = settings.SoftenTreble;
        _smoothing.IsOn = settings.VowelSmoothing;
        _creak.IsOn = settings.CreakRepair;
        _updatingCleanup = false;
    }

    /// Hushwire's model is Amazon's: nothing downloads until the user accepts this notice.
    async Task ConfirmHushwireDownload()
    {
        var dialog = new ContentDialog
        {
            XamlRoot = Host.XamlRoot,
            Title = S.HushwireNoticeTitle,
            Content = Build.Text(S.HushwireNoticeBody),
            PrimaryButtonText = S.HushwireNoticeAccept,
            CloseButtonText = S.Cancel,
            DefaultButton = ContentDialogButton.Close,
        };
        if (await dialog.ShowAsync() == ContentDialogResult.Primary)
            Host.Send("download_hushwire");
    }

    void UpdateAsio(EngineState state)
    {
        _asio.Visibility = state.Asio is null ? Visibility.Collapsed : Visibility.Visible;
        if (state.Asio is not { } asio) return;
        var sizes = asio.Sizes;
        int chosen = state.Settings.AsioBuffer;
        // Sizes the driver accepts, plus the chosen one so the box always shows it.
        _asioBuffers = AsioBuffers
            .Where(frames => frames == 0 || frames == chosen || sizes is null || (frames >= sizes.Min && frames <= sizes.Max))
            .ToList();
        _setAsioBuffer(
            _asioBuffers.Select(frames => frames == 0 ? S.AsioBufferDriver(sizes?.Preferred) : S.AsioSamples(frames)).ToList(),
            _asioBuffers.IndexOf(chosen));
        _asioInfo.Text = (asio.InUse is int inUse ? S.AsioInUse(inUse) : S.AsioIdle) + " "
            + (sizes is null ? S.AsioUnknown : S.AsioRange(sizes));
        _asioPanel.IsEnabled = !state.Running;
    }

    public override void UpdateMeters(EngineState state, Meters meters)
    {
        bool hasFile = state.FilePath is not null;
        ((FontIcon)_playPause.Content).Glyph = state.FilePlaying ? "\uE769" : "\uE768";
        _playPause.IsEnabled = state.FilePlaying || hasFile;
        _stop.IsEnabled = hasFile;
        double duration = Math.Max(state.FileDuration ?? 0, 1);
        if (!_seeking)
        {
            _updatingSeek = true;
            _seek.Maximum = duration;
            _seek.Value = Math.Min(meters.FilePosition ?? 0, duration);
            _updatingSeek = false;
        }
        _time.Text = $"{MmSs(_seek.Value)} / {MmSs(state.FileDuration ?? 0)}";
    }

    void OnSeekChanged(object sender, RangeBaseValueChangedEventArgs args)
    {
        if (_updatingSeek) return;
        _time.Text = $"{MmSs(args.NewValue)} / {MmSs(Host.State?.FileDuration ?? 0)}";
        if (!_seeking) Host.Send("file_seek", new JsonObject { ["seconds"] = args.NewValue }); // keyboard
    }

    void EndSeek()
    {
        if (!_seeking) return;
        _seeking = false;
        Host.Send("file_seek", new JsonObject { ["seconds"] = _seek.Value });
    }

    public static string MmSs(double seconds)
    {
        long total = (long)Math.Max(seconds, 0);
        return $"{total / 60:00}:{total % 60:00}";
    }

    async Task PickFile()
    {
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.MusicLibrary };
        foreach (var type in new[] { ".wav", ".flac", ".mp3", ".ogg", ".m4a", ".opus", ".aac", ".mp4", ".mkv", "*" })
            picker.FileTypeFilter.Add(type);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, Host.Hwnd);
        var file = await picker.PickSingleFileAsync();
        if (file is not null) Host.Send("file_select", new JsonObject { ["path"] = file.Path });
    }
}
