using System.Globalization;
using System.Text.Json.Nodes;
using CausalVC.Realtime.Engine;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace CausalVC.Realtime.Ui.Pages;

/// The voice, its pitch shaping, per-voice LPF and the levels (pages.rs: model_page).
public sealed class ModelPage : PageBase
{
    public static readonly string[] LoudnessTargets = ["voice_chat", "streaming"];
    static readonly (string Id, string Label)[] CurveModes =
    [
        ("off", S.PitchCurveOff),
        ("m2f", S.PitchCurveM2f),
        ("f2m", S.PitchCurveF2m),
        ("custom", S.PitchCurveCustom),
    ];
    static readonly (double Value, string Label)[] CurvePresets =
    [
        (0.35, S.PitchCurveMild),
        (0.65, S.PitchCurveMedium),
        (1.00, S.PitchCurveStrong),
    ];
    static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

    readonly SettingRow _modelRow;
    readonly ComboBox _model;
    readonly Action<IReadOnlyList<string>, int> _setModels;
    // Live merge preview notice (shown only while previewing a merge).
    readonly SettingsSection _previewBanner = new(S.MergePreview) { Visibility = Visibility.Collapsed };
    // The selected voice's checkpoints, shown only when it has more than one.
    readonly SettingsSection _models = new(S.SectionModels);
    readonly SettingRow _checkpointRow;
    readonly Action<IReadOnlyList<string>, int> _setCheckpoints;
    readonly UIElement _modelBar;
    List<string> _voiceCheckpoints = [];
    List<string> _checkpointNames = [];
    bool? _checkpointShown;
    readonly TextBlock _files = Build.Caption("");
    readonly List<SliderSetting> _sliders = [];
    readonly SettingRow _levelRow;
    readonly TextBlock _adjust = Build.Text("");
    readonly Button _apply;
    readonly Action<IReadOnlyList<string>, int> _setTarget;
    List<string> _modelNames = [];

    // Voice section: pitch, formant, per-voice 13 kHz LPF, index, and unified Pitch Shaping card.
    readonly SettingsSection _voice = new(S.SectionVoice);
    readonly SettingRow _pitchRow;
    readonly SettingRow _formantRow;
    readonly ToggleSwitch _lpf = new() { OnContent = "", OffContent = "", MinWidth = 0 };
    readonly SettingRow _lpfRow;
    bool _updatingLpf;
    readonly SettingRow _advancedRow;
    readonly StackPanel _shapingPanel = new() { Spacing = 10, Padding = new Thickness(16, 12, 16, 12) };
    readonly Dictionary<string, Button> _modeButtons = [];
    readonly Dictionary<double, Button> _presetButtons = [];
    readonly StackPanel _presetRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
    readonly StackPanel _customPanel = new() { Spacing = 8 };
    readonly Grid _savedCurvesRow = new();
    readonly ComboBox _savedCurves;
    readonly Action<IReadOnlyList<string>, int> _setSavedCurves;
    readonly Button _deleteCurveBtn;
    readonly TextBox _curveNameBox;
    readonly Button _saveCurveBtn;
    List<string> _savedCurveNames = [];
    Dictionary<string, List<double[]>> _savedCurvesMap = [];
    string? _selectedCurveName;
    readonly PitchCurveCanvas _curveCanvas;
    readonly SettingRow _strengthRow;
    readonly SettingRow _baselineRow;
    readonly Button _learnBtn;
    readonly SettingRow _learnRow;
    readonly SettingRow _offsetRow;
    readonly SettingRow _floorRow;
    readonly SettingRow _floorKeepRow;
    readonly SettingRow _ceilingRow;
    readonly SettingRow _keepRow;
    readonly SettingRow _indexRow;
    readonly SettingRow _noIndexRow = new(S.IndexRate, S.IndexRateNone, Build.Text(S.Off));
    bool _hasIndex;
    readonly Button _advancedToggle;
    bool _advancedOpen;
    string _curveMode = "off";

    // Baseline learning state (5-second median of voiced input_pitch_hz).
    DateTimeOffset? _learnStarted;
    readonly List<double> _learnSamples = [];

    public ModelPage(IHost host) : base(host)
    {
        _model = Choice(index => Host.SendSetting("model_name", _voiceCheckpoints[index]), out _setModels);
        _modelRow = new SettingRow(S.Model, control: _model);
        var checkpoint = Choice(index => Host.SendSetting("model_name", _checkpointNames[index]), out _setCheckpoints);
        _checkpointRow = new SettingRow(S.Checkpoint, S.CheckpointDescription, checkpoint);
        _modelBar = Build.Bar(
            _files,
            Build.Button(S.PageLibrary, (_, _) => Host.ShowPage(PageKind.Library), "\uE8F1"),
            Build.Button(S.Reload, (_, _) => Host.Send("reload_models"), "\uE72C"));
        RenderModels(false);

        _pitchRow = Slider(S.Pitch, Num.Pitch);
        _formantRow = Slider(S.FormantShift, Num.FormantShift);
        _lpf.Toggled += (_, _) =>
        {
            if (!_updatingLpf) Host.SendSetting("output_lpf", _lpf.IsOn);
        };
        _lpfRow = new SettingRow(S.OutputLpf, S.OutputLpfDetail, _lpf);
        _indexRow = Slider(S.IndexRate, Num.IndexRate);

        _strengthRow = Slider(S.PitchCurveStrength, Num.PitchCurveStrength);
        _baselineRow = Slider(S.PitchBaseline, Num.PitchBaseline);
        _offsetRow = Slider(S.PitchOffset, Num.PitchOffset);
        _floorRow = Slider(S.PitchFloor, Num.PitchFloor);
        _floorKeepRow = Slider(S.PitchFloorKeep, Num.PitchFloorKeep);
        _ceilingRow = Slider(S.PitchCeiling, Num.PitchCeiling);
        _keepRow = Slider(S.PitchCeilingKeep, Num.PitchCeilingKeep);

        // Mode segmented bar + interactive curve canvas
        var modeRow = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        foreach (var (id, label) in CurveModes)
        {
            var btn = Build.Button(label, (_, _) => Host.SendSetting("pitch_curve_mode", id));
            _modeButtons[id] = btn;
            modeRow.Children.Add(btn);
        }
        var modeHeader = new Grid();
        modeHeader.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        modeHeader.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var modeTitle = Build.Text(S.PitchCurveMode);
        modeTitle.VerticalAlignment = VerticalAlignment.Center;
        modeHeader.Children.Add(modeTitle);
        Grid.SetColumn(modeRow, 1);
        modeHeader.Children.Add(modeRow);

        _curveCanvas = new PitchCurveCanvas(pts =>
        {
            _selectedCurveName = null;
            _setSavedCurves(_savedCurveNames, -1);
            _deleteCurveBtn.IsEnabled = false;
            SendCurvePoints(pts);
        });

        foreach (var (val, label) in CurvePresets)
        {
            var btn = Build.Button(label, (_, _) => Host.SendSetting("pitch_curve_strength", val));
            _presetButtons[val] = btn;
            _presetRow.Children.Add(btn);
        }

        var customBar = new Grid();
        customBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        customBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var hint = Build.Caption(S.PitchCurveCustomHint);
        hint.VerticalAlignment = VerticalAlignment.Center;
        var resetCurve = Build.Button(S.PitchCurveReset, (_, _) =>
        {
            _selectedCurveName = null;
            SendCurvePoints(Settings.DefaultCurvePoints());
        });
        customBar.Children.Add(hint);
        Grid.SetColumn(resetCurve, 1);
        customBar.Children.Add(resetCurve);

        _savedCurves = Choice(index =>
        {
            if (index >= 0 && index < _savedCurveNames.Count)
            {
                string name = _savedCurveNames[index];
                if (_savedCurvesMap.TryGetValue(name, out var pts))
                {
                    _selectedCurveName = name;
                    _curveNameBox.Text = name;
                    _deleteCurveBtn.IsEnabled = true;
                    SendCurvePoints(pts);
                }
            }
        }, out _setSavedCurves);
        _savedCurves.HorizontalAlignment = HorizontalAlignment.Stretch;
        _deleteCurveBtn = Build.IconButton("\uE74D", S.PitchCurveDelete, (_, _) => DeleteSavedCurve());
        _deleteCurveBtn.IsEnabled = false;

        _savedCurvesRow.ColumnSpacing = 8;
        _savedCurvesRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _savedCurvesRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        _savedCurvesRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        var savedLabel = Build.Text(S.PitchCurvePresets);
        savedLabel.VerticalAlignment = VerticalAlignment.Center;
        _savedCurvesRow.Children.Add(savedLabel);
        Grid.SetColumn(_savedCurves, 1);
        _savedCurvesRow.Children.Add(_savedCurves);
        Grid.SetColumn(_deleteCurveBtn, 2);
        _savedCurvesRow.Children.Add(_deleteCurveBtn);

        _curveNameBox = new TextBox { PlaceholderText = S.PitchCurveNamePlaceholder, MaxLength = 64 };
        _saveCurveBtn = Build.Button(S.PitchCurveSave, (_, _) => SaveCurrentCurve(), style: "AccentButtonStyle");
        _saveCurveBtn.IsEnabled = false;
        _curveNameBox.TextChanged += (_, _) => _saveCurveBtn.IsEnabled = !string.IsNullOrWhiteSpace(_curveNameBox.Text);
        _curveNameBox.KeyDown += (_, e) =>
        {
            if (e.Key == Windows.System.VirtualKey.Enter && !string.IsNullOrWhiteSpace(_curveNameBox.Text))
            {
                SaveCurrentCurve();
                e.Handled = true;
            }
        };

        var saveRow = new Grid { ColumnSpacing = 8 };
        saveRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        saveRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        saveRow.Children.Add(_curveNameBox);
        Grid.SetColumn(_saveCurveBtn, 1);
        saveRow.Children.Add(_saveCurveBtn);

        _customPanel.Children.Add(customBar);
        _customPanel.Children.Add(_savedCurvesRow);
        _customPanel.Children.Add(saveRow);

        _shapingPanel.Children.Add(modeHeader);
        _shapingPanel.Children.Add(_curveCanvas);
        _shapingPanel.Children.Add(_presetRow);
        _shapingPanel.Children.Add(_customPanel);

        _learnBtn = Build.Button(S.PitchBaselineLearn, (_, _) => ToggleLearnBaseline());
        ToolTipService.SetToolTip(_learnBtn, S.PitchBaselineStartHint);
        _learnRow = new SettingRow(S.PitchBaselineDetail, control: _learnBtn);

        _advancedToggle = Build.IconButton("\uE70D", S.PitchAdvancedShow, (_, _) =>
        {
            _advancedOpen = !_advancedOpen;
            RenderVoice();
        });
        _advancedRow = new SettingRow(S.PitchAdvanced, S.PitchAdvancedDetail(S.PitchCurveOff, NumInfo.Ceiling(0), NumInfo.Ceiling(0)), _advancedToggle);
        RenderVoice();

        _apply = Build.Button(S.OutputLevelApply, (_, _) => Host.ApplyLoudness(), style: "AccentButtonStyle");
        var target = Choice(
            index => Host.SendSetting("loudness_target", LoudnessTargets[index]),
            out _setTarget);
        target.MinWidth = 160;
        _levelRow = new SettingRow(S.OutputLevel, S.OutputLevelIdle, Build.Row(_adjust, _apply, target));
        var levels = new SettingsSection(S.SectionLevels)
            .Add(Slider(S.OutputGain, Num.OutputGain))
            .Add(_levelRow)
            .Add(Slider(S.MonitorGain, Num.MonitorGain));

        _previewBanner.Add(new SettingRow(
            S.MergePreviewBannerTitle,
            S.MergePreviewBannerDetail,
            Build.Row(
                Build.Button(S.MergePreviewOpen, (_, _) => Host.ShowPage(PageKind.Merge)),
                Build.CriticalButton(S.MergePreviewStop, (_, _) => Host.Send("stop_merge_preview")))));
        Column.Children.Add(_previewBanner);
        Column.Children.Add(_models);
        Column.Children.Add(_voice);
        Column.Children.Add(levels);
        Column.Children.Add(ResetRow(S.ResetModelSettings, "general"));
    }

    void SendCurvePoints(List<double[]> points)
    {
        var arr = new JsonArray();
        foreach (var pt in points)
            arr.Add(new JsonArray(JsonValue.Create(pt[0]), JsonValue.Create(pt[1])));
        Host.SendSetting("pitch_curve_points", arr);
    }

    void SaveCurrentCurve()
    {
        string name = _curveNameBox.Text.Trim();
        if (string.IsNullOrEmpty(name) || Host.State is null) return;
        var arr = new JsonArray();
        foreach (var pt in Host.State.Settings.PitchCurvePoints)
            arr.Add(new JsonArray(JsonValue.Create(pt[0]), JsonValue.Create(pt[1])));
        _selectedCurveName = name;
        Host.Send("save_pitch_curve", new JsonObject { ["name"] = name, ["points"] = arr });
    }

    void DeleteSavedCurve()
    {
        if (string.IsNullOrEmpty(_selectedCurveName)) return;
        string name = _selectedCurveName;
        _selectedCurveName = null;
        if (_curveNameBox.Text.Trim() == name) _curveNameBox.Text = "";
        Host.Send("delete_pitch_curve", new JsonObject { ["name"] = name });
    }

    void ToggleLearnBaseline()
    {
        if (_learnStarted is not null)
        {
            _learnStarted = null;
            _learnSamples.Clear();
            _learnBtn.Content = S.PitchBaselineLearn;
            return;
        }
        if (Host.State is not { Running: true }) return;
        _learnStarted = DateTimeOffset.UtcNow;
        _learnSamples.Clear();
        _learnBtn.Content = S.PitchBaselineLearning(5);
    }

    void RenderModels(bool showCheckpoint)
    {
        if (_checkpointShown == showCheckpoint) return;
        _checkpointShown = showCheckpoint;
        _models.Clear();
        _models.Add(_modelRow);
        if (showCheckpoint) _models.Add(_checkpointRow);
        _models.Add(_modelBar);
    }

    void RenderVoice()
    {
        _voice.Clear();
        _voice.Add(_pitchRow).Add(_formantRow).Add(_lpfRow).Add(_hasIndex ? _indexRow : _noIndexRow).Add(_advancedRow);
        if (_advancedOpen)
        {
            _voice.Add(_shapingPanel);
            bool isPreset = _curveMode is "m2f" or "f2m";
            _presetRow.Visibility = isPreset ? Visibility.Visible : Visibility.Collapsed;
            _customPanel.Visibility = _curveMode == "custom" ? Visibility.Visible : Visibility.Collapsed;
            if (isPreset) _voice.Add(_strengthRow);
            if (_curveMode != "off") _voice.Add(_baselineRow).Add(_learnRow);
            _voice.Add(_floorRow).Add(_floorKeepRow).Add(_ceilingRow).Add(_keepRow).Add(_offsetRow);
        }
        ((FontIcon)_advancedToggle.Content).Glyph = _advancedOpen ? "\uE70E" : "\uE70D";
        ToolTipService.SetToolTip(_advancedToggle, _advancedOpen ? S.PitchAdvancedHide : S.PitchAdvancedShow);
    }

    SettingRow Slider(string title, Num num)
    {
        var slider = new SliderSetting(title, num, SendNum);
        _sliders.Add(slider);
        return slider.Row;
    }

    static void StyleActive(Button button, bool active)
    {
        string key = active ? "AccentButtonStyle" : "DefaultButtonStyle";
        if (Application.Current.Resources.TryGetValue(key, out object? style) && style is Style s)
            button.Style = s;
    }

    public override void Update(EngineState state)
    {
        var settings = state.Settings;
        var voices = state.Voices.Count > 0 || state.Models.Count == 0
            ? state.Voices
            : state.Models.Select(model => new Voice(model.Name, [model.Name], model.Name)).ToList();
        var selectedVoice = voices.FirstOrDefault(voice => voice.Checkpoints.Contains(settings.ModelName));
        _modelNames = voices.Select(voice => voice.Name).ToList();
        _voiceCheckpoints = voices.Select(voice => voice.Checkpoint).ToList();
        bool empty = state.Models.Count == 0;
        // The note goes under the title, where it wraps; in the control slot (sized to its content)
        // it would take its full length and run past the window's edge.
        _modelRow.Control = empty ? null : _model;
        _modelRow.Description = empty ? S.ModelsEmpty : "";
        _setModels(_modelNames, selectedVoice is null ? -1 : _modelNames.IndexOf(selectedVoice.Name));
        _checkpointNames = selectedVoice?.Checkpoints ?? [];
        var checkpoints = _checkpointNames
            .Select(name => state.Models.FirstOrDefault(model => model.Name == name))
            .ToList();
        string? newest = checkpoints.Where(model => model?.Step is not null).MaxBy(model => model!.Step)?.Name;
        _setCheckpoints(
            _checkpointNames.Zip(checkpoints, (name, model) =>
            {
                string label = model is null ? name : Library.CheckpointLabel(model);
                return name == newest ? S.CheckpointNewest(label) : label;
            }).ToList(),
            _checkpointNames.IndexOf(settings.ModelName));
        RenderModels(_checkpointNames.Count > 1);
        var selected = state.Models.FirstOrDefault(model => model.Name == settings.ModelName);
        _files.Text = selected is null ? "" : S.ModelFiles(selected.ModelFile);

        _previewBanner.Visibility = state.MergePreview is not null ? Visibility.Visible : Visibility.Collapsed;
        bool hasIndex = state.MergePreview is { } preview ? preview.HasIndex : (selected?.HasIndex ?? false);
        bool needsVoiceRender = false;
        if (hasIndex != _hasIndex)
        {
            _hasIndex = hasIndex;
            needsVoiceRender = true;
        }
        if (settings.PitchCurveMode != _curveMode)
        {
            _curveMode = settings.PitchCurveMode;
            needsVoiceRender = true;
        }
        if (needsVoiceRender) RenderVoice();

        _updatingLpf = true;
        _lpf.IsOn = settings.OutputLpf;
        _updatingLpf = false;

        foreach (var slider in _sliders) slider.Update(slider.Num.Get(settings));
        foreach (var (id, btn) in _modeButtons) StyleActive(btn, id == settings.PitchCurveMode);
        foreach (var (val, btn) in _presetButtons) StyleActive(btn, Math.Abs(settings.PitchCurveStrength - val) < 0.04);

        string curveLabel = settings.PitchCurveMode switch
        {
            "m2f" => S.PitchCurveM2f,
            "f2m" => S.PitchCurveF2m,
            "custom" => S.PitchCurveCustom,
            _ => S.PitchCurveOff,
        };
        _advancedRow.Description = S.PitchAdvancedDetail(
            curveLabel,
            NumInfo.Ceiling(settings.PitchFloorHz),
            NumInfo.Ceiling(settings.PitchCeilingHz));

        _learnBtn.IsEnabled = state.Running || _learnStarted is not null;
        _savedCurvesMap = state.PitchCurves;
        _savedCurveNames = state.PitchCurves.Keys.OrderBy(n => n, StringComparer.OrdinalIgnoreCase).ToList();
        _savedCurvesRow.Visibility = _savedCurveNames.Count > 0 ? Visibility.Visible : Visibility.Collapsed;
        int selectedCurveIdx = _selectedCurveName is null ? -1 : _savedCurveNames.IndexOf(_selectedCurveName);
        if (selectedCurveIdx < 0) _selectedCurveName = null;
        _setSavedCurves(_savedCurveNames, selectedCurveIdx);
        _deleteCurveBtn.IsEnabled = selectedCurveIdx >= 0;

        _curveCanvas.UpdateState(
            settings.PitchCurveMode, settings.PitchCurveStrength, settings.PitchBaselineHz,
            settings.Pitch, settings.PitchOffsetHz,
            settings.PitchFloorHz, settings.PitchFloorKeep,
            settings.PitchCeilingHz, settings.PitchCeilingKeep,
            settings.PitchCurvePoints);

        _setTarget([S.LoudnessTargetVoiceChat, S.LoudnessTargetStreaming], Array.IndexOf(LoudnessTargets, settings.LoudnessTarget));
        UpdateMeters(state, Host.Meters);
    }

    public override void UpdateMeters(EngineState state, Meters meters)
    {
        var reading = state.Running ? meters.Loudness : null;
        _levelRow.Description = Describe(reading);
        bool canApply = reading is { Verdict: not null } && reading.AdjustDb != 0;
        _adjust.Text = canApply ? $"{reading!.AdjustDb.ToString("+0.0;-0.0", Invariant)} dB" : "";
        _adjust.Visibility = canApply ? Visibility.Visible : Visibility.Collapsed;
        _apply.Visibility = canApply ? Visibility.Visible : Visibility.Collapsed;

        double inHz = state.Running ? meters.InputPitchHz : 0;
        double outHz = state.Running ? meters.OutputPitchHz : 0;
        _curveCanvas.UpdateLivePitch(inHz, outHz);

        if (_learnStarted is DateTimeOffset started)
        {
            if (inHz >= 50 && inHz <= 500) _learnSamples.Add(inHz);
            double elapsed = (DateTimeOffset.UtcNow - started).TotalSeconds;
            if (elapsed >= 5.0)
            {
                _learnStarted = null;
                _learnBtn.Content = S.PitchBaselineLearn;
                if (_learnSamples.Count > 0)
                {
                    _learnSamples.Sort();
                    double median = Math.Clamp(Math.Round(_learnSamples[_learnSamples.Count / 2]), 50, 500);
                    Host.SendSetting("pitch_baseline_hz", median);
                }
                _learnSamples.Clear();
            }
            else
            {
                _learnBtn.Content = S.PitchBaselineLearning(Math.Max(1, (int)Math.Ceiling(5.0 - elapsed)));
            }
        }
    }

    static string Describe(Loudness? reading)
    {
        if (reading is null) return S.OutputLevelIdle;
        if (reading.Lufs is not double lufs) return S.OutputLevelListening;
        string level = lufs.ToString("0.0", Invariant);
        if (reading.Verdict is not string verdict)
            return S.OutputLevelMeasuring(level, reading.SpeechSeconds.ToString("0", Invariant));
        string text = verdict switch
        {
            "quiet" when reading.AdjustDb > 0 => S.OutputLevelQuiet,
            "quiet" => S.OutputLevelQuietPeaky,
            "loud" when reading.OverPercent > 1 => S.OutputLevelSquashed,
            "loud" => S.OutputLevelLoud,
            _ => S.OutputLevelGood,
        };
        return S.OutputLevelReading(level, reading.TargetLufs.ToString("0", Invariant), text);
    }
}
