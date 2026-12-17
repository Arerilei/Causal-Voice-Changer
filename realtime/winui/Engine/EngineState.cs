// Engine messages and state (docs/engine-protocol.md), parsed leniently: unknown fields are
// ignored and missing optional ones take defaults, so an engine a little newer still works.

using System.Text.Json.Nodes;
using CausalVC.Realtime.Ui;

namespace CausalVC.Realtime.Engine;

public abstract record EngineEvent
{
    /// Connected; commands can be sent.
    public sealed record Connected : EngineEvent;
    /// The connection dropped or the engine could not be started.
    public sealed record Disconnected(string Reason) : EngineEvent;
    /// Sent once per connection; State is null while the engine starts.
    public sealed record Hello(EngineState? State, string? InitError, UpdateInfo? Update) : EngineEvent;
    /// The updater's state changed (causalvc/update.py).
    public sealed record UpdateChanged(UpdateInfo Info) : EngineEvent;
    public sealed record Ready(EngineState State) : EngineEvent;
    public sealed record Fatal(string Message) : EngineEvent;
    public sealed record StateChanged(EngineState State) : EngineEvent;
    public sealed record MetersChanged(Meters Meters) : EngineEvent;
    public sealed record Status(string Code, JsonObject Data) : EngineEvent;
    public sealed record Error(ErrorInfo Info) : EngineEvent;
    public sealed record Log(string Text) : EngineEvent;
    /// Failure is set when the command failed (named so it does not clash with the Error event).
    public sealed record Response(long Id, JsonNode? Result, ErrorInfo? Failure) : EngineEvent;

    public static EngineEvent? Parse(string line)
    {
        if (JsonNode.Parse(line) is not JsonObject message) return null;
        if (message["id"] is JsonValue idValue && idValue.TryGetValue(out long id) && message.ContainsKey("ok"))
        {
            bool ok = message["ok"]?.GetValue<bool>() ?? false;
            return ok
                ? new Response(id, message["result"], null)
                : new Response(id, null, ErrorInfo.From(message["error"] as JsonObject));
        }
        var name = message["event"]?.GetValue<string>();
        var data = message["data"];
        return name switch
        {
            "hello" => new Hello(
                data?["state"] is JsonObject state ? EngineState.From(state) : null,
                data?["init_error"]?.GetValue<string>(),
                data?["update"] is JsonObject update ? UpdateInfo.From(update) : null),
            "update" when data is JsonObject update => new UpdateChanged(UpdateInfo.From(update)),
            "ready" when data is JsonObject state => new Ready(EngineState.From(state)),
            "state" when data is JsonObject state => new StateChanged(EngineState.From(state)),
            "fatal" => new Fatal(data?["message"]?.GetValue<string>() ?? "The engine could not start."),
            "meters" when data is JsonObject meters => new MetersChanged(Meters.From(meters)),
            "status" when data is JsonObject status => new Status(status.Str("code"), status),
            "error" when data is JsonObject error => new Error(ErrorInfo.From(error)),
            "log" => new Log(data?["text"]?.GetValue<string>() ?? ""),
            _ => null,
        };
    }
}

public sealed record ErrorInfo(string Code, string Message, JsonObject Details)
{
    public static ErrorInfo From(JsonObject? error) => new(
        error?.Str("code") ?? "internal_error",
        error?.Str("message") ?? "",
        error?["details"] as JsonObject ?? new JsonObject());
}

public sealed class EngineState
{
    public bool Running;
    public string Function = "vc";
    public Settings Settings = new();
    public List<Model> Models = [];
    /// Each voice once, with its checkpoints (models); empty from an older engine.
    public List<Voice> Voices = [];
    /// Saved custom pitch curve presets: name -> [[in_st, out_st], ...].
    public Dictionary<string, List<double[]>> PitchCurves = [];
    public List<string> Inputs = [];
    public List<string> Outputs = [];
    /// The same devices with their driver, name and channels, for the grouped device pickers.
    public List<Device> InputDevices = [];
    public List<Device> OutputDevices = [];
    public List<Gpu> Gpus = [];
    public int? SampleRate;
    public long? DelayMs;
    public bool Recording;
    public string? FilePath;
    public double? FileDuration;
    public bool FilePlaying;
    public bool Ffmpeg;
    public bool RnNoise;
    /// Hushwire's model: "ready", "needs_download", "downloading", "failed" or "unavailable".
    public string Hushwire = "";
    /// The ASIO device in the selected route, or null when none is ASIO.
    public AsioInfo? Asio;
    /// The voice being updated in the background (update_voice), if any.
    public string? VoiceUpdate;
    /// Active live merge preview, if any.
    public MergePreview? MergePreview;

    public static EngineState From(JsonObject json)
    {
        var devices = json["devices"] as JsonObject;
        var file = json["file"] as JsonObject;
        return new EngineState
        {
            Running = json.Bool("running"),
            Function = json.Str("function", "vc"),
            Settings = Settings.From(json["settings"] as JsonObject ?? new JsonObject()),
            Models = (json["models"] as JsonArray ?? []).OfType<JsonObject>().Select(Model.From).ToList(),
            Voices = (json["voices"] as JsonArray ?? []).OfType<JsonObject>().Select(Voice.From).ToList(),
            PitchCurves = ParsePitchCurves(json["pitch_curves"] as JsonObject),
            Inputs = Labels(devices?["inputs"]),
            Outputs = Labels(devices?["outputs"]),
            InputDevices = Devices(devices?["inputs"]),
            OutputDevices = Devices(devices?["outputs"]),
            Gpus = (json["gpus"] as JsonArray ?? []).OfType<JsonObject>()
                .Select(gpu => new Gpu(gpu.Str("id"), gpu.StrOrNull("label"))).ToList(),
            SampleRate = json.IntOrNull("samplerate"),
            DelayMs = json.LongOrNull("delay_ms"),
            Recording = json.Bool("recording"),
            FilePath = file?.StrOrNull("path"),
            FileDuration = file?.DoubleOrNull("duration"),
            FilePlaying = file?.Bool("playing") ?? false,
            Ffmpeg = json.Bool("ffmpeg"),
            RnNoise = json.Bool("rnnoise"),
            Hushwire = json.Str("hushwire"),
            Asio = json["asio"] is JsonObject asio ? AsioInfo.From(asio) : null,
            VoiceUpdate = json.StrOrNull("voice_update"),
            MergePreview = json["merge_preview"] is JsonObject preview ? MergePreview.From(preview) : null,
        };
    }

    public bool IsInMergePreview(string name) =>
        MergePreview?.Voices.Any(v => v.Name == name) == true;

    /// The voice the selected model belongs to.
    public Voice? SelectedVoice => Voices.FirstOrDefault(voice => voice.Checkpoints.Contains(Settings.ModelName));

    static List<string> Labels(JsonNode? list) =>
        (list as JsonArray ?? []).OfType<JsonObject>().Select(device => device.Str("label")).ToList();

    static List<Device> Devices(JsonNode? list) =>
        (list as JsonArray ?? []).OfType<JsonObject>().Select(Device.From).ToList();

    static Dictionary<string, List<double[]>> ParsePitchCurves(JsonObject? obj)
    {
        var result = new Dictionary<string, List<double[]>>();
        if (obj is null) return result;
        foreach (var (name, node) in obj)
        {
            if (string.IsNullOrWhiteSpace(name)) continue;
            var pts = Settings.ParseCurvePoints(node);
            if (pts.Count >= 2) result[name] = pts;
        }
        return result;
    }
}

public sealed record MergePreviewVoice(string Name, double Strength);

public sealed record MergePreview(List<MergePreviewVoice> Voices, bool HasIndex, bool ActiveIndex)
{
    public static MergePreview From(JsonObject json) => new(
        (json["voices"] as JsonArray ?? [])
            .OfType<JsonObject>()
            .Select(item => new MergePreviewVoice(item.Str("name"), item.DoubleOrNull("strength") ?? 0))
            .ToList(),
        json.Bool("has_index"),
        json.Bool("active_index"));
}

/// One device the engine offers (a channel pair or channel of an ASIO device is one each):
/// Label is what settings name; Api the driver ("WASAPI", "ASIO"); Channels the 1-based channels
/// picked on the device, empty for a WASAPI device.
public sealed record Device(string Label, string Api, string Name, IReadOnlyList<int> Channels)
{
    public static Device From(JsonObject json)
    {
        string label = json.Str("label");
        var channels = (json["channels"] as JsonArray ?? []).OfType<JsonValue>()
            .Select(value => value.TryGetValue(out int channel) ? channel : 0).Where(channel => channel > 0).ToList();
        // An older engine sends the label alone: "[WASAPI] Speakers (Realtek)".
        string api = json.StrOrNull("api") ?? ApiOf(label);
        string name = json.StrOrNull("name") ?? NameOf(label);
        return new Device(label, api, name, channels);
    }

    /// "[ASIO] Focusrite USB ASIO — 1 / 2" -> "ASIO".
    public static string ApiOf(string label)
    {
        int end = label.IndexOf("] ", StringComparison.Ordinal);
        return label.StartsWith('[') && end > 0 ? label[1..end] : "";
    }

    /// "[ASIO] Focusrite USB ASIO — 1 / 2" -> "Focusrite USB ASIO".
    public static string NameOf(string label)
    {
        int end = label.IndexOf("] ", StringComparison.Ordinal);
        string rest = label.StartsWith('[') && end > 0 ? label[(end + 2)..] : label;
        int dash = rest.LastIndexOf(" — ", StringComparison.Ordinal);
        return dash > 0 ? rest[..dash] : rest;
    }
}

/// What the ASIO driver accepts (null when it could not be asked) and the
/// buffer it is delivering while running, in samples.
public sealed record AsioInfo(AsioSizes? Sizes, int? InUse)
{
    public static AsioInfo From(JsonObject json) => new(
        json["sizes"] is JsonObject sizes
            ? new AsioSizes(sizes.IntOrNull("min") ?? 0, sizes.IntOrNull("max") ?? 0,
                sizes.IntOrNull("preferred") ?? 0, sizes.IntOrNull("granularity") ?? 0)
            : null,
        json.IntOrNull("in_use"));
}

/// Granularity 0: only min, max or the preferred size; -1: powers of two.
public sealed record AsioSizes(int Min, int Max, int Preferred, int Granularity)
{
    public bool Fixed => Min == Max;
}

public sealed class Settings
{
    public string ModelName = "";
    public string Gpu = "auto";
    public string InputSource = "microphone";
    public string InputDevice = "";
    public string OutputDevice = "";
    public string? MonitorDevice;
    /// The monitor is silenced without closing its device (the monitor shortcut flips this).
    public bool MonitorMuted;
    /// The monitor shortcut, such as "Ctrl+Alt+M" (Ui/Hotkey.cs); empty for none.
    public string MonitorHotkey = "";
    public double BlockTime = 0.1;
    /// Samples; 0 keeps the driver's own setting.
    public int AsioBuffer;
    public bool InputDenoise;
    public string InputDenoiseMethod = "hushwire";
    /// Hushwire's model: "c10" (lightest) to "c100" (most thorough).
    public string HushwireModel = "c20";
    /// Replay each block's recorded GPU work (a CUDA graph) instead of launching it piece by piece.
    public bool CudaGraphs = true;
    /// Stretch sudden mid-word treble in the converted voice (5 ms of look-ahead).
    public bool SoftenTreble;
    public string LoudnessTarget = "voice_chat";
    public string RecordingFolder = "";
    public string RecordingMode = "separate";
    public double FileInputVolume = 1;
    public double PitchBaselineHz = 120;
    public double InputGainDb;
    public double OutputGainDb;
    public double MonitorGainDb;
    public double NoiseGateDb = -60;
    public double Pitch;
    public double FormantShift;
    public double PitchOffsetHz;
    public double PitchFloorHz;
    public double PitchFloorKeep = 0.25;
    public double PitchCeilingHz;
    public double PitchCeilingKeep = 0.25;
    public string PitchCurveMode = "off";
    public double PitchCurveStrength = 0.35;
    public List<double[]> PitchCurvePoints = DefaultCurvePoints();
    public bool OutputLpf = true;
    public double IndexRate;
    public bool VowelSmoothing;
    public bool CreakRepair;

    public static List<double[]> DefaultCurvePoints() =>
    [
        [-12, -12], [-6, -6], [0, 0], [6, 6], [12, 12],
    ];

    public static List<double[]> ParseCurvePoints(JsonNode? node)
    {
        if (node is not JsonArray arr || arr.Count < 2) return DefaultCurvePoints();
        var pts = new List<double[]>();
        foreach (var item in arr)
        {
            if (item is JsonArray pair && pair.Count == 2
                && pair[0] is JsonValue vx && vx.TryGetValue(out double x) && double.IsFinite(x)
                && pair[1] is JsonValue vy && vy.TryGetValue(out double y) && double.IsFinite(y))
            {
                pts.Add([x, y]);
            }
        }
        return pts.Count >= 2 ? pts : DefaultCurvePoints();
    }

    public static Settings From(JsonObject json) => new()
    {
        ModelName = json.Str("model_name"),
        Gpu = json.Str("gpu", "auto"),
        InputSource = json.Str("input_source", "microphone"),
        InputDevice = json.Str("input_device"),
        OutputDevice = json.Str("output_device"),
        MonitorDevice = json.StrOrNull("monitor_device"),
        MonitorMuted = json.Bool("monitor_muted"),
        MonitorHotkey = json.Str("monitor_hotkey"),
        BlockTime = json.DoubleOrNull("block_time") ?? 0.1,
        AsioBuffer = json.IntOrNull("asio_buffer") ?? 0,
        InputDenoise = json.Bool("input_denoise"),
        InputDenoiseMethod = json.Str("input_denoise_method", "hushwire"),
        HushwireModel = json.Str("hushwire_model", "c20"),
        CudaGraphs = json.BoolOr("cuda_graphs", true),
        SoftenTreble = json.Bool("soften_treble"),
        LoudnessTarget = json.Str("loudness_target", "voice_chat"),
        RecordingFolder = json.Str("recording_folder"),
        RecordingMode = json.Str("recording_mode", "separate"),
        FileInputVolume = json.DoubleOrNull("file_input_volume") ?? 1,
        PitchBaselineHz = json.DoubleOrNull("pitch_baseline_hz") ?? 120,
        InputGainDb = json.DoubleOrNull("input_gain_db") ?? 0,
        OutputGainDb = json.DoubleOrNull("output_gain_db") ?? 0,
        MonitorGainDb = json.DoubleOrNull("monitor_gain_db") ?? 0,
        NoiseGateDb = json.DoubleOrNull("noise_gate_db") ?? -60,
        Pitch = json.DoubleOrNull("pitch") ?? 0,
        FormantShift = json.DoubleOrNull("formant_shift") ?? 0,
        PitchOffsetHz = json.DoubleOrNull("pitch_offset_hz") ?? 0,
        PitchFloorHz = json.DoubleOrNull("pitch_floor_hz") ?? 0,
        PitchFloorKeep = json.DoubleOrNull("pitch_floor_keep") ?? 0.25,
        PitchCeilingHz = json.DoubleOrNull("pitch_ceiling_hz") ?? 0,
        PitchCeilingKeep = json.DoubleOrNull("pitch_ceiling_keep") ?? 0.25,
        PitchCurveMode = json.Str("pitch_curve_mode", "off"),
        PitchCurveStrength = json.DoubleOrNull("pitch_curve_strength") ?? 0.35,
        PitchCurvePoints = ParseCurvePoints(json["pitch_curve_points"]),
        OutputLpf = json.BoolOr("output_lpf", true),
        IndexRate = json.DoubleOrNull("index_rate") ?? 0,
        VowelSmoothing = json.BoolOr("vowel_smoothing", true),
        CreakRepair = json.BoolOr("creak_repair", true),
    };
}

/// MergeFamily: voices with the same value can be merged together; null when this one cannot be.
/// Voice: the voice this model is a checkpoint of (empty from an older engine); Step: the
/// training step in its name (Kira-1000s: 1000), or null. HasIndex: the voice's file carries an
/// index, for the Index slider.
/// Upgrade: what an update or a rebuild would bring it (none from an older engine).
public sealed record Model(string Name, string ModelFile, long SizeBytes, long Modified, string? MergeFamily = null,
    string Voice = "", long? Step = null, bool HasIndex = false, string Folder = "", Upgrade? Upgrade = null)
{
    public static Model From(JsonObject json) => new(
        json.Str("name"), json.Str("model_file"), json.LongOrNull("size_bytes") ?? 0, json.LongOrNull("modified") ?? 0,
        json.StrOrNull("merge_family"), json.Str("voice"), json.LongOrNull("step"), json.Bool("has_index"),
        json.Str("folder"), json["upgrade"] is JsonObject upgrade ? Upgrade.From(upgrade) : null);
}

/// What an update or a rebuild would bring a voice file (causalvc.upgrades). Level: "none", "update" (in
/// place, about a minute) or "rebuild" (in the trainer). Tracked: the file records how it was built.
/// CanUpdate: it has an update to make. Dismissed: the user hid what is listed now.
/// Seen: the user acknowledged the Library's banner (the badge stays, but no longer calls for attention).
/// Recordings: the voice's training audio is on this machine (else the update estimates from the voice itself).
public sealed record Upgrade(string Level, bool Tracked, List<UpgradeItem> Items, bool CanUpdate, bool Dismissed, bool Seen = false,
    bool Recordings = false)
{
    public static Upgrade From(JsonObject json) => new(
        json.Str("level", "none"), json.Bool("tracked"),
        (json["items"] as JsonArray ?? []).OfType<JsonObject>()
            .Select(item => new UpgradeItem(item.Str("kind"), item.Str("en"))).ToList(),
        json.Bool("can_update"), json.Bool("dismissed"), json.Bool("seen"), json.Bool("recordings"));

    /// Worth showing: something is listed and the user hasn't dismissed it.
    public bool Shows => Level != "none" && Items.Count > 0 && !Dismissed;

    /// Calls for attention: the Library's banner and its navigation count.
    public bool Calls => Shows && !Seen;

    public bool Has(string kind) => Items.Any(item => item.Kind == kind);
}

/// Kind: "update" or "rebuild"; Text: the improvement in plain words.
public sealed record UpgradeItem(string Kind, string Text);

/// A voice and its checkpoints (model names, oldest step first), which share its settings;
/// Checkpoint is the one picking the voice loads: the one picked last, else the newest.
public sealed record Voice(string Name, List<string> Checkpoints, string Checkpoint)
{
    public static Voice From(JsonObject json) => new(
        json.Str("name"),
        (json["checkpoints"] as JsonArray ?? []).OfType<JsonValue>()
            .Select(value => value.TryGetValue(out string? name) ? name : null).OfType<string>().ToList(),
        json.Str("checkpoint"));
}

public sealed record Gpu(string Id, string? Label);

public sealed record Loudness(
    double? Lufs, double TargetLufs, double SpeechSeconds, double OverPercent, string? Verdict, double AdjustDb)
{
    public static Loudness From(JsonObject json) => new(
        json.DoubleOrNull("lufs"),
        json.DoubleOrNull("target_lufs") ?? 0,
        json.DoubleOrNull("speech_seconds") ?? 0,
        json.DoubleOrNull("over_percent") ?? 0,
        json.StrOrNull("verdict"),
        json.DoubleOrNull("adjust_db") ?? 0);
}

public sealed record Meters(
    double Input, double Output, double Monitor, double? InferMs, double? QueuedMs,
    double? RecordingSeconds, double? FilePosition, Loudness? Loudness,
    double InputPitchHz = 0, double OutputPitchHz = 0)
{
    public static readonly Meters Empty = new(0, 0, 0, null, null, null, null, null);

    public static Meters From(JsonObject json) => new(
        json.DoubleOrNull("input") ?? 0,
        json.DoubleOrNull("output") ?? 0,
        json.DoubleOrNull("monitor") ?? 0,
        json.DoubleOrNull("infer_ms"),
        json.DoubleOrNull("queued_ms"),
        json.DoubleOrNull("recording_seconds"),
        json.DoubleOrNull("file_position"),
        json["loudness"] is JsonObject loudness ? Loudness.From(loudness) : null,
        json.DoubleOrNull("input_pitch_hz") ?? 0,
        json.DoubleOrNull("output_pitch_hz") ?? 0);
}

/// Lenient accessors: a missing, null or mistyped field gives the default.
static class JsonAccess
{
    public static string Str(this JsonObject json, string key, string fallback = "") => json.StrOrNull(key) ?? fallback;

    public static string? StrOrNull(this JsonObject json, string key) =>
        json[key] is JsonValue value && value.TryGetValue(out string? text) ? text : null;

    public static bool Bool(this JsonObject json, string key) =>
        json[key] is JsonValue value && value.TryGetValue(out bool flag) && flag;

    public static bool BoolOr(this JsonObject json, string key, bool fallback) =>
        json[key] is JsonValue value && value.TryGetValue(out bool flag) ? flag : fallback;

    public static double? DoubleOrNull(this JsonObject json, string key) =>
        json[key] is JsonValue value && value.TryGetValue(out double number) ? number : null;

    public static long? LongOrNull(this JsonObject json, string key)
    {
        if (json[key] is not JsonValue value) return null;
        if (value.TryGetValue(out long whole)) return whole;
        return value.TryGetValue(out double number) ? (long)Math.Round(number) : null;
    }

    public static int? IntOrNull(this JsonObject json, string key) => (int?)json.LongOrNull(key);
}
