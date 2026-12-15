// Numeric settings edited with sliders, as in ../ui/src/app.rs (Num).

using System.Globalization;
using CausalVC.Realtime.Engine;

namespace CausalVC.Realtime.Ui;

public enum Num { InputGain, OutputGain, MonitorGain, NoiseGate, Pitch, FormantShift, PitchOffset, PitchFloor, PitchFloorKeep, PitchCeiling, PitchCeilingKeep, PitchBaseline, PitchCurveStrength, IndexRate, BlockTime, FileVolume }

public static class NumInfo
{
    static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

    public static string Key(this Num num) => num switch
    {
        Num.InputGain => "input_gain_db",
        Num.OutputGain => "output_gain_db",
        Num.MonitorGain => "monitor_gain_db",
        Num.NoiseGate => "noise_gate_db",
        Num.Pitch => "pitch",
        Num.FormantShift => "formant_shift",
        Num.PitchOffset => "pitch_offset_hz",
        Num.PitchFloor => "pitch_floor_hz",
        Num.PitchFloorKeep => "pitch_floor_keep",
        Num.PitchCeiling => "pitch_ceiling_hz",
        Num.PitchCeilingKeep => "pitch_ceiling_keep",
        Num.PitchBaseline => "pitch_baseline_hz",
        Num.PitchCurveStrength => "pitch_curve_strength",
        Num.IndexRate => "index_rate",
        Num.BlockTime => "block_time",
        _ => "file_input_volume",
    };

    /// Slider range and step.
    public static (double Min, double Max, double Step) Range(this Num num) => num switch
    {
        Num.InputGain or Num.OutputGain or Num.MonitorGain => (-24, 24, 0.5),
        Num.NoiseGate => (-60, 0, 1),
        // 0.1-semitone steps allow fine tuning such as +11.5.
        Num.Pitch => (-24, 24, 0.1),
        // Output formant shift in semitones (settings.py FORMANT_SHIFT_LIMIT).
        Num.FormantShift => (-4, 4, 0.1),
        // Hz either way, as far as the engine allows (settings.py PITCH_OFFSET_LIMIT).
        Num.PitchOffset => (-300, 300, 1),
        // 0 is no floor/ceiling (settings.py PITCH_FLOOR_LIMIT / PITCH_CEILING_LIMIT).
        Num.PitchFloor => (0, 500, 5),
        Num.PitchFloorKeep => (0, 1, 0.01),
        Num.PitchCeiling => (0, 1000, 5),
        Num.PitchCeilingKeep => (0, 1, 0.01),
        Num.PitchBaseline => (50, 500, 1),
        Num.PitchCurveStrength => (0, 1, 0.05),
        Num.IndexRate => (0, 1, 0.05),
        // Whole 10 ms frames; delay is the model's 50 ms plus one block. Stored in seconds, shown in ms.
        Num.BlockTime => (0.01, 0.5, 0.01),
        _ => (0, 1, 0.01),
    };

    /// Changing these stops a running stream, so they are sent once the slider settles.
    public static bool NeedsRestart(this Num num) => num == Num.BlockTime;

    public static double Get(this Num num, Settings settings) => num switch
    {
        Num.InputGain => settings.InputGainDb,
        Num.OutputGain => settings.OutputGainDb,
        Num.MonitorGain => settings.MonitorGainDb,
        Num.NoiseGate => settings.NoiseGateDb,
        Num.Pitch => settings.Pitch,
        Num.FormantShift => settings.FormantShift,
        Num.PitchOffset => settings.PitchOffsetHz,
        Num.PitchFloor => settings.PitchFloorHz,
        Num.PitchFloorKeep => settings.PitchFloorKeep,
        Num.PitchCeiling => settings.PitchCeilingHz,
        Num.PitchCeilingKeep => settings.PitchCeilingKeep,
        Num.PitchBaseline => settings.PitchBaselineHz,
        Num.PitchCurveStrength => settings.PitchCurveStrength,
        Num.IndexRate => settings.IndexRate,
        Num.BlockTime => settings.BlockTime,
        _ => settings.FileInputVolume,
    };

    public static void Set(this Num num, Settings settings, double value)
    {
        switch (num)
        {
            case Num.InputGain: settings.InputGainDb = value; break;
            case Num.OutputGain: settings.OutputGainDb = value; break;
            case Num.MonitorGain: settings.MonitorGainDb = value; break;
            case Num.NoiseGate: settings.NoiseGateDb = value; break;
            case Num.Pitch: settings.Pitch = value; break;
            case Num.FormantShift: settings.FormantShift = value; break;
            case Num.PitchOffset: settings.PitchOffsetHz = value; break;
            case Num.PitchFloor: settings.PitchFloorHz = value; break;
            case Num.PitchFloorKeep: settings.PitchFloorKeep = value; break;
            case Num.PitchCeiling: settings.PitchCeilingHz = value; break;
            case Num.PitchCeilingKeep: settings.PitchCeilingKeep = value; break;
            case Num.PitchBaseline: settings.PitchBaselineHz = value; break;
            case Num.PitchCurveStrength: settings.PitchCurveStrength = value; break;
            case Num.IndexRate: settings.IndexRate = value; break;
            case Num.BlockTime: settings.BlockTime = value; break;
            default: settings.FileInputVolume = value; break;
        }
    }

    /// The value as shown beside its slider.
    public static string Format(this Num num, double value) => num switch
    {
        Num.Pitch or Num.FormantShift => value.ToString("+0.0;-0.0;0.0", Invariant),
        Num.PitchOffset => Hertz(value),
        Num.PitchFloor or Num.PitchCeiling => Ceiling(value),
        Num.PitchBaseline => $"{value.ToString("0", Invariant)} Hz",
        Num.NoiseGate => value <= -60 ? S.Off : $"{value.ToString("0", Invariant)} dB",
        Num.BlockTime => $"{(value * 1000).ToString("0", Invariant)} ms",
        Num.IndexRate when value <= 0 => S.Off,
        Num.FileVolume or Num.PitchFloorKeep or Num.PitchCeilingKeep or Num.PitchCurveStrength or Num.IndexRate => $"{(value * 100).ToString("0", Invariant)}%",
        _ => $"{value.ToString("+0.0;-0.0;0.0", Invariant)} dB",
    };

    public static string Hertz(double value) => $"{value.ToString("+0;-0;0", Invariant)} Hz";

    public static string Ceiling(double value) => value <= 0 ? S.Off : $"{value.ToString("0", Invariant)} Hz";

    /// Shown and typed in percent, stored as 0-1.
    static bool IsPercent(this Num num) => num is Num.FileVolume or Num.PitchFloorKeep or Num.PitchCeilingKeep or Num.PitchCurveStrength or Num.IndexRate;

    /// Shown and typed in milliseconds, stored in seconds.
    static bool IsMillis(this Num num) => num is Num.BlockTime;

    /// The value as plain text for the edit field (no unit or sign padding).
    public static string EditText(this Num num, double value)
    {
        double shown = num.IsPercent() ? value * 100 : num.IsMillis() ? value * 1000 : value;
        return Math.Round(shown, 3).ToString("0.###", Invariant);
    }

    /// Parse a typed value: units, a leading +, and a decimal comma are accepted, "off" means
    /// -60 dB for the noise gate, and the file volume is typed in percent. The result is
    /// clamped to the slider's range.
    public static double? Parse(this Num num, string text)
    {
        var (min, max, _) = num.Range();
        text = text.Trim().ToLowerInvariant();
        if ((num is Num.NoiseGate or Num.PitchFloor or Num.PitchCeiling or Num.IndexRate) && (text == "off" || text == S.Off.ToLowerInvariant())) return min;
        // A block size is typed in ms; "0.02s" (seconds, as it used to be shown) still works.
        bool typedSeconds = num.IsMillis() && text.EndsWith('s') && !text.EndsWith("ms");
        if (text.EndsWith("ms")) text = text[..^2];
        text = text.TrimEnd('%', 's');
        if (text.EndsWith("db") || text.EndsWith("hz")) text = text[..^2];
        text = text.Trim().TrimStart('+').Replace(',', '.');
        if (!double.TryParse(text, NumberStyles.Float, Invariant, out double value) || !double.IsFinite(value))
            return null;
        if (num.IsPercent()) value /= 100;
        else if (num.IsMillis() && !typedSeconds) value /= 1000;
        return Math.Clamp(value, min, max);
    }

    public static string? Description(this Num num) => num switch
    {
        Num.Pitch => S.PitchDetail,
        Num.FormantShift => S.FormantShiftDetail,
        Num.PitchOffset => S.PitchOffsetDetail,
        Num.PitchFloor => S.PitchFloorDetail,
        Num.PitchFloorKeep => S.PitchFloorKeepDetail,
        Num.PitchCeiling => S.PitchCeilingDetail,
        Num.PitchCeilingKeep => S.PitchCeilingKeepDetail,
        Num.PitchBaseline => S.PitchBaselineDetail,
        Num.PitchCurveStrength => S.PitchCurveStrengthDetail,
        Num.IndexRate => S.IndexRateDetail,
        Num.InputGain => S.InputGainDetail,
        Num.OutputGain => S.OutputGainDetail,
        Num.MonitorGain => S.MonitorGainDetail,
        Num.NoiseGate => S.NoiseGateDetail,
        Num.BlockTime => S.ChunkDetail,
        _ => S.FileVolumeDetail,
    };
}
