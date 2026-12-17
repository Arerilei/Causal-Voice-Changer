// English text, from the Linux front end's ../ui/i18n/en/*.ftl (same wording, so both
// front ends read alike). Windows-specific lines are marked.

namespace CausalVC.Realtime.Ui;

static class S
{
    public const string AppTitle = "CausalVC Realtime";

    // Drag and drop
    public const string DropTitle = "Drop to add voices";
    // Windows only: what Explorer hands over for a file inside a .zip, or from a browser or chat app.
    public const string DropNotAFile = "That isn't a file on disk yet. Extract or save the .cvc to a folder first (it may be inside a .zip), then drop it from there, or use Add voice in the Library.";
    public const string DropDetail = "Drop .cvc voice files to add them to your library.";
    public static string ModelImported(string names) => $"Added model: {names}";

    // Typed values
    public const string ValueClickToType = "Click to type a value";
    public const string ValueInvalid = "Enter a number";

    // Navigation
    public const string PageModel = "Model";
    public const string PageLibrary = "Library";
    public const string PageMerge = "Merge";
    public const string PageAudio = "Audio";
    public const string PagePerformance = "Performance";
    public const string PageRecording = "Recording";
    public const string PageLog = "Log";
    public const string PageAbout = "About";

    // Engine connection
    public const string EngineStarting = "Starting the engine…";
    public const string EngineStartingDetail = "Loading PyTorch, models, and audio devices.";
    public const string EngineUnavailable = "The engine is not available";
    public const string EngineRetrying = "Retrying automatically.";

    // Model page
    public const string SectionModels = "Models";
    public const string Model = "Model";
    public const string LibraryAdd = "Add voice…";
    public const string ModelsEmpty = "No voices yet. Train one in CausalVC Trainer, click Add voice in the Library, or drop a .cvc file here.";
    public static string ModelFiles(string model) => $"Voice file: {model}";
    public const string Checkpoint = "Checkpoint";
    public const string CheckpointDescription = "Saved during training; all checkpoints share this voice's settings.";
    public static string CheckpointStep(long step) => $"{step} steps";
    public static string CheckpointNewest(string label) => $"{label} (newest)";
    public const string Reload = "Reload";
    public const string SectionVoice = "Voice";
    public const string Pitch = "Pitch (semitones)";
    public const string PitchDetail = "How far to shift your voice: +12 is one octave up.";
    public const string FormantShift = "Formant (semitones)";
    public const string FormantShiftDetail = "Shifts voice tone/resonance without changing pitch—higher sounds brighter, lower sounds deeper. Adds 5 ms delay when active.";
    public const string PitchAdvanced = "Pitch shaping";
    public static string PitchAdvancedDetail(string curve, string floor, string ceiling) => $"Curve: {curve} · floor: {floor} · ceiling: {ceiling}";
    public const string PitchAdvancedShow = "Show";
    public const string PitchAdvancedHide = "Hide";
    public const string PitchCurveMode = "Pitch curve";
    public const string PitchCurveOff = "Off";
    public const string PitchCurveM2f = "M2F";
    public const string PitchCurveF2m = "F2M";
    public const string PitchCurveCustom = "Custom";
    public const string PitchCurveStrength = "Expressiveness";
    public const string PitchCurveStrengthDetail = "How strongly the curve shapes pitch expression around your baseline.";
    public const string PitchCurveMild = "Mild";
    public const string PitchCurveMedium = "Medium";
    public const string PitchCurveStrong = "Strong";
    public const string PitchCurveCustomHint = "Drag points · Click graph to add · Right-click to remove";
    public const string PitchCurveReset = "Reset curve";
    public const string PitchCurvePresets = "Saved curves";
    public const string PitchCurveNamePlaceholder = "Preset name…";
    public const string PitchCurveSave = "Save";
    public const string PitchCurveDelete = "Delete preset";
    public const string PitchBaseline = "Your voice baseline (Hz)";
    public const string PitchBaselineDetail = "Your natural speaking pitch. The curve expands or flattens around this point.";
    public const string PitchBaselineLearn = "Learn (5 s)";
    public static string PitchBaselineLearning(int seconds) => $"Listening… {seconds} s";
    public const string PitchBaselineStartHint = "Start converting to learn your baseline pitch";
    public const string OutputLpf = "High-end reshaping";
    public const string OutputLpfDetail = "Replaces high-end harmonics with shaped noise to reduce aliasing. On by default for v4 or older voices; v4.5 voices don't need it.";
    public const string VowelSmoothing = "Vowel smoothing";
    public const string VowelSmoothingDetail = "Steadies held vowels (most noticeable on \"ee\" sounds) without softening consonants or adding delay.";
    public const string CreakRepair = "Creak repair";
    public const string CreakRepairDetail = "Keeps the voice steady through creak and vocal fry instead of breaking up. Adds no delay.";
    public const string PitchOffset = "Pitch offset (Hz)";
    public const string PitchFloor = "Pitch floor";
    public const string PitchFloorDetail = "Gently lifts pitch below this Hz to reduce vocal fry. Off by default.";
    public const string PitchFloorKeep = "Below the floor";
    public const string PitchFloorKeepDetail = "How much pitch drop below the floor is kept (in semitones). 0% stops at the floor; 100% is off.";
    public const string PitchCeiling = "Pitch ceiling";
    public const string PitchCeilingDetail = "Softly limits pitch above this Hz to prevent squeaky peaks. Off by default.";
    public const string PitchCeilingKeep = "Above the ceiling";
    public const string PitchCeilingKeepDetail = "How much pitch rise above the ceiling is kept (in semitones). 0% stops at the ceiling; 100% is off.";
    public const string IndexRate = "Index";
    public const string IndexRateDetail = "Blends in traits from this voice's training audio. Higher sounds closer to the voice, but too high can blur words. Off by default.";
    public const string IndexRateNone = "This voice has no index. Voices built from now on carry one; an older voice can be given one from its audio (python -m causalvc.index).";
    public const string PitchOffsetDetail = "Hz added to your shifted pitch. Positive narrows your pitch range; negative widens it. 0 is off.";
    public const string OutputLevel = "Output level";
    public const string OutputLevelIdle = "Measures live output loudness. Targets -21 LUFS for voice chat or -16 LUFS for streaming (OBS).";
    public const string OutputLevelListening = "Talk to measure your level.";
    public static string OutputLevelMeasuring(string lufs, string seconds) => $"{lufs} LUFS so far; measuring ({seconds} of 5 s of speech)";
    public static string OutputLevelReading(string lufs, string target, string verdict) => $"{lufs} LUFS (target {target}): {verdict}";
    public const string LoudnessTargetVoiceChat = "Voice chat (-21)";
    public const string LoudnessTargetStreaming = "Streaming (-16)";
    public const string OutputLevelGood = "a good level.";
    public const string OutputLevelQuiet = "too quiet; raise the output gain.";
    public const string OutputLevelQuietPeaky = "quiet, but your peaks already reach full scale, so raising the gain would squash them.";
    public const string OutputLevelLoud = "too loud; lower the output gain.";
    public const string OutputLevelSquashed = "too loud; peaks are being squashed. Lower the output gain.";
    public const string OutputLevelApply = "Apply";
    public const string LevelGood = "Level: good";
    public const string LevelQuiet = "Level: too quiet";
    public const string LevelLoud = "Level: too loud";
    public const string LevelMeasuring = "Level: measuring…";
    public const string SectionLevels = "Levels";
    public const string InputGain = "Input gain";
    public const string InputGainDetail = "Boosts or cuts your mic before conversion. The converted voice follows your input level, so this also changes how loud you come out.";
    public const string OutputGain = "Output gain";
    public const string OutputGainDetail = "Volume of the converted voice on the output device, which is what others hear. Output level below suggests a value.";
    public const string MonitorGain = "Monitor gain";
    public const string MonitorGainDetail = "Volume of the copy you hear yourself on the monitor device. Doesn't change what others hear.";
    public const string NoiseGate = "Noise gate";
    public const string NoiseGateDetail = "Mutes your mic whenever it's quieter than this, so background sound between words isn't converted. Off at -60 dB. Kept per voice.";
    public const string Off = "Off";
    public const string ResetModelSettings = "Reset model settings";

    // Library
    public const string LibrarySearch = "Search models";
    public const string LibrarySortName = "By name";
    public const string LibrarySortNewest = "Newest first";
    public const string LibraryExpandAll = "Expand all";
    public const string LibraryCollapseAll = "Collapse all";
    public const string LibraryShowMore = "Show more";
    public static string LibraryCount(int shown, int total) => $"{shown} of {total} models";
    public const string LibraryNoMatch = "No models match your search.";
    public static string LibraryVoice(string voice, int count) => $"{voice} ({count})";
    public static string LibraryCheckpoint(string detail, uint epochs) => $"{detail} · {epochs} epochs";
    public static string LibraryEpochs(uint epochs) => $"{epochs} epochs";
    public const string LibraryUse = "Use";
    public const string LibrarySelected = "Selected";
    public const string LibraryOpenFolder = "Open folder";
    public const string LibraryExport = "Export .cvc";
    public const string VoiceFileType = "CausalVC voice";
    public static string StatusModelExported(string name, string path) => $"Exported {name} to {path}";
    // Windows: the Recycle Bin rather than the Trash.
    public const string LibraryDelete = "Move to the Recycle Bin";
    public const string LibraryDeleteInUse = "Stop converting to delete this model";
    public const string DeleteModelTitle = "Move model to the Recycle Bin?";
    public static string DeleteModelBody(string name) => $"{name} and its saved settings (pitch, gains) will be moved to the Recycle Bin. You can restore it from there.";
    public const string DeleteModelConfirm = "Move to Recycle Bin";
    public const string Cancel = "Cancel";
    public static string StatusModelDeleted(string name) => $"Moved {name} to the Recycle Bin";
    public const string LibraryDeleteVoice = "Move this voice and all its checkpoints to the Recycle Bin";
    public const string LibraryDeleteVoiceInUse = "Stop converting to delete this voice";
    public const string DeleteVoiceTitle = "Move voice to the Recycle Bin?";
    public static string DeleteVoiceBody(string voice, int count) => count == 1
        ? $"{voice}, its checkpoint and its saved settings will be moved to the Recycle Bin. You can restore them from there."
        : $"{voice}, all {count} of its checkpoints and its saved settings will be moved to the Recycle Bin. You can restore them from there.";
    public static string StatusVoiceDeleted(string voice) => $"Moved {voice} to the Recycle Bin";
    public const string ErrorModelInUse = "Stop converting before deleting this model.";
    public static string ErrorDeleteFailed(string detail) => $"Could not move the model to the Recycle Bin: {detail}";
    public static string LibraryAttentionTitle(int count) => count == 1 ? "A voice could be improved" : $"{count} voices could be improved";
    public static string LibraryAttentionUpdates(int count) => count == 1 ? "1 voice has a quick update (~1 min)." : $"{count} voices have a quick update (~1 min).";
    public static string LibraryAttentionRebuilds(int count) => count == 1 ? "1 voice can be rebuilt for better quality." : $"{count} voices can be rebuilt for better quality.";
    public const string LibraryAttentionBody = "Click a voice's badge below for details.";
    public const string LibraryAttentionDismiss = "Dismiss";
    public const string LibraryUpdateBadge = "Update available";
    public const string LibraryRebuildBadge = "Rebuild recommended";
    public const string LibraryUpgradeTip = "See available improvements";
    public const string LibraryUpdating = "Updating…";
    public static string UpgradeTitle(string voice) => $"Improvements for {voice}";
    public const string UpgradeUpdateHeading = "Quick update (~1 min, no training)";
    public const string UpgradeRebuildHeading = "Rebuild for";
    public const string UpgradeRebuildHow = "Rebuild this voice in the trainer from its recordings. Your current voice stays intact until replaced.";
    public const string UpgradeUntracked = "This voice was built before the app kept track of builds.";
    public const string UpgradeEstimate = "Original recordings weren't found, so brightness will be estimated from the model. Select the recordings for a closer match if you have them.";
    public const string UpgradeInUse = "Stop converting with this voice to update it.";
    public const string UpgradeUpdateNow = "Update now";
    public const string UpgradeUseRecordings = "Use recordings instead…";
    public const string UpgradeNotNow = "Not now";
    public const string UpgradeDismiss = "Don't show again";
    public const string LibraryRename = "Rename";
    public const string LibraryRenameInUse = "Stop converting to rename this model";
    public const string RenameModelTitle = "Rename model";
    public const string RenameModelBody = "This renames the voice's file; its saved settings stay with it.";
    public const string RenameModelConfirm = "Rename";
    public static string StatusModelRenamed(string name, string newName) => $"Renamed {name} to {newName}";
    public const string ErrorModelNameTaken = "Another model already has that name.";
    public const string ErrorBadModelName = "That name can't be used: it can't be empty, start with a dot, or contain / \\ : * ? \" < > |";
    public static string ErrorRenameFailed(string detail) => $"Could not rename the model: {detail}";

    // Merge page
    public const string MergeIntro = "Blend two or more voices into a new one. Sliders control each voice's weight; pitch and gain are copied from Voice 1.";
    public const string MergeNotEnough = "You need at least two compatible trained voices to merge.";
    public const string MergeVoices = "Voices";
    public static string MergeSlot(int number) => $"Voice {number}";
    public const string MergeSlotEmpty = "Choose a voice";
    public const string MergeSlotIncompatible = "Can't be merged with the first voice: it was built from another base or with other settings.";
    public static string MergeShare(double percent) => $"{percent:0}% of the result";
    public const string MergeAddSlot = "Add a voice";
    public const string MergeRemoveSlot = "Remove this voice";
    public const string MergeResult = "New voice";
    public const string MergeName = "Name";
    public const string MergeNameDetail = "The new voice's name in the library.";
    public const string MergeNamePlaceholder = "e.g. Kira-Noor";
    public const string MergeButton = "Merge";
    public const string MergeRunning = "Merging…";
    public const string MergeNeedTwo = "Choose at least two voices.";
    public const string MergeNeedTwoNonZero = "Give at least two voices a strength above zero to save a merge.";
    public const string MergeNeedStrength = "Give at least one voice a strength above zero.";
    public const string MergeDuplicate = "Each voice can only be chosen once.";
    public const string MergeIncompatible = "Some of these voices can't be merged together.";
    public const string MergeNeedName = "Give the new voice a name.";
    public static string MergeDone(string name) => $"Merged into {name}; it is now the selected voice.";
    public const string MergePreview = "Live preview";
    public const string MergePreviewStart = "Start preview";
    public const string MergePreviewStarting = "Starting preview…";
    public const string MergePreviewStop = "Stop preview";
    public const string MergePreviewDetail = "Hear the blend live as you drag the sliders, without saving a file. Uses your current microphone or audio file; set a slider to 0 to solo another voice.";
    public const string MergePreviewActiveDetail = "Previewing live — move the sliders above to hear changes immediately. Saving keeps the pitch and gain settings from this preview.";
    public const string MergePreviewBannerTitle = "Live merge preview is active";
    public const string MergePreviewBannerDetail = "Adjustments here apply to the live preview without overwriting saved voice settings. Picking another voice ends the preview.";
    public const string MergePreviewOpen = "Back to Merge";

    // Audio page
    public const string SectionInput = "Input";
    public const string InputSource = "Source";
    public const string InputSourceDetail = "Convert your microphone live, or play an audio file through the model.";
    public const string SourceMicrophone = "Microphone / audio device";
    public const string SourceFile = "Audio file";
    public const string AudioFile = "File";
    public const string NoFile = "No file selected";
    public const string Browse = "Browse…";
    public const string FileVolume = "File volume";
    public const string FileVolumeDetail = "Playback volume of the converted file.";
    public const string InputDevice = "Input device";
    public const string InputDeviceDetail = "Your microphone.";
    public const string SectionOutput = "Output";
    public const string OutputDevice = "Output device";
    public const string OutputDeviceDetail = "Where the converted voice goes, usually the virtual mic that Discord or OBS listens to.";
    public const string MonitorDevice = "Monitor device";
    public const string MonitorDeviceDetail = "An optional second output so you can hear yourself, such as your headphones.";
    public const string MonitorDisabled = "Disabled";
    public const string MonitorListen = "Listen on the monitor";
    public const string MonitorListenDetail = "Hear yourself on the monitor device. Muting takes effect immediately without affecting what others hear.";
    public const string MonitorListenNoDevice = "Choose a monitor device above to hear yourself.";
    public const string MonitorMuted = "Monitor muted";
    public const string MonitorListening = "Monitor on";
    // Windows only: the monitor shortcut (registered with Windows, so it works in other apps).
    public const string MonitorHotkey = "Monitor shortcut";
    public const string MonitorHotkeyDetail = "Turns listening on the monitor on or off, even while another app such as a game or Discord is in front.";
    public static string MonitorHotkeyTaken(string keys) => $"{keys} is already used by another app; choose another shortcut.";
    public const string HotkeyNotSet = "Set shortcut…";
    public const string HotkeyDialogTitle = "Monitor shortcut";
    public const string HotkeyDialogBody = "Press the keys to use, such as Ctrl + Alt + M. Letters and numbers need Ctrl, Alt or Shift with them; F1 to F24 and Pause also work alone.";
    public const string HotkeyWaiting = "Press a shortcut…";
    public const string HotkeySave = "Save";
    public const string HotkeyRemove = "Remove shortcut";
    public const string HotkeyUnsupported = "That key can't be used in a shortcut.";
    public const string HotkeyNeedsModifier = "Add Ctrl, Alt or Shift to that key.";
    public static string MonitorToggleTip(bool listening, string? keys) =>
        (listening ? "Listening on the monitor: click to mute it" : "The monitor is muted: click to listen")
        + (keys is null ? "" : $" ({keys})");
    // Windows only: the device pickers (driver, device, channels).
    public const string DriverDetail = "The audio driver. WASAPI works with every device; ASIO gives the lowest delay, with interfaces that have an ASIO driver.";
    public static string DeviceMissing(string name) => $"Not connected: {name}";
    public const string AllChannels = "All channels";
    public static string ChannelPair(string channels) => $"Channels {channels}";
    public static string ChannelSingle(string channel) => $"Channel {channel}";
    public const string ReloadDevices = "Reload devices";
    public static string SampleRateValue(int rate) => $"Sample rate: {rate} Hz";
    public const string SampleRateIdle = "Sample rate: — (not running)";
    // Windows in place of the Linux JACK hint.
    public const string DeviceHint = "ASIO devices give the lowest latency; their buffer size is set below. WASAPI works with every device.";
    public const string SectionAsio = "ASIO";
    public const string AsioBuffer = "Buffer size";
    public const string AsioBufferDetail = "Smaller buffers lower the delay; raise it if the sound crackles. Changing it stops the voice changer.";
    public static string AsioBufferDriver(int? preferred) =>
        preferred is int size ? $"Driver setting ({AsioSamples(size)})" : "Driver setting";
    public static string AsioSamples(int frames) =>
        $"{frames} samples ({(frames * 1000.0 / 48000).ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)} ms)";
    public static string AsioInUse(int frames) => $"In use: {AsioSamples(frames)}.";
    public const string AsioIdle = "In use: shown while running.";
    public const string AsioUnknown = "The driver did not report which sizes it accepts.";
    public static string AsioRange(Engine.AsioSizes sizes) =>
        sizes.Fixed ? $"This driver only uses the size set in its control panel ({sizes.Min} samples)."
        : sizes.Granularity == 0 ? $"This driver only takes its control panel size ({sizes.Preferred}), {sizes.Min} or {sizes.Max} samples; for other sizes, use its control panel."
        : $"This driver accepts {sizes.Min} to {sizes.Max} samples.";
    public const string AsioPanel = "Driver control panel";
    public const string AsioPanelDetail = "The driver's own settings, including its buffer size. Available while stopped.";
    public const string AsioPanelOpen = "Open";

    // Performance page
    public const string SectionBuffering = "Buffering";
    public const string Chunk = "Block size";
    public const string ChunkDetail = "Audio processed per block (10 ms steps). Total delay is 50 ms + one block; lower values reduce latency but need a faster GPU. Restarts conversion.";
    public const string SectionInference = "Inference";
    public const string Gpu = "GPU";
    public const string GpuDetail = "The graphics card that runs the model. Changing it restarts conversion.";
    public const string CudaGraphs = "Fast GPU replay";
    public const string CudaGraphsDetail = "Caches GPU work for ~2× faster, steadier inference. Turn off if audio glitches or fails to start. Restarts conversion.";
    public const string GpuAutomatic = "Automatic (recommended)";
    public const string SoftenTreble = "Soften sudden treble";
    public const string SoftenTrebleDetail = "Reduces brief mid-word treble clicks on some voices. Adds 5 ms delay.";
    public const string SectionCleanup = "Sound cleanup";
    public const string InputDenoise = "Input noise reduction";
    public const string InputDenoiseDetail = "Removes background noise like keyboards, fans and traffic from your mic before conversion.";
    public const string DenoiseMethod = "Noise reduction model";
    public const string DenoiseMethodHushwire = "Hushwire (Amazon Voice Focus)";
    public const string DenoiseMethodRnnoise = "RNNoise";
    public const string HushwireModel = "Hushwire model";
    public const string HushwireModelDetail = "Larger models remove noise more thoroughly and use more CPU; the delay is the same. Switching takes effect right away. A model that isn't downloaded yet is fetched with Download model\u2026 above.";
    public static readonly string[] HushwireModelLabels = ["c10 (lightest)", "c20 (default)", "c50", "c100 (most thorough)"];
    public const string DenoiseHushwireReady = "Strongest cleanup, keeps the voice natural. Adds about 11 ms of delay.";
    public const string DenoiseHushwireNeedsDownload = "Hushwire's model comes from Amazon and is downloaded once, after you accept. Until then your mic isn't denoised.";
    public const string DenoiseHushwireDownloading = "Downloading Hushwire's model\u2026";
    public const string DenoiseHushwireFailed = "Hushwire's model could not be downloaded. Check your connection and try again.";
    public const string DenoiseHushwireUnavailable = "Hushwire needs the wasmtime package, which is missing; run run-realtime.bat again to reinstall it.";
    public const string DenoiseRnnoiseReady = "Lighter cleanup with no added delay.";
    public const string DenoiseHushwireDownload = "Download model\u2026";
    public const string HushwireNoticeTitle = "Download Hushwire's model?";
    public const string HushwireNoticeBody = "Hushwire's noise reduction model is Amazon Voice Focus, which is Amazon's proprietary software and is not included with CausalVC. Downloading fetches it from Amazon's servers (static.sdkassets.chime.aws) to this computer. Its use is subject to Amazon's terms. Neither Hushwire nor CausalVC is affiliated with or endorsed by Amazon.";
    public const string HushwireNoticeAccept = "Accept and download";
    // Windows: RNNoise comes with the pyrnnoise package, so it is only missing after a broken install.
    public const string InputDenoiseMissing = "Removes background noise from your mic before conversion. RNNoise is not installed, so this has no effect; run run-realtime.bat again to reinstall it.";
    public const string ResetPerformance = "Reset performance settings";
    public const string ResetCleanup = "Reset sound cleanup";

    // Recording page
    public const string SectionRecording = "Recording";
    public const string RecordingMode = "Mode";
    public const string RecordingModeDetail = "Recordings capture your raw mic and the converted voice; choose how they're saved.";
    public const string RecordingSeparate = "Separate files (input + output)";
    public const string RecordingMix = "Mix (input + output)";
    public const string RecordingStereo = "Split L/R (left: input / right: output)";
    public const string SaveFolder = "Save folder";
    public const string Change = "Change…";
    public const string OpenFolder = "Open folder";
    public const string Record = "Record";
    public const string StopRecording = "Stop recording";
    public const string RecordHint = "Start conversion before recording.";

    // Log page
    public const string SaveLog = "Save log";
    public const string ClearLog = "Clear log";
    public static string LogSaved(string path) => $"Log saved: {path}";

    // Control bar
    public const string Start = "Start";
    public const string Starting = "Starting…";
    public const string Converting = "Converting";
    public const string Passthrough = "Passthrough";
    public const string PassthroughActive = "Passthrough active";
    public const string MeterIn = "In";
    public const string MeterOut = "Out";
    public const string MeterMon = "Mon";
    public static string Latency(string value) => $"Latency: {value} ms";
    public const string LatencyDetail = "Estimated mic-to-output delay (buffers + queue). Spikes mean the engine briefly fell behind and will catch up on your next pause.";
    public static string Inference(string value) => $"Inference: {value} ms";
    public const string InferenceDetail = "Time to convert each block. It must stay well below the block size, or the audio stutters.";

    // Engine status
    public const string StatusPreparing = "Preparing…";
    public const string StatusImportingModel = "Adding model…";
    public static string StatusRecordingSaved(string paths) => $"Recording saved:\n{paths}";

    public static string StatusText(string code, System.Text.Json.Nodes.JsonObject data)
    {
        string Text(string key) => data[key] is System.Text.Json.Nodes.JsonValue value && value.TryGetValue(out string? text) ? text : "";
        return code switch
        {
            "preparing" => StatusPreparing,
            "loading_model" => "Loading model…",
            "checkpoint_switched" => $"Now converting with {Text("name")}",
            "preparing_inference" => "Preparing inference…",
            "starting_audio" => "Starting audio devices…",
            "conversion_started" => "Conversion started",
            "passthrough_started" => "Passthrough started",
            "conversion_stopped" => "Conversion stopped",
            "passthrough_stopped" => "Passthrough stopped",
            "settings_changed" => "Stopped for a settings change",
            "stream_stopped" => "The audio device stopped unexpectedly",
            "file_selected" => $"Audio file selected: {Text("name")}",
            "playing" => "Playing",
            "paused" => "Paused",
            "playback_stopped" => "Playback stopped",
            "recording_started" => "Recording started",
            "importing_model" => StatusImportingModel,
            "merging_models" => "Merging voices…",
            // The toast from the merge response names the voice.
            "model_merged" => "",
            "merge_preview_started" => "Live merge preview active",
            "merge_preview_stopped" => "Returned to selected voice",
            "model_deleted" => StatusModelDeleted(Text("name")),
            "voice_deleted" => StatusVoiceDeleted(Text("voice")),
            "voice_updating" => $"Updating {Text("voice")}…",
            "voice_updated" => $"Updated {Text("voice")}. The old files were kept as a backup.",
            "model_renamed" => StatusModelRenamed(Text("name"), Text("new_name")),
            "model_exported" => StatusModelExported(Text("name"), Text("path")),
            "hushwire_downloaded" => "Hushwire's model is downloaded; noise reduction is ready",
            // The toast from the import response names the model.
            "model_imported" => "",
            "recording_saved" => StatusRecordingSaved(string.Join("\n",
                (data["paths"] as System.Text.Json.Nodes.JsonArray ?? [])
                    .Select(path => path?.GetValue<string>() ?? ""))),
            _ => code,
        };
    }

    public static string ErrorText(Engine.ErrorInfo error) => error.Code switch
    {
        "no_model" => "Select a model from the models folder.",
        "model_file_missing" => "The model file was not found.",
        "no_audio_file" => "Select an audio file first.",
        // Windows: where to get FFmpeg.
        "ffmpeg_missing" => "FFmpeg was not found. Install it (winget install Gyan.FFmpeg) and restart, or put ffmpeg.exe in realtime\\tools\\ffmpeg.",
        "record_requires_running" => RecordHint,
        "no_common_samplerate" => "The input, output, and monitor devices have no common sample rate. Set them to the same rate (usually 48 kHz).",
        "audio_start_failed" => $"Could not start the audio devices: {error.Message}",
        "asio_one_device" => "ASIO can only use one device at a time. Choose the same ASIO device for input and output, or a [WASAPI] device for one of them.",
        "asio_panel_busy" => "Stop the voice changer before opening the driver's control panel.",
        "asio_panel_failed" => "The ASIO driver's control panel could not be opened.",
        "monitor_failed" => $"The monitor device could not start; continuing on the main output only. ({error.Message})",
        "not_ready" => "The engine is still starting.",
        "import_no_model_file" => "Drop a voice's .cvc file (written when a voice is built).",
        "export_failed" => $"Could not export the voice: {error.Message}",
        "merge_incompatible" => "These voices can't be merged: they were built from different bases or with different settings.",
        "merge_failed" => $"Could not merge the voices: {error.Message}",
        "hushwire_download_failed" => $"Could not download Hushwire's model: {error.Message}",
        "hushwire_unavailable" => "Hushwire needs the wasmtime package; run run-realtime.bat again to reinstall it.",
        "import_failed" => $"Could not add the model: {error.Message}",
        "model_load_failed" => $"Could not load the model: {error.Message}",
        "model_in_use" => ErrorModelInUse,
        "delete_failed" => ErrorDeleteFailed(error.Message),
        "model_name_taken" => ErrorModelNameTaken,
        "bad_model_name" => ErrorBadModelName,
        "rename_failed" => ErrorRenameFailed(error.Message),
        "voice_update_failed" => $"Could not update the voice: {error.Message}",
        "voice_needs_audio" => "Choose the folder with this voice's recordings to update it.",
        "voice_update_busy" => "Another voice is being updated. Try again when it's done.",
        "voice_update_in_use" => UpgradeInUse,
        "voice_updating" => "This voice is being updated; it can be used in a moment.",
        _ => error.Message,
    };
}
