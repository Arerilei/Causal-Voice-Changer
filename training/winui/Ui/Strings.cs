// The app's text, in English: the same wording as the Linux front end's
// ../ui/i18n/en/causalvc_training.ftl.

using CausalVC.Training.Trainer;

namespace CausalVC.Training.Ui;

static class S
{
    public const string AppTitle = "CausalVC Trainer";

    public const string PageVoice = "New voice";
    public const string PageBuilds = "Builds";
    public const string PageLog = "Log";
    public const string PageAbout = "About";

    public const string ServiceStarting = "Starting…";
    public const string ServiceStartingDetail = "Loading the training tools.";
    public const string ServiceUnavailable = "The trainer could not start";
    public const string ServiceRetrying = "Trying again in a few seconds. The message below says what went wrong.";

    public const string SectionDataset = "Dataset";
    public const string Audio = "Recordings";
    public const string AudioDetail = "A folder of the target's speech, or one long recording. Any format and sample rate; pauses can stay in.";
    public const string AudioPlaceholder = "Paste a path, or choose a folder or file";
    public const string ChooseFolder = "Folder…";
    public const string ChooseFile = "File…";
    public const string VoiceName = "Voice name";
    public const string VoiceNameDetail = "Letters, digits, '-', '_' or '.'. Building the same name again picks up where it left off.";

    public const string SectionTraining = "Training";
    public const string Steps = "Steps";
    public const string StepsDetail = "How many steps to train for.";
    public const string SaveEvery = "Save a version every";
    public const string SaveEveryDetail = "Steps between saved versions (NAME-1000s, NAME-2000s and so on), to compare and keep the best.";
    public const string Batch = "Batch size";
    public const string BatchDetail = "Number of clips trained on at once. Lower it if the GPU runs out of memory.";
    public const string Noise = "Ignore background sounds";
    public const string NoiseDetail = "Trains the voice to stay silent through clicks, snaps, claps and room noise. Whispers and laughs lose a little detail.";
    public const string Restart = "Start over";
    public const string RestartDetail = "Ignore earlier progress for this voice and train from scratch. Applies to the next build only.";

    public const string SectionHardware = "Base & hardware";
    public const string Base = "Base";
    public const string BaseDetail = "The voice model training starts from. Your own bases go in the custom-base folder.";
    public const string BaseDefault = "Default";
    public const string Gpu = "GPU";
    public const string GpuDetail = "The graphics card used for training.";
    public const string GpuLoading = "Looking for GPUs…";
    public const string GpuCpu = "No GPU found, training with CPU (this will be slow)";

    public const string SectionInstall = "Voice changer";
    public const string Install = "Add to the voice changer";
    public const string InstallDetail = "Every saved version appears in the voice changer's library as it is written.";
    public const string InstallFolder = "Voices folder";
    public const string Change = "Change…";

    public const string Start = "Start training";
    public const string QueueBuild = "Add to queue";
    public static string BuildQueued(string name, int position) =>
        $"{name} added to the queue ({(position == 1 ? "next up" : $"#{position} in line")}). See it on the Builds page.";
    public const string Stop = "Stop";
    public const string EndNow = "End now";
    public const string StopDetail = "Stop saves a checkpoint first. Click again to end immediately without saving.";

    public static string Progress(long step, long total) => $"Step {step:N0} of {total:N0}";
    public static string ProgressTimes(string elapsed, string remaining, double rate) =>
        $"{elapsed} elapsed · {remaining} left · {rate:0.00} steps/s";

    public const string BuildsCurrent = "Now";
    public const string BuildsNone = "Nothing is training.";
    public const string BuildsQueue = "Up next";
    public const string BuildsQueueEmpty = "The queue is empty. Use “Add to queue” to train several voices one after another.";
    public static string BuildsSteps(long steps) => $"{steps:N0} steps";
    public const string Remove = "Remove";
    public const string BuildNow = "Build now";
    public const string BuildsQueueDrag = "Drag to reorder. Build now pauses the current build and runs this one first.";
    public const string CloseNote = "Closing the window saves a checkpoint and keeps your queue for next time.";
    public const string BuildsSaved = "Saved from last time";
    public const string BuildsSavedDetail = "Queued builds from your last session. Click Resume queue to continue.";
    public const string ResumeQueue = "Resume queue";
    public static string ResumeQueueCount(int count) => $"Resume queue ({count})";
    public const string DiscardQueue = "Discard";

    public const string LogEmpty = "Messages from training appear here.";
    public const string ClearLog = "Clear";

    public static string Phase(TrainerState state)
    {
        string name = state.Current?.Name ?? "";
        return state.Phase switch
        {
            "starting" => $"Starting {name}…",
            "training" => $"Training {name}",
            "stopping" when state.Next is { } next => $"Saving {name} to switch to {next.Name}; {name} resumes next…",
            "stopping" => $"Stopping {name}: saving a checkpoint first…",
            "finished" => $"{name} is finished",
            "stopped" => $"{name} build stopped",
            "failed" => $"{name} failed (exit code {state.ExitCode}). Check log for details",
            _ => "Ready to train",
        };
    }

    public const string SectionRuns = "Continue a training";
    public static string RunsCount(int count) => count == 1 ? "1 training" : $"{count:N0} trainings";
    public static string RunsCountFiltered(int shown, int total) => $"{shown:N0} of {total:N0} trainings";
    public static string RunsLoadedTag(string name) => $"{name} loaded";
    public const string RunsShow = "Show trainings";
    public const string RunsHide = "Hide trainings";
    public const string RunsSearch = "Filter trainings…";
    public const string RunsFilterAll = "All";
    public const string RunsFilterInProgress = "In progress";
    public const string RunsFilterFinished = "Finished";
    public const string RunsFilterMissingAudio = "Missing recordings";
    public const string RunsNoMatch = "No trainings match your filter.";
    public const string RunsClearFilter = "Clear filter";
    public const string RunsDetail = "Load a previous run to resume it, or select runs to delete.";
    public const string RunSelect = "Load";
    public const string RunSelected = "Loaded";
    public const string RunNoCheckpoint = "No checkpoint yet";
    public static string RunComplete(long step, long total) => $"Step {step:N0} of {total:N0} (finished)";
    public static string RunSummary(long batch, long saveEvery) => $"batch {batch:N0} · save every {saveEvery:N0}";
    public const string RunMissingAudio = "recordings missing";
    public static string RunLoaded(string name) => $"Loaded settings for {name}.";
    public static string RunDeleted(string name) => $"Deleted training for {name}.";
    public static string RunsDeleted(int count) => $"Deleted {count:N0} trainings.";
    public const string RunsSelectAll = "Select all";
    public const string RunsClearSelection = "Clear selection";
    public static string RunsSelectedCount(int count) => $"{count:N0} selected";
    public static string RunsDeleteSelected(int count) => $"Delete selected ({count:N0})";
    public const string Delete = "Delete";
    public const string Cancel = "Cancel";
    public static string DeleteRunTitle(string name) => $"Delete training for {name}?";
    public const string DeleteRunBody = "This removes its checkpoints and training data so it can no longer be resumed. Voices already added to the voice changer are kept.";
    public static string DeleteRunsTitle(int count) => $"Delete {count:N0} trainings?";
    public static string DeleteRunsBody(string names) => $"This removes checkpoints and training data for {names} so they can no longer be resumed. Voices already added to the voice changer are kept.";

    public static string Error(string code, string message, IReadOnlyList<string> names) => code switch
    {
        "missing_saved" => $"The recordings are missing for {string.Join(", ", names)}, so they stay saved. Check that the drive or folder is available, then resume again.",
        "invalid_name" => "Give the voice a name using letters, digits, '-', '_' or '.'.",
        "missing_audio" => "The recordings folder or file doesn't exist.",
        "invalid_numbers" => "Steps, the save interval and the batch size must be whole numbers of at least 1.",
        "busy" => "A voice is already training. Add this one to the queue instead.",
        "run_busy" => "That voice is currently training or in the queue. Stop or remove it first.",
        "missing_run" => "That training could not be found.",
        _ => message,
    };
}
