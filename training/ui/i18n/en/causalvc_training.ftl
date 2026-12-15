app-title = CausalVC Trainer

page-voice = New voice
page-builds = Builds
page-log = Log

service-starting = Starting…
service-starting-detail = Loading the training tools.
service-unavailable = The trainer could not start
service-retrying = Trying again in a few seconds. The message below says what went wrong.

section-dataset = Dataset
audio = Recordings
audio-detail = A folder of the target's speech, or one long recording. Any format and sample rate; pauses can stay in.
audio-placeholder = Paste a path, or choose a folder or file
choose-folder = Folder…
choose-file = File…
pick-audio-folder = Choose the folder of recordings
pick-audio-file = Choose a recording
voice-name = Voice name
voice-name-detail = Letters, digits, '-', '_' or '.'. Building the same name again picks up where it left off.

section-training = Training
steps = Steps
steps-detail = How long to train. 10,000 is a good start; more steps follow the voice more closely.
save-every = Save a version every
save-every-detail = Steps between saved versions (NAME-1000s, NAME-2000s and so on), to compare and keep the best.
batch = Batch size
batch-detail = Clips trained on at once. Lower it if the GPU runs out of memory.
noise = Ignore background sounds
noise-detail = Trains the voice to stay silent through clicks, snaps, claps and room noise. Whispers and laughs lose a little detail.
colour = Random microphone colour
colour-detail = Gives half of the training inputs a random microphone sound, so the voice depends less on your mic. On by default.
restart = Start over
restart-detail = Ignore this voice name's earlier progress and train from the beginning. Applies to the next build only.

section-hardware = Starting point and hardware
base = Base
base-detail = The voice model training starts from. Your own bases go in the custom-base folder.
base-default = Default
gpu = GPU
gpu-detail = The graphics card that trains the voice.
gpu-loading = Looking for GPUs…
gpu-cpu = No GPU found (very slow)

section-install = Voice changer
install = Add to the voice changer
install-detail = Every saved version appears in the voice changer's library as it is written.
install-folder = Voices folder
pick-install-folder = Choose the voice changer's voices folder
change = Change…

start = Start training
queue-build = Add to queue
build-queued = { $name } added to the queue ({ $position ->
    [1] next up
   *[other] #{ $position } in line
}). See it on the Builds page.
stop = Stop
end-now = End now
stop-detail = Stop saves a checkpoint first; building the same voice again resumes. Click again to end at once without saving.

phase-idle = Ready. Fill in the voice and start training.
phase-starting = Starting { $name } (loading the models takes a little while)…
phase-training = Training { $name }
phase-stopping = Stopping { $name }: saving a checkpoint first…
phase-switching = Saving { $name } to switch to { $next }; { $name } resumes next…
phase-finished = { $name } is finished
phase-stopped = { $name } stopped; build it again to continue
phase-failed = { $name } failed (exit code { $code }); the log says why
progress = Step { $step } of { $total }
progress-times = { $elapsed } elapsed · { $remaining } left · { $rate } steps/s

builds-current = Now
builds-none = Nothing is training.
builds-queue = Up next
builds-queue-empty = The queue is empty. Use “Add to queue” to train several voices one after another.
builds-steps = { $steps } steps
remove = Remove
build-now = Build now
builds-queue-drag = Drag a build by its handle to change the order. Build now saves the current build and puts it first in line, to resume after.
close-note = Closing this window stops training the same way Stop does: a checkpoint is saved first. The queue is kept, and the stopped build resumes first when you resume it.
builds-saved = Saved from last time
builds-saved-detail = These builds were waiting when the window closed. Nothing starts until you resume.
resume-queue = Resume queue
resume-queue-count = Resume queue ({ $count })
discard-queue = Discard

log-empty = Messages from training appear here.
clear-log = Clear

error-invalid_name = Give the voice a name using letters, digits, '-', '_' or '.'.
error-missing_audio = The recordings folder or file doesn't exist.
error-invalid_numbers = Steps, the save interval and the batch size must be whole numbers of at least 1.
error-busy = A voice is already training. Add this one to the queue instead.
error-missing_saved = The recordings are missing for { $names }, so they stay saved. Check that the drive or folder is available, then resume again.
error-run_busy = That voice is currently training or in the queue. Stop or remove it first.
error-missing_run = That training could not be found.
error-other = { $message }

section-runs = Continue a training
runs-count = { $count ->
    [1] 1 training
   *[other] { $count } trainings
}
runs-count-filtered = { $shown } of { $total } trainings
runs-loaded-tag = { $name } loaded
runs-show = Show trainings
runs-hide = Hide trainings
runs-search = Filter trainings…
runs-filter-all = All
runs-filter-in-progress = In progress
runs-filter-finished = Finished
runs-filter-missing-audio = Missing recordings
runs-no-match = No trainings match your filter.
runs-clear-filter = Clear filter
runs-detail = Load a training into the form below to start or queue it, or check multiple trainings to delete them.
run-select = Load
run-selected = Loaded
run-no-checkpoint = No checkpoint yet
run-complete = Step { $step } of { $total } (finished)
run-summary = batch { $batch } · save every { $save_every }
run-missing-audio = recordings missing
run-loaded = Loaded settings for { $name }.
run-deleted = Deleted training for { $name }.
runs-deleted = Deleted { $count } trainings.
runs-select-all = Select all
runs-clear-selection = Clear selection
runs-selected-count = { $count } selected
runs-delete-selected = Delete selected ({ $count })
delete = Delete
cancel = Cancel
delete-run-title = Delete training for { $name }?
delete-run-body = This removes its checkpoints and training data so it can no longer be resumed. Voices already added to the voice changer are kept.
delete-runs-title = Delete { $count } trainings?
delete-runs-body = This removes checkpoints and training data for { $names } so they can no longer be resumed. Voices already added to the voice changer are kept.

# Updates (the same keys in the realtime and training apps)
page-about = About
section-updates = Updates
update-version = Version
patch-notes-view = View patch notes
patch-notes = Patch notes
patch-notes-loading = Loading patch notes…
update-check-at-launch = Check for updates at launch
update-check-at-launch-detail = Look for a new release on GitHub each time the app starts.
update-check = Check for updates
update-check-button = Check now
update-status-unknown = Available once the app has finished starting.
update-status-idle = Not checked yet.
update-status-checking = Checking…
update-status-available = { $version } is available.
update-status-downloading = Downloading… { $percent }%
update-none = You have the latest version ({ $version }).
update-available-title = { $version } is available
update-available-body = You have { $current }. Update downloads the new release, closes the app, installs it and opens the app again. Your voices, builds and settings are kept.
update-available-git = You have { $current }. This copy is a git checkout: update it with git pull.
update-now = Update
update-open-page = Open release page
update-later = Ask me next time
update-skip = Skip this version
update-history = Previous release notes
update-downloading = Updating to { $version }
update-downloading-body = Downloading the new release…
update-restarting = Installing. The app will close and open again.
update-hide = Hide
update-failed-title = The update did not finish
update-try-again = Try again
update-close = Close
