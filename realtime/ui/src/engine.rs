//! Connection to the Python engine (`python -m engine.server`).
//!
//! The protocol is documented in `docs/engine-protocol.md`: newline-delimited
//! JSON over a Unix socket.  [`connection`] is an iced subscription that
//! starts the engine when nothing is listening, reconnects when the socket
//! drops, and turns incoming lines into [`Event`]s.  Commands go out through
//! the [`Handle`] delivered in [`Event::Connected`].

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cosmic::iced::futures::{SinkExt, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;

/// Seconds the engine keeps running after its last client disconnects.
const ENGINE_IDLE_EXIT_SECONDS: &str = "10";
const SPAWN_CONNECT_TIMEOUT: Duration = Duration::from_secs(20);
const RECONNECT_DELAY: Duration = Duration::from_secs(1);

#[derive(Clone, Debug, Deserialize)]
pub struct State {
    pub running: bool,
    pub function: String,
    pub settings: Settings,
    pub models: Vec<Model>,
    /// Each voice once, with its checkpoints (models).
    #[serde(default)]
    pub voices: Vec<Voice>,
    /// Saved custom pitch curve presets: name -> [[in_st, out_st], ...].
    #[serde(default)]
    pub pitch_curves: std::collections::BTreeMap<String, Vec<[f32; 2]>>,
    pub devices: Devices,
    pub gpus: Vec<Gpu>,
    pub samplerate: Option<u32>,
    pub delay_ms: Option<i64>,
    pub recording: bool,
    pub file: FileState,
    pub ffmpeg: bool,
    /// Whether input noise reduction (RNNoise) is installed.
    #[serde(default)]
    pub rnnoise: bool,
    /// Hushwire's model: "ready", "needs_download", "downloading", "failed" or "unavailable".
    #[serde(default)]
    pub hushwire: String,
    /// The voice being updated in the background (update_voice), if any.
    #[serde(default)]
    pub voice_update: Option<String>,
    /// Active live merge preview, if any.
    #[serde(default)]
    pub merge_preview: Option<MergePreview>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MergePreviewVoice {
    pub name: String,
    pub strength: f32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct MergePreview {
    pub voices: Vec<MergePreviewVoice>,
    #[serde(default)]
    pub has_index: bool,
    #[serde(default)]
    pub active_index: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Settings {
    pub model_name: String,
    pub gpu: String,
    pub input_source: String,
    pub input_device: String,
    pub output_device: String,
    pub monitor_device: Option<String>,
    /// The monitor is silenced without closing its device (live).
    #[serde(default)]
    pub monitor_muted: bool,
    pub block_time: f32,
    pub input_denoise: bool,
    /// Replay each block's recorded GPU work (a CUDA graph) instead of launching it piece by piece.
    #[serde(default = "default_true")]
    pub cuda_graphs: bool,
    /// Stretch sudden mid-word treble in the converted voice (5 ms of look-ahead).
    #[serde(default)]
    pub soften_treble: bool,
    /// `"hushwire"` (Amazon Voice Focus) or `"rnnoise"`.
    #[serde(default = "default_denoise_method")]
    pub input_denoise_method: String,
    /// Hushwire's model: `"c10"` (lightest) to `"c100"` (most thorough).
    #[serde(default = "default_hushwire_model")]
    pub hushwire_model: String,
    /// Output-level target: `"voice_chat"` (-21 LUFS) or `"streaming"` (-16).
    #[serde(default = "default_loudness_target")]
    pub loudness_target: String,
    pub recording_folder: String,
    pub recording_mode: String,
    pub file_input_volume: f32,
    /// Speaker's natural speaking pitch baseline (Hz) used as the pivot for pitch curves.
    #[serde(default = "default_pitch_baseline")]
    pub pitch_baseline_hz: f32,
    pub input_gain_db: f32,
    pub output_gain_db: f32,
    pub monitor_gain_db: f32,
    pub noise_gate_db: f32,
    pub pitch: f32,
    /// Output formant shift in semitones (-4..+4; 0 = off).
    #[serde(default)]
    pub formant_shift: f32,
    /// Hz added to the shifted pitch of voiced frames (0 = off).
    #[serde(default)]
    pub pitch_offset_hz: f32,
    /// Output pitch below which only `pitch_floor_keep` (0-1) of the drop is kept (0 = no floor).
    #[serde(default)]
    pub pitch_floor_hz: f32,
    #[serde(default = "default_ceiling_keep")]
    pub pitch_floor_keep: f32,
    /// Output pitch above which only `pitch_ceiling_keep` (0-1) of the rise is kept (0 = no ceiling).
    #[serde(default)]
    pub pitch_ceiling_hz: f32,
    #[serde(default = "default_ceiling_keep")]
    pub pitch_ceiling_keep: f32,
    /// Contour-split pitch expressiveness curve: "off", "m2f", "f2m", or "custom".
    #[serde(default = "default_curve_mode")]
    pub pitch_curve_mode: String,
    /// Preset strength for m2f/f2m (0..1; 0.35 = mild, 0.65 = medium, 1.0 = strong).
    #[serde(default = "default_curve_strength")]
    pub pitch_curve_strength: f32,
    /// Custom monotone control points [[in_st, out_st], ...] relative to pitch_baseline_hz.
    #[serde(default = "default_curve_points")]
    pub pitch_curve_points: Vec<[f32; 2]>,
    /// 13 kHz stopband Chebyshev-II output low-pass (tames v4 high-end mirroring), refilling the band with shaped noise.
    #[serde(default = "default_true")]
    pub output_lpf: bool,
    /// How much of what is said is drawn from the voice's own audio (its index), 0-1; 0 is off.
    #[serde(default)]
    pub index_rate: f32,
    /// Gated smoothing of held, voiced sounds (smoother vowels, consonants untouched, no added delay).
    #[serde(default = "default_true")]
    pub vowel_smoothing: bool,
    /// Keep the voice going through vocal fry and creak, where the pitch tracker loses it.
    #[serde(default = "default_true")]
    pub creak_repair: bool,
}

fn default_pitch_baseline() -> f32 {
    120.0
}

fn default_curve_mode() -> String {
    "off".to_string()
}

fn default_curve_strength() -> f32 {
    0.35
}

pub fn default_curve_points() -> Vec<[f32; 2]> {
    vec![
        [-12.0, -12.0],
        [-6.0, -6.0],
        [0.0, 0.0],
        [6.0, 6.0],
        [12.0, 12.0],
    ]
}

fn default_ceiling_keep() -> f32 {
    0.25
}

fn default_true() -> bool {
    true
}

fn default_denoise_method() -> String {
    "hushwire".to_string()
}

fn default_hushwire_model() -> String {
    "c20".to_string()
}

fn default_loudness_target() -> String {
    "voice_chat".to_string()
}

#[derive(Clone, Debug, Deserialize)]
pub struct Model {
    pub name: String,
    pub model_file: String,
    /// Size of the voice's decoder file in bytes.
    #[serde(default)]
    pub size_bytes: u64,
    /// Modification time of the model file (Unix seconds).
    #[serde(default)]
    pub modified: i64,
    /// Voices with the same value can be merged together; None: this one cannot be merged.
    #[serde(default)]
    pub merge_family: Option<String>,
    /// The voice's file carries an index, for the Index slider.
    #[serde(default)]
    pub has_index: bool,
    /// The voice this model is a checkpoint of (see `State::voices`); empty from an older engine.
    #[serde(default)]
    pub voice: String,
    /// The training step in its name (`Kira-1000s`: 1000).
    #[serde(default)]
    pub step: Option<u64>,
    /// The folder its file is in; empty from an older engine.
    #[serde(default)]
    pub folder: String,
    /// What an update or a rebuild would bring it (causalvc.upgrades); none from an older engine.
    #[serde(default)]
    pub upgrade: Upgrade,
}

/// What an update or a rebuild would bring a voice file.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Upgrade {
    /// "none", "update" (in place, about a minute) or "rebuild" (in the trainer).
    #[serde(default)]
    pub level: String,
    /// The file records how it was built (false: built before version tracking).
    #[serde(default)]
    pub tracked: bool,
    #[serde(default)]
    pub items: Vec<UpgradeItem>,
    /// The update can run (it has an update to make).
    #[serde(default)]
    pub can_update: bool,
    /// The voice's training audio is on this machine; else the update estimates from the voice itself.
    #[serde(default)]
    pub recordings: bool,
    /// The user dismissed everything listed now.
    #[serde(default)]
    pub dismissed: bool,
    /// The user acknowledged the Library's banner: the badge stays, but it no longer calls for attention.
    #[serde(default)]
    pub seen: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct UpgradeItem {
    /// "update" or "rebuild".
    pub kind: String,
    /// The improvement in plain words, in English and in Japanese (the engine carries the text).
    pub en: String,
    #[serde(default)]
    pub ja: String,
}

impl UpgradeItem {
    pub fn text(&self) -> &str {
        if crate::i18n::is_japanese() && !self.ja.is_empty() { &self.ja } else { &self.en }
    }
}

impl Upgrade {
    /// Worth showing: something is listed and the user hasn't dismissed it.
    pub fn shows(&self) -> bool {
        self.level != "none" && !self.level.is_empty() && !self.items.is_empty() && !self.dismissed
    }

    /// Calls for attention: the Library's banner and its navigation count.
    pub fn calls(&self) -> bool {
        self.shows() && !self.seen
    }

    pub fn has(&self, kind: &str) -> bool {
        self.items.iter().any(|item| item.kind == kind)
    }
}

/// A voice and its checkpoints, which share its settings.
#[derive(Clone, Debug, Deserialize)]
pub struct Voice {
    pub name: String,
    /// Model names, oldest step first.
    pub checkpoints: Vec<String>,
    /// The checkpoint picking this voice loads: the one picked last, else the newest.
    pub checkpoint: String,
}

impl State {
    /// The voice the selected model belongs to.
    pub fn selected_voice(&self) -> Option<&Voice> {
        let selected = &self.settings.model_name;
        self.voices
            .iter()
            .find(|voice| voice.checkpoints.iter().any(|name| name == selected))
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Devices {
    pub inputs: Vec<Device>,
    pub outputs: Vec<Device>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Device {
    pub label: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Gpu {
    pub id: String,
    pub label: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct FileState {
    pub path: Option<String>,
    pub duration: Option<f64>,
    pub playing: bool,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Meters {
    pub input: f32,
    pub output: f32,
    pub monitor: f32,
    #[serde(default)]
    pub input_pitch_hz: f32,
    #[serde(default)]
    pub output_pitch_hz: f32,
    pub infer_ms: Option<u32>,
    /// Audio waiting between the mic and the output right now.
    #[serde(default)]
    pub queued_ms: Option<u32>,
    pub recording_seconds: Option<f64>,
    pub file_position: Option<f64>,
    /// How loud the output sounds to others (tools/loudness.py).
    #[serde(default)]
    pub loudness: Option<Loudness>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct Loudness {
    /// Speech loudness at the current output gain; `None` before any speech.
    pub lufs: Option<f32>,
    /// The loudness aimed for (LUFS).
    #[serde(default)]
    pub target_lufs: f32,
    pub speech_seconds: f32,
    /// Share of speech samples over full scale (squashed by the clipper).
    pub over_percent: f32,
    /// `"quiet"`, `"good"` or `"loud"`; `None` until enough speech is heard.
    pub verdict: Option<String>,
    /// Output-gain change (dB) that reaches the target.
    pub adjust_db: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ErrorInfo {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub details: Value,
}

#[derive(Clone, Debug)]
pub enum Event {
    /// Connected; commands can be sent through the handle.
    Connected(Handle),
    /// The connection dropped or the engine could not be started.
    Disconnected(String),
    /// Sent once per connection; `state` is `None` while the engine starts.
    Hello {
        state: Option<Box<State>>,
        init_error: Option<String>,
        /// The updater's state (None from an older engine).
        update: Option<crate::update::UpdateInfo>,
    },
    /// The updater's state changed.
    Update(crate::update::UpdateInfo),
    Ready(Box<State>),
    Fatal(String),
    State(Box<State>),
    Meters(Meters),
    Status {
        code: String,
        data: Value,
    },
    Error(ErrorInfo),
    Log(String),
    Response {
        id: u64,
        result: Result<Value, ErrorInfo>,
    },
}

/// Sends commands to the engine; cheap to clone.
#[derive(Clone, Debug)]
pub struct Handle {
    sender: mpsc::UnboundedSender<String>,
    next_id: Arc<AtomicU64>,
}

impl Handle {
    /// Queue one command; returns its request id for matching the response.
    pub fn send(&self, cmd: &str, args: Value) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let line = json!({"id": id, "cmd": cmd, "args": args}).to_string();
        // A closed channel means the connection is gone; the subscription
        // reports that separately as Event::Disconnected.
        let _ = self.sender.send(line);
        id
    }
}

/// This copy of the app's engine socket: one per app folder, so a window never talks to the
/// engine of another copy (an older release unpacked elsewhere, say). Matches
/// engine.protocol.default_socket_path().
pub fn socket_path() -> PathBuf {
    let runtime_dir = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let uid = current_uid();
            PathBuf::from(format!("/tmp/causalvc-realtime-{uid}"))
        });
    let name = match project_dir() {
        Some(dir) => format!("causalvc-realtime-{}.sock", app_key(&absolute(&dir))),
        None => String::from("causalvc-realtime.sock"),
    };
    runtime_dir.join(name)
}

/// The folder as a full path, without `.` or `..` parts (like Python's os.path.abspath and
/// normpath: symlinks are kept, so both sides see the same text).
fn absolute(dir: &Path) -> PathBuf {
    let full = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut out = PathBuf::new();
    for part in full.components() {
        match part {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// engine.protocol.app_key: 64-bit FNV-1a of the folder's path in UTF-8, as 16 hex digits.
fn app_key(dir: &Path) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in dir.to_string_lossy().as_bytes() {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn current_uid() -> u32 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self")
        .map(|meta| meta.uid())
        .unwrap_or(0)
}

/// The app folder: `CAUSALVC_REALTIME_DIR`, or the first ancestor of the
/// executable or working directory that contains `engine/server.py`.
pub fn project_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("CAUSALVC_REALTIME_DIR") {
        return Some(PathBuf::from(dir));
    }
    let starts = [std::env::current_exe().ok(), std::env::current_dir().ok()];
    starts.into_iter().flatten().find_map(|start| {
        start
            .ancestors()
            .find(|dir| dir.join("engine").join("server.py").is_file())
            .map(Path::to_path_buf)
    })
}

/// The engine's Python. The app shares the Python environment of the repository it lives in
/// (../.venv), the one run-training.sh installs; an environment of its own (./.venv) is only for
/// a copy of the app outside the repository, so one left behind by an older setup can't take over.
fn engine_python(root: &Path) -> PathBuf {
    [root.join(".."), root.to_path_buf()]
        .into_iter()
        .map(|dir| dir.join(".venv").join("bin").join("python"))
        .find(|python| python.is_file())
        .unwrap_or_else(|| root.join("..").join(".venv").join("bin").join("python"))
}

/// A shell command that mutes the monitor or listens on it again, for a keyboard shortcut set in
/// the desktop's own settings (Wayland lets no app take keys from the others).
pub fn monitor_toggle_command() -> Option<String> {
    let root = project_dir()?;
    let quote = |text: &str| format!("'{}'", text.replace('\'', "'\\''"));
    let inner = format!(
        "cd {} && exec {} -m engine.cli monitor toggle",
        quote(&root.to_string_lossy()),
        quote(&engine_python(&root).to_string_lossy()),
    );
    Some(format!("sh -c {}", quote(&inner)))
}

fn spawn_engine(socket: &Path) -> Result<(), String> {
    let root = project_dir().ok_or_else(|| {
        "Could not find the project folder (engine/server.py). Set CAUSALVC_REALTIME_DIR.".to_string()
    })?;
    let python = engine_python(&root);
    if !python.is_file() {
        return Err(format!(
            "Python environment not found: {}",
            python.display()
        ));
    }
    tokio::process::Command::new(&python)
        .args([
            "-m",
            "engine.server",
            "--exit-when-idle",
            ENGINE_IDLE_EXIT_SECONDS,
            "--socket",
        ])
        .arg(socket)
        .current_dir(&root)
        .stdin(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|error| format!("Could not start the engine ({}): {error}", python.display()))
}

/// Connect to a running engine, or start one and wait for its socket.
async fn connect() -> Result<UnixStream, String> {
    let socket = socket_path();
    if let Ok(stream) = UnixStream::connect(&socket).await {
        return Ok(stream);
    }
    spawn_engine(&socket)?;
    let deadline = tokio::time::Instant::now() + SPAWN_CONNECT_TIMEOUT;
    loop {
        tokio::time::sleep(Duration::from_millis(100)).await;
        match UnixStream::connect(&socket).await {
            Ok(stream) => return Ok(stream),
            Err(error) if tokio::time::Instant::now() >= deadline => {
                // engine.protocol.log_path: everything the engine printed since it started.
                let mut log = socket.clone().into_os_string();
                log.push(".log");
                return Err(format!(
                    "The engine did not open {}: {error}. Its log: {}",
                    socket.display(),
                    Path::new(&log).display()
                ));
            }
            Err(_) => {}
        }
    }
}

fn parse_line(line: &str) -> Option<Event> {
    let message: Value = serde_json::from_str(line).ok()?;
    if let Some(id) = message.get("id").and_then(Value::as_u64) {
        let result = if message.get("ok").and_then(Value::as_bool) == Some(true) {
            Ok(message.get("result").cloned().unwrap_or(Value::Null))
        } else {
            Err(serde_json::from_value(message.get("error")?.clone()).ok()?)
        };
        return Some(Event::Response { id, result });
    }
    let event = message.get("event")?.as_str()?;
    let data = message.get("data").cloned().unwrap_or(Value::Null);
    let state = |value: Value| serde_json::from_value::<State>(value).ok().map(Box::new);
    Some(match event {
        "hello" => Event::Hello {
            state: data.get("state").cloned().and_then(state),
            init_error: data
                .get("init_error")
                .and_then(Value::as_str)
                .map(String::from),
            update: data
                .get("update")
                .cloned()
                .and_then(|value| serde_json::from_value(value).ok()),
        },
        "update" => Event::Update(serde_json::from_value(data).ok()?),
        "ready" => Event::Ready(state(data)?),
        "state" => Event::State(state(data)?),
        "fatal" => Event::Fatal(data.get("message")?.as_str()?.to_string()),
        "meters" => Event::Meters(serde_json::from_value(data).ok()?),
        "status" => Event::Status {
            code: data.get("code")?.as_str()?.to_string(),
            data,
        },
        "error" => Event::Error(serde_json::from_value(data).ok()?),
        "log" => Event::Log(data.get("text")?.as_str()?.to_string()),
        _ => return None,
    })
}

/// Subscription stream: one engine connection at a time, reconnecting forever.
pub fn connection() -> impl Stream<Item = Event> {
    cosmic::iced::stream::channel(256, async |mut output| {
        let next_id = Arc::new(AtomicU64::new(1));
        loop {
            let stream = match connect().await {
                Ok(stream) => stream,
                Err(error) => {
                    let _ = output.send(Event::Disconnected(error)).await;
                    tokio::time::sleep(RECONNECT_DELAY * 3).await;
                    continue;
                }
            };
            let (read_half, mut write_half) = stream.into_split();
            let (sender, mut receiver) = mpsc::unbounded_channel::<String>();
            let handle = Handle {
                sender,
                next_id: next_id.clone(),
            };
            let _ = output.send(Event::Connected(handle)).await;

            let writer = tokio::spawn(async move {
                while let Some(mut line) = receiver.recv().await {
                    line.push('\n');
                    if write_half.write_all(line.as_bytes()).await.is_err() {
                        break;
                    }
                }
            });
            let mut lines = BufReader::new(read_half).lines();
            let reason = loop {
                match lines.next_line().await {
                    Ok(Some(line)) => {
                        if let Some(event) = parse_line(&line) {
                            let _ = output.send(event).await;
                        }
                    }
                    Ok(None) => break "The engine closed the connection.".to_string(),
                    Err(error) => break error.to_string(),
                }
            };
            writer.abort();
            let _ = output.send(Event::Disconnected(reason)).await;
            tokio::time::sleep(RECONNECT_DELAY).await;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_key_matches_the_engine() {
        // engine.protocol.app_key("/opt/causalvc/realtime"); also in realtime/tests/test_engine_server.py.
        assert_eq!(app_key(Path::new("/opt/causalvc/realtime")), "8f89d62bd5c3af82");
        assert_eq!(absolute(Path::new("/opt/causalvc/x/../realtime/.")), Path::new("/opt/causalvc/realtime"));
    }

    #[test]
    fn parses_responses() {
        match parse_line(r#"{"id":3,"ok":true,"result":{"paths":["a.wav"]}}"#) {
            Some(Event::Response {
                id: 3,
                result: Ok(value),
            }) => {
                assert_eq!(value["paths"][0], "a.wav");
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse_line(
            r#"{"id":4,"ok":false,"error":{"code":"no_model","message":"m","details":{}}}"#,
        ) {
            Some(Event::Response {
                id: 4,
                result: Err(error),
            }) => assert_eq!(error.code, "no_model"),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn parses_events_and_ignores_unknown_ones() {
        assert!(matches!(
            parse_line(r#"{"event":"meters","data":{"input":0.5,"output":0,"monitor":0,"infer_ms":null,"recording_seconds":null,"file_position":1.5}}"#),
            Some(Event::Meters(Meters { input, file_position: Some(_), .. })) if input == 0.5
        ));
        assert!(matches!(
            parse_line(
                r#"{"event":"hello","data":{"protocol":1,"ready":false,"init_error":null,"state":null}}"#
            ),
            Some(Event::Hello {
                state: None,
                init_error: None,
                update: None,
            })
        ));
        match parse_line(
            r#"{"event":"meters","data":{"input":0,"output":0,"monitor":0,"infer_ms":20,"recording_seconds":null,"file_position":null,"loudness":{"lufs":-23.7,"speech_seconds":12.3,"over_percent":0.0,"verdict":"quiet","adjust_db":7.5}}}"#,
        ) {
            Some(Event::Meters(meters)) => {
                let loudness = meters.loudness.expect("loudness");
                assert_eq!(loudness.verdict.as_deref(), Some("quiet"));
                assert_eq!(loudness.adjust_db, 7.5);
            }
            other => panic!("unexpected {other:?}"),
        }
        assert!(parse_line(r#"{"event":"future_thing","data":{}}"#).is_none());
        assert!(parse_line("not json").is_none());
    }
}
