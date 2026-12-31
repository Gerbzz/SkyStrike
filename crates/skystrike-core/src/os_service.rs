//! Cross-OS background service lifecycle abstraction ([`ServiceBackend`]) with
//! self-removal-safe uninstall ordering across Windows, Linux, and macOS:
//!
//! - [`WindowsTaskScheduler`]: Windows Task Scheduler 1.2 XML + PATH-free
//!   `%SystemRoot%\System32\schtasks.exe` execution & status parser.
//! - [`SystemdUser`]: Linux `systemd --user` unit generator + atomic install,
//!   `systemctl --user` control plane & `systemctl show` parser.
//! - [`Launchd`]: macOS `launchd` `LaunchAgents` XML 1.0 `.plist` generator +
//!   `launchctl bootstrap/bootout/kickstart/print` control plane.
//!
//! Self-removal safety invariant:
//! When a running SkyStrike daemon uninstalls itself ([`UninstallMode::SelfRemovalSafe`]),
//! persistent auto-start definitions are removed/disabled **before** signaling
//! termination so the OS service supervisor never kills the process mid-cleanup
//! or respawns it behind the uninstaller's back.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use thiserror::Error;

// ============================================================================
// Errors & Common Types
// ============================================================================

/// Errors produced by [`ServiceBackend`] planning, rendering, or execution.
#[derive(Debug, Clone, PartialEq, Eq, Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceError {
    #[error("invalid service name '{name}': {reason}")]
    InvalidServiceName { name: String, reason: String },
    #[error("invalid executable path '{path}': {reason}")]
    InvalidExecutablePath { path: String, reason: String },
    #[error("invalid service argument or environment entry: {0}")]
    InvalidArgument(String),
    #[error("service backend '{backend}' is not native to this host OS")]
    UnsupportedPlatform { backend: ServiceBackendKind },
    #[error("service command '{program}' failed (exit={exit_code:?}): {stderr}")]
    CommandFailed {
        program: String,
        exit_code: Option<i32>,
        stderr: String,
    },
    #[error("filesystem error at '{path}': {detail}")]
    Io { path: String, detail: String },
}

/// Concrete OS service manager implementation selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceBackendKind {
    WindowsTaskScheduler,
    SystemdUser,
    Launchd,
}

impl ServiceBackendKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WindowsTaskScheduler => "windows_task_scheduler",
            Self::SystemdUser => "systemd_user",
            Self::Launchd => "launchd",
        }
    }
}

impl fmt::Display for ServiceBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Installation scope of a managed background service.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceScope {
    #[default]
    CurrentUser,
    System,
}

/// Restart supervision policy enforced by the host service manager.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestartPolicy {
    Never,
    OnFailure {
        delay_secs: u32,
        max_burst: Option<u32>,
    },
    Always {
        delay_secs: u32,
    },
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self::OnFailure {
            delay_secs: 5,
            max_burst: Some(5),
        }
    }
}

/// Uninstall ordering mode protecting against premature supervisor termination.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UninstallMode {
    /// Stop the service first, then disable/remove its persisted definition.
    Normal,
    /// Disable and remove persisted auto-start definition FIRST, reload supervisor,
    /// and stop the running service LAST so a self-uninstalling daemon completes cleanup.
    #[default]
    SelfRemovalSafe,
}

/// Declarative specification of a SkyStrike background daemon/agent service.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceSpec {
    pub name: String,
    pub display_name: String,
    pub description: String,
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub working_dir: Option<PathBuf>,
    pub env: BTreeMap<String, String>,
    pub scope: ServiceScope,
    pub run_at_login: bool,
    pub restart: RestartPolicy,
    pub stdout_log: Option<PathBuf>,
    pub stderr_log: Option<PathBuf>,
}

impl ServiceSpec {
    /// Creates a user-scoped SkyStrike service spec with conservative defaults.
    pub fn new(name: impl Into<String>, executable: impl Into<PathBuf>) -> Self {
        let name_str = name.into();
        Self {
            display_name: format!("SkyStrike ({name_str})"),
            description: "SkyStrike Pure-Rust Desktop Automation Agent".into(),
            name: name_str,
            executable: executable.into(),
            args: Vec::new(),
            working_dir: None,
            env: BTreeMap::new(),
            scope: ServiceScope::CurrentUser,
            run_at_login: true,
            restart: RestartPolicy::default(),
            stdout_log: None,
            stderr_log: None,
        }
    }

    /// Validates all fields against control characters, path traversal, and invalid env names.
    pub fn validate(&self) -> Result<(), ServiceError> {
        validate_service_name(&self.name)?;
        let exe_str = self.executable.to_string_lossy();
        if exe_str.is_empty()
            || exe_str.contains('\0')
            || exe_str.contains('\r')
            || exe_str.contains('\n')
        {
            return Err(ServiceError::InvalidExecutablePath {
                path: exe_str.into_owned(),
                reason: "executable path must be non-empty without NUL/CR/LF".into(),
            });
        }
        if !is_plausible_absolute_path(&exe_str) {
            return Err(ServiceError::InvalidExecutablePath {
                path: exe_str.into_owned(),
                reason: "executable path must be absolute".into(),
            });
        }
        for arg in &self.args {
            if arg.contains('\0') || arg.contains('\r') || arg.contains('\n') {
                return Err(ServiceError::InvalidArgument(
                    "service argument contains NUL/CR/LF".into(),
                ));
            }
        }
        for (k, v) in &self.env {
            if k.is_empty()
                || !k.bytes().enumerate().all(|(i, b)| {
                    if i == 0 {
                        b.is_ascii_alphabetic() || b == b'_'
                    } else {
                        b.is_ascii_alphanumeric() || b == b'_'
                    }
                })
            {
                return Err(ServiceError::InvalidArgument(format!(
                    "invalid environment variable key '{k}'"
                )));
            }
            if v.contains('\0') || v.contains('\r') || v.contains('\n') {
                return Err(ServiceError::InvalidArgument(format!(
                    "environment variable '{k}' value contains NUL/CR/LF"
                )));
            }
        }
        Ok(())
    }
}

/// Validates a canonical service identifier (`[A-Za-z0-9._-]`, 1..=96 chars, no `..`).
pub fn validate_service_name(name: &str) -> Result<(), ServiceError> {
    if name.is_empty() || name.len() > 96 {
        return Err(ServiceError::InvalidServiceName {
            name: name.to_owned(),
            reason: "length must be 1..=96 ASCII bytes".into(),
        });
    }
    if name.starts_with('.') || name.starts_with('-') || name.contains("..") {
        return Err(ServiceError::InvalidServiceName {
            name: name.to_owned(),
            reason: "must not start with '.' or '-' or contain '..'".into(),
        });
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ServiceError::InvalidServiceName {
            name: name.to_owned(),
            reason: "only ASCII [A-Za-z0-9._-] characters are permitted".into(),
        });
    }
    Ok(())
}

/// Returns `true` for POSIX (`/usr/...`), Windows drive (`C:\...`), or UNC (`\\...`) absolute paths.
fn is_plausible_absolute_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.starts_with(b"/") || bytes.starts_with(b"\\\\") {
        return true;
    }
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

/// Live runtime state of an installed OS service.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceState {
    NotInstalled,
    Stopped,
    Running {
        pid: Option<u32>,
    },
    Failed {
        exit_code: Option<i32>,
        reason: String,
    },
    Unknown,
}

/// Structured status snapshot returned by [`ServiceBackend`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceStatus {
    pub backend: ServiceBackendKind,
    pub name: String,
    pub state: ServiceState,
    pub unit_path: Option<PathBuf>,
    pub enabled: bool,
}

/// Single discrete step inside an inspectable [`ServicePlan`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceStep {
    WriteFile {
        path: PathBuf,
        contents: String,
        mode_octal: u32,
    },
    RemoveFileIfExists {
        path: PathBuf,
    },
    RunCommand {
        program: String,
        args: Vec<String>,
        ignore_failure: bool,
        description: String,
    },
}

/// Ordered sequence of filesystem and OS supervisor steps for dry-run inspection or execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServicePlan {
    pub backend: ServiceBackendKind,
    pub service_name: String,
    pub self_removal_safe: bool,
    pub steps: Vec<ServiceStep>,
}

// ============================================================================
// ServiceBackend Trait
// ============================================================================

/// Unified cross-OS service lifecycle contract.
pub trait ServiceBackend {
    fn kind(&self) -> ServiceBackendKind;
    fn unit_path(&self, name: &str) -> Result<PathBuf, ServiceError>;
    fn render_definition(&self, spec: &ServiceSpec) -> Result<String, ServiceError>;
    fn plan_install(&self, spec: &ServiceSpec) -> Result<ServicePlan, ServiceError>;
    fn plan_uninstall(&self, name: &str, mode: UninstallMode) -> Result<ServicePlan, ServiceError>;
    fn plan_start(&self, name: &str) -> Result<ServicePlan, ServiceError>;
    fn plan_stop(&self, name: &str) -> Result<ServicePlan, ServiceError>;
    fn plan_status(&self, name: &str) -> Result<ServicePlan, ServiceError>;

    fn install(&self, spec: &ServiceSpec) -> Result<ServiceStatus, ServiceError>;
    fn uninstall(&self, name: &str, mode: UninstallMode) -> Result<(), ServiceError>;
    fn start(&self, name: &str) -> Result<ServiceStatus, ServiceError>;
    fn stop(&self, name: &str) -> Result<ServiceStatus, ServiceError>;
    fn status(&self, name: &str) -> Result<ServiceStatus, ServiceError>;
}

// ============================================================================
// 1. WindowsTaskScheduler Backend
// ============================================================================

/// Windows Task Scheduler (`ITaskService` / XML 1.2 + PATH-free `schtasks.exe`) service backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowsTaskScheduler {
    /// Folder namespace inside Windows Task Scheduler (default `\SkyStrike`).
    pub task_folder: String,
    /// Directory where rendered XML task definitions are persisted before registration.
    pub staging_dir: PathBuf,
    /// Anchored path to `schtasks.exe` (`%SystemRoot%\System32\schtasks.exe`).
    pub schtasks_exe: PathBuf,
}

impl Default for WindowsTaskScheduler {
    fn default() -> Self {
        let sys_root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_owned());
        let local_app =
            std::env::var("LOCALAPPDATA").unwrap_or_else(|_| r"C:\ProgramData".to_owned());
        Self {
            task_folder: r"\SkyStrike".to_owned(),
            staging_dir: PathBuf::from(local_app).join("SkyStrike").join("tasks"),
            schtasks_exe: PathBuf::from(sys_root)
                .join("System32")
                .join("schtasks.exe"),
        }
    }
}

impl WindowsTaskScheduler {
    /// Creates a [`WindowsTaskScheduler`] with explicit staging dir and `schtasks.exe` path.
    pub fn with_paths(staging_dir: impl Into<PathBuf>, schtasks_exe: impl Into<PathBuf>) -> Self {
        Self {
            task_folder: r"\SkyStrike".to_owned(),
            staging_dir: staging_dir.into(),
            schtasks_exe: schtasks_exe.into(),
        }
    }

    /// Returns the full Task Scheduler path `\SkyStrike\<name>`.
    pub fn task_name(&self, name: &str) -> Result<String, ServiceError> {
        validate_service_name(name)?;
        let folder = self.task_folder.trim_end_matches('\\');
        Ok(format!(r"{folder}\{name}"))
    }

    /// Parses `schtasks /Query /FO LIST /V` stdout into a [`ServiceStatus`].
    pub fn parse_query_output(&self, name: &str, stdout: &str) -> ServiceStatus {
        let mut status_val = String::new();
        let mut last_result: Option<i32> = None;
        let mut enabled = true;
        for line in stdout.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "status" => status_val = val.to_ascii_lowercase(),
                    "scheduled task state" => {
                        enabled = !val.eq_ignore_ascii_case("disabled");
                    }
                    "last result" => {
                        last_result = val.parse::<i32>().ok();
                    }
                    _ => {}
                }
            }
        }
        let state = match status_val.as_str() {
            "running" => ServiceState::Running { pid: None },
            "ready" | "queued" => ServiceState::Stopped,
            "disabled" => {
                enabled = false;
                ServiceState::Stopped
            }
            "" => ServiceState::NotInstalled,
            other => {
                if let Some(code) = last_result
                    && code != 0
                {
                    ServiceState::Failed {
                        exit_code: Some(code),
                        reason: format!("task status={other}"),
                    }
                } else {
                    ServiceState::Unknown
                }
            }
        };
        ServiceStatus {
            backend: ServiceBackendKind::WindowsTaskScheduler,
            name: name.to_owned(),
            state,
            unit_path: self.unit_path(name).ok(),
            enabled,
        }
    }
}

impl ServiceBackend for WindowsTaskScheduler {
    fn kind(&self) -> ServiceBackendKind {
        ServiceBackendKind::WindowsTaskScheduler
    }

    fn unit_path(&self, name: &str) -> Result<PathBuf, ServiceError> {
        validate_service_name(name)?;
        Ok(self.staging_dir.join(format!("{name}.xml")))
    }

    fn render_definition(&self, spec: &ServiceSpec) -> Result<String, ServiceError> {
        spec.validate()?;
        let logon_trigger = if spec.run_at_login {
            "    <LogonTrigger>\n      <Enabled>true</Enabled>\n    </LogonTrigger>\n"
        } else {
            ""
        };
        let restart_xml = match spec.restart {
            RestartPolicy::Never => String::new(),
            RestartPolicy::OnFailure {
                delay_secs,
                max_burst,
            } => {
                let count = max_burst.unwrap_or(3).clamp(1, 999);
                format!(
                    "    <RestartOnFailure>\n      <Interval>PT{}S</Interval>\n      <Count>{}</Count>\n    </RestartOnFailure>\n",
                    delay_secs.max(1),
                    count
                )
            }
            RestartPolicy::Always { delay_secs } => format!(
                "    <RestartOnFailure>\n      <Interval>PT{}S</Interval>\n      <Count>999</Count>\n    </RestartOnFailure>\n",
                delay_secs.max(1)
            ),
        };
        let run_level = match spec.scope {
            ServiceScope::CurrentUser => "LeastPrivilege",
            ServiceScope::System => "HighestAvailable",
        };
        let args_joined = quote_windows_args(&spec.args);
        let args_xml = if args_joined.is_empty() {
            String::new()
        } else {
            format!(
                "      <Arguments>{}</Arguments>\n",
                xml_escape(&args_joined)
            )
        };
        let wd_xml = match &spec.working_dir {
            Some(dir) => format!(
                "      <WorkingDirectory>{}</WorkingDirectory>\n",
                xml_escape(&dir.to_string_lossy())
            ),
            None => String::new(),
        };

        Ok(format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\n\
  <RegistrationInfo>\n\
    <Description>{desc}</Description>\n\
    <URI>{uri}</URI>\n\
  </RegistrationInfo>\n\
  <Triggers>\n\
{logon_trigger}  </Triggers>\n\
  <Principals>\n\
    <Principal id=\"Author\">\n\
      <LogonType>InteractiveToken</LogonType>\n\
      <RunLevel>{run_level}</RunLevel>\n\
    </Principal>\n\
  </Principals>\n\
  <Settings>\n\
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\n\
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\n\
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\n\
    <AllowHardTerminate>true</AllowHardTerminate>\n\
    <StartWhenAvailable>true</StartWhenAvailable>\n\
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>\n\
    <AllowStartOnDemand>true</AllowStartOnDemand>\n\
    <Enabled>true</Enabled>\n\
    <Hidden>false</Hidden>\n\
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\n\
    <Priority>7</Priority>\n\
{restart_xml}  </Settings>\n\
  <Actions Context=\"Author\">\n\
    <Exec>\n\
      <Command>{cmd}</Command>\n\
{args_xml}{wd_xml}    </Exec>\n\
  </Actions>\n\
</Task>\n",
            desc = xml_escape(&spec.description),
            uri = xml_escape(&self.task_name(&spec.name)?),
            logon_trigger = logon_trigger,
            run_level = run_level,
            restart_xml = restart_xml,
            cmd = xml_escape(&spec.executable.to_string_lossy()),
            args_xml = args_xml,
            wd_xml = wd_xml,
        ))
    }

    fn plan_install(&self, spec: &ServiceSpec) -> Result<ServicePlan, ServiceError> {
        let xml = self.render_definition(spec)?;
        let xml_path = self.unit_path(&spec.name)?;
        let task_name = self.task_name(&spec.name)?;
        let prog = self.schtasks_exe.to_string_lossy().into_owned();
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: spec.name.clone(),
            self_removal_safe: false,
            steps: vec![
                ServiceStep::WriteFile {
                    path: xml_path.clone(),
                    contents: xml,
                    mode_octal: 0o600,
                },
                ServiceStep::RunCommand {
                    program: prog,
                    args: vec![
                        "/Create".into(),
                        "/TN".into(),
                        task_name,
                        "/XML".into(),
                        xml_path.to_string_lossy().into_owned(),
                    ],
                    ignore_failure: false,
                    description: "Register Windows Task Scheduler definition".into(),
                },
            ],
        })
    }

    fn plan_uninstall(&self, name: &str, mode: UninstallMode) -> Result<ServicePlan, ServiceError> {
        let task_name = self.task_name(name)?;
        let xml_path = self.unit_path(name)?;
        let prog = self.schtasks_exe.to_string_lossy().into_owned();

        let end_step = ServiceStep::RunCommand {
            program: prog.clone(),
            args: vec!["/End".into(), "/TN".into(), task_name.clone()],
            ignore_failure: true,
            description: "Stop running Windows scheduled task".into(),
        };
        let delete_step = ServiceStep::RunCommand {
            program: prog,
            args: vec!["/Delete".into(), "/TN".into(), task_name, "/F".into()],
            ignore_failure: false,
            description: "Delete Windows Task Scheduler registration".into(),
        };
        let rm_xml_step = ServiceStep::RemoveFileIfExists { path: xml_path };

        let steps = match mode {
            UninstallMode::Normal => vec![end_step, delete_step, rm_xml_step],
            // Self-removal-safe: delete scheduled registration & XML FIRST so Task Scheduler
            // cannot restart the agent, then end the running instance LAST.
            UninstallMode::SelfRemovalSafe => vec![delete_step, rm_xml_step, end_step],
        };

        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: mode == UninstallMode::SelfRemovalSafe,
            steps,
        })
    }

    fn plan_start(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let task_name = self.task_name(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.schtasks_exe.to_string_lossy().into_owned(),
                args: vec!["/Run".into(), "/TN".into(), task_name],
                ignore_failure: false,
                description: "Start Windows scheduled task".into(),
            }],
        })
    }

    fn plan_stop(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let task_name = self.task_name(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.schtasks_exe.to_string_lossy().into_owned(),
                args: vec!["/End".into(), "/TN".into(), task_name],
                ignore_failure: false,
                description: "Stop Windows scheduled task".into(),
            }],
        })
    }

    fn plan_status(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let task_name = self.task_name(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.schtasks_exe.to_string_lossy().into_owned(),
                args: vec![
                    "/Query".into(),
                    "/TN".into(),
                    task_name,
                    "/FO".into(),
                    "LIST".into(),
                    "/V".into(),
                ],
                ignore_failure: true,
                description: "Query Windows Task Scheduler status".into(),
            }],
        })
    }

    fn install(&self, spec: &ServiceSpec) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_install(spec)?;
        execute_plan(&plan)?;
        self.status(&spec.name)
    }

    fn uninstall(&self, name: &str, mode: UninstallMode) -> Result<(), ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_uninstall(name, mode)?;
        let _ = execute_plan(&plan)?;
        Ok(())
    }

    fn start(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_start(name)?;
        execute_plan(&plan)?;
        self.status(name)
    }

    fn stop(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_stop(name)?;
        execute_plan(&plan)?;
        self.status(name)
    }

    fn status(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_status(name)?;
        let stdout = execute_plan(&plan)?;
        Ok(self.parse_query_output(name, &stdout))
    }
}

// ============================================================================
// 2. SystemdUser Backend (Linux)
// ============================================================================

/// Linux `systemd --user` service backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemdUser {
    /// Target directory for `.service` unit files (`$XDG_CONFIG_HOME/systemd/user`).
    pub unit_dir: PathBuf,
    /// `systemctl` binary path (default `/usr/bin/systemctl` or `systemctl`).
    pub systemctl_bin: String,
}

impl Default for SystemdUser {
    fn default() -> Self {
        let unit_dir = if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            PathBuf::from(xdg).join("systemd").join("user")
        } else {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned());
            PathBuf::from(home)
                .join(".config")
                .join("systemd")
                .join("user")
        };
        Self {
            unit_dir,
            systemctl_bin: "systemctl".to_owned(),
        }
    }
}

impl SystemdUser {
    /// Creates a [`SystemdUser`] instance rooted at `unit_dir`.
    pub fn with_unit_dir(unit_dir: impl Into<PathBuf>) -> Self {
        Self {
            unit_dir: unit_dir.into(),
            systemctl_bin: "systemctl".to_owned(),
        }
    }

    /// Canonical unit filename `<name>.service`.
    pub fn unit_name(&self, name: &str) -> Result<String, ServiceError> {
        validate_service_name(name)?;
        if name.ends_with(".service") {
            Ok(name.to_owned())
        } else {
            Ok(format!("{name}.service"))
        }
    }

    /// Parses `systemctl --user show` output into a [`ServiceStatus`].
    pub fn parse_show_output(&self, name: &str, stdout: &str) -> ServiceStatus {
        let mut load_state = "";
        let mut active_state = "";
        let mut sub_state = "";
        let mut main_pid: Option<u32> = None;
        let mut exec_status: Option<i32> = None;
        let mut unit_file_state = "";

        for line in stdout.lines() {
            if let Some((k, v)) = line.split_once('=') {
                match k.trim() {
                    "LoadState" => load_state = v.trim(),
                    "ActiveState" => active_state = v.trim(),
                    "SubState" => sub_state = v.trim(),
                    "MainPID" => {
                        main_pid = v.trim().parse::<u32>().ok().filter(|&p| p > 0);
                    }
                    "ExecMainStatus" => {
                        exec_status = v.trim().parse::<i32>().ok();
                    }
                    "UnitFileState" => unit_file_state = v.trim(),
                    _ => {}
                }
            }
        }

        let state = if load_state == "not-found" || active_state.is_empty() {
            ServiceState::NotInstalled
        } else {
            match active_state {
                "active" | "reloading" | "activating" => ServiceState::Running { pid: main_pid },
                "inactive" | "deactivating" => ServiceState::Stopped,
                "failed" => ServiceState::Failed {
                    exit_code: exec_status,
                    reason: format!("systemd substate={sub_state}"),
                },
                _ => ServiceState::Unknown,
            }
        };

        ServiceStatus {
            backend: ServiceBackendKind::SystemdUser,
            name: name.to_owned(),
            state,
            unit_path: self.unit_path(name).ok(),
            enabled: matches!(unit_file_state, "enabled" | "enabled-runtime" | "static"),
        }
    }
}

impl ServiceBackend for SystemdUser {
    fn kind(&self) -> ServiceBackendKind {
        ServiceBackendKind::SystemdUser
    }

    fn unit_path(&self, name: &str) -> Result<PathBuf, ServiceError> {
        let unit = self.unit_name(name)?;
        Ok(self.unit_dir.join(unit))
    }

    fn render_definition(&self, spec: &ServiceSpec) -> Result<String, ServiceError> {
        spec.validate()?;
        let mut out = String::new();
        out.push_str("[Unit]\n");
        out.push_str(&format!(
            "Description={}\n",
            sanitize_systemd_line(&spec.description)
        ));
        out.push_str("After=graphical-session.target\n");
        out.push_str("PartOf=graphical-session.target\n\n");

        out.push_str("[Service]\n");
        out.push_str("Type=simple\n");

        let mut exec_parts = vec![quote_systemd_arg(&spec.executable.to_string_lossy())];
        for arg in &spec.args {
            exec_parts.push(quote_systemd_arg(arg));
        }
        out.push_str(&format!("ExecStart={}\n", exec_parts.join(" ")));

        if let Some(wd) = &spec.working_dir {
            out.push_str(&format!(
                "WorkingDirectory={}\n",
                quote_systemd_arg(&wd.to_string_lossy())
            ));
        }

        for (k, v) in &spec.env {
            out.push_str(&format!(
                "Environment={}\n",
                quote_systemd_arg(&format!("{k}={v}"))
            ));
        }

        match spec.restart {
            RestartPolicy::Never => {
                out.push_str("Restart=no\n");
            }
            RestartPolicy::OnFailure {
                delay_secs,
                max_burst,
            } => {
                out.push_str("Restart=on-failure\n");
                out.push_str(&format!("RestartSec={}\n", delay_secs.max(1)));
                if let Some(burst) = max_burst {
                    out.push_str(&format!("StartLimitBurst={}\n", burst.max(1)));
                }
            }
            RestartPolicy::Always { delay_secs } => {
                out.push_str("Restart=always\n");
                out.push_str(&format!("RestartSec={}\n", delay_secs.max(1)));
            }
        }

        if let Some(stdout) = &spec.stdout_log {
            out.push_str(&format!(
                "StandardOutput=append:{}\n",
                sanitize_systemd_line(&stdout.to_string_lossy())
            ));
        }
        if let Some(stderr) = &spec.stderr_log {
            out.push_str(&format!(
                "StandardError=append:{}\n",
                sanitize_systemd_line(&stderr.to_string_lossy())
            ));
        }

        out.push_str("NoNewPrivileges=yes\n");
        out.push_str("PrivateTmp=yes\n\n");

        out.push_str("[Install]\n");
        if spec.run_at_login {
            out.push_str("WantedBy=default.target\n");
        }
        Ok(out)
    }

    fn plan_install(&self, spec: &ServiceSpec) -> Result<ServicePlan, ServiceError> {
        let unit_body = self.render_definition(spec)?;
        let path = self.unit_path(&spec.name)?;
        let unit = self.unit_name(&spec.name)?;
        let mut steps = vec![
            ServiceStep::WriteFile {
                path,
                contents: unit_body,
                mode_octal: 0o600,
            },
            ServiceStep::RunCommand {
                program: self.systemctl_bin.clone(),
                args: vec!["--user".into(), "daemon-reload".into()],
                ignore_failure: false,
                description: "Reload systemd user manager configuration".into(),
            },
        ];
        if spec.run_at_login {
            steps.push(ServiceStep::RunCommand {
                program: self.systemctl_bin.clone(),
                args: vec!["--user".into(), "enable".into(), unit],
                ignore_failure: false,
                description: "Enable systemd user unit on login".into(),
            });
        }
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: spec.name.clone(),
            self_removal_safe: false,
            steps,
        })
    }

    fn plan_uninstall(&self, name: &str, mode: UninstallMode) -> Result<ServicePlan, ServiceError> {
        let path = self.unit_path(name)?;
        let unit = self.unit_name(name)?;

        let disable_step = ServiceStep::RunCommand {
            program: self.systemctl_bin.clone(),
            args: vec!["--user".into(), "disable".into(), unit.clone()],
            ignore_failure: true,
            description: "Disable systemd user unit".into(),
        };
        let remove_step = ServiceStep::RemoveFileIfExists { path };
        let reload_step = ServiceStep::RunCommand {
            program: self.systemctl_bin.clone(),
            args: vec!["--user".into(), "daemon-reload".into()],
            ignore_failure: true,
            description: "Reload systemd user manager after removal".into(),
        };
        let stop_step = ServiceStep::RunCommand {
            program: self.systemctl_bin.clone(),
            args: vec!["--user".into(), "stop".into(), unit],
            ignore_failure: true,
            description: "Stop running systemd user unit".into(),
        };

        let steps = match mode {
            UninstallMode::Normal => vec![stop_step, disable_step, remove_step, reload_step],
            // Self-removal-safe: disable, remove unit file, and daemon-reload FIRST
            // so SIGTERM from `stop` arrives strictly after all persistent state is cleaned.
            UninstallMode::SelfRemovalSafe => {
                vec![disable_step, remove_step, reload_step, stop_step]
            }
        };

        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: mode == UninstallMode::SelfRemovalSafe,
            steps,
        })
    }

    fn plan_start(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let unit = self.unit_name(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.systemctl_bin.clone(),
                args: vec!["--user".into(), "start".into(), unit],
                ignore_failure: false,
                description: "Start systemd user unit".into(),
            }],
        })
    }

    fn plan_stop(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let unit = self.unit_name(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.systemctl_bin.clone(),
                args: vec!["--user".into(), "stop".into(), unit],
                ignore_failure: false,
                description: "Stop systemd user unit".into(),
            }],
        })
    }

    fn plan_status(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let unit = self.unit_name(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.systemctl_bin.clone(),
                args: vec![
                    "--user".into(),
                    "show".into(),
                    "--property=LoadState,ActiveState,SubState,MainPID,ExecMainStatus,UnitFileState"
                        .into(),
                    unit,
                ],
                ignore_failure: true,
                description: "Query systemd user unit properties".into(),
            }],
        })
    }

    fn install(&self, spec: &ServiceSpec) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_install(spec)?;
        execute_plan(&plan)?;
        self.status(&spec.name)
    }

    fn uninstall(&self, name: &str, mode: UninstallMode) -> Result<(), ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_uninstall(name, mode)?;
        let _ = execute_plan(&plan)?;
        Ok(())
    }

    fn start(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_start(name)?;
        execute_plan(&plan)?;
        self.status(name)
    }

    fn stop(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_stop(name)?;
        execute_plan(&plan)?;
        self.status(name)
    }

    fn status(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_status(name)?;
        let stdout = execute_plan(&plan)?;
        Ok(self.parse_show_output(name, &stdout))
    }
}

// ============================================================================
// 3. Launchd Backend (macOS)
// ============================================================================

/// macOS `launchd` (`~/Library/LaunchAgents`) service backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launchd {
    /// Directory storing `.plist` LaunchAgent definitions.
    pub agents_dir: PathBuf,
    /// Reverse-DNS prefix applied when `name` is not already dot-qualified.
    pub label_prefix: String,
    /// Numeric macOS GUI user ID (`gui/<uid>` domain).
    pub uid: u32,
    /// `launchctl` executable path (default `/bin/launchctl`).
    pub launchctl_bin: String,
}

impl Default for Launchd {
    fn default() -> Self {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_owned());
        Self {
            agents_dir: PathBuf::from(home).join("Library").join("LaunchAgents"),
            label_prefix: "com.skystrike".to_owned(),
            uid: current_unix_uid().unwrap_or(501),
            launchctl_bin: "/bin/launchctl".to_owned(),
        }
    }
}

impl Launchd {
    /// Creates a [`Launchd`] backend rooted at `agents_dir` for `uid`.
    pub fn with_dir_and_uid(agents_dir: impl Into<PathBuf>, uid: u32) -> Self {
        Self {
            agents_dir: agents_dir.into(),
            label_prefix: "com.skystrike".to_owned(),
            uid,
            launchctl_bin: "/bin/launchctl".to_owned(),
        }
    }

    /// Resolves the canonical reverse-DNS launchd label (`com.skystrike.<name>`).
    pub fn label_for(&self, name: &str) -> Result<String, ServiceError> {
        validate_service_name(name)?;
        if name.contains('.') {
            Ok(name.to_owned())
        } else {
            Ok(format!(
                "{}.{name}",
                self.label_prefix.trim_end_matches('.')
            ))
        }
    }

    fn domain_target(&self) -> String {
        format!("gui/{}", self.uid)
    }

    fn service_target(&self, name: &str) -> Result<String, ServiceError> {
        Ok(format!(
            "{}/{}",
            self.domain_target(),
            self.label_for(name)?
        ))
    }

    /// Parses `launchctl print gui/<uid>/<label>` output into a [`ServiceStatus`].
    pub fn parse_print_output(&self, name: &str, stdout: &str) -> ServiceStatus {
        let mut state_text = "";
        let mut pid: Option<u32> = None;
        let mut last_exit: Option<i32> = None;
        for line in stdout.lines() {
            let trimmed = line.trim();
            if let Some((k, v)) = trimmed.split_once('=') {
                let key = k.trim();
                let val = v.trim();
                match key {
                    "state" => state_text = val,
                    "pid" => pid = val.parse::<u32>().ok().filter(|&p| p > 0),
                    "last exit code" => last_exit = val.parse::<i32>().ok(),
                    _ => {}
                }
            }
        }
        let unit_path = self.unit_path(name).ok();
        let state = match state_text {
            "running" => ServiceState::Running { pid },
            "waiting" | "not running" | "spawn scheduled" => ServiceState::Stopped,
            "" => ServiceState::NotInstalled,
            other => {
                if let Some(code) = last_exit
                    && code != 0
                {
                    ServiceState::Failed {
                        exit_code: Some(code),
                        reason: format!("launchd state={other}"),
                    }
                } else {
                    ServiceState::Unknown
                }
            }
        };
        let enabled = !matches!(state, ServiceState::NotInstalled);
        ServiceStatus {
            backend: ServiceBackendKind::Launchd,
            name: name.to_owned(),
            state,
            unit_path,
            enabled,
        }
    }
}

impl ServiceBackend for Launchd {
    fn kind(&self) -> ServiceBackendKind {
        ServiceBackendKind::Launchd
    }

    fn unit_path(&self, name: &str) -> Result<PathBuf, ServiceError> {
        let label = self.label_for(name)?;
        Ok(self.agents_dir.join(format!("{label}.plist")))
    }

    fn render_definition(&self, spec: &ServiceSpec) -> Result<String, ServiceError> {
        spec.validate()?;
        let label = self.label_for(&spec.name)?;
        let mut out = String::new();
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        out.push_str("<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n");
        out.push_str("<plist version=\"1.0\">\n<dict>\n");
        out.push_str(&format!(
            "  <key>Label</key>\n  <string>{}</string>\n",
            xml_escape(&label)
        ));

        out.push_str("  <key>ProgramArguments</key>\n  <array>\n");
        out.push_str(&format!(
            "    <string>{}</string>\n",
            xml_escape(&spec.executable.to_string_lossy())
        ));
        for arg in &spec.args {
            out.push_str(&format!("    <string>{}</string>\n", xml_escape(arg)));
        }
        out.push_str("  </array>\n");

        if let Some(wd) = &spec.working_dir {
            out.push_str(&format!(
                "  <key>WorkingDirectory</key>\n  <string>{}</string>\n",
                xml_escape(&wd.to_string_lossy())
            ));
        }

        if !spec.env.is_empty() {
            out.push_str("  <key>EnvironmentVariables</key>\n  <dict>\n");
            for (k, v) in &spec.env {
                out.push_str(&format!(
                    "    <key>{}</key>\n    <string>{}</string>\n",
                    xml_escape(k),
                    xml_escape(v)
                ));
            }
            out.push_str("  </dict>\n");
        }

        out.push_str(&format!(
            "  <key>RunAtLoad</key>\n  <{}/>\n",
            if spec.run_at_login { "true" } else { "false" }
        ));

        match spec.restart {
            RestartPolicy::Never => {
                out.push_str("  <key>KeepAlive</key>\n  <false/>\n");
            }
            RestartPolicy::OnFailure { delay_secs, .. } => {
                out.push_str(
                    "  <key>KeepAlive</key>\n  <dict>\n    <key>SuccessfulExit</key>\n    <false/>\n  </dict>\n",
                );
                out.push_str(&format!(
                    "  <key>ThrottleInterval</key>\n  <integer>{}</integer>\n",
                    delay_secs.max(1)
                ));
            }
            RestartPolicy::Always { delay_secs } => {
                out.push_str("  <key>KeepAlive</key>\n  <true/>\n");
                out.push_str(&format!(
                    "  <key>ThrottleInterval</key>\n  <integer>{}</integer>\n",
                    delay_secs.max(1)
                ));
            }
        }

        out.push_str("  <key>LimitLoadToSessionType</key>\n  <string>Aqua</string>\n");
        out.push_str("  <key>ProcessType</key>\n  <string>Interactive</string>\n");

        if let Some(stdout) = &spec.stdout_log {
            out.push_str(&format!(
                "  <key>StandardOutPath</key>\n  <string>{}</string>\n",
                xml_escape(&stdout.to_string_lossy())
            ));
        }
        if let Some(stderr) = &spec.stderr_log {
            out.push_str(&format!(
                "  <key>StandardErrorPath</key>\n  <string>{}</string>\n",
                xml_escape(&stderr.to_string_lossy())
            ));
        }

        out.push_str("</dict>\n</plist>\n");
        Ok(out)
    }

    fn plan_install(&self, spec: &ServiceSpec) -> Result<ServicePlan, ServiceError> {
        let plist = self.render_definition(spec)?;
        let plist_path = self.unit_path(&spec.name)?;
        let domain = self.domain_target();
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: spec.name.clone(),
            self_removal_safe: false,
            steps: vec![
                ServiceStep::WriteFile {
                    path: plist_path.clone(),
                    contents: plist,
                    mode_octal: 0o600,
                },
                ServiceStep::RunCommand {
                    program: self.launchctl_bin.clone(),
                    args: vec![
                        "bootstrap".into(),
                        domain,
                        plist_path.to_string_lossy().into_owned(),
                    ],
                    ignore_failure: false,
                    description: "Bootstrap macOS launchd LaunchAgent".into(),
                },
            ],
        })
    }

    fn plan_uninstall(&self, name: &str, mode: UninstallMode) -> Result<ServicePlan, ServiceError> {
        let plist_path = self.unit_path(name)?;
        let target = self.service_target(name)?;
        let remove_plist = ServiceStep::RemoveFileIfExists { path: plist_path };
        let bootout = ServiceStep::RunCommand {
            program: self.launchctl_bin.clone(),
            args: vec!["bootout".into(), target],
            ignore_failure: true,
            description: "Bootout macOS launchd LaunchAgent".into(),
        };

        let steps = match mode {
            UninstallMode::Normal => vec![bootout, remove_plist],
            // Self-removal-safe: delete `.plist` on disk FIRST so launchd cannot reload
            // across crash/re-login, then call `bootout` LAST.
            UninstallMode::SelfRemovalSafe => vec![remove_plist, bootout],
        };

        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: mode == UninstallMode::SelfRemovalSafe,
            steps,
        })
    }

    fn plan_start(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let target = self.service_target(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.launchctl_bin.clone(),
                args: vec!["kickstart".into(), "-k".into(), target],
                ignore_failure: false,
                description: "Kickstart macOS launchd agent".into(),
            }],
        })
    }

    fn plan_stop(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let target = self.service_target(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.launchctl_bin.clone(),
                args: vec!["kill".into(), "SIGTERM".into(), target],
                ignore_failure: false,
                description: "Send SIGTERM to macOS launchd agent".into(),
            }],
        })
    }

    fn plan_status(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        let target = self.service_target(name)?;
        Ok(ServicePlan {
            backend: self.kind(),
            service_name: name.to_owned(),
            self_removal_safe: false,
            steps: vec![ServiceStep::RunCommand {
                program: self.launchctl_bin.clone(),
                args: vec!["print".into(), target],
                ignore_failure: true,
                description: "Inspect macOS launchd agent state".into(),
            }],
        })
    }

    fn install(&self, spec: &ServiceSpec) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_install(spec)?;
        execute_plan(&plan)?;
        self.status(&spec.name)
    }

    fn uninstall(&self, name: &str, mode: UninstallMode) -> Result<(), ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_uninstall(name, mode)?;
        let _ = execute_plan(&plan)?;
        Ok(())
    }

    fn start(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_start(name)?;
        execute_plan(&plan)?;
        self.status(name)
    }

    fn stop(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_stop(name)?;
        execute_plan(&plan)?;
        self.status(name)
    }

    fn status(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        ensure_host_os(self.kind())?;
        let plan = self.plan_status(name)?;
        let stdout = execute_plan(&plan)?;
        Ok(self.parse_print_output(name, &stdout))
    }
}

// ============================================================================
// Static-Dispatch NativeServiceBackend
// ============================================================================

/// Zero-overhead static-dispatch enum selecting the host OS [`ServiceBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NativeServiceBackend {
    Windows(WindowsTaskScheduler),
    Systemd(SystemdUser),
    Launchd(Launchd),
}

impl NativeServiceBackend {
    /// Returns the default service backend for the compiled target OS.
    pub fn current() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::Windows(WindowsTaskScheduler::default())
        }
        #[cfg(target_os = "macos")]
        {
            Self::Launchd(Launchd::default())
        }
        #[cfg(not(any(target_os = "windows", target_os = "macos")))]
        {
            Self::Systemd(SystemdUser::default())
        }
    }
}

macro_rules! dispatch_service {
    ($self:expr, $method:ident ( $($arg:expr),* )) => {
        match $self {
            Self::Windows(b) => b.$method($($arg),*),
            Self::Systemd(b) => b.$method($($arg),*),
            Self::Launchd(b) => b.$method($($arg),*),
        }
    };
}

impl ServiceBackend for NativeServiceBackend {
    fn kind(&self) -> ServiceBackendKind {
        dispatch_service!(self, kind())
    }
    fn unit_path(&self, name: &str) -> Result<PathBuf, ServiceError> {
        dispatch_service!(self, unit_path(name))
    }
    fn render_definition(&self, spec: &ServiceSpec) -> Result<String, ServiceError> {
        dispatch_service!(self, render_definition(spec))
    }
    fn plan_install(&self, spec: &ServiceSpec) -> Result<ServicePlan, ServiceError> {
        dispatch_service!(self, plan_install(spec))
    }
    fn plan_uninstall(&self, name: &str, mode: UninstallMode) -> Result<ServicePlan, ServiceError> {
        dispatch_service!(self, plan_uninstall(name, mode))
    }
    fn plan_start(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        dispatch_service!(self, plan_start(name))
    }
    fn plan_stop(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        dispatch_service!(self, plan_stop(name))
    }
    fn plan_status(&self, name: &str) -> Result<ServicePlan, ServiceError> {
        dispatch_service!(self, plan_status(name))
    }
    fn install(&self, spec: &ServiceSpec) -> Result<ServiceStatus, ServiceError> {
        dispatch_service!(self, install(spec))
    }
    fn uninstall(&self, name: &str, mode: UninstallMode) -> Result<(), ServiceError> {
        dispatch_service!(self, uninstall(name, mode))
    }
    fn start(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        dispatch_service!(self, start(name))
    }
    fn stop(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        dispatch_service!(self, stop(name))
    }
    fn status(&self, name: &str) -> Result<ServiceStatus, ServiceError> {
        dispatch_service!(self, status(name))
    }
}

// ============================================================================
// Escaping, Execution, and Platform Helpers
// ============================================================================

fn ensure_host_os(kind: ServiceBackendKind) -> Result<(), ServiceError> {
    let matches_host = matches!(
        (kind, std::env::consts::OS),
        (ServiceBackendKind::WindowsTaskScheduler, "windows")
            | (ServiceBackendKind::SystemdUser, "linux")
            | (ServiceBackendKind::Launchd, "macos")
    );
    if matches_host {
        Ok(())
    } else {
        Err(ServiceError::UnsupportedPlatform { backend: kind })
    }
}

fn execute_plan(plan: &ServicePlan) -> Result<String, ServiceError> {
    let mut last_stdout = String::new();
    for step in &plan.steps {
        match step {
            ServiceStep::WriteFile {
                path,
                contents,
                mode_octal,
            } => {
                write_unit_file_atomic(path, contents, *mode_octal)?;
            }
            ServiceStep::RemoveFileIfExists { path } => match fs::remove_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(ServiceError::Io {
                        path: path.display().to_string(),
                        detail: e.to_string(),
                    });
                }
            },
            ServiceStep::RunCommand {
                program,
                args,
                ignore_failure,
                ..
            } => {
                let output = Command::new(program)
                    .args(args)
                    .stdin(std::process::Stdio::null())
                    .output()
                    .map_err(|e| ServiceError::CommandFailed {
                        program: program.clone(),
                        exit_code: None,
                        stderr: e.to_string(),
                    })?;
                last_stdout = String::from_utf8_lossy(&output.stdout).into_owned();
                if !output.status.success() && !ignore_failure {
                    return Err(ServiceError::CommandFailed {
                        program: program.clone(),
                        exit_code: output.status.code(),
                        stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
                    });
                }
            }
        }
    }
    Ok(last_stdout)
}

fn write_unit_file_atomic(
    path: &Path,
    contents: &str,
    mode_octal: u32,
) -> Result<(), ServiceError> {
    crate::connect::ensure_safe_regular_file(path).map_err(|e| ServiceError::Io {
        path: path.display().to_string(),
        detail: e.to_string(),
    })?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| ServiceError::Io {
            path: parent.display().to_string(),
            detail: e.to_string(),
        })?;
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(ServiceError::Io {
            path: path.display().to_string(),
            detail: "refusing to overwrite symbolic link".into(),
        });
    }
    let tmp = path.with_extension("skystrike.tmp");
    use std::io::Write;
    fs::File::create_new(&tmp)
        .and_then(|mut f| {
            f.write_all(contents.as_bytes())?;
            f.sync_all()
        })
        .map_err(|e| ServiceError::Io {
            path: tmp.display().to_string(),
            detail: e.to_string(),
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode_octal));
    }
    #[cfg(not(unix))]
    let _ = mode_octal;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ServiceError::Io {
            path: path.display().to_string(),
            detail: e.to_string(),
        }
    })
}

/// Escapes XML 1.0 special characters for Task Scheduler XML and Apple `.plist` documents.
pub fn xml_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

/// Quotes arguments following Windows `CommandLineToArgvW` rules.
fn quote_windows_args(args: &[String]) -> String {
    args.iter()
        .map(|arg| {
            if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
                return arg.clone();
            }
            let mut quoted = String::with_capacity(arg.len() + 2);
            quoted.push('"');
            let mut backslashes = 0usize;
            for ch in arg.chars() {
                match ch {
                    '\\' => backslashes += 1,
                    '"' => {
                        for _ in 0..(backslashes * 2 + 1) {
                            quoted.push('\\');
                        }
                        quoted.push('"');
                        backslashes = 0;
                    }
                    c => {
                        for _ in 0..backslashes {
                            quoted.push('\\');
                        }
                        backslashes = 0;
                        quoted.push(c);
                    }
                }
            }
            for _ in 0..(backslashes * 2) {
                quoted.push('\\');
            }
            quoted.push('"');
            quoted
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Quotes a single token for systemd `ExecStart=` / `Environment=` / `WorkingDirectory=`.
fn quote_systemd_arg(raw: &str) -> String {
    let needs_quote = raw.is_empty()
        || raw
            .bytes()
            .any(|b| b.is_ascii_whitespace() || matches!(b, b'"' | b'\\' | b'\'' | b'%' | b'$'));
    if !needs_quote {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len() + 4);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '%' => out.push_str("%%"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn sanitize_systemd_line(raw: &str) -> String {
    raw.chars()
        .filter(|&c| c != '\r' && c != '\n' && c != '\0')
        .collect()
}

fn current_unix_uid() -> Option<u32> {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn getuid() -> u32;
        }
        // SAFETY: POSIX `getuid` has no preconditions and cannot fail.
        Some(unsafe { getuid() })
    }
    #[cfg(not(unix))]
    {
        None
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec(exe: &str) -> ServiceSpec {
        let mut spec = ServiceSpec::new("skystrike-agent", exe);
        spec.args = vec![
            "daemon".into(),
            "run".into(),
            "--label".into(),
            "A & B <studio>".into(),
        ];
        spec.env
            .insert("SKYSTRIKE_MODE".into(), "background".into());
        spec.working_dir = Some(PathBuf::from(exe).parent().unwrap().to_path_buf());
        spec
    }

    #[test]
    fn service_name_and_spec_validation_rejects_injection() {
        assert!(validate_service_name("skystrike-agent").is_ok());
        assert!(validate_service_name("com.skystrike.daemon_1").is_ok());
        assert!(validate_service_name("").is_err());
        assert!(validate_service_name("../evil").is_err());
        assert!(validate_service_name("bad name").is_err());
        assert!(validate_service_name("bad;rm").is_err());

        let mut bad_spec = ServiceSpec::new("ok-svc", "relative/path/skystrike");
        assert!(bad_spec.validate().is_err());

        bad_spec.executable = PathBuf::from("/usr/local/bin/skystrike");
        bad_spec.env.insert("1BAD".into(), "val".into());
        assert!(bad_spec.validate().is_err());
    }

    #[test]
    fn windows_task_scheduler_renders_xml_and_self_removal_safe_plan() {
        let win = WindowsTaskScheduler::with_paths(
            r"C:\Users\Test\AppData\Local\SkyStrike\tasks",
            r"C:\Windows\System32\schtasks.exe",
        );
        let spec = sample_spec(r"C:\Program Files\SkyStrike\skystrike-cli.exe");
        let xml = win.render_definition(&spec).unwrap();
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(xml.contains("<LogonTrigger>"));
        assert!(xml.contains("A &amp; B &lt;studio&gt;"));
        assert!(xml.contains("<URI>\\SkyStrike\\skystrike-agent</URI>"));
        assert!(xml.contains("<RestartOnFailure>"));

        let safe_plan = win
            .plan_uninstall("skystrike-agent", UninstallMode::SelfRemovalSafe)
            .unwrap();
        assert!(safe_plan.self_removal_safe);
        assert_eq!(safe_plan.steps.len(), 3);
        // Step 0 must delete Task Scheduler registration BEFORE ending the task (step 2).
        match &safe_plan.steps[0] {
            ServiceStep::RunCommand { args, .. } => assert_eq!(args[0], "/Delete"),
            other => panic!("expected /Delete first, got {other:?}"),
        }
        assert!(matches!(
            safe_plan.steps[1],
            ServiceStep::RemoveFileIfExists { .. }
        ));
        match &safe_plan.steps[2] {
            ServiceStep::RunCommand { args, .. } => assert_eq!(args[0], "/End"),
            other => panic!("expected /End last, got {other:?}"),
        }

        let parsed = win.parse_query_output(
            "skystrike-agent",
            "TaskName: \\SkyStrike\\skystrike-agent\nStatus: Running\nScheduled Task State: Enabled\nLast Result: 0\n",
        );
        assert_eq!(parsed.state, ServiceState::Running { pid: None });
        assert!(parsed.enabled);
    }

    #[test]
    fn systemd_user_renders_hardened_unit_and_self_removal_safe_order() {
        let sysd = SystemdUser::with_unit_dir("/home/test/.config/systemd/user");
        let spec = sample_spec("/usr/local/bin/skystrike-cli");
        let unit = sysd.render_definition(&spec).unwrap();
        assert!(unit.contains("[Unit]"));
        assert!(unit.contains(
            "ExecStart=/usr/local/bin/skystrike-cli daemon run --label \"A & B <studio>\""
        ));
        assert!(unit.contains("Environment=SKYSTRIKE_MODE=background"));
        assert!(unit.contains("NoNewPrivileges=yes"));
        assert!(unit.contains("WantedBy=default.target"));

        let plan = sysd
            .plan_uninstall("skystrike-agent", UninstallMode::SelfRemovalSafe)
            .unwrap();
        assert!(plan.self_removal_safe);
        assert_eq!(plan.steps.len(), 4);
        // Verify disable -> remove file -> daemon-reload -> stop (LAST!).
        assert!(matches!(
            &plan.steps[0],
            ServiceStep::RunCommand { args, .. } if args.contains(&"disable".to_owned())
        ));
        assert!(matches!(
            &plan.steps[1],
            ServiceStep::RemoveFileIfExists { .. }
        ));
        assert!(matches!(
            &plan.steps[2],
            ServiceStep::RunCommand { args, .. } if args.contains(&"daemon-reload".to_owned())
        ));
        assert!(matches!(
            &plan.steps[3],
            ServiceStep::RunCommand { args, .. } if args.contains(&"stop".to_owned())
        ));

        let status = sysd.parse_show_output(
            "skystrike-agent",
            "LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=4242\nExecMainStatus=0\nUnitFileState=enabled\n",
        );
        assert_eq!(status.state, ServiceState::Running { pid: Some(4242) });
        assert!(status.enabled);
    }

    #[test]
    fn launchd_renders_valid_plist_and_self_removal_safe_order() {
        let launchd = Launchd::with_dir_and_uid("/Users/test/Library/LaunchAgents", 501);
        let spec = sample_spec("/Applications/SkyStrike.app/Contents/MacOS/skystrike-cli");
        let plist = launchd.render_definition(&spec).unwrap();
        assert!(plist.contains("<!DOCTYPE plist"));
        assert!(plist.contains("<string>com.skystrike.skystrike-agent</string>"));
        assert!(plist.contains("<string>A &amp; B &lt;studio&gt;</string>"));
        assert!(plist.contains("<key>LimitLoadToSessionType</key>"));
        assert!(plist.contains("<string>Aqua</string>"));

        let plan = launchd
            .plan_uninstall("skystrike-agent", UninstallMode::SelfRemovalSafe)
            .unwrap();
        assert!(plan.self_removal_safe);
        assert_eq!(plan.steps.len(), 2);
        // Remove plist FIRST, bootout LAST!
        assert!(matches!(
            &plan.steps[0],
            ServiceStep::RemoveFileIfExists { .. }
        ));
        assert!(matches!(
            &plan.steps[1],
            ServiceStep::RunCommand { args, .. } if args[0] == "bootout" && args[1] == "gui/501/com.skystrike.skystrike-agent"
        ));

        let status = launchd.parse_print_output(
            "skystrike-agent",
            "gui/501/com.skystrike.skystrike-agent = {\n\tstate = running\n\tpid = 8192\n\tlast exit code = 0\n}\n",
        );
        assert_eq!(status.state, ServiceState::Running { pid: Some(8192) });
        assert!(status.enabled);
    }
}
