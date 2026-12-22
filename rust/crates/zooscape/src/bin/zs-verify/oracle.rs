//! Running the C# oracle (`dotnet/Oracle`, see `docs/ORACLE_PROTOCOL.md`) as a child process.

use crate::util::repo_root;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

/// Where `Oracle.dll` is: `--oracle`, `$ZS_ORACLE`, or `<repo>/dotnet/out/oracle/Oracle.dll`.
pub fn default_oracle_path() -> PathBuf {
    match std::env::var_os("ZS_ORACLE") {
        Some(path) => PathBuf::from(path),
        None => repo_root().join("dotnet/out/oracle/Oracle.dll"),
    }
}

fn dotnet_command(oracle: &PathBuf) -> Command {
    // Prefer the user-local SDK the project is built with.
    let local = std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".dotnet/dotnet"))
        .filter(|path| path.exists());
    let mut command = Command::new(local.unwrap_or_else(|| PathBuf::from("dotnet")));
    command
        .arg(oracle)
        .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
        .env("DOTNET_NOLOGO", "1")
        .env("HUSKY", "0");
    command
}

/// Lets another thread (the watchdog) kill an oracle process.
#[derive(Clone)]
pub struct Killer(Arc<Mutex<Child>>);

impl Killer {
    pub fn kill(&self) {
        if let Ok(mut child) = self.0.lock() {
            let _ = child.kill();
        }
    }
}

/// One oracle process with line-based stdin/stdout. Its stderr is collected (see
/// [`Oracle::stderr_text`]): refusals and engine exceptions are reported there.
pub struct Oracle {
    child: Arc<Mutex<Child>>,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    stderr: Arc<Mutex<String>>,
    stderr_reader: Option<std::thread::JoinHandle<()>>,
}

impl Oracle {
    pub fn spawn(oracle: &PathBuf, args: &[String]) -> io::Result<Oracle> {
        if !oracle.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "{} not found; build the oracle with dotnet/Oracle/build.sh",
                    oracle.display()
                ),
            ));
        }
        let mut child = dotnet_command(oracle)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take().map(BufWriter::new);
        let stdout = child.stdout.take().map(BufReader::new).ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "oracle stdout not captured")
        })?;
        let stderr = Arc::new(Mutex::new(String::new()));
        let stderr_reader = child.stderr.take().map(|mut pipe| {
            let stderr = stderr.clone();
            std::thread::spawn(move || {
                let mut chunk = [0u8; 4096];
                while let Ok(n) = pipe.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    if let Ok(mut text) = stderr.lock() {
                        text.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    }
                }
            })
        });
        Ok(Oracle {
            child: Arc::new(Mutex::new(child)),
            stdin,
            stdout,
            stderr,
            stderr_reader,
        })
    }

    /// Everything the oracle wrote to stderr so far (complete once it has exited, see
    /// [`wait`](Self::wait)).
    pub fn stderr_text(&self) -> String {
        self.stderr.lock().map(|text| text.clone()).unwrap_or_default()
    }

    /// Waits for the stderr reader (the process has exited or closed stderr).
    fn join_stderr(&mut self) {
        if let Some(reader) = self.stderr_reader.take() {
            let _ = reader.join();
        }
    }

    pub fn killer(&self) -> Killer {
        Killer(self.child.clone())
    }

    pub fn send_line(&mut self, line: &str) -> io::Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::BrokenPipe, "oracle stdin closed"))?;
        stdin.write_all(line.as_bytes())?;
        stdin.write_all(b"\n")?;
        stdin.flush()
    }

    /// Next stdout line without its newline; `None` at end of output.
    pub fn read_line(&mut self) -> io::Result<Option<String>> {
        let mut line = String::new();
        if self.stdout.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        while line.ends_with('\n') || line.ends_with('\r') {
            line.pop();
        }
        Ok(Some(line))
    }

    /// Closes stdin, drains stdout, waits for the exit code (`None` if killed by a signal) and
    /// returns it with the complete stderr text.
    pub fn finish(&mut self) -> io::Result<(Option<i32>, String)> {
        self.stdin = None;
        // Drain what is left so the oracle cannot block on a full pipe.
        let mut rest = Vec::new();
        let _ = self.stdout.read_to_end(&mut rest);
        let code = {
            let mut child = self
                .child
                .lock()
                .map_err(|_| io::Error::other("oracle handle poisoned"))?;
            child.wait()?.code()
        };
        self.join_stderr();
        Ok((code, self.stderr_text()))
    }

    pub fn kill(mut self) {
        self.stdin = None;
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.join_stderr();
    }
}

/// Runs the oracle to completion with `input` on stdin and returns its stdout.
pub fn run_to_end(oracle: &PathBuf, args: &[String], input: &str) -> io::Result<String> {
    let mut process = Oracle::spawn(oracle, args)?;
    // Feed stdin from a thread: the oracle may start printing before it has read everything.
    let mut stdin = process.stdin.take();
    let input = input.to_string();
    let writer = std::thread::spawn(move || {
        if let Some(stdin) = stdin.as_mut() {
            let _ = stdin.write_all(input.as_bytes());
            let _ = stdin.flush();
        }
        drop(stdin);
    });
    let mut output = String::new();
    process.stdout.read_to_string(&mut output)?;
    let _ = writer.join();
    match process.finish()? {
        (Some(0), _) => Ok(output),
        (code, stderr) => Err(io::Error::other(format!(
            "oracle {args:?} exited with {code:?}: {}",
            stderr.trim()
        ))),
    }
}

/// How an oracle run that did not produce its normal output ended, from its exit code and
/// stderr (`docs/ORACLE_PROTOCOL.md`): exit 2 = refused (`oracle: game: <message>`), exit 1 =
/// unexpected failure (`oracle: unexpected failure: <Type>: <message>` + stack trace).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleEnd {
    Refused(String),
    /// The first line of the exception: `<Type>: <message>`.
    Exception(String),
    Other(Option<i32>, String),
}

impl OracleEnd {
    pub fn classify(code: Option<i32>, stderr: &str) -> OracleEnd {
        // Only the line break is dropped: a message can end in spaces (a key " 01 ").
        let first = stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        match code {
            Some(2) => OracleEnd::Refused(
                first
                    .strip_prefix("oracle: game: ")
                    .or_else(|| first.strip_prefix("oracle: "))
                    .unwrap_or(first)
                    .to_string(),
            ),
            Some(1) if first.starts_with("oracle: unexpected failure: ") => OracleEnd::Exception(
                first["oracle: unexpected failure: ".len()..].to_string(),
            ),
            _ => OracleEnd::Other(code, stderr.trim().chars().take(600).collect()),
        }
    }
}
