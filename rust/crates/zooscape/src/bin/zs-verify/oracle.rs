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

/// One oracle process with line-based stdin/stdout.
pub struct Oracle {
    child: Arc<Mutex<Child>>,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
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
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = child.stdin.take().map(BufWriter::new);
        let stdout = child.stdout.take().map(BufReader::new).ok_or_else(|| {
            io::Error::new(io::ErrorKind::BrokenPipe, "oracle stdout not captured")
        })?;
        Ok(Oracle {
            child: Arc::new(Mutex::new(child)),
            stdin,
            stdout,
        })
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

    /// Closes stdin and waits for the exit code (`None` if killed by a signal).
    pub fn wait(mut self) -> io::Result<Option<i32>> {
        self.stdin = None;
        // Drain what is left so the oracle cannot block on a full pipe.
        let mut rest = Vec::new();
        let _ = self.stdout.read_to_end(&mut rest);
        let mut child = self
            .child
            .lock()
            .map_err(|_| io::Error::other("oracle handle poisoned"))?;
        Ok(child.wait()?.code())
    }

    pub fn kill(mut self) {
        self.stdin = None;
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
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
    match process.wait()? {
        Some(0) => Ok(output),
        code => Err(io::Error::other(format!(
            "oracle {args:?} exited with {code:?}"
        ))),
    }
}
