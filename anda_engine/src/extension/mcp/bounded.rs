//! Bound the SDK's byte input without implementing JSON-RPC framing or decoding.

use rmcp::transport::child_process::process_wrap::tokio::{
    self as process, ChildWrapper, CommandWrap,
};
use std::{
    io,
    pin::Pin,
    process::Stdio,
    task::{Context, Poll},
};
use tokio::{
    io::{AsyncRead, ReadBuf},
    process::{ChildStdin, ChildStdout, Command},
};

pub(super) struct LineLimitedReader<R> {
    inner: R,
    length: usize,
    limit: usize,
    failed: bool,
}
impl<R> LineLimitedReader<R> {
    pub fn new(inner: R, limit: usize) -> Self {
        Self {
            inner,
            length: 0,
            limit,
            failed: false,
        }
    }
}
impl<R: AsyncRead + Unpin> AsyncRead for LineLimitedReader<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        output: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.failed {
            return Poll::Ready(Err(io::Error::other("MCP stdio message limit exceeded")));
        }
        if output.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        let mut bytes = [0u8; 8192];
        let n = output.remaining().min(bytes.len());
        let mut input = ReadBuf::new(&mut bytes[..n]);
        match Pin::new(&mut self.inner).poll_read(cx, &mut input) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(Err(err)) => return Poll::Ready(Err(err)),
            Poll::Ready(Ok(())) => {}
        }
        for byte in input.filled() {
            if *byte == b'\n' {
                self.length = 0;
            } else {
                self.length += 1;
                if self.length > self.limit {
                    self.failed = true;
                    return Poll::Ready(Err(io::Error::other("MCP stdio message limit exceeded")));
                }
            }
        }
        output.put_slice(input.filled());
        Poll::Ready(Ok(()))
    }
}

pub(super) struct StdioProcess {
    child: Box<dyn ChildWrapper>,
}
impl Drop for StdioProcess {
    fn drop(&mut self) {
        // The child remains owned until this guard drops, including failed/cancelled handshakes.
        let _ = self.child.start_kill();
    }
}

type StdioIo = (LineLimitedReader<ChildStdout>, ChildStdin);
pub(super) fn spawn(mut command: Command, limit: usize) -> io::Result<(StdioProcess, StdioIo)> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    // Use rmcp's process wrappers directly so the bounded reader remains
    // between the child's stdout and the SDK's JSON-RPC decoder.
    let mut command = CommandWrap::from(command);
    command.wrap(process::KillOnDrop);
    #[cfg(unix)]
    command.wrap(process::ProcessGroup::leader());
    #[cfg(windows)]
    command.wrap(process::JobObject);
    let mut process = StdioProcess {
        child: command.spawn()?,
    };
    let stdout = process
        .child
        .stdout()
        .take()
        .ok_or_else(|| io::Error::other("MCP stdout missing"))?;
    let stdin = process
        .child
        .stdin()
        .take()
        .ok_or_else(|| io::Error::other("MCP stdin missing"))?;
    Ok((process, (LineLimitedReader::new(stdout, limit), stdin)))
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

    #[tokio::test]
    async fn dropping_stdio_session_closes_descendant_pipes() {
        // Run this test binary as both launcher and server. Only the grandchild
        // reports readiness, so dropping the guard must close its pipe too.
        const ROLE: &str = "ANDA_TEST_MCP_STDIO_ROLE";
        let executable = std::env::current_exe().unwrap();
        let args = [
            "dropping_stdio_session_closes_descendant_pipes",
            "--nocapture",
        ];
        match std::env::var(ROLE).as_deref() {
            Ok("server") => {
                println!("mcp-grandchild-ready");
                tokio::time::sleep(Duration::from_secs(30)).await;
                return;
            }
            Ok("launcher") => {
                std::process::Command::new(executable)
                    .args(args)
                    .env(ROLE, "server")
                    .status()
                    .unwrap();
                return;
            }
            _ => {}
        }
        let mut command = tokio::process::Command::new(executable);
        command.args(args).env(ROLE, "launcher");
        let (process, (read, _write)) = super::spawn(command, 4096).unwrap();
        let mut reader = BufReader::new(read);
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut line = String::new();
            while !line.contains("mcp-grandchild-ready") {
                line.clear();
                assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
            }
        })
        .await
        .unwrap();
        drop(process);
        tokio::time::timeout(Duration::from_secs(5), reader.read_to_end(&mut Vec::new()))
            .await
            .unwrap()
            .unwrap();
    }
}
