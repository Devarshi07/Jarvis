//! Run document tools (TeX Live, Tectonic, Pandoc, LibreOffice) inside a bubblewrap sandbox.
//! Port of services/docs/sandbox.py: identical bwrap command lines, environment, timeouts and mounts.
//!
//! Model output and user uploads are untrusted: TeX can \input any readable file, Pandoc can embed local
//! images and LibreOffice follows links in documents. Each run sees only /usr, a few font/TLS files from /etc,
//! the tool binaries, TeX Live (read-only) and a fresh work directory. Home (with .env and the databases) is not
//! mounted and all namespaces are unshared, including the network. Only the old Tectonic fallback (used if TeX
//! Live is missing) gets the network, to fetch packages it has not cached.

use std::ffi::{CString, OsString};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use once_cell::sync::Lazy;
use rand::Rng;
use tokio::io::AsyncReadExt;

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
}

pub static ENVS: Lazy<PathBuf> =
    Lazy::new(|| std::env::var_os("DOCS_ENV").map(PathBuf::from).unwrap_or_else(|| home().join("llm-envs").join("docs")));
pub static BIN: Lazy<PathBuf> = Lazy::new(|| ENVS.join("bin"));
static TEX_CACHE: Lazy<PathBuf> = Lazy::new(|| ENVS.join("cache"));
static LO_PROFILE: Lazy<PathBuf> = Lazy::new(|| ENVS.join("lo-profile"));
static WORK_ROOT: Lazy<PathBuf> = Lazy::new(|| {
    std::env::var_os("DOCS_WORK").map(PathBuf::from).unwrap_or_else(gettempdir)
});
pub static TEXLIVE: Lazy<PathBuf> = Lazy::new(|| ENVS.join("texlive")); // mounted read-only at /opt/texlive
static FONTCONF: Lazy<PathBuf> = Lazy::new(|| ENVS.join("fontconfig"));
static TL_VAR: Lazy<PathBuf> = Lazy::new(|| ENVS.join("texmf-var"));
const TL_MOUNT: &str = "/opt/texlive";

const ETC_RO: [&str; 11] = [
    "/etc/fonts", "/etc/ssl", "/etc/ca-certificates", "/etc/pki", "/etc/hosts", "/etc/nsswitch.conf",
    "/etc/ld.so.cache", "/etc/localtime", "/etc/resolv.conf", "/run/systemd/resolve", "/etc/libreoffice",
];

/// Output kept from one tool run. Python keeps all of it; this keeps the first and last 32 MiB of anything
/// larger (a runaway TeX loop can print gigabytes inside the timeout, and the service is capped at 2 GB).
const OUT_HEAD: usize = 32 << 20;
const OUT_TAIL: usize = 32 << 20;

/// tempfile.gettempdir(): $TMPDIR, $TEMP, $TMP, then /tmp, /var/tmp, /usr/tmp.
fn gettempdir() -> PathBuf {
    for v in ["TMPDIR", "TEMP", "TMP"] {
        if let Some(p) = std::env::var_os(v) {
            if !p.is_empty() {
                return PathBuf::from(p);
            }
        }
    }
    for d in ["/tmp", "/var/tmp", "/usr/tmp"] {
        if Path::new(d).is_dir() {
            return PathBuf::from(d);
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/tmp"))
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub code: i32,
    pub out: String,
    pub timed_out: bool,
}

/// tempfile.mkdtemp(prefix="doc-", dir=WORK_ROOT): a fresh 0700 directory.
pub fn work_dir() -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(&*WORK_ROOT)?;
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let mut rng = rand::thread_rng();
    for _ in 0..10000 {
        let name: String = (0..8).map(|_| CHARS[rng.gen_range(0..CHARS.len())] as char).collect();
        let p = WORK_ROOT.join(format!("doc-{name}"));
        match std::fs::DirBuilder::new().mode(0o700).create(&p) {
            Ok(()) => return Ok(std::path::absolute(&p).unwrap_or(p)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "No usable temporary directory name found"))
}

pub fn cleanup(path: &Path) {
    let _ = std::fs::remove_dir_all(path);
}

/// Everything about a run except the work dir and argv (sandbox.py's run() keyword arguments).
#[derive(Debug, Clone, Default)]
pub struct Opts {
    pub net: bool,
    pub rw_extra: Vec<(PathBuf, String)>,
    pub ro_extra: Vec<(PathBuf, String)>,
    pub env: Vec<(String, String)>,
    pub overlay: Vec<(PathBuf, String)>,
}

/// A planned tool run: the full bwrap command line and its timeout.
#[derive(Debug, Clone)]
pub struct Plan {
    pub argv: Vec<OsString>,
    pub timeout: f64,
}

fn os(s: &str) -> OsString {
    OsString::from(s)
}

/// sandbox._bwrap
pub fn bwrap_argv(work: &Path, argv: &[OsString], o: &Opts) -> Vec<OsString> {
    let mut cmd: Vec<OsString> = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind",
    ]
    .iter()
    .map(|s| os(s))
    .collect();
    cmd.push(BIN.clone().into_os_string());
    cmd.push(os("/opt/docs/bin"));
    cmd.push(os("--bind"));
    cmd.push(work.as_os_str().to_owned());
    for s in [
        "/work", "--chdir", "/work", "--setenv", "HOME", "/work", "--setenv", "PATH", "/opt/docs/bin:/usr/bin",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "TMPDIR", "/tmp",
    ] {
        cmd.push(os(s));
    }
    for p in ETC_RO {
        cmd.extend([os("--ro-bind-try"), os(p), os(p)]);
    }
    for (src, dst) in &o.ro_extra {
        cmd.extend([os("--ro-bind"), src.clone().into_os_string(), os(dst)]);
    }
    for (src, dst) in &o.rw_extra {
        cmd.extend([os("--bind"), src.clone().into_os_string(), os(dst)]);
    }
    for (src, dst) in &o.overlay {
        // writable copy-on-write view of src; writes are discarded after the run
        cmd.extend([os("--overlay-src"), src.clone().into_os_string(), os("--tmp-overlay"), os(dst)]);
    }
    for (k, v) in &o.env {
        // after the defaults above, so env can override PATH
        cmd.extend([os("--setenv"), os(k), os(v)]);
    }
    if o.net {
        cmd.push(os("--share-net"));
    }
    cmd.extend(argv.iter().cloned());
    cmd
}

/// Set FD_CLOEXEC on every descriptor above stderr in the child (Python's close_fds=True). Async-signal-safe.
fn cloexec_from_3() {
    // SAFETY: plain syscalls on the child's own descriptor table.
    unsafe {
        const CLOSE_RANGE_CLOEXEC: libc::c_uint = 1 << 2;
        if libc::syscall(libc::SYS_close_range, 3 as libc::c_uint, libc::c_uint::MAX, CLOSE_RANGE_CLOEXEC) == 0 {
            return;
        }
        let max = match libc::sysconf(libc::_SC_OPEN_MAX) {
            n if n > 0 => n as libc::c_int,
            _ => 1024,
        };
        for fd in 3..max {
            let fl = libc::fcntl(fd, libc::F_GETFD);
            if fl >= 0 {
                libc::fcntl(fd, libc::F_SETFD, fl | libc::FD_CLOEXEC);
            }
        }
    }
}

/// execve() arguments prepared before fork. The environment is passed to bwrap in Python's order (PATH, then
/// LANG): it is visible inside the sandbox as /proc/1/environ, so a document that \input's it must see the same
/// bytes. std's Command would sort it, hence the explicit execve (PATH lookup as in _posixsubprocess).
struct Exec {
    progs: Vec<CString>,
    _argv: Vec<CString>,
    _envp: Vec<CString>,
    argv_p: Vec<*const libc::c_char>,
    envp_p: Vec<*const libc::c_char>,
}

// SAFETY: the raw pointers point into the CStrings owned by the same struct, which is never mutated.
unsafe impl Send for Exec {}
unsafe impl Sync for Exec {}

impl Exec {
    fn new(argv: &[OsString]) -> std::io::Result<Exec> {
        use std::os::unix::ffi::OsStrExt;
        let c = |b: &[u8]| CString::new(b).map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "embedded null byte"));
        let a: Vec<CString> = argv.iter().map(|x| c(x.as_bytes())).collect::<std::io::Result<_>>()?;
        let e: Vec<CString> = vec![c(b"PATH=/usr/bin:/bin")?, c(b"LANG=C.UTF-8")?];
        let prog = argv[0].as_bytes();
        let progs: Vec<CString> = if prog.contains(&b'/') {
            vec![c(prog)?]
        } else {
            ["/usr/bin", "/bin"].iter().map(|d| c(&[d.as_bytes(), b"/", prog].concat())).collect::<std::io::Result<_>>()?
        };
        let mut argv_p: Vec<*const libc::c_char> = a.iter().map(|x| x.as_ptr()).collect();
        argv_p.push(std::ptr::null());
        let mut envp_p: Vec<*const libc::c_char> = e.iter().map(|x| x.as_ptr()).collect();
        envp_p.push(std::ptr::null());
        Ok(Exec { progs, _argv: a, _envp: e, argv_p, envp_p })
    }

    /// Only returns on failure.
    fn exec(&self) -> std::io::Error {
        let mut err = libc::ENOENT;
        for p in &self.progs {
            // SAFETY: NUL-terminated arrays of valid C strings, prepared before fork.
            unsafe { libc::execve(p.as_ptr(), self.argv_p.as_ptr(), self.envp_p.as_ptr()) };
            let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::ENOENT);
            if e != libc::ENOENT && e != libc::ENOTDIR && err == libc::ENOENT {
                err = e;
            }
        }
        std::io::Error::from_raw_os_error(err)
    }
}

/// sandbox.run: execute a plan. bwrap itself is PID 1 inside the sandbox and its /proc/1/environ is readable
/// there, so it gets only PATH and LANG (never the service's environment, which holds the .env secrets).
pub async fn run_plan(plan: &Plan) -> std::io::Result<RunResult> {
    let exec = Arc::new(Exec::new(&plan.argv)?);
    let (reader, writer) = std::io::pipe()?;
    let writer2 = writer.try_clone()?;
    let mut child = {
        let mut cmd = tokio::process::Command::new(&plan.argv[0]);
        cmd.args(&plan.argv[1..])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("LANG", "C.UTF-8")
            .stdin(Stdio::null())
            .stdout(Stdio::from(writer))
            .stderr(Stdio::from(writer2));
        let ex = exec.clone();
        // SAFETY: only async-signal-safe calls (setsid, fcntl/close_range, execve) on memory prepared before fork.
        unsafe {
            cmd.pre_exec(move || {
                if libc::setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                cloexec_from_3();
                Err(ex.exec())
            });
        }
        cmd.spawn()?
        // cmd (holding the parent's copies of the pipe's write end) is dropped here
    };
    let pid = child.id().map(|p| p as i32);
    let mut rx = tokio::net::unix::pipe::Receiver::from_owned_fd(std::os::fd::OwnedFd::from(reader))?;
    let work = async {
        let mut head: Vec<u8> = Vec::new();
        let mut tail: std::collections::VecDeque<u8> = std::collections::VecDeque::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = rx.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            let mut chunk = &buf[..n];
            if head.len() < OUT_HEAD {
                let take = (OUT_HEAD - head.len()).min(chunk.len());
                head.extend_from_slice(&chunk[..take]);
                chunk = &chunk[take..];
            }
            tail.extend(chunk);
            while tail.len() > OUT_TAIL {
                let extra = tail.len() - OUT_TAIL;
                tail.drain(..extra);
            }
        }
        let status = child.wait().await?;
        head.extend(tail);
        Ok::<_, std::io::Error>((status, head))
    };
    match tokio::time::timeout(Duration::from_secs_f64(plan.timeout.max(0.0)), work).await {
        Ok(r) => {
            let (status, out) = r?;
            use std::os::unix::process::ExitStatusExt;
            let code = status.code().unwrap_or_else(|| -status.signal().unwrap_or(0));
            Ok(RunResult { code, out: String::from_utf8_lossy(&out).into_owned(), timed_out: false })
        }
        Err(_) => {
            if let Some(pid) = pid {
                // SAFETY: kill the process group the child leads (setsid made it a group leader).
                unsafe {
                    libc::killpg(pid, libc::SIGKILL);
                }
            }
            let _ = child.wait().await;
            Ok(RunResult { code: -9, out: String::new(), timed_out: true })
        }
    }
}

// ------------------------------------------------------------------ TeX Live (offline; scripts/install_texlive.sh)
/// Newest installed TeX Live year directory that has latexmk, or None (then Tectonic is used).
pub fn texlive_year() -> Option<String> {
    if !TEXLIVE.is_dir() {
        return None;
    }
    let mut years: Vec<String> = std::fs::read_dir(&*TEXLIVE)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.len() == 4 && n.bytes().all(|b| b.is_ascii_digit()))
        .collect();
    years.sort();
    years.reverse();
    years.into_iter().find(|y| {
        let d = TEXLIVE.join(y).join("bin/x86_64-linux");
        d.join("latexmk").exists() && d.join("pdflatex").exists()
    })
}

/// run() keyword arguments for a TeX Live run. TeX Live is read-only; each run gets a copy-on-write overlay of
/// the prebuilt luaotfload caches. setup=true writes the prebuilt caches instead.
fn tl(year: &str, setup: bool) -> std::io::Result<Opts> {
    let bin_dir = format!("{TL_MOUNT}/{year}/bin/x86_64-linux");
    let env: Vec<(String, String)> = [
        ("PATH", format!("{bin_dir}:/opt/docs/bin:/usr/bin")),
        ("TEXMFVAR", "/tmp/texmf-var".into()),
        ("TEXMFCONFIG", "/tmp/texmf-config".into()),
        ("TEXMFHOME", "/tmp/texmf-home".into()),
        // kpathsea settings (environment overrides texmf.cnf): no shell escape at all, write only below cwd,
        // unwrapped log lines and longer error context so errors can be parsed and shown to the model
        ("shell_escape", "f".into()),
        ("openout_any", "p".into()),
        ("max_print_line", "10000".into()),
        ("error_line", "254".into()),
        ("half_error_line", "238".into()),
        ("FONTCONFIG_FILE", "/opt/docs/fontconfig/fonts.conf".into()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    if setup {
        return Ok(Opts {
            ro_extra: vec![(TEXLIVE.clone(), TL_MOUNT.into())],
            env,
            rw_extra: vec![(FONTCONF.clone(), "/opt/docs/fontconfig".into()), (TL_VAR.clone(), "/tmp/texmf-var".into())],
            ..Default::default()
        });
    }
    std::fs::create_dir_all(&*TL_VAR)?;
    Ok(Opts {
        ro_extra: vec![(TEXLIVE.clone(), TL_MOUNT.into()), (FONTCONF.clone(), "/opt/docs/fontconfig".into())],
        env,
        overlay: vec![(TL_VAR.clone(), "/tmp/texmf-var".into())],
        ..Default::default()
    })
}

fn plan(work: &Path, argv: &[&str], timeout: f64, o: &Opts) -> Plan {
    let argv: Vec<OsString> = argv.iter().map(|s| os(s)).collect();
    Plan { argv: bwrap_argv(work, &argv, o), timeout }
}

/// fontconfig file for the sandbox: system fonts + TeX Live's OpenType/TrueType fonts, prebuilt cache first.
fn fonts_conf(year: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(&*FONTCONF)?;
    match std::fs::create_dir(FONTCONF.join("cache")) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    let conf = format!(
        r#"<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<!-- written by services/docs/sandbox.py: fonts for sandboxed XeLaTeX/LuaLaTeX/pandoc builds -->
<fontconfig>
  <cachedir>/opt/docs/fontconfig/cache</cachedir>
  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>
  <dir>{TL_MOUNT}/{year}/texmf-dist/fonts/opentype</dir>
  <dir>{TL_MOUNT}/{year}/texmf-dist/fonts/truetype</dir>
  <cachedir>/tmp/fontconfig</cachedir>
</fontconfig>
"#
    );
    std::fs::write(FONTCONF.join("fonts.conf"), conf)
}

const WARM_TEX: &str = "\\documentclass{article}\\usepackage{fontspec}\\usepackage{fontawesome5}\\usepackage{xcolor}\\setsansfont{TeX Gyre Heros}\\begin{document}Warm-up \\textsf{fonts} \\faGithub\\ {\\color{blue}ok}\\end{document}\n";
const WARM_SCRIPT: &str = "fc-cache -f >/dev/null 2>&1; echo fc-cache $?; luaotfload-tool --update --force -q; echo luaotfload $?; lualatex -interaction=nonstopmode warm.tex >/dev/null; echo lualatex $?; xelatex -interaction=nonstopmode warm.tex >/dev/null; echo xelatex $?";

pub fn texlive_setup_plan(work: &Path, year: &str, timeout: f64) -> std::io::Result<Plan> {
    Ok(plan(work, &["/bin/sh", "-c", WARM_SCRIPT], timeout, &tl(year, true)?))
}

/// One-time (re)build of the font databases inside the sandbox layout (sandbox.texlive_setup).
pub async fn texlive_setup(timeout: f64) -> std::io::Result<RunResult> {
    let Some(year) = texlive_year() else {
        return Ok(RunResult { code: 1, out: "TeX Live is not installed (run scripts/install_texlive.sh)".into(), timed_out: false });
    };
    fonts_conf(&year)?;
    std::fs::create_dir_all(&*TL_VAR)?;
    let work = work_dir()?;
    let r = async {
        std::fs::write(work.join("warm.tex"), WARM_TEX)?;
        run_plan(&texlive_setup_plan(&work, &year, timeout)?).await
    }
    .await;
    cleanup(&work);
    r
}

/// latexmk with TeX Live: no network, no shell escape, no rc files (a document could write a latexmkrc).
pub fn latexmk_plan(work: &Path, main: &str, engine: &str, timeout: f64) -> std::io::Result<Option<Plan>> {
    let Some(year) = texlive_year() else { return Ok(None) };
    let flag = match engine {
        "pdflatex" => "-pdf",
        "xelatex" => "-pdfxe",
        "lualatex" => "-pdflua",
        _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "unknown engine")),
    };
    let argv = ["latexmk", "-norc", flag, "-interaction=nonstopmode", "-file-line-error", "-no-shell-escape", main];
    Ok(Some(plan(work, &argv, timeout, &tl(&year, false)?)))
}

pub async fn latexmk(work: &Path, main: &str, engine: &str, timeout: f64) -> std::io::Result<RunResult> {
    match latexmk_plan(work, main, engine, timeout)? {
        Some(p) => run_plan(&p).await,
        None => Ok(RunResult { code: 127, out: "TeX Live is not installed".into(), timed_out: false }),
    }
}

// ------------------------------------------------------------------ tools
fn tex_opts() -> Opts {
    Opts {
        net: true,
        rw_extra: vec![(TEX_CACHE.clone(), "/opt/docs/cache".into())],
        env: vec![("TECTONIC_CACHE_DIR".into(), "/opt/docs/cache".into())],
        ..Default::default()
    }
}

pub fn tectonic_plan(work: &Path, main: &str, timeout: f64) -> std::io::Result<Plan> {
    std::fs::create_dir_all(&*TEX_CACHE)?;
    Ok(plan(work, &["tectonic", "-X", "compile", "--untrusted", "--keep-logs", main], timeout, &tex_opts()))
}

pub async fn tectonic(work: &Path, main: &str) -> std::io::Result<RunResult> {
    run_plan(&tectonic_plan(work, main, 90.0)?).await
}

/// PDF engine for Markdown -> PDF: TeX Live's XeLaTeX (offline) when installed, else Tectonic.
pub fn pdf_engine() -> &'static str {
    if texlive_year().is_some() {
        "xelatex"
    } else {
        "tectonic"
    }
}

pub fn pandoc_plan(work: &Path, args: &[String], timeout: f64, pdf: bool) -> std::io::Result<Plan> {
    // --sandbox stops pandoc reading files itself, but it must run the PDF engine, so PDF runs rely on bwrap alone
    let mut argv: Vec<&str> = if pdf { vec!["pandoc"] } else { vec!["pandoc", "--sandbox"] };
    argv.extend(args.iter().map(String::as_str));
    if pdf {
        if let Some(year) = texlive_year() {
            return Ok(plan(work, &argv, timeout, &tl(&year, false)?));
        }
        std::fs::create_dir_all(&*TEX_CACHE)?;
        return Ok(plan(work, &argv, timeout, &tex_opts()));
    }
    Ok(plan(work, &argv, timeout, &Opts::default()))
}

pub async fn pandoc(work: &Path, args: &[String], pdf: bool) -> std::io::Result<RunResult> {
    run_plan(&pandoc_plan(work, args, 90.0, pdf)?).await
}

pub fn soffice_plan(work: &Path, name: &str, timeout: f64) -> std::io::Result<Plan> {
    std::fs::create_dir_all(&*LO_PROFILE)?;
    let o = Opts { rw_extra: vec![(LO_PROFILE.clone(), "/opt/docs/lo".into())], ..Default::default() };
    Ok(plan(
        work,
        &[
            "soffice", "-env:UserInstallation=file:///opt/docs/lo", "--headless", "--norestore", "--nolockcheck",
            "--convert-to", "pdf", "--outdir", "/work/out", name,
        ],
        timeout,
        &o,
    ))
}

pub async fn soffice_to_pdf(work: &Path, name: &str) -> std::io::Result<RunResult> {
    run_plan(&soffice_plan(work, name, 90.0)?).await
}
