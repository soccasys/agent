use std::ffi::CString;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use nix::mount::{MntFlags, MsFlags, mount, umount2};
use nix::sched::{CloneFlags, unshare};
use nix::sys::wait::{WaitStatus, waitpid};
use nix::unistd::{ForkResult, execve, fork, getgid, getuid, pivot_root, sethostname};
use serde::{Deserialize, Serialize};

pub const WORKER_ARG: &str = "__sandbox_worker";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxSpec {
    pub workspace: PathBuf,
    pub new_root: PathBuf,
    pub command: String,
    pub allow_network: bool,
    #[serde(default)]
    pub read_only_work: bool,
    pub ro_binds: Vec<PathBuf>,
    #[serde(default)]
    pub ro_bind_targets: Vec<(PathBuf, PathBuf)>,
    pub extra_paths: Vec<String>,
    pub extra_envs: Vec<String>,
    #[serde(default)]
    pub git_name: Option<String>,
    #[serde(default)]
    pub git_email: Option<String>,
}

/// Strictly single-threaded entrypoint invoked before Tokio initializes.
/// Never returns; exits the process with the sandboxed command's exit code.
pub fn run_worker_and_exit() -> ! {
    let code = match run_worker_inner() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("sandbox worker error: {err}");
            126
        }
    };
    std::process::exit(code);
}

fn run_worker_inner() -> Result<i32, String> {
    // Ensure worker dies immediately if host process terminates unexpectedly.
    set_pdeathsig_sigkill();

    let mut raw_spec = String::new();
    io::stdin()
        .read_to_string(&mut raw_spec)
        .map_err(|e| format!("failed reading sandbox spec from stdin: {e}"))?;
    let spec: SandboxSpec = serde_json::from_str(&raw_spec)
        .map_err(|e| format!("failed parsing sandbox spec JSON: {e}"))?;

    // Capture resolved resolv.conf contents on host if network is enabled,
    // because systemd-resolved often symlinks /etc/resolv.conf into /run.
    let resolv_conf_bytes = if spec.allow_network {
        fs::read("/etc/resolv.conf").ok()
    } else {
        None
    };

    let host_uid = getuid().as_raw();
    let host_gid = getgid().as_raw();

    let mut flags = CloneFlags::CLONE_NEWUSER
        | CloneFlags::CLONE_NEWNS
        | CloneFlags::CLONE_NEWPID
        | CloneFlags::CLONE_NEWUTS;
    if !spec.allow_network {
        flags |= CloneFlags::CLONE_NEWNET;
    }

    unshare(flags).map_err(|e| {
        if e == nix::errno::Errno::EPERM || e == nix::errno::Errno::EACCES {
            format!(
                "unshare({flags:?}) failed with {e}. Ensure unprivileged user namespaces are enabled \
                 (e.g. sysctl kernel.unprivileged_userns_clone=1 or check AppArmor userns restrictions)."
            )
        } else {
            format!("unshare({flags:?}) failed: {e}")
        }
    })?;

    write_id_maps(host_uid, host_gid)?;

    // Fork so the child becomes PID 1 inside the newly created PID namespace.
    // Killing PID 1 atomically terminates every descendant process in the namespace.
    match unsafe { fork() }.map_err(|e| format!("fork into PID namespace failed: {e}"))? {
        ForkResult::Parent { child } => loop {
            match waitpid(child, None) {
                Ok(WaitStatus::Exited(_, code)) => return Ok(code),
                Ok(WaitStatus::Signaled(_, sig, _)) => return Ok(128 + sig as i32),
                Ok(_) => continue,
                Err(nix::errno::Errno::EINTR) => continue,
                Err(e) => return Err(format!("waitpid failed: {e}")),
            }
        },
        ForkResult::Child => {
            let Err(err) = exec_inside_pid1(&spec, resolv_conf_bytes.as_deref());
            eprintln!("sandbox init error: {err}");
            std::process::exit(126);
        }
    }
}

fn write_id_maps(host_uid: u32, host_gid: u32) -> Result<(), String> {
    if let Err(e) = fs::write("/proc/self/setgroups", "deny\n")
        && e.kind() != io::ErrorKind::NotFound
    {
        return Err(format!("failed writing /proc/self/setgroups: {e}"));
    }
    fs::write("/proc/self/uid_map", format!("0 {host_uid} 1\n"))
        .map_err(|e| format!("failed writing /proc/self/uid_map: {e}"))?;
    fs::write("/proc/self/gid_map", format!("0 {host_gid} 1\n"))
        .map_err(|e| format!("failed writing /proc/self/gid_map: {e}"))?;
    Ok(())
}

fn exec_inside_pid1(
    spec: &SandboxSpec,
    resolv_conf_bytes: Option<&[u8]>,
) -> Result<std::convert::Infallible, String> {
    set_pdeathsig_sigkill();
    let _ = sethostname("agent-sandbox");
    if !spec.allow_network {
        bring_up_loopback()?;
    }

    // Prevent any mount events from propagating back to the host namespace.
    mount(
        None::<&str>,
        "/",
        None::<&str>,
        MsFlags::MS_PRIVATE | MsFlags::MS_REC,
        None::<&str>,
    )
    .map_err(|e| format!("failed making root mount private: {e}"))?;

    let new_root = &spec.new_root;
    mount(
        Some("tmpfs"),
        new_root,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("size=16m,mode=0755"),
    )
    .map_err(|e| format!("failed mounting tmpfs on new_root {}: {e}", new_root.display()))?;

    // Bind-mount essential host system directories read-only, preserving symlinks on merged-/usr distros.
    for dir in ["usr", "etc", "bin", "sbin", "lib", "lib64"] {
        let host_path = Path::new("/").join(dir);
        let meta = match fs::symlink_metadata(&host_path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let target = new_root.join(dir);
        if meta.file_type().is_symlink() {
            let link_target = fs::read_link(&host_path)
                .map_err(|e| format!("failed reading symlink {}: {e}", host_path.display()))?;
            symlink(&link_target, &target)
                .map_err(|e| format!("failed creating symlink {}: {e}", target.display()))?;
        } else if meta.file_type().is_dir() {
            fs::create_dir_all(&target)
                .map_err(|e| format!("failed creating dir {}: {e}", target.display()))?;
            bind_mount_readonly(&host_path, &target)?;
        }
    }

    // If networking is enabled and we captured a resolved /etc/resolv.conf, bind a clean copy over it
    // in case /etc/resolv.conf on the host was a symlink into unmounted /run.
    if let Some(resolv_bytes) = resolv_conf_bytes {
        let resolv_target = new_root.join("etc/resolv.conf");
        if resolv_target.symlink_metadata().is_ok() {
            let staging_dir = new_root.join(".resolv");
            let _ = fs::create_dir_all(&staging_dir);
            let staging_file = staging_dir.join("resolv.conf");
            if fs::write(&staging_file, resolv_bytes).is_ok() {
                let _ = mount(
                    Some(&staging_file),
                    &resolv_target,
                    None::<&str>,
                    MsFlags::MS_BIND,
                    None::<&str>,
                );
                let _ = remount_readonly(&resolv_target);
            }
        }
    }

    // Mount ephemeral writable /tmp BEFORE user ro_binds so ro_binds under /tmp are not shadowed.
    let target_tmp = new_root.join("tmp");
    fs::create_dir_all(&target_tmp).map_err(|e| format!("failed creating /tmp: {e}"))?;
    mount(
        Some("tmpfs"),
        &target_tmp,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        Some("size=256m,mode=1777"),
    )
    .map_err(|e| format!("failed mounting /tmp: {e}"))?;

    // Optional user-configured read-only host mounts (e.g. ~/.cargo, ~/.rustup).
    for host_bind in &spec.ro_binds {
        if !host_bind.exists() {
            continue;
        }
        let rel = host_bind.strip_prefix("/").unwrap_or(host_bind.as_path());
        if rel == Path::new("work") || rel.starts_with("work/") {
            continue;
        }
        let target = new_root.join(rel);
        if host_bind.is_dir() {
            fs::create_dir_all(&target)
                .map_err(|e| format!("failed creating ro_bind dir {}: {e}", target.display()))?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating ro_bind parent {}: {e}", parent.display()))?;
            }
            File::create(&target)
                .map_err(|e| format!("failed creating ro_bind file {}: {e}", target.display()))?;
        }
        bind_mount_readonly(host_bind, &target)?;
    }

    // Read-only bind mounts with explicit container target paths (e.g. /skills/<id>).
    for (host_src, container_dst) in &spec.ro_bind_targets {
        if !host_src.exists() {
            continue;
        }
        let rel = container_dst
            .strip_prefix("/")
            .unwrap_or(container_dst.as_path());
        if rel.as_os_str().is_empty()
            || rel == Path::new("work")
            || rel.starts_with("work/")
            || rel.components().any(|c| matches!(c, std::path::Component::ParentDir))
        {
            continue;
        }
        let target = new_root.join(rel);
        if host_src.is_dir() {
            fs::create_dir_all(&target).map_err(|e| {
                format!("failed creating ro_bind_target dir {}: {e}", target.display())
            })?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed creating ro_bind_target parent {}: {e}",
                        parent.display()
                    )
                })?;
            }
            File::create(&target).map_err(|e| {
                format!("failed creating ro_bind_target file {}: {e}", target.display())
            })?;
        }
        bind_mount_readonly(host_src, &target)?;
    }

    // Mount project workspace at /work (read-write by default, or read-only for explore subagent).
    let target_work = new_root.join("work");
    fs::create_dir_all(&target_work)
        .map_err(|e| format!("failed creating /work mountpoint: {e}"))?;
    if spec.read_only_work {
        bind_mount_readonly(&spec.workspace, &target_work)?;
    } else {
        mount(
            Some(&spec.workspace),
            &target_work,
            None::<&str>,
            MsFlags::MS_BIND | MsFlags::MS_REC,
            None::<&str>,
        )
        .map_err(|e| {
            format!(
                "failed bind-mounting workspace {} to /work: {e}",
                spec.workspace.display()
            )
        })?;
    }

    // Mount fresh /proc for the private PID namespace.
    let target_proc = new_root.join("proc");
    fs::create_dir_all(&target_proc).map_err(|e| format!("failed creating /proc: {e}"))?;
    mount(
        Some("proc"),
        &target_proc,
        Some("proc"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
        None::<&str>,
    )
    .map_err(|e| format!("failed mounting /proc: {e}"))?;

    // Mount minimal /dev with only safe device nodes.
    setup_minimal_dev(new_root)?;

    // Pivot root and completely detach the host root filesystem.
    let old_root = new_root.join(".old_root");
    fs::create_dir_all(&old_root).map_err(|e| format!("failed creating .old_root: {e}"))?;
    pivot_root(new_root, &old_root).map_err(|e| format!("pivot_root failed: {e}"))?;
    std::env::set_current_dir("/work").map_err(|e| format!("chdir(/work) failed: {e}"))?;
    umount2("/.old_root", MntFlags::MNT_DETACH)
        .map_err(|e| format!("umount2(/.old_root) failed: {e}"))?;
    let _ = fs::remove_dir("/.old_root");

    // Lock down container root `/` read-only so only /work and /tmp are writable.
    mount(
        None::<&str>,
        "/",
        None::<&str>,
        MsFlags::MS_REMOUNT | MsFlags::MS_RDONLY | MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
        None::<&str>,
    )
    .map_err(|e| format!("failed remounting container root read-only: {e}"))?;

    // Write minimal global ~/.gitconfig (HOME=/tmp) with only [user] name/email so `git commit`
    // works cleanly while still letting repo-local `.git/config` take precedence.
    if let Some(gitconfig) =
        format_gitconfig(spec.git_name.as_deref(), spec.git_email.as_deref())
    {
        fs::write("/tmp/.gitconfig", gitconfig)
            .map_err(|e| format!("failed writing /tmp/.gitconfig: {e}"))?;
    }

    // Redirect stdin to /dev/null so non-interactive commands never hang reading stdin.
    let dev_null = File::open("/dev/null").map_err(|e| format!("failed opening /dev/null: {e}"))?;
    unsafe {
        if libc::dup2(dev_null.as_raw_fd(), libc::STDIN_FILENO) < 0 {
            return Err(format!(
                "dup2(/dev/null, stdin) failed: {}",
                io::Error::last_os_error()
            ));
        }
    }
    drop(dev_null);

    // Build sanitized environment and exec /bin/bash.
    let mut path_parts = spec.extra_paths.clone();
    path_parts.extend(
        [
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/local/sbin",
            "/usr/sbin",
            "/sbin",
        ]
        .map(String::from),
    );
    let final_path = path_parts.join(":");

    let mut envs = vec![
        format!("PATH={final_path}"),
        "HOME=/tmp".to_string(),
        "TMPDIR=/tmp".to_string(),
        "TERM=xterm-256color".to_string(),
        "LANG=C.UTF-8".to_string(),
    ];
    envs.extend(spec.extra_envs.iter().cloned());

    let bash_path = CString::new("/bin/bash").unwrap();
    let argv = [
        CString::new("bash").unwrap(),
        CString::new("-c").unwrap(),
        CString::new(spec.command.as_str())
            .map_err(|_| "command contains interior NUL byte".to_string())?,
    ];
    let envp: Vec<CString> = envs
        .into_iter()
        .filter_map(|e| CString::new(e).ok())
        .collect();

    execve(&bash_path, &argv, &envp).map_err(|e| format!("execve(/bin/bash) failed: {e}"))
}

fn setup_minimal_dev(new_root: &Path) -> Result<(), String> {
    let target_dev = new_root.join("dev");
    fs::create_dir_all(&target_dev).map_err(|e| format!("failed creating /dev: {e}"))?;
    mount(
        Some("tmpfs"),
        &target_dev,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
        Some("mode=0755,size=64k"),
    )
    .map_err(|e| format!("failed mounting minimal /dev tmpfs: {e}"))?;

    for node in ["null", "zero", "full", "random", "urandom", "tty"] {
        let host_node = Path::new("/dev").join(node);
        if !host_node.exists() {
            continue;
        }
        let dest = target_dev.join(node);
        File::create(&dest)
            .map_err(|e| format!("failed creating /dev/{node} placeholder: {e}"))?;
        mount(
            Some(&host_node),
            &dest,
            None::<&str>,
            MsFlags::MS_BIND,
            None::<&str>,
        )
        .map_err(|e| format!("failed bind-mounting /dev/{node}: {e}"))?;
    }

    let _ = symlink("/proc/self/fd", target_dev.join("fd"));
    let _ = symlink("/proc/self/fd/0", target_dev.join("stdin"));
    let _ = symlink("/proc/self/fd/1", target_dev.join("stdout"));
    let _ = symlink("/proc/self/fd/2", target_dev.join("stderr"));

    let shm = target_dev.join("shm");
    fs::create_dir_all(&shm).map_err(|e| format!("failed creating /dev/shm: {e}"))?;
    mount(
        Some("tmpfs"),
        &shm,
        Some("tmpfs"),
        MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
        Some("mode=1777,size=64m"),
    )
    .map_err(|e| format!("failed mounting /dev/shm: {e}"))?;

    Ok(())
}

fn bind_mount_readonly(host_path: &Path, target: &Path) -> Result<(), String> {
    mount(
        Some(host_path),
        target,
        None::<&str>,
        MsFlags::MS_BIND | MsFlags::MS_REC,
        None::<&str>,
    )
    .map_err(|e| format!("failed bind-mounting {} -> {}: {e}", host_path.display(), target.display()))?;
    remount_readonly(target)
}

fn remount_readonly(target: &Path) -> Result<(), String> {
    let preserved = read_mount_flags(target);
    mount(
        None::<&str>,
        target,
        None::<&str>,
        MsFlags::MS_BIND | MsFlags::MS_REMOUNT | MsFlags::MS_RDONLY | preserved,
        None::<&str>,
    )
    .map_err(|e| format!("failed remounting {} read-only: {e}", target.display()))
}

fn read_mount_flags(path: &Path) -> MsFlags {
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return MsFlags::empty();
    };
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(cpath.as_ptr(), &mut st) } != 0 {
        return MsFlags::empty();
    }
    let f = st.f_flag;
    let mut out = MsFlags::empty();
    if f & libc::ST_NOSUID != 0 {
        out |= MsFlags::MS_NOSUID;
    }
    if f & libc::ST_NODEV != 0 {
        out |= MsFlags::MS_NODEV;
    }
    if f & libc::ST_NOEXEC != 0 {
        out |= MsFlags::MS_NOEXEC;
    }
    if f & libc::ST_NOATIME != 0 {
        out |= MsFlags::MS_NOATIME;
    }
    if f & libc::ST_NODIRATIME != 0 {
        out |= MsFlags::MS_NODIRATIME;
    }
    if f & libc::ST_RELATIME != 0 {
        out |= MsFlags::MS_RELATIME;
    }
    out
}

fn set_pdeathsig_sigkill() {
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
    }
}

/// Bring the container-local `lo` interface UP inside the isolated `CLONE_NEWNET` namespace
/// so `127.0.0.1` and `::1` work out of the box without exposing host or outbound networking.
fn bring_up_loopback() -> Result<(), String> {
    let sock = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if sock < 0 {
        return Err(format!(
            "failed creating socket to configure loopback: {}",
            io::Error::last_os_error()
        ));
    }

    let result = (|| {
        let mut ifr: libc::ifreq = unsafe { std::mem::zeroed() };
        ifr.ifr_name[0] = b'l' as libc::c_char;
        ifr.ifr_name[1] = b'o' as libc::c_char;

        if unsafe { libc::ioctl(sock, libc::SIOCGIFFLAGS as _, &mut ifr) } < 0 {
            return Err(format!(
                "ioctl(SIOCGIFFLAGS, lo) failed: {}",
                io::Error::last_os_error()
            ));
        }
        unsafe {
            ifr.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
        }
        if unsafe { libc::ioctl(sock, libc::SIOCSIFFLAGS as _, &ifr) } < 0 {
            return Err(format!(
                "ioctl(SIOCSIFFLAGS, lo) failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(())
    })();

    unsafe {
        libc::close(sock);
    }
    result
}

/// Format a minimal global `.gitconfig` containing only `[user]` `name` and/or `email`.
/// Values are double-quoted with `\` and `"` escaped so `#`, `;`, quotes, and whitespace
/// are preserved verbatim without risking git config injection.
pub(crate) fn format_gitconfig(git_name: Option<&str>, git_email: Option<&str>) -> Option<String> {
    let clean = |s: Option<&str>| -> Option<String> {
        let trimmed = s?.trim();
        if trimmed.is_empty()
            || trimmed.contains('\0')
            || trimmed.contains('\n')
            || trimmed.contains('\r')
        {
            return None;
        }
        let mut escaped = String::with_capacity(trimmed.len() + 2);
        escaped.push('"');
        for ch in trimmed.chars() {
            match ch {
                '\\' => escaped.push_str("\\\\"),
                '"' => escaped.push_str("\\\""),
                other => escaped.push(other),
            }
        }
        escaped.push('"');
        Some(escaped)
    };

    let name = clean(git_name);
    let email = clean(git_email);
    if name.is_none() && email.is_none() {
        return None;
    }

    let mut out = String::from("[user]\n");
    if let Some(n) = name {
        out.push_str(&format!("\tname = {n}\n"));
    }
    if let Some(e) = email {
        out.push_str(&format!("\temail = {e}\n"));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_gitconfig_quotes_and_escapes_user_fields() {
        assert_eq!(format_gitconfig(None, None), None);
        assert_eq!(format_gitconfig(Some("   "), Some("")), None);
        assert_eq!(
            format_gitconfig(Some("Bad\n[core]"), Some("ok@example.com")),
            Some("[user]\n\temail = \"ok@example.com\"\n".to_string())
        );
        assert_eq!(
            format_gitconfig(Some(r#"Jane "J" #1 \ Dev"#), Some("jane@example.com")),
            Some(
                "[user]\n\tname = \"Jane \\\"J\\\" #1 \\\\ Dev\"\n\temail = \"jane@example.com\"\n"
                    .to_string()
            )
        );
    }
}
