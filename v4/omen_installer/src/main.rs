/*
 * omen_installer — M1 Orchestrator → HP Omen RTX 2060 Remote Setup
 *
 * Connects via SSH, deploys pqtSIM CUDA kernel, starts the daemon.
 */
use clap::Parser;
use ssh2::Session;
use std::io::Read;
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

const REMOTE_PORT: u16 = 22;
const PQT_DAEMON_PORT: u16 = 8888;
const CUDA_FILE_NAME: &str = "pqt_cellular_stencil.cu";
const BINARY_NAME: &str = "pqt_cellular_stencil";

#[derive(Parser, Debug)]
#[command(author, version, about = "MiniMax Ternary v4 — Omen RTX 2060 Remote Setup Installer")]
struct Args {
    #[arg(long, default_value = "172.16.47.111")]
    host: String,
    #[arg(long, default_value = "peter")]
    user: String,
    #[arg(long)]
    password: Option<String>,
    #[arg(long)]
    key_file: Option<String>,
    #[arg(long, default_value_t = REMOTE_PORT)]
    port: u16,
    #[arg(long)]
    cuda_file: Option<String>,
    #[arg(long)]
    skip_compile: bool,
    #[arg(short, long)]
    verbose: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║  omen_installer — MiniMax Ternary v4 RTX 2060 Remote Setup     ║");
    println!("║  M1 Orchestrator → HP Omen RTX 2060 (SSH + Thunderbolt bridge) ║");
    println!("╚═════════════════════════════════════════════════════════════════╝");
    println!();

    println!("[1/7] Connecting to {}:{} as {}", args.host, args.port, args.user);
    let sess = connect_ssh(&args)?;
    println!("    ✓ SSH connection established");

    println!("[2/7] Checking NVIDIA driver & GPU...");
    check_nvidia_driver(&sess)?;
    println!("    ✓ NVIDIA driver & RTX 2060 detected");

    println!("[3/7] Enabling MPS persistence mode...");
    enable_persistence_mode(&sess, args.verbose)?;
    println!("    ✓ MPS persistence mode enabled");

    println!("[4/7] Activating Thunderbolt bridge...");
    activate_thunderbolt(&sess)?;
    println!("    ✓ Thunderbolt bridge checked");

    if !args.skip_compile {
        println!("[5/7] Deploying & compiling pqtSIM CUDA kernel...");
        deploy_cuda_kernel(&sess, &args)?;
        println!("    ✓ CUDA kernel compiled & ready");
    } else {
        println!("[5/7] Skipping CUDA compilation (--skip-compile)");
    }

    println!("[6/7] Starting pqtSIM daemon on port {}...", PQT_DAEMON_PORT);
    start_pqt_daemon(&sess, PQT_DAEMON_PORT)?;
    println!("    ✓ pqtSIM daemon listening");

    println!("[7/7] Verifying end-to-end pipeline...");
    verify_pipeline(&sess, PQT_DAEMON_PORT)?;
    println!("    ✓ All systems operational");

    println!();
    println!("══════════════════════════════════════════════════════════════════");
    println!("  Omen RTX 2060 is ready as pqtSIM worker on port {}", PQT_DAEMON_PORT);
    println!("  M1 orchestrator can stream frames via SSH/gRPC to {}:{}", args.host, PQT_DAEMON_PORT);
    println!("══════════════════════════════════════════════════════════════════");

    sess.disconnect(None, None, None);
    Ok(())
}

fn connect_ssh(args: &Args) -> Result<Session, Box<dyn std::error::Error>> {
    let tcp = TcpStream::connect((args.host.as_str(), args.port))?;
    tcp.set_read_timeout(Some(Duration::from_secs(10)))?;
    tcp.set_write_timeout(Some(Duration::from_secs(10)))?;

    let mut sess = Session::new()?;
    sess.set_tcp_stream(tcp);
    sess.handshake()?;

    if let Some(key_file) = &args.key_file {
        let result = sess.userauth_pubkey_file(args.user.as_str(), None, Path::new(key_file), None);
        if result.is_ok() {
            return Ok(sess);
        }
        if args.verbose {
            eprintln!("[warn] key auth failed, trying password...");
        }
    }

    if let Some(password) = &args.password {
        sess.userauth_password(args.user.as_str(), password)?;
    } else {
        return Err("No authentication method provided (use --password or --key-file)".into());
    }

    if !sess.authenticated() {
        return Err("SSH authentication failed".into());
    }

    Ok(sess)
}

fn check_nvidia_driver(sess: &Session) -> Result<(), Box<dyn std::error::Error>> {
    let output = exec_remote(sess, "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader")?;
    if output.is_empty() || !output.contains("RTX 2060") {
        return Err(format!("RTX 2060 not found or nvidia-smi failed:\n{}", output).into());
    }
    println!("        {}", output.trim());
    Ok(())
}

fn enable_persistence_mode(sess: &Session, verbose: bool) -> Result<(), Box<dyn std::error::Error>> {
    let output = exec_remote(sess, "sudo nvidia-smi -pm 1")?;
    if verbose {
        println!("        {}", output.trim());
    }
    Ok(())
}

fn activate_thunderbolt(sess: &Session) -> Result<(), Box<dyn std::error::Error>> {
    let _ = exec_remote(sess, "sudo modprobe thunderbolt 2>/dev/null || true");
    let output = exec_remote(
        sess,
        "for iface in $(ls /sys/class/net/ | grep -E '^(th|tb)'); do sudo ip link set $iface up 2>/dev/null || true; done; ip -o link show | grep -E '^(th|tb)' || echo 'no-thunderbolt-iface'",
    )?;
    if output.contains("no-thunderbolt-iface") {
        println!("        [warn] No thunderbolt network interface found (may need reboot or firmware)");
    } else {
        println!("        {}", output.trim());
    }
    Ok(())
}

fn deploy_cuda_kernel(sess: &Session, args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let cuda_path = args.cuda_file.as_deref().unwrap_or("pqt_cellular_stencil.cu");
    let local_path = Path::new(cuda_path);

    if !local_path.exists() {
        return Err(format!("CUDA source not found: {}", cuda_path).into());
    }

    // Read CUDA source
    let mut file = std::fs::File::open(local)?;
    let mut contents = String::new();
    file.read_to_end(&mut contents)?;

    // Base64 encode for safe shell transport
    let encoded = base64_encode(&contents);

    // Write via base64-encoded heredoc in small chunks
    let mut cmd = String::new();
    for (i, chunk) in encoded.as_bytes().chunks(500).enumerate() {
        let chunk_str = std::str::from_utf8(chunk).unwrap_or("");
        if i == 0 {
            cmd.push_str(&format!("echo '{}' | base64 -d > {}", chunk_str, remote_path(&args, CUDA_FILE_NAME)));
        } else {
            cmd.push_str(&format!(" && echo '{}' | base64 -d >> {}", chunk_str, remote_path(&args, CUDA_FILE_NAME)));
        }
    }

    let output = exec_remote(sess, &cmd)?;
    if !output.is_empty() {
        eprintln!("[scp output] {}", output.trim());
    }

    // Verify upload
    let check = exec_remote(sess, &format!("ls -la {}", CUDA_FILE_NAME))?;
    println!("        {}", check.trim());
    if !check.contains(CUDA_FILE_NAME) {
        return Err("CUDA file upload failed".into());
    }

    // Compile
    let compile_cmd = format!(
        "nvcc -O3 -arch=sm_75 {} -o {}",
        CUDA_FILE_NAME, BINARY_NAME
    );
    let output = exec_remote(sess, &compile_cmd)?;
    if !output.is_empty() {
        println!("        nvcc: {}", output.trim());
    }

    let check = exec_remote(sess, &format!("ls -la {}", BINARY_NAME))?;
    if check.contains("No such file") {
        return Err("CUDA compilation failed - binary not found".into());
    }
    println!("        {}", check.trim());
    Ok(())
}

fn start_pqt_daemon(sess: &Session, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let _ = exec_remote(sess, &format!("pkill -f {} 2>/dev/null || true", BINARY_NAME));

    let cmd = format!(
        "nohup ./{} --port {} --gpu 0 --threads 12 --mode udt-audit-stencil > /tmp/pqtsim.log 2>&1 & echo $!",
        BINARY_NAME, port
    );
    let output = exec_remote(sess, &cmd)?;
    let pid = output.trim();
    println!("        PID: {}", pid);

    std::thread::sleep(Duration::from_secs(2));

    let check = exec_remote(sess, &format!("ss -tlnp | grep :{} || ss -tulnp | grep :{}", port, port))?;
    if check.is_empty() {
        let check2 = exec_remote(sess, &format!("ps aux | grep {} | grep -v grep", BINARY_NAME))?;
        if check2.is_empty() {
            return Err("pqtSIM daemon failed to start".into());
        }
    }
    Ok(())
}

fn verify_pipeline(sess: &Session, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let ps = exec_remote(sess, &format!("ps aux | grep {} | grep -v grep", BINARY_NAME))?;
    if ps.is_empty() {
        return Err("pqtSIM daemon not running".into());
    }

    let ss = exec_remote(sess, &format!("ss -tln | grep :{}", port))?;
    if ss.is_empty() {
        return Err(format!("Port {} not listening", port).into());
    }

    println!("        Process: {}", ps.lines().next().unwrap_or("unknown"));
    println!("        Listening: {}", ss.lines().next().unwrap_or("unknown"));

    Ok(())
}

fn exec_remote(sess: &Session, cmd: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut channel = sess.channel_session()?;
    channel.exec(cmd)?;
    let mut output = String::new();
    channel.read_to_string(&mut output)?;
    let mut stderr = String::new();
    let _ = channel.stderr().read_to_string(&mut stderr);
    let _ = channel.close();
    let _ = channel.wait_close();
    Ok(output)
}

fn scp_upload(sess: &Session, local: &Path, remote: &Path) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Read;

    let mut file = std::fs::File::open(local)?;
    let mut contents = Vec::new();
    file.read_to_end(&mut contents)?;

    let encoded = base64_encode(&contents);

    let mut cmd = String::new();
    for (i, chunk) in encoded.as_bytes().chunks(1500).enumerate() {
        let chunk_str = std::str::from_utf8(chunk).unwrap_or("");
        if i == 0 {
            cmd.push_str(&format!("echo '{}' | base64 -d > {}", chunk_str, remote.display()));
        } else {
            cmd.push_str(&format!(" && echo '{}' | base64 -d >> {}", chunk_str, remote.display()));
        }
    }

    let output = exec_remote(sess, &cmd)?;
    if !output.is_empty() {
        eprintln!("[scp output] {}", output.trim());
    }

    Ok(())
}

fn base64_encode(input: &[u8]) -> String {
    const CHARS: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut result = String::new();
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i] as u32;
        let b1 = if i + 1 < input.len() { input[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        result.push(CHARS[((triple >> 18) & 0x3F) as usize] as char);
        result.push(CHARS[((triple >> 12) & 0x3F) as usize] as char);
        result.push(
            if i + 1 < input.len() {
                CHARS[((triple >> 6) & 0x3F) as usize] as char
            } else {
                '='
            },
        );
        result.push(
            if i + 2 < input.len() {
                CHARS[(triple & 0x3F) as usize] as char
            } else {
                '='
            },
        );
        i += 3;
    }
    result
}
