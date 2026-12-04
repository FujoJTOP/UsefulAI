use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_path() -> PathBuf {
    if let Ok(p) = env::var("CUDA_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return pb;
        }
    }
    let root = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if let Ok(entries) = std::fs::read_dir(&root) {
        let mut versions: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return latest;
        }
    }
    panic!("CUDA_PATH not found");
}

fn find_msvc_bindir() -> Option<PathBuf> {
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.exists() {
        if let Ok(out) = Command::new(vswhere)
            .args(["-latest", "-property", "installationPath"])
            .output()
        {
            if out.status.success() {
                let install = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let msvc_root = PathBuf::from(install).join(r"VC\Tools\MSVC");
                if let Ok(entries) = std::fs::read_dir(&msvc_root) {
                    let mut vers: Vec<PathBuf> = entries
                        .filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| p.is_dir())
                        .collect();
                    vers.sort();
                    if let Some(latest) = vers.pop() {
                        let bin = latest.join(r"bin\Hostx64\x64");
                        if bin.join("cl.exe").exists() {
                            return Some(bin);
                        }
                    }
                }
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=cuda/useful_v2.cu");
    println!("cargo:rerun-if-changed=cuda/cortex_omega.cu");
    println!("cargo:rerun-if-changed=cuda/fluent_core_v8.cu");
    println!("cargo:rerun-if-changed=cuda/fluent_core_100b.cu");
    println!("cargo:rerun-if-changed=cuda/asym_core_36b.cu");
    println!("cargo:rerun-if-changed=cuda/spine_core_52b.cu");
    println!("cargo:rerun-if-changed=cuda/ude_omega_168b.cu");
    println!("cargo:rerun-if-changed=build.rs");

    if env::var_os("CARGO_FEATURE_USEFUL2").is_none() {
        return;
    }

    let cuda_path = find_cuda_path();
    let nvcc = cuda_path.join("bin").join("nvcc.exe");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let ccbin_opt = find_msvc_bindir();

    let compile_cu = |cu_file: &str, lib_name: &str| {
        let lib_path = out_dir.join(format!("{}.lib", lib_name));
        let cu_mtime = std::fs::metadata(cu_file).and_then(|m| m.modified()).ok();
        let lib_mtime = std::fs::metadata(&lib_path).and_then(|m| m.modified()).ok();
        let up_to_date = match (cu_mtime, lib_mtime) {
            (Some(cm), Some(lm)) => lm >= cm && std::fs::metadata(&lib_path).map(|m| m.len() > 1024).unwrap_or(false),
            _ => false,
        };
        if up_to_date {
            println!("cargo:rustc-link-lib=static={}", lib_name);
            return;
        }
        let mut cmd = Command::new(&nvcc);
        cmd.args([
            "-lib",
            "-O3",
            "-std=c++17",
            "-arch=sm_89",
            "--use_fast_math",
            "--allow-unsupported-compiler",
            "-Xcompiler",
            "/wd4819",
            "-Xcompiler",
            "/utf-8",
            "-Xcompiler",
            "/O2",
        ]);
        if let Some(ref ccbin) = ccbin_opt {
            cmd.arg("-ccbin").arg(ccbin);
        }
        cmd.arg(cu_file).arg("-o").arg(&lib_path);
        let status = cmd.status().expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed to compile {}", cu_file);
        println!("cargo:rustc-link-lib=static={}", lib_name);
    };

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!(
        "cargo:rustc-link-search=native={}",
        cuda_path.join("lib").join("x64").display()
    );
    compile_cu("cuda/useful_v2.cu", "useful_v2_cuda");
    compile_cu("cuda/cortex_omega.cu", "cortex_omega_cuda");
    compile_cu("cuda/fluent_core_v8.cu", "fluent_core_v8_cuda");
    compile_cu("cuda/fluent_core_100b.cu", "fluent_core_100b_cuda");
    compile_cu("cuda/asym_core_36b.cu", "asym_core_36b_cuda");
    compile_cu("cuda/spine_core_52b.cu", "spine_core_52b_cuda");
    compile_cu("cuda/ude_omega_168b.cu", "ude_omega_168b_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
}
