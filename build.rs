// Assembles every shaders/*.s for the Raphael iGPU (gfx1036) into a raw code blob in OUT_DIR.
use std::{env, fs, path::PathBuf, process::Command};

fn tool(name: &str) -> String {
    for v in ["21", "20", "18"] {
        let p = format!("/usr/bin/{name}-{v}");
        if fs::metadata(&p).is_ok() {
            return p;
        }
    }
    name.to_string()
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rustc-link-lib=drm_amdgpu");
    println!("cargo:rustc-link-lib=drm");
    println!("cargo:rustc-link-lib=zstd");
    let (mc, objcopy) = (tool("llvm-mc"), tool("llvm-objcopy"));
    for entry in fs::read_dir("shaders").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("s") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let obj = out.join(format!("{stem}.o"));
        let bin = out.join(format!("{stem}.bin"));
        let ok = Command::new(&mc)
            .args(["-arch=amdgcn", "-mcpu=gfx1036", "-mattr=+wavefrontsize64", "-filetype=obj", "-o"])
            .arg(&obj)
            .arg(&path)
            .status()
            .expect("llvm-mc");
        assert!(ok.success(), "assembling {}", path.display());
        let ok = Command::new(&objcopy)
            .args(["-O", "binary", "--only-section=.text"])
            .arg(&obj)
            .arg(&bin)
            .status()
            .expect("llvm-objcopy");
        assert!(ok.success(), "extracting {}", path.display());
    }
}
