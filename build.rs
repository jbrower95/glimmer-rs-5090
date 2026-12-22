use std::env;
use std::path::PathBuf;
use std::process::Command;

fn find_cuda_home() -> PathBuf {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(val) = env::var(var) {
            let p = PathBuf::from(val);
            if p.join("bin/nvcc").exists() {
                return p;
            }
        }
    }
    let std_cuda = PathBuf::from("/usr/local/cuda");
    if std_cuda.join("bin/nvcc").exists() {
        return std_cuda;
    }
    // Fallback: locate nvcc on PATH
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Some(root) = PathBuf::from(s).parent().and_then(|p| p.parent()) {
                return root.to_path_buf();
            }
        }
    }
    panic!(
        "Could not locate CUDA Toolkit (nvcc >= 13.2 required for Blackwell sm_120a). \
         Set CUDA_HOME=/path/to/cuda"
    );
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");

    let cuda_home = find_cuda_home();
    let nvcc = cuda_home.join("bin/nvcc");
    let cu_inc = cuda_home.join("include");
    let cu_lib = if cuda_home.join("lib64").exists() {
        cuda_home.join("lib64")
    } else {
        cuda_home.join("lib")
    };
    let extra_lib = env::var("CUDA_LIB_DIR").ok().map(PathBuf::from);
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let cuda_sources = [
        "cuda/hw_bench.cu",
        "cuda/nvfp4_cublas.cu",
        "cuda/nvfp4_m16_tc.cu",
        "cuda/nvfp4_gemv.cu",
        "cuda/quant_norm.cu",
        "cuda/sampling.cu",
        "cuda/attention.cu",
        "cuda/dflash2.cu",
    ];

    println!("cargo:rerun-if-changed=cuda/common.cuh");
    println!("cargo:rerun-if-changed=cuda/answer_tree.cuh");
    let mut objs = Vec::new();

    for src in &cuda_sources {
        println!("cargo:rerun-if-changed={src}");
        if !std::path::Path::new(src).exists() {
            continue;
        }
        let stem = std::path::Path::new(src)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap();
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "-Xcompiler",
                "-fPIC,-O3",
                "-I",
                cu_inc.to_str().unwrap(),
                "-I",
                cuda_home.join("include/cccl").to_str().unwrap(),
                "-I",
                "cuda",
                "-c",
                src,
                "-o",
                obj.to_str().unwrap(),
            ])
            .status()
            .expect("failed to execute nvcc");
        assert!(status.success(), "nvcc failed on {src}");
        objs.push(obj);
    }

    if !objs.is_empty() {
        let lib = out_dir.join("libglimmer_kernels.a");
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&lib);
        for obj in &objs {
            ar.arg(obj);
        }
        let status = ar.status().expect("failed to execute ar");
        assert!(status.success(), "ar failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=glimmer_kernels");
    }

    println!("cargo:rustc-link-search=native={}", cu_lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cu_lib.display());
    if let Some(ref extra) = extra_lib {
        println!("cargo:rustc-link-search=native={}", extra.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", extra.display());
    }
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
