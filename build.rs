use std::env;
use std::fs;
use std::path::Path;

fn main() {
    emit_git_sha();

    #[cfg(target_os = "macos")]
    {
        for file in [
            "csrc/mist_apple.m",
            "csrc/mist_metal.m",
            "csrc/mist_shaders.metal",
            "csrc/mist_shaders_train.metal",
        ] {
            println!("cargo:rerun-if-changed={file}");
        }

        // Embed the MSL shader sources into Objective-C raw string includes.
        let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
        let shaders = fs::read_to_string("csrc/mist_shaders.metal")
            .expect("failed to read csrc/mist_shaders.metal");
        let generated = format!("static NSString *kMistShaders = @R\"MSL(\n{shaders}\n)MSL\";\n");
        fs::write(Path::new(&out_dir).join("mist_shaders.inc"), generated)
            .expect("failed to write generated shader include");

        let train_shaders = fs::read_to_string("csrc/mist_shaders_train.metal")
            .expect("failed to read csrc/mist_shaders_train.metal");
        let generated_train =
            format!("static NSString *kMistTrainShaders = @R\"MSL(\n{train_shaders}\n)MSL\";\n");
        fs::write(
            Path::new(&out_dir).join("mist_shaders_train.inc"),
            generated_train,
        )
        .expect("failed to write generated training shader include");

        let deployment_target =
            env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "13.0".to_string());
        println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

        let mut build = cc::Build::new();
        build
            .file("csrc/mist_apple.m")
            .file("csrc/mist_metal.m")
            .include(&out_dir)
            .flag("-O3")
            .flag("-fobjc-arc")
            .flag(format!("-mmacosx-version-min={deployment_target}"))
            .flag("-Wno-deprecated-declarations");
        let compiler = build.get_compiler();
        build.compile("mist_apple");

        // Objective-C `@available(...)` checks emit `___isPlatformVersionAtLeast` from
        // Clang's Darwin runtime library, which `rustc` (`-nodefaultlibs`) does not link
        // automatically when deployment target < checked OS versions (e.g. 13.0 vs 15.0/26.0).
        if let Ok(out) = compiler.to_command().arg("--print-resource-dir").output() {
            if out.status.success() {
                let resource_dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let darwin_lib_dir = Path::new(&resource_dir).join("lib/darwin");
                if darwin_lib_dir.join("libclang_rt.osx.a").exists() {
                    println!(
                        "cargo:rustc-link-search=native={}",
                        darwin_lib_dir.display()
                    );
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }

        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
        println!("cargo:rustc-link-lib=framework=ImageIO");
        println!("cargo:rustc-link-lib=framework=IOKit");
        println!("cargo:rustc-link-lib=framework=Security");

        // macOS 27+ Metal.framework applies an SDK-linked (`dyld_program_sdk_at_least`) runtime
        // path when `LC_BUILD_VERSION.sdk >= 27.0` that adds ~2–3 ms per MTP-3 verify step
        // (~5% slower decode vs binaries linked against macOS 26.5 SDK). When building on a
        // macOS 27+ SDK host, pin the linked binary's platform SDK version to 26.5 (matching
        // macos-26 release builds) while keeping macOS 13+ deployment compatibility.
        if env::var("MIST_ALLOW_MACOS27_SDK").as_deref() != Ok("1") {
            if let Ok(out) = std::process::Command::new("xcrun")
                .args(["-sdk", "macosx", "--show-sdk-version"])
                .output()
            {
                if out.status.success() {
                    let ver = String::from_utf8_lossy(&out.stdout);
                    let major: u32 = ver
                        .trim()
                        .split('.')
                        .next()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    if major >= 27 {
                        println!(
                            "cargo:rustc-link-arg-bins=-Wl,-platform_version,macos,{deployment_target},26.5"
                        );
                    }
                }
            }
        }
        println!("cargo:rerun-if-env-changed=MIST_ALLOW_MACOS27_SDK");
    }
}

fn emit_git_sha() {
    let git_dir = Path::new(".git");
    if git_dir.join("HEAD").exists() {
        println!("cargo:rerun-if-changed=.git/HEAD");
        if let Ok(head) = fs::read_to_string(git_dir.join("HEAD")) {
            if let Some(ref_path) = head.trim().strip_prefix("ref: ") {
                let full_ref = git_dir.join(ref_path.trim());
                if full_ref.exists() {
                    println!("cargo:rerun-if-changed={}", full_ref.display());
                }
            }
        }
    }
    let sha = std::process::Command::new("git")
        .args(["rev-parse", "--short=10", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=MIST_GIT_SHA={sha}");
}
