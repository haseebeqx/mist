use std::env;
use std::fs;
use std::path::Path;

fn main() {
    #[cfg(target_os = "macos")]
    {
        for file in [
            "csrc/mist_apple.m",
            "csrc/mist_metal.m",
            "csrc/mist_shaders.metal",
        ] {
            println!("cargo:rerun-if-changed={file}");
        }

        // Embed the MSL shader source into an Objective-C raw string include.
        let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
        let shaders = fs::read_to_string("csrc/mist_shaders.metal")
            .expect("failed to read csrc/mist_shaders.metal");
        let generated = format!("static NSString *kMistShaders = @R\"MSL(\n{shaders}\n)MSL\";\n");
        fs::write(Path::new(&out_dir).join("mist_shaders.inc"), generated)
            .expect("failed to write generated shader include");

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
    }
}
