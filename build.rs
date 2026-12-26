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

        cc::Build::new()
            .file("csrc/mist_apple.m")
            .file("csrc/mist_metal.m")
            .include(&out_dir)
            .flag("-O3")
            .flag("-fobjc-arc")
            .flag("-Wno-deprecated-declarations")
            .compile("mist_apple");

        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=CoreGraphics");
        println!("cargo:rustc-link-lib=framework=ImageIO");
    }
}
