use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use super::{
    apply_setup, inspect_tool_at, json_edit::strip_jsonc, ModelEntry, SetupOptions, SetupTool,
    ToolStatus, DEFAULT_FLASH_MODEL_ID, DEFAULT_NANO_MODEL_ID,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mist-setup-test-{prefix}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.path.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn opts_at(path: PathBuf) -> SetupOptions {
    SetupOptions {
        config_path: Some(path),
        ..SetupOptions::default()
    }
}

#[test]
fn parse_tool_names_and_aliases() {
    assert_eq!(SetupTool::parse("pi").unwrap(), SetupTool::Pi);
    assert_eq!(SetupTool::parse("PI-CODING-AGENT").unwrap(), SetupTool::Pi);
    assert_eq!(SetupTool::parse("vibe").unwrap(), SetupTool::Vibe);
    assert_eq!(SetupTool::parse("mistral-vibe").unwrap(), SetupTool::Vibe);
    assert_eq!(SetupTool::parse("opencode").unwrap(), SetupTool::OpenCode);
    assert_eq!(SetupTool::parse("codex").unwrap(), SetupTool::Codex);
    assert_eq!(SetupTool::parse("hermes").unwrap(), SetupTool::Hermes);
    assert_eq!(SetupTool::parse("hermes-agent").unwrap(), SetupTool::Hermes);
    assert_eq!(SetupTool::parse("openclaw").unwrap(), SetupTool::OpenClaw);
    assert_eq!(SetupTool::parse("claude").unwrap(), SetupTool::Claude);
    assert_eq!(SetupTool::parse("claude-code").unwrap(), SetupTool::Claude);
    assert!(SetupTool::parse("unknown-tool").is_err());
}

#[test]
fn url_normalization_handles_v1_and_trailing_slashes() {
    let mut opts = SetupOptions {
        url: "http://127.0.0.1:8080".to_string(),
        ..SetupOptions::default()
    };
    assert_eq!(opts.openai_base_url(), "http://127.0.0.1:8080/v1");
    assert_eq!(opts.anthropic_base_url(), "http://127.0.0.1:8080");

    opts.url = "http://127.0.0.1:9000/v1/".to_string();
    assert_eq!(opts.openai_base_url(), "http://127.0.0.1:9000/v1");
    assert_eq!(opts.anthropic_base_url(), "http://127.0.0.1:9000");

    opts.url = "https://mac.local:8443///".to_string();
    assert_eq!(opts.openai_base_url(), "https://mac.local:8443/v1");
    assert_eq!(opts.anthropic_base_url(), "https://mac.local:8443");

    opts.url = "ftp://invalid".to_string();
    assert!(opts.validate().is_err());
}

#[test]
fn model_resolution_defaults_shorthands_and_custom() {
    let defaults = ModelEntry::resolve_many(&[]).unwrap();
    assert_eq!(defaults.len(), 2);
    assert_eq!(defaults[0].id, DEFAULT_NANO_MODEL_ID);
    assert_eq!(defaults[0].vibe_alias, "mist-nano");
    assert_eq!(defaults[1].id, DEFAULT_FLASH_MODEL_ID);
    assert_eq!(defaults[1].vibe_alias, "mist-flash");

    let custom =
        ModelEntry::resolve_many(&["flash".to_string(), "nano,my-org/Custom.LoRA@1".to_string()])
            .unwrap();
    assert_eq!(custom.len(), 3);
    assert_eq!(custom[0].id, DEFAULT_FLASH_MODEL_ID);
    assert_eq!(custom[1].id, DEFAULT_NANO_MODEL_ID);
    assert_eq!(custom[2].id, "my-org/Custom.LoRA@1");
    assert_eq!(custom[2].vibe_alias, "mist-custom-lora-1");
}

#[test]
fn path_resolution_respects_env_overrides() {
    let home = Path::new("/Users/tester");
    let envs: HashMap<&str, &str> = [
        ("PI_CODING_AGENT_DIR", "/custom/pi-agent"),
        ("VIBE_HOME", "~/my-vibe"),
        ("XDG_CONFIG_HOME", "/custom/xdg"),
        ("CODEX_HOME", "/custom/codex"),
        ("HERMES_HOME", "/custom/hermes"),
        ("OPENCLAW_STATE_DIR", "/custom/openclaw"),
        ("CLAUDE_CONFIG_DIR", "/custom/claude"),
    ]
    .into_iter()
    .collect();

    let lookup = |k: &str| envs.get(k).map(|v| (*v).to_string());
    assert_eq!(
        SetupTool::Pi.resolve_config_path_with(home, lookup),
        PathBuf::from("/custom/pi-agent/models.json")
    );
    assert_eq!(
        SetupTool::Vibe.resolve_config_path_with(home, lookup),
        PathBuf::from("/Users/tester/my-vibe/config.toml")
    );
    assert_eq!(
        SetupTool::OpenCode.resolve_config_path_with(home, lookup),
        PathBuf::from("/custom/xdg/opencode/opencode.json")
    );
    assert_eq!(
        SetupTool::Codex.resolve_config_path_with(home, lookup),
        PathBuf::from("/custom/codex/config.toml")
    );
    assert_eq!(
        SetupTool::Hermes.resolve_config_path_with(home, lookup),
        PathBuf::from("/custom/hermes/config.yaml")
    );
    assert_eq!(
        SetupTool::OpenClaw.resolve_config_path_with(home, lookup),
        PathBuf::from("/custom/openclaw/openclaw.json")
    );
    assert_eq!(
        SetupTool::Claude.resolve_config_path_with(home, lookup),
        PathBuf::from("/custom/claude/settings.json")
    );

    // Defaults with no env vars
    let empty = |_: &str| None;
    assert_eq!(
        SetupTool::Pi.resolve_config_path_with(home, empty),
        PathBuf::from("/Users/tester/.pi/agent/models.json")
    );
    assert_eq!(
        SetupTool::Hermes.resolve_config_path_with(home, empty),
        PathBuf::from("/Users/tester/.hermes/config.yaml")
    );
}

#[test]
fn strip_jsonc_handles_comments_urls_and_trailing_commas() {
    let raw = r#"{
        // Top-level comment
        "url": "http://127.0.0.1:8080/v1", /* inline block */
        "items": [
            "a//not-a-comment",
            "b/*also-string*/",
        ],
    }"#;
    let cleaned = strip_jsonc(raw);
    let parsed: Value = serde_json::from_str(&cleaned).expect("valid JSON after strip_jsonc");
    assert_eq!(parsed["url"], "http://127.0.0.1:8080/v1");
    assert_eq!(parsed["items"][0], "a//not-a-comment");
    assert_eq!(parsed["items"][1], "b/*also-string*/");
}

#[test]
fn pi_merge_idempotent_and_remove_preserves_other_providers() {
    let tmp = TempDir::new("pi");
    let cfg = tmp.join(".pi/agent/models.json");
    fs::create_dir_all(cfg.parent().unwrap()).unwrap();
    fs::write(
        &cfg,
        r#"{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "ollama": {
      "baseUrl": "http://localhost:11434/v1",
      "api": "openai-completions",
      "apiKey": "ollama",
      "models": [{"id": "qwen3:8b"}]
    }
  }
}
"#,
    )
    .unwrap();

    assert_eq!(inspect_tool_at(SetupTool::Pi, &cfg), ToolStatus::Detected);

    let mut opts = opts_at(cfg.clone());
    opts.url = "http://127.0.0.1:8080".to_string();
    let res = apply_setup(SetupTool::Pi, &opts).unwrap();
    assert!(res.changed);
    assert!(res.existed_before);
    assert_eq!(inspect_tool_at(SetupTool::Pi, &cfg), ToolStatus::Configured);

    let parsed: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
    assert_eq!(
        parsed["$schema"],
        "https://pi.dev/schemas/models.schema.json"
    );
    assert_eq!(parsed["providers"]["ollama"]["apiKey"], "ollama");
    assert_eq!(
        parsed["providers"]["mist"]["baseUrl"],
        "http://127.0.0.1:8080/v1"
    );
    assert_eq!(parsed["providers"]["mist"]["api"], "openai-completions");
    assert_eq!(parsed["providers"]["mist"]["apiKey"], "mist");
    let models = parsed["providers"]["mist"]["models"].as_array().unwrap();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0]["id"], DEFAULT_NANO_MODEL_ID);
    assert_eq!(models[0]["reasoning"], true);
    assert_eq!(models[0]["contextWindow"], 1_048_576);
    assert_eq!(models[0]["compat"]["supportsDeveloperRole"], true);
    assert_eq!(models[0]["compat"]["supportsReasoningEffort"], true);
    assert_eq!(models[1]["id"], DEFAULT_FLASH_MODEL_ID);

    // Idempotent second run
    let res2 = apply_setup(SetupTool::Pi, &opts).unwrap();
    assert!(!res2.changed);

    // Clean removal preserves ollama provider
    let mut rm_opts = opts_at(cfg.clone());
    rm_opts.remove = true;
    let rm = apply_setup(SetupTool::Pi, &rm_opts).unwrap();
    assert!(rm.removed);
    assert!(rm.changed);
    assert_eq!(inspect_tool_at(SetupTool::Pi, &cfg), ToolStatus::Detected);

    let after_rm: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
    assert!(after_rm["providers"].get("mist").is_none());
    assert_eq!(after_rm["providers"]["ollama"]["apiKey"], "ollama");
}

#[test]
fn vibe_preserves_comments_and_other_providers() {
    let tmp = TempDir::new("vibe");
    let cfg = tmp.join(".vibe/config.toml");
    fs::create_dir_all(cfg.parent().unwrap()).unwrap();
    fs::write(
        &cfg,
        r#"# User's global Vibe settings
active_model = "devstral"
enable_telemetry = false

[[providers]]
name = "mistral"
api_base = "https://api.mistral.ai/v1"
api_key_env_var = "MISTRAL_API_KEY"

[[models]]
name = "devstral-small"
provider = "mistral"
alias = "devstral"
"#,
    )
    .unwrap();

    // Without --default, existing active_model must be preserved.
    let opts = opts_at(cfg.clone());
    let res = apply_setup(SetupTool::Vibe, &opts).unwrap();
    assert!(res.changed);
    assert_eq!(
        inspect_tool_at(SetupTool::Vibe, &cfg),
        ToolStatus::Configured
    );
    let content = fs::read_to_string(&cfg).unwrap();
    assert!(content.contains("# User's global Vibe settings"));
    assert!(content.contains("active_model = \"devstral\""));
    assert!(content.contains("enable_telemetry = false"));
    assert!(content.contains("name = \"mistral\""));
    assert!(content.contains("name = \"mist\""));
    assert!(content.contains("alias = \"mist-nano\""));
    assert!(content.contains("alias = \"mist-flash\""));

    // Idempotent second run
    let res2 = apply_setup(SetupTool::Vibe, &opts).unwrap();
    assert!(!res2.changed);

    // With --default, active_model switches to mist-nano above the first table
    let mut def_opts = opts_at(cfg.clone());
    def_opts.set_default = true;
    def_opts.api_key = Some("$MIST_API_KEY".to_string());
    let res3 = apply_setup(SetupTool::Vibe, &def_opts).unwrap();
    assert!(res3.changed);
    let content3 = fs::read_to_string(&cfg).unwrap();
    assert!(content3.contains("active_model = \"mist-nano\""));
    assert!(content3.contains("api_key_env_var = \"MIST_API_KEY\""));
    assert!(
        content3.find("active_model").unwrap() < content3.find("[[providers]]").unwrap(),
        "active_model must remain above the first [[providers]] table"
    );

    // Remove strips mist provider, mist models, and mist active_model while keeping mistral
    let mut rm_opts = opts_at(cfg.clone());
    rm_opts.remove = true;
    let rm = apply_setup(SetupTool::Vibe, &rm_opts).unwrap();
    assert!(rm.removed);
    let after = fs::read_to_string(&cfg).unwrap();
    assert!(after.contains("name = \"mistral\""));
    assert!(after.contains("name = \"devstral-small\""));
    assert!(!after.contains("name = \"mist\""));
    assert!(!after.contains("active_model = \"mist-nano\""));
}

#[test]
fn opencode_merges_jsonc_and_supports_default_and_remove() {
    let tmp = TempDir::new("opencode");
    let cfg = tmp.join("opencode.json");
    fs::write(
        &cfg,
        r#"{
  // existing comment
  "provider": {
    "anthropic": {
      "name": "Anthropic",
    },
  },
  "model": "anthropic/claude-sonnet-4-5",
}
"#,
    )
    .unwrap();

    let mut opts = opts_at(cfg.clone());
    opts.api_key = Some("$MIST_API_KEY".to_string());
    let res = apply_setup(SetupTool::OpenCode, &opts).unwrap();
    assert!(res.changed);
    let parsed: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
    assert_eq!(parsed["provider"]["anthropic"]["name"], "Anthropic");
    assert_eq!(parsed["model"], "anthropic/claude-sonnet-4-5");
    assert_eq!(
        parsed["provider"]["mist"]["npm"],
        "@ai-sdk/openai-compatible"
    );
    assert_eq!(
        parsed["provider"]["mist"]["options"]["apiKey"],
        "{env:MIST_API_KEY}"
    );
    assert_eq!(
        parsed["provider"]["mist"]["models"][DEFAULT_NANO_MODEL_ID]["limit"]["context"],
        1_048_576
    );

    opts.set_default = true;
    apply_setup(SetupTool::OpenCode, &opts).unwrap();
    let parsed2: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
    assert_eq!(parsed2["model"], format!("mist/{DEFAULT_NANO_MODEL_ID}"));

    let mut rm_opts = opts_at(cfg.clone());
    rm_opts.remove = true;
    let rm = apply_setup(SetupTool::OpenCode, &rm_opts).unwrap();
    assert!(rm.removed);
    let after: Value = serde_json::from_str(&fs::read_to_string(&cfg).unwrap()).unwrap();
    assert!(after["provider"].get("mist").is_none());
    assert!(after.get("model").is_none());
    assert_eq!(after["provider"]["anthropic"]["name"], "Anthropic");
}

#[test]
fn codex_adds_provider_and_profiles_without_clobbering_default() {
    let tmp = TempDir::new("codex");
    let cfg = tmp.join(".codex/config.toml");
    fs::create_dir_all(cfg.parent().unwrap()).unwrap();
    fs::write(
        &cfg,
        r#"# Existing Codex setup
model = "gpt-5"

[projects."/tmp/demo"]
trust_level = "trusted"
"#,
    )
    .unwrap();

    let opts = opts_at(cfg.clone());
    let res = apply_setup(SetupTool::Codex, &opts).unwrap();
    assert!(res.changed);
    let content = fs::read_to_string(&cfg).unwrap();
    assert!(content.contains("model = \"gpt-5\""));
    assert!(content.contains("[projects.\"/tmp/demo\"]"));
    assert!(content.contains("[model_providers.mist]"));
    assert!(content.contains("wire_api = \"responses\""));
    assert!(content.contains("requires_openai_auth = false"));
    assert!(content.contains("[profiles.mist]"));
    assert!(content.contains("[profiles.mist-nano]"));
    assert!(content.contains("[profiles.mist-flash]"));

    // Idempotent second run
    let res2 = apply_setup(SetupTool::Codex, &opts).unwrap();
    assert!(!res2.changed);

    // --default sets top-level model_provider & model
    let mut def_opts = opts_at(cfg.clone());
    def_opts.set_default = true;
    apply_setup(SetupTool::Codex, &def_opts).unwrap();
    let content3 = fs::read_to_string(&cfg).unwrap();
    assert!(content3.contains("model_provider = \"mist\""));
    assert!(
        content3.find("model_provider = \"mist\"").unwrap() < content3.find("[projects.").unwrap()
    );

    // Remove cleans up provider, profiles, and top-level mist default
    let mut rm_opts = opts_at(cfg.clone());
    rm_opts.remove = true;
    let rm = apply_setup(SetupTool::Codex, &rm_opts).unwrap();
    assert!(rm.removed);
    let after = fs::read_to_string(&cfg).unwrap();
    assert!(after.contains("[projects.\"/tmp/demo\"]"));
    assert!(!after.contains("[model_providers.mist]"));
    assert!(!after.contains("[profiles.mist]"));
    assert!(!after.contains("model_provider = \"mist\""));
}

#[test]
fn hermes_merges_yaml_preserves_comments_and_supports_default_and_remove() {
    let tmp = TempDir::new("hermes");
    let cfg = tmp.join(".hermes/config.yaml");
    fs::create_dir_all(cfg.parent().unwrap()).unwrap();
    fs::write(
        &cfg,
        r#"# User Hermes Agent config
model:
  default: "anthropic/claude-sonnet-4.5"
  provider: openrouter

providers:
  openrouter:
    base_url: "https://openrouter.ai/api/v1"
    key_env: OPENROUTER_API_KEY

memory:
  enabled: true
"#,
    )
    .unwrap();

    assert_eq!(
        inspect_tool_at(SetupTool::Hermes, &cfg),
        ToolStatus::Detected
    );

    // Without --default, existing `model:` block and sibling providers/comments must stay intact.
    let mut opts = opts_at(cfg.clone());
    opts.api_key = Some("$MIST_API_KEY".to_string());
    let res = apply_setup(SetupTool::Hermes, &opts).unwrap();
    assert!(res.changed);
    assert_eq!(
        inspect_tool_at(SetupTool::Hermes, &cfg),
        ToolStatus::Configured
    );
    let content = fs::read_to_string(&cfg).unwrap();
    assert!(content.contains("# User Hermes Agent config"));
    assert!(content.contains("provider: openrouter"));
    assert!(content.contains("openrouter:"));
    assert!(content.contains("memory:\n  enabled: true"));
    assert!(content.contains("  mist:\n"));
    assert!(content.contains("    base_url: \"http://127.0.0.1:8080/v1\""));
    assert!(content.contains("    transport: chat_completions"));
    assert!(content.contains("    key_env: \"MIST_API_KEY\""));
    assert!(content.contains(&format!("      \"{DEFAULT_NANO_MODEL_ID}\":")));
    assert!(content.contains(&format!("      \"{DEFAULT_FLASH_MODEL_ID}\":")));

    // Idempotent second run
    let res2 = apply_setup(SetupTool::Hermes, &opts).unwrap();
    assert!(!res2.changed);

    // With --default, `model:` switches to `custom:mist`
    let mut def_opts = opts_at(cfg.clone());
    def_opts.set_default = true;
    def_opts.api_key = Some("$MIST_API_KEY".to_string());
    apply_setup(SetupTool::Hermes, &def_opts).unwrap();
    let content3 = fs::read_to_string(&cfg).unwrap();
    assert!(content3.contains("provider: \"custom:mist\""));
    assert!(content3.contains(&format!("default: \"{DEFAULT_NANO_MODEL_ID}\"")));

    // Remove strips `providers.mist` and `model:` (since it points to `custom:mist`), keeping openrouter & memory
    let mut rm_opts = opts_at(cfg.clone());
    rm_opts.remove = true;
    let rm = apply_setup(SetupTool::Hermes, &rm_opts).unwrap();
    assert!(rm.removed);
    let after = fs::read_to_string(&cfg).unwrap();
    assert!(after.contains("openrouter:"));
    assert!(after.contains("memory:\n  enabled: true"));
    assert!(!after.contains("  mist:\n"));
    assert!(!after.contains("custom:mist"));
    assert_eq!(
        inspect_tool_at(SetupTool::Hermes, &cfg),
        ToolStatus::Detected
    );

    // Fresh config creation automatically includes both `providers.mist` and `model:`
    let fresh_cfg = tmp.join("fresh/.hermes/config.yaml");
    let fresh_res = apply_setup(SetupTool::Hermes, &opts_at(fresh_cfg.clone())).unwrap();
    assert!(fresh_res.changed);
    let fresh_text = fs::read_to_string(&fresh_cfg).unwrap();
    assert!(fresh_text.contains("providers:\n  mist:\n"));
    assert!(fresh_text.contains("model:\n"));
    assert!(fresh_text.contains("provider: \"custom:mist\""));
}

#[test]
fn openclaw_and_claude_merge_and_remove_cleanly() {
    let tmp = TempDir::new("openclaw-claude");

    // OpenClaw
    let claw_cfg = tmp.join(".openclaw/openclaw.json");
    let mut claw_opts = opts_at(claw_cfg.clone());
    claw_opts.set_default = true;
    claw_opts.models = vec!["nano".to_string()];
    apply_setup(SetupTool::OpenClaw, &claw_opts).unwrap();
    let parsed: Value = serde_json::from_str(&fs::read_to_string(&claw_cfg).unwrap()).unwrap();
    assert_eq!(
        parsed["models"]["providers"]["mist"]["baseUrl"],
        "http://127.0.0.1:8080/v1"
    );
    assert_eq!(
        parsed["agents"]["defaults"]["model"]["primary"],
        format!("mist/{DEFAULT_NANO_MODEL_ID}")
    );

    let mut claw_rm = opts_at(claw_cfg.clone());
    claw_rm.remove = true;
    let rm = apply_setup(SetupTool::OpenClaw, &claw_rm).unwrap();
    assert!(rm.removed);
    let after: Value = serde_json::from_str(&fs::read_to_string(&claw_cfg).unwrap()).unwrap();
    assert!(after["models"]["providers"].get("mist").is_none());
    assert!(after["agents"]["defaults"]["model"]
        .get("primary")
        .is_none());

    // Claude Code (no `/v1` suffix on ANTHROPIC_BASE_URL!)
    let claude_cfg = tmp.join(".claude/settings.json");
    fs::create_dir_all(claude_cfg.parent().unwrap()).unwrap();
    fs::write(&claude_cfg, r#"{"permissions": {"allow": ["Bash"]}}"#).unwrap();

    let mut claude_opts = opts_at(claude_cfg.clone());
    claude_opts.url = "http://127.0.0.1:8080/v1".to_string();
    apply_setup(SetupTool::Claude, &claude_opts).unwrap();
    assert_eq!(
        inspect_tool_at(SetupTool::Claude, &claude_cfg),
        ToolStatus::Configured
    );
    let cparsed: Value = serde_json::from_str(&fs::read_to_string(&claude_cfg).unwrap()).unwrap();
    assert_eq!(cparsed["permissions"]["allow"][0], "Bash");
    assert_eq!(
        cparsed["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:8080"
    );
    assert_eq!(cparsed["env"]["ANTHROPIC_AUTH_TOKEN"], "mist");
    assert_eq!(cparsed["env"]["ANTHROPIC_API_KEY"], "");
    assert_eq!(cparsed["env"]["ANTHROPIC_MODEL"], DEFAULT_NANO_MODEL_ID);

    let mut claude_rm = opts_at(claude_cfg.clone());
    claude_rm.remove = true;
    let crm = apply_setup(SetupTool::Claude, &claude_rm).unwrap();
    assert!(crm.removed);
    let cafter: Value = serde_json::from_str(&fs::read_to_string(&claude_cfg).unwrap()).unwrap();
    assert_eq!(cafter["permissions"]["allow"][0], "Bash");
    assert!(cafter.get("env").is_none());
}

#[test]
fn dry_run_does_not_create_or_modify_files() {
    let tmp = TempDir::new("dry-run");
    let cfg = tmp.join(".pi/agent/models.json");
    let mut opts = opts_at(cfg.clone());
    opts.dry_run = true;

    let res = apply_setup(SetupTool::Pi, &opts).unwrap();
    assert!(res.dry_run);
    assert!(!cfg.exists());
    assert!(res.rendered.contains("NemoChonk-Nano-95B-A7B-Preview"));
}
