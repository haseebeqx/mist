//! Zero-dependency, constant-time `XChaCha20-Poly1305` (RFC 8439 + draft-irtf-cfrg-xchacha)
//! AEAD encryption and key management for the `HiState v3` SSD prefix cache.
//!
//! Container format (`MISTENC1`, 52 bytes overhead per file):
//! - `[0..8]`   : Magic `b"MISTENC1"`
//! - `[8]`      : Format version (`1`)
//! - `[9]`      : Payload kind (`1` = exact snapshot, `2` = radix KV page, `3` = radix GDP boundary)
//! - `[10..12]` : Reserved (`[0, 0]`)
//! - `[12..36]` : Random 192-bit nonce (`OsRng`)
//! - `[36..N-16]`: Ciphertext (exact length of plaintext payload)
//! - `[N-16..N]` : 128-bit Poly1305 authentication tag
//!
//! Associated Data (AAD) authenticated by Poly1305: `header[0..36] || expected_lookup_key[0..32]`.
//! This binds ciphertext to both its container header (magic/version/kind/nonce) and its
//! content-addressed BLAKE3 lookup key, preventing file-swapping and kind-confusion attacks.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{compiler_fence, Ordering};

use anyhow::{anyhow, bail, ensure, Context, Result};
use rand::RngCore;

use crate::memory;

use super::codec::blake3_hash;

pub const ENCRYPTED_MAGIC: &[u8; 8] = b"MISTENC1";
pub const ENCRYPTED_VERSION: u8 = 1;
pub const HEADER_LEN: usize = 36;
pub const TAG_LEN: usize = 16;
pub const OVERHEAD_LEN: usize = HEADER_LEN + TAG_LEN;

const PASSPHRASE_KDF_ROUNDS: u32 = 65_536;
const KEYCHAIN_SERVICE: &str = "com.mist.prefix-cache";

/// On-disk `HiState v3` encrypted payload type bound into AEAD AAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EncryptedPayloadKind {
    ExactSnapshot = 1,
    RadixKvPage = 2,
    RadixGdpBoundary = 3,
}

/// Key source specification for `HiState v3` SSD encryption.
#[derive(Clone, PartialEq, Eq)]
pub enum PrefixCacheKeySource {
    /// Fresh 256-bit OS-CSPRNG key held strictly in RAM; never stored on disk.
    /// Session cache files are deleted on clean shutdown and cryptographically shredded on exit.
    Ephemeral,
    /// Load or create a 256-bit key in the macOS Keychain (`com.mist.prefix-cache`, account).
    Keychain { account: String },
    /// Load key material from a local file (32 raw bytes, 64 hex chars, or passphrase text).
    File(PathBuf),
    /// Load key material from the named environment variable.
    Env(String),
    /// Explicit 256-bit key decoded from 64 hex characters.
    RawKey([u8; 32]),
    /// Explicit passphrase hardened with iterated BLAKE3 KDF.
    Passphrase(String),
}

impl fmt::Debug for PrefixCacheKeySource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ephemeral => f.write_str("PrefixCacheKeySource::Ephemeral"),
            Self::Keychain { account } => f
                .debug_struct("PrefixCacheKeySource::Keychain")
                .field("account", account)
                .finish(),
            Self::File(p) => f
                .debug_tuple("PrefixCacheKeySource::File")
                .field(p)
                .finish(),
            Self::Env(var) => f
                .debug_tuple("PrefixCacheKeySource::Env")
                .field(var)
                .finish(),
            Self::RawKey(_) => f.write_str("PrefixCacheKeySource::RawKey([REDACTED])"),
            Self::Passphrase(_) => f.write_str("PrefixCacheKeySource::Passphrase([REDACTED])"),
        }
    }
}

impl PrefixCacheKeySource {
    /// Parse a `--prefix-cache-key` or `MIST_PREFIX_CACHE_KEY` specification:
    /// - `ephemeral` | `random`
    /// - `keychain` | `keychain:<ACCOUNT>`
    /// - `file:<PATH>`
    /// - `env:<VAR>`
    /// - `hex:<64_HEX_CHARS>`
    /// - `passphrase:<TEXT>`
    /// - bare 64-hex string -> `RawKey`, otherwise bare non-empty string -> `Passphrase`
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            bail!("prefix cache key specification must not be empty");
        }
        if trimmed.eq_ignore_ascii_case("ephemeral") || trimmed.eq_ignore_ascii_case("random") {
            return Ok(Self::Ephemeral);
        }
        if trimmed.eq_ignore_ascii_case("keychain") {
            return Ok(Self::Keychain {
                account: "default".to_string(),
            });
        }
        if let Some(rest) = strip_ascii_prefix(trimmed, "keychain:") {
            let account = rest.trim();
            if account.is_empty() {
                bail!("invalid keychain key spec '{trimmed}': account name must not be empty");
            }
            return Ok(Self::Keychain {
                account: account.to_string(),
            });
        }
        if let Some(rest) = strip_ascii_prefix(trimmed, "file:") {
            let path = rest.trim();
            if path.is_empty() {
                bail!("invalid file key spec '{trimmed}': path must not be empty");
            }
            return Ok(Self::File(expand_tilde(Path::new(path))));
        }
        if let Some(rest) = strip_ascii_prefix(trimmed, "env:") {
            let var = rest.trim();
            if var.is_empty() {
                bail!("invalid env key spec '{trimmed}': variable name must not be empty");
            }
            return Ok(Self::Env(var.to_string()));
        }
        if let Some(rest) = strip_ascii_prefix(trimmed, "hex:") {
            let key = decode_hex_key_32(rest.trim())
                .context("invalid hex: prefix cache key (expected 64 hex characters)")?;
            return Ok(Self::RawKey(key));
        }
        if let Some(rest) = strip_ascii_prefix(trimmed, "passphrase:") {
            if rest.is_empty() {
                bail!("passphrase: prefix cache key must not be empty");
            }
            return Ok(Self::Passphrase(rest.to_string()));
        }
        if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Self::RawKey(decode_hex_key_32(trimmed)?));
        }
        Ok(Self::Passphrase(trimmed.to_string()))
    }
}

/// Ephemeral per-file seekable `ChaCha20` cipher for unlinked Tier-2 NVMe KV spill files.
/// Each spill file receives a fresh OS-CSPRNG 256-bit key and 96-bit nonce and writes every
/// 512 KiB KV page at most once, guaranteeing unique keystream bytes across all 64-byte-aligned
/// random-access reads and writes with zero APFS alignment or size overhead.
pub struct SpillCipher {
    key: [u8; 32],
    nonce: [u8; 12],
}

impl fmt::Debug for SpillCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SpillCipher([REDACTED])")
    }
}

impl Drop for SpillCipher {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.key);
        zeroize_bytes(&mut self.nonce);
    }
}

impl SpillCipher {
    /// Generate a fresh OS-CSPRNG `(key, nonce)` pair for one temporary spill file.
    pub fn new_random() -> Result<Self> {
        let mut key = [0u8; 32];
        let mut nonce = [0u8; 12];
        fill_os_random(&mut key)?;
        if let Err(e) = fill_os_random(&mut nonce) {
            zeroize_bytes(&mut key);
            return Err(e);
        }
        Ok(Self { key, nonce })
    }

    /// XOR `data` in place with the ChaCha20 keystream starting at `byte_offset`
    /// (`byte_offset` must be a multiple of 64 bytes — satisfied by all 2 KiB tokens and
    /// 16 KiB APFS blocks).
    #[inline]
    pub fn xor_at_offset(&self, byte_offset: u64, data: &mut [u8]) -> Result<()> {
        ensure!(
            byte_offset.is_multiple_of(64),
            "SpillCipher byte_offset {byte_offset} must be 64-byte aligned"
        );
        let block_idx = byte_offset / 64;
        let initial_counter = u32::try_from(block_idx)
            .map_err(|_| anyhow!("SpillCipher byte_offset {byte_offset} exceeds 256 GiB"))?;
        chacha20_xor_in_place(&self.key, initial_counter, &self.nonce, data)
    }
}

/// Active `HiState v3` AEAD cipher with domain-separated encryption key and lookup-scope salt.
pub struct PrefixCacheCipher {
    enc_key: [u8; 32],
    scope_salt: [u8; 32],
    ephemeral: bool,
    mode_label: String,
}

impl fmt::Debug for PrefixCacheCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrefixCacheCipher")
            .field("mode", &self.mode_label)
            .field("ephemeral", &self.ephemeral)
            .finish_non_exhaustive()
    }
}

impl Drop for PrefixCacheCipher {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.enc_key);
        zeroize_bytes(&mut self.scope_salt);
    }
}

impl PrefixCacheCipher {
    /// Resolve key material from a [`PrefixCacheKeySource`] and initialize the cipher.
    pub fn from_source(source: &PrefixCacheKeySource) -> Result<Self> {
        match source {
            PrefixCacheKeySource::Ephemeral => {
                let mut master = [0u8; 32];
                fill_os_random(&mut master)?;
                let cipher = Self::from_master_key(&master, true, "XChaCha20-Poly1305 (ephemeral)");
                zeroize_bytes(&mut master);
                Ok(cipher)
            }
            PrefixCacheKeySource::Keychain { account } => {
                let mut master = load_or_create_keychain_key(account)?;
                let label = if account == "default" {
                    "XChaCha20-Poly1305 (keychain)".to_string()
                } else {
                    format!("XChaCha20-Poly1305 (keychain:{account})")
                };
                let cipher = Self::from_master_key(&master, false, &label);
                zeroize_bytes(&mut master);
                Ok(cipher)
            }
            PrefixCacheKeySource::File(path) => {
                let mut master = load_key_from_file(path)?;
                let cipher = Self::from_master_key(&master, false, "XChaCha20-Poly1305 (file)");
                zeroize_bytes(&mut master);
                Ok(cipher)
            }
            PrefixCacheKeySource::Env(var) => {
                let mut raw = std::env::var(var).with_context(|| {
                    format!("prefix cache key environment variable '{var}' is not set")
                })?;
                let mut master = derive_key_from_secret_text(&raw)
                    .with_context(|| format!("invalid key material in env var '{var}'"))?;
                // Best-effort clear of temporary String copy.
                unsafe { zeroize_bytes(raw.as_bytes_mut()) };
                let cipher = Self::from_master_key(&master, false, "XChaCha20-Poly1305 (env)");
                zeroize_bytes(&mut master);
                Ok(cipher)
            }
            PrefixCacheKeySource::RawKey(key) => Ok(Self::from_master_key(
                key,
                false,
                "XChaCha20-Poly1305 (key)",
            )),
            PrefixCacheKeySource::Passphrase(pass) => {
                let mut master = kdf_passphrase(pass.as_bytes());
                let cipher =
                    Self::from_master_key(&master, false, "XChaCha20-Poly1305 (passphrase)");
                zeroize_bytes(&mut master);
                Ok(cipher)
            }
        }
    }

    /// Construct a cipher directly from a 256-bit master key (used internally and in tests).
    pub fn from_master_key(master: &[u8; 32], ephemeral: bool, mode_label: &str) -> Self {
        let mut enc_in = [0u8; 20 + 32];
        enc_in[..20].copy_from_slice(b"MIST_HISTATE_ENC_V1\0");
        enc_in[20..].copy_from_slice(master);
        let enc_key = blake3_hash(&enc_in);
        zeroize_bytes(&mut enc_in);

        let mut salt_in = [0u8; 22 + 32];
        salt_in[..22].copy_from_slice(b"MIST_HISTATE_SCOPE_V1\0");
        salt_in[22..].copy_from_slice(master);
        let scope_salt = blake3_hash(&salt_in);
        zeroize_bytes(&mut salt_in);

        Self {
            enc_key,
            scope_salt,
            ephemeral,
            mode_label: mode_label.to_string(),
        }
    }

    pub fn is_ephemeral(&self) -> bool {
        self.ephemeral
    }

    pub fn mode_label(&self) -> &str {
        &self.mode_label
    }

    /// Key-derived 256-bit lookup salt mixed into `HiStatePrefixCache` scope fingerprints so
    /// filenames are isolated per encryption key and cannot be correlated across keys or
    /// collide with unencrypted cache entries.
    pub fn scope_salt(&self) -> &[u8; 32] {
        &self.scope_salt
    }

    /// Encrypt `plaintext` into a `MISTENC1` container authenticated with `(kind, lookup_key)`.
    pub fn seal(
        &self,
        kind: EncryptedPayloadKind,
        lookup_key: &[u8; 32],
        plaintext: &[u8],
    ) -> Result<Vec<u8>> {
        let mut nonce = [0u8; 24];
        fill_os_random(&mut nonce)?;
        self.seal_with_nonce(kind, lookup_key, &nonce, plaintext)
    }

    pub(crate) fn seal_with_nonce(
        &self,
        kind: EncryptedPayloadKind,
        lookup_key: &[u8; 32],
        nonce: &[u8; 24],
        plaintext: &[u8],
    ) -> Result<Vec<u8>> {
        let total = plaintext
            .len()
            .checked_add(OVERHEAD_LEN)
            .ok_or_else(|| anyhow!("encrypted payload size overflow"))?;
        let mut out = memory::try_vec(total, 0u8, "HiState encrypted payload")?;

        out[0..8].copy_from_slice(ENCRYPTED_MAGIC);
        out[8] = ENCRYPTED_VERSION;
        out[9] = kind as u8;
        out[10] = 0;
        out[11] = 0;
        out[12..36].copy_from_slice(nonce);

        let mut aad = [0u8; HEADER_LEN + 32];
        aad[..HEADER_LEN].copy_from_slice(&out[..HEADER_LEN]);
        aad[HEADER_LEN..].copy_from_slice(lookup_key);

        let ct_end = HEADER_LEN + plaintext.len();
        out[HEADER_LEN..ct_end].copy_from_slice(plaintext);
        let tag = xchacha20_poly1305_seal_in_place(
            &self.enc_key,
            nonce,
            &aad,
            &mut out[HEADER_LEN..ct_end],
        )?;
        out[ct_end..ct_end + TAG_LEN].copy_from_slice(&tag);
        Ok(out)
    }

    /// Authenticate and decrypt a `MISTENC1` container. Rejects plaintext, wrong magic/version/kind,
    /// swapped files (mismatched `lookup_key`), truncated containers, or tampered bytes.
    pub fn open(
        &self,
        expected_kind: EncryptedPayloadKind,
        lookup_key: &[u8; 32],
        container: &[u8],
    ) -> Result<Vec<u8>> {
        ensure!(
            container.len() >= OVERHEAD_LEN,
            "encrypted HiState container truncated ({} bytes)",
            container.len()
        );
        ensure!(
            &container[0..8] == ENCRYPTED_MAGIC,
            "HiState file is not encrypted (expected MISTENC1 magic)"
        );
        ensure!(
            container[8] == ENCRYPTED_VERSION,
            "unsupported encrypted HiState version {}",
            container[8]
        );
        ensure!(
            container[9] == expected_kind as u8,
            "encrypted HiState payload kind mismatch (got {}, expected {})",
            container[9],
            expected_kind as u8
        );
        ensure!(
            container[10] == 0 && container[11] == 0,
            "unsupported encrypted HiState header flags"
        );

        let mut nonce = [0u8; 24];
        nonce.copy_from_slice(&container[12..36]);

        let mut aad = [0u8; HEADER_LEN + 32];
        aad[..HEADER_LEN].copy_from_slice(&container[..HEADER_LEN]);
        aad[HEADER_LEN..].copy_from_slice(lookup_key);

        let ct_end = container.len() - TAG_LEN;
        let ct = &container[HEADER_LEN..ct_end];
        let mut expected_tag = [0u8; TAG_LEN];
        expected_tag.copy_from_slice(&container[ct_end..]);

        let mut plaintext = memory::try_vec(ct.len(), 0u8, "HiState decrypted payload")?;
        plaintext.copy_from_slice(ct);
        if !xchacha20_poly1305_open_in_place(
            &self.enc_key,
            &nonce,
            &aad,
            &mut plaintext,
            &expected_tag,
        )? {
            zeroize_bytes(&mut plaintext);
            bail!("encrypted HiState authentication failed (wrong key or tampered file)");
        }
        Ok(plaintext)
    }
}

// ============================================================================
// Key Loading & Derivation Helpers
// ============================================================================

fn strip_ascii_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn expand_tilde(p: &Path) -> PathBuf {
    let Some(s) = p.to_str() else {
        return p.to_path_buf();
    };
    if let Some(rest) = s.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(rest);
        }
    }
    p.to_path_buf()
}

fn fill_os_random(dst: &mut [u8]) -> Result<()> {
    rand::rngs::OsRng
        .try_fill_bytes(dst)
        .map_err(|e| anyhow!("OS CSPRNG failed: {e}"))
}

fn decode_hex_key_32(hex: &str) -> Result<[u8; 32]> {
    ensure!(
        hex.len() == 64,
        "expected exactly 64 hex characters (got {})",
        hex.len()
    );
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[i * 2])
            .ok_or_else(|| anyhow!("invalid hex character at offset {}", i * 2))?;
        let lo = hex_nibble(bytes[i * 2 + 1])
            .ok_or_else(|| anyhow!("invalid hex character at offset {}", i * 2 + 1))?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn kdf_passphrase(passphrase: &[u8]) -> [u8; 32] {
    let mut init = Vec::with_capacity(24 + passphrase.len());
    init.extend_from_slice(b"MIST_HISTATE_KDF_V1\0");
    init.extend_from_slice(passphrase);
    let mut state = blake3_hash(&init);
    zeroize_bytes(&mut init);

    let mut round_buf = [0u8; 36];
    for round in 0..PASSPHRASE_KDF_ROUNDS {
        round_buf[..32].copy_from_slice(&state);
        round_buf[32..36].copy_from_slice(&round.to_le_bytes());
        state = blake3_hash(&round_buf);
    }
    zeroize_bytes(&mut round_buf);
    state
}

fn derive_key_from_secret_text(raw: &str) -> Result<[u8; 32]> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("key material must not be empty");
    }
    if let Some(hex) = strip_ascii_prefix(trimmed, "hex:") {
        return decode_hex_key_32(hex.trim());
    }
    if let Some(pass) = strip_ascii_prefix(trimmed, "passphrase:") {
        ensure!(!pass.is_empty(), "passphrase must not be empty");
        return Ok(kdf_passphrase(pass.as_bytes()));
    }
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return decode_hex_key_32(trimmed);
    }
    Ok(kdf_passphrase(trimmed.as_bytes()))
}

fn load_key_from_file(path: &Path) -> Result<[u8; 32]> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to read prefix cache key file '{}'", path.display()))?;
    ensure!(
        meta.is_file(),
        "prefix cache key path '{}' is not a regular file",
        path.display()
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if mode & 0o077 != 0 {
            eprintln!(
                "[mist] WARNING: prefix cache key file '{}' has overly broad permissions ({mode:04o}); recommend `chmod 600`",
                path.display()
            );
        }
    }

    let mut data = fs::read(path)
        .with_context(|| format!("failed to read prefix cache key file '{}'", path.display()))?;
    ensure!(
        !data.is_empty(),
        "prefix cache key file '{}' is empty",
        path.display()
    );

    let key = if data.len() == 32 {
        let mut k = [0u8; 32];
        k.copy_from_slice(&data);
        k
    } else if let Ok(text) = std::str::from_utf8(&data) {
        derive_key_from_secret_text(text).with_context(|| {
            format!(
                "invalid key material in prefix cache key file '{}'",
                path.display()
            )
        })?
    } else {
        kdf_passphrase(&data)
    };
    zeroize_bytes(&mut data);
    Ok(key)
}

#[cfg(target_os = "macos")]
extern "C" {
    fn mist_macos_keychain_get_or_create_key(
        service: *const std::ffi::c_char,
        account: *const std::ffi::c_char,
        create_if_missing: std::ffi::c_int,
        out_key: *mut u8,
        out_os_status: *mut i32,
    ) -> std::ffi::c_int;
}

#[cfg(target_os = "macos")]
fn load_or_create_keychain_key(account: &str) -> Result<[u8; 32]> {
    let c_service = std::ffi::CString::new(KEYCHAIN_SERVICE)?;
    let c_account = std::ffi::CString::new(account)
        .with_context(|| format!("invalid keychain account name '{account}'"))?;
    let mut key = [0u8; 32];
    let mut os_status: i32 = 0;
    let rc = unsafe {
        mist_macos_keychain_get_or_create_key(
            c_service.as_ptr(),
            c_account.as_ptr(),
            1,
            key.as_mut_ptr(),
            &mut os_status,
        )
    };
    if rc != 0 {
        zeroize_bytes(&mut key);
        bail!(
            "failed to load/create macOS Keychain key (service='{KEYCHAIN_SERVICE}', account='{account}', rc={rc}, OSStatus={os_status}); unlock your login keychain or use `--prefix-cache-key ephemeral` / `file:<PATH>` / `MIST_PREFIX_CACHE_KEY`"
        );
    }
    Ok(key)
}

#[cfg(not(target_os = "macos"))]
fn load_or_create_keychain_key(_account: &str) -> Result<[u8; 32]> {
    bail!("macOS Keychain prefix cache keys are only supported on macOS");
}

/// Best-effort volatile zeroization to prevent dead-store elimination of secret material.
pub fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe {
            std::ptr::write_volatile(b, 0);
        }
    }
    compiler_fence(Ordering::SeqCst);
}

#[inline]
fn constant_time_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

// ============================================================================
// Pure-Rust ChaCha20, HChaCha20, Poly1305, and XChaCha20-Poly1305 (RFC 8439)
// ============================================================================

const CHACHA_CONST: [u32; 4] = [0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574];

#[inline(always)]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

#[inline(always)]
fn chacha20_rounds(s: &mut [u32; 16]) {
    for _ in 0..10 {
        quarter_round(s, 0, 4, 8, 12);
        quarter_round(s, 1, 5, 9, 13);
        quarter_round(s, 2, 6, 10, 14);
        quarter_round(s, 3, 7, 11, 15);
        quarter_round(s, 0, 5, 10, 15);
        quarter_round(s, 1, 6, 11, 12);
        quarter_round(s, 2, 7, 8, 13);
        quarter_round(s, 3, 4, 9, 14);
    }
}

#[inline(always)]
fn read_le_u32(src: &[u8]) -> u32 {
    u32::from_le_bytes([src[0], src[1], src[2], src[3]])
}

pub(crate) fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let initial = [
        CHACHA_CONST[0],
        CHACHA_CONST[1],
        CHACHA_CONST[2],
        CHACHA_CONST[3],
        read_le_u32(&key[0..4]),
        read_le_u32(&key[4..8]),
        read_le_u32(&key[8..12]),
        read_le_u32(&key[12..16]),
        read_le_u32(&key[16..20]),
        read_le_u32(&key[20..24]),
        read_le_u32(&key[24..28]),
        read_le_u32(&key[28..32]),
        counter,
        read_le_u32(&nonce[0..4]),
        read_le_u32(&nonce[4..8]),
        read_le_u32(&nonce[8..12]),
    ];
    let mut working = initial;
    chacha20_rounds(&mut working);
    let mut out = [0u8; 64];
    for i in 0..16 {
        let w = working[i].wrapping_add(initial[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn hchacha20(key: &[u8; 32], nonce16: &[u8; 16]) -> [u8; 32] {
    let mut s = [
        CHACHA_CONST[0],
        CHACHA_CONST[1],
        CHACHA_CONST[2],
        CHACHA_CONST[3],
        read_le_u32(&key[0..4]),
        read_le_u32(&key[4..8]),
        read_le_u32(&key[8..12]),
        read_le_u32(&key[12..16]),
        read_le_u32(&key[16..20]),
        read_le_u32(&key[20..24]),
        read_le_u32(&key[24..28]),
        read_le_u32(&key[28..32]),
        read_le_u32(&nonce16[0..4]),
        read_le_u32(&nonce16[4..8]),
        read_le_u32(&nonce16[8..12]),
        read_le_u32(&nonce16[12..16]),
    ];
    chacha20_rounds(&mut s);
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 4..i * 4 + 4].copy_from_slice(&s[i].to_le_bytes());
        out[16 + i * 4..16 + i * 4 + 4].copy_from_slice(&s[12 + i].to_le_bytes());
    }
    out
}

fn chacha20_xor_in_place(
    key: &[u8; 32],
    initial_counter: u32,
    nonce: &[u8; 12],
    data: &mut [u8],
) -> Result<()> {
    let max_blocks = (u32::MAX - initial_counter) as u64 + 1;
    let needed_blocks = (data.len() as u64).div_ceil(64);
    ensure!(
        needed_blocks <= max_blocks,
        "ChaCha20 payload exceeds maximum safe block count"
    );

    let mut counter = initial_counter;
    let mut offset = 0usize;
    while offset < data.len() {
        let mut ks = chacha20_block(key, counter, nonce);
        let take = (data.len() - offset).min(64);
        for i in 0..take {
            data[offset + i] ^= ks[i];
        }
        zeroize_bytes(&mut ks);
        offset += take;
        counter = counter.wrapping_add(1);
    }
    Ok(())
}

/// Constant-time Poly1305 authenticator (RFC 8439 §2.5, 5×26-bit limb arithmetic).
struct Poly1305 {
    r: [u32; 5],
    s: [u32; 4], // r[1..5] * 5
    h: [u32; 5],
    pad: [u32; 4],
    buf: [u8; 16],
    buf_len: usize,
}

impl Drop for Poly1305 {
    fn drop(&mut self) {
        self.r = [0; 5];
        self.s = [0; 4];
        self.h = [0; 5];
        self.pad = [0; 4];
        zeroize_bytes(&mut self.buf);
    }
}

impl Poly1305 {
    fn new(otk: &[u8; 32]) -> Self {
        let mut rb = [0u8; 16];
        rb.copy_from_slice(&otk[0..16]);
        // RFC 8439 §2.5 clamping
        rb[3] &= 15;
        rb[7] &= 15;
        rb[11] &= 15;
        rb[15] &= 15;
        rb[4] &= 252;
        rb[8] &= 252;
        rb[12] &= 252;

        let r0 = read_le_u32(&rb[0..4]) & 0x03ff_ffff;
        let r1 = (read_le_u32(&rb[3..7]) >> 2) & 0x03ff_ffff;
        let r2 = (read_le_u32(&rb[6..10]) >> 4) & 0x03ff_ffff;
        let r3 = (read_le_u32(&rb[9..13]) >> 6) & 0x03ff_ffff;
        let r4 = (read_le_u32(&rb[12..16]) >> 8) & 0x03ff_ffff;
        zeroize_bytes(&mut rb);

        let pad = [
            read_le_u32(&otk[16..20]),
            read_le_u32(&otk[20..24]),
            read_le_u32(&otk[24..28]),
            read_le_u32(&otk[28..32]),
        ];

        Self {
            r: [r0, r1, r2, r3, r4],
            s: [r1 * 5, r2 * 5, r3 * 5, r4 * 5],
            h: [0; 5],
            pad,
            buf: [0; 16],
            buf_len: 0,
        }
    }

    #[inline]
    fn process_block(&mut self, blk: &[u8; 16], hibit: u32) {
        let r0 = self.r[0] as u64;
        let r1 = self.r[1] as u64;
        let r2 = self.r[2] as u64;
        let r3 = self.r[3] as u64;
        let r4 = self.r[4] as u64;
        let s1 = self.s[0] as u64;
        let s2 = self.s[1] as u64;
        let s3 = self.s[2] as u64;
        let s4 = self.s[3] as u64;

        let h0 = (self.h[0] + (read_le_u32(&blk[0..4]) & 0x03ff_ffff)) as u64;
        let h1 = (self.h[1] + ((read_le_u32(&blk[3..7]) >> 2) & 0x03ff_ffff)) as u64;
        let h2 = (self.h[2] + ((read_le_u32(&blk[6..10]) >> 4) & 0x03ff_ffff)) as u64;
        let h3 = (self.h[3] + ((read_le_u32(&blk[9..13]) >> 6) & 0x03ff_ffff)) as u64;
        let h4 = (self.h[4] + (read_le_u32(&blk[12..16]) >> 8) + hibit) as u64;

        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;

        let mut c = (d0 >> 26) as u32;
        let mut nh0 = (d0 as u32) & 0x03ff_ffff;
        d1 += c as u64;
        c = (d1 >> 26) as u32;
        let mut nh1 = (d1 as u32) & 0x03ff_ffff;
        d2 += c as u64;
        c = (d2 >> 26) as u32;
        let nh2 = (d2 as u32) & 0x03ff_ffff;
        d3 += c as u64;
        c = (d3 >> 26) as u32;
        let nh3 = (d3 as u32) & 0x03ff_ffff;
        d4 += c as u64;
        c = (d4 >> 26) as u32;
        let nh4 = (d4 as u32) & 0x03ff_ffff;
        nh0 += c * 5;
        c = nh0 >> 26;
        nh0 &= 0x03ff_ffff;
        nh1 += c;

        self.h = [nh0, nh1, nh2, nh3, nh4];
    }

    fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let take = (16 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 16 {
                let blk = self.buf;
                self.buf_len = 0;
                self.process_block(&blk, 1 << 24);
            }
        }
        while data.len() >= 16 {
            let blk: [u8; 16] = data[..16].try_into().unwrap();
            self.process_block(&blk, 1 << 24);
            data = &data[16..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn update_padded16(&mut self, data: &[u8]) {
        self.update(data);
        let rem = data.len() % 16;
        if rem != 0 {
            let zeros = [0u8; 16];
            self.update(&zeros[..16 - rem]);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        if self.buf_len > 0 {
            let mut blk = [0u8; 16];
            blk[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
            blk[self.buf_len] = 1;
            self.buf_len = 0;
            self.process_block(&blk, 0);
        }

        let mut h0 = self.h[0];
        let mut h1 = self.h[1];
        let mut h2 = self.h[2];
        let mut h3 = self.h[3];
        let mut h4 = self.h[4];

        let mut c = h1 >> 26;
        h1 &= 0x03ff_ffff;
        h2 += c;
        c = h2 >> 26;
        h2 &= 0x03ff_ffff;
        h3 += c;
        c = h3 >> 26;
        h3 &= 0x03ff_ffff;
        h4 += c;
        c = h4 >> 26;
        h4 &= 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;

        // Compute h + 5 - 2^130
        let mut g0 = h0.wrapping_add(5);
        c = g0 >> 26;
        g0 &= 0x03ff_ffff;
        let mut g1 = h1.wrapping_add(c);
        c = g1 >> 26;
        g1 &= 0x03ff_ffff;
        let mut g2 = h2.wrapping_add(c);
        c = g2 >> 26;
        g2 &= 0x03ff_ffff;
        let mut g3 = h3.wrapping_add(c);
        c = g3 >> 26;
        g3 &= 0x03ff_ffff;
        let mut g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);

        // Constant-time select: mask = 0xffff_ffff if h >= 2^130 - 5, else 0.
        let mask = (g4 >> 31).wrapping_sub(1);
        g0 &= mask;
        g1 &= mask;
        g2 &= mask;
        g3 &= mask;
        g4 &= mask;
        let nmask = !mask;
        h0 = (h0 & nmask) | g0;
        h1 = (h1 & nmask) | g1;
        h2 = (h2 & nmask) | g2;
        h3 = (h3 & nmask) | g3;
        h4 = (h4 & nmask) | g4;

        // Recombine 128-bit integer and add pad mod 2^128
        let f0 = ((h0) | (h1 << 26)) as u64 + self.pad[0] as u64;
        let f1 = ((h1 >> 6) | (h2 << 20)) as u64 + self.pad[1] as u64 + (f0 >> 32);
        let f2 = ((h2 >> 12) | (h3 << 14)) as u64 + self.pad[2] as u64 + (f1 >> 32);
        let f3 = ((h3 >> 18) | (h4 << 8)) as u64 + self.pad[3] as u64 + (f2 >> 32);

        let mut tag = [0u8; 16];
        tag[0..4].copy_from_slice(&(f0 as u32).to_le_bytes());
        tag[4..8].copy_from_slice(&(f1 as u32).to_le_bytes());
        tag[8..12].copy_from_slice(&(f2 as u32).to_le_bytes());
        tag[12..16].copy_from_slice(&(f3 as u32).to_le_bytes());
        tag
    }
}

#[cfg(test)]
pub(crate) fn poly1305_mac(otk: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let mut st = Poly1305::new(otk);
    st.update(msg);
    st.finalize()
}

pub(crate) fn chacha20_poly1305_seal_in_place(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    data: &mut [u8],
) -> Result<[u8; 16]> {
    let mut block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    zeroize_bytes(&mut block0);

    chacha20_xor_in_place(key, 1, nonce, data)?;

    let mut poly = Poly1305::new(&otk);
    zeroize_bytes(&mut otk);
    poly.update_padded16(aad);
    poly.update_padded16(data);
    poly.update(&(aad.len() as u64).to_le_bytes());
    poly.update(&(data.len() as u64).to_le_bytes());
    Ok(poly.finalize())
}

pub(crate) fn chacha20_poly1305_open_in_place(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    data: &mut [u8],
    expected_tag: &[u8; 16],
) -> Result<bool> {
    let mut block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);
    zeroize_bytes(&mut block0);

    let mut poly = Poly1305::new(&otk);
    zeroize_bytes(&mut otk);
    poly.update_padded16(aad);
    poly.update_padded16(data);
    poly.update(&(aad.len() as u64).to_le_bytes());
    poly.update(&(data.len() as u64).to_le_bytes());
    let computed = poly.finalize();

    if !constant_time_eq_16(&computed, expected_tag) {
        return Ok(false);
    }

    chacha20_xor_in_place(key, 1, nonce, data)?;
    Ok(true)
}

pub(crate) fn xchacha20_poly1305_seal_in_place(
    key: &[u8; 32],
    nonce: &[u8; 24],
    aad: &[u8],
    data: &mut [u8],
) -> Result<[u8; 16]> {
    let nonce16: [u8; 16] = nonce[0..16].try_into().unwrap();
    let mut subkey = hchacha20(key, &nonce16);
    let mut ietf_nonce = [0u8; 12];
    ietf_nonce[4..12].copy_from_slice(&nonce[16..24]);
    let res = chacha20_poly1305_seal_in_place(&subkey, &ietf_nonce, aad, data);
    zeroize_bytes(&mut subkey);
    res
}

pub(crate) fn xchacha20_poly1305_open_in_place(
    key: &[u8; 32],
    nonce: &[u8; 24],
    aad: &[u8],
    data: &mut [u8],
    expected_tag: &[u8; 16],
) -> Result<bool> {
    let nonce16: [u8; 16] = nonce[0..16].try_into().unwrap();
    let mut subkey = hchacha20(key, &nonce16);
    let mut ietf_nonce = [0u8; 12];
    ietf_nonce[4..12].copy_from_slice(&nonce[16..24]);
    let res = chacha20_poly1305_open_in_place(&subkey, &ietf_nonce, aad, data, expected_tag);
    zeroize_bytes(&mut subkey);
    res
}
