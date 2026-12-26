//! Binary codec for `StateSnapshot` (`MISTHS02`/`MISTHS03`) and DSA layers.

use std::io::Write;

use anyhow::Result;

use crate::memory;

use super::{DsaLayerState, GdpLayerState, StateSnapshot};

pub(super) fn write_blob<W: Write>(out: &mut W, data: &[u8]) -> Result<()> {
    out.write_all(&(data.len() as u64).to_le_bytes())?;
    out.write_all(data)?;
    Ok(())
}

pub(super) fn read_blob<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let n = read_u64_le(buf, pos)? as usize;
    read_bytes(buf, pos, n)
}

#[cfg(test)]
pub(super) fn push_f32_slice(out: &mut Vec<u8>, s: &[f32]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    out.extend_from_slice(bytes);
}

pub(super) fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(n)
        .ok_or_else(|| anyhow::anyhow!("HiState snapshot offset overflow"))?;
    anyhow::ensure!(
        end <= buf.len(),
        "HiState snapshot truncated: need {end} bytes, have {}",
        buf.len()
    );
    let s = &buf[*pos..end];
    *pos = end;
    Ok(s)
}

pub(super) fn read_u64_le(buf: &[u8], pos: &mut usize) -> Result<u64> {
    Ok(u64::from_le_bytes(read_bytes(buf, pos, 8)?.try_into()?))
}

pub(super) fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32> {
    Ok(u32::from_le_bytes(read_bytes(buf, pos, 4)?.try_into()?))
}

pub(super) fn read_f32_slice(buf: &[u8], pos: &mut usize) -> Result<Vec<f32>> {
    let n = read_u64_le(buf, pos)? as usize;
    let byte_len = n
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("HiState f32 slice size overflow"))?;
    let src = read_bytes(buf, pos, byte_len)?;
    let mut out = memory::try_vec(n, 0.0f32, "HiState deserialize f32 slice")?;
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
    }
    Ok(out)
}

pub(super) fn write_f32_slice<W: Write>(out: &mut W, s: &[f32]) -> Result<()> {
    out.write_all(&(s.len() as u64).to_le_bytes())?;
    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    out.write_all(bytes)?;
    Ok(())
}

pub(super) fn write_dsa_layer<W: Write>(out: &mut W, d: &DsaLayerState) -> Result<()> {
    out.write_all(&(d.len as u64).to_le_bytes())?;
    out.write_all(&(d.head_dim as u32).to_le_bytes())?;
    out.write_all(&(d.idx_head_dim as u32).to_le_bytes())?;
    out.write_all(&[if d.kv_bf16 { 1 } else { 0 }])?;
    write_f32_slice(out, &d.k_cache)?;
    write_f32_slice(out, &d.v_cache)?;
    out.write_all(&(d.k_cache_bf16.len() as u64).to_le_bytes())?;
    for &b in &d.k_cache_bf16 {
        out.write_all(&b.to_le_bytes())?;
    }
    out.write_all(&(d.v_cache_bf16.len() as u64).to_le_bytes())?;
    for &b in &d.v_cache_bf16 {
        out.write_all(&b.to_le_bytes())?;
    }
    write_f32_slice(out, &d.idx_k_cache)?;
    Ok(())
}

pub(super) fn write_snapshot<W: Write>(
    out: &mut W,
    prefix_ids: &[u32],
    snap: &StateSnapshot,
) -> Result<()> {
    out.write_all(b"MISTHS02")?;
    out.write_all(&(prefix_ids.len() as u64).to_le_bytes())?;
    for &t in prefix_ids {
        out.write_all(&t.to_le_bytes())?;
    }
    out.write_all(&(snap.pos as u64).to_le_bytes())?;
    out.write_all(&(snap.gdp.len() as u64).to_le_bytes())?;
    for g in &snap.gdp {
        out.write_all(&(g.conv_len as u32).to_le_bytes())?;
        out.write_all(&(g.q_head as u32).to_le_bytes())?;
        out.write_all(&(g.k_head as u32).to_le_bytes())?;
        out.write_all(&(g.v_head as u32).to_le_bytes())?;
        write_f32_slice(out, &g.q_conv)?;
        write_f32_slice(out, &g.k_conv)?;
        write_f32_slice(out, &g.v_conv)?;
        write_f32_slice(out, &g.ssm)?;
    }
    out.write_all(&(snap.dsa.len() as u64).to_le_bytes())?;
    for d in &snap.dsa {
        write_dsa_layer(out, d)?;
    }
    write_f32_slice(out, &snap.last_hidden_pre_norm)?;
    write_dsa_layer(out, &snap.mtp_dsa)?;
    Ok(())
}

#[cfg(test)]
pub(super) fn serialize_dsa_layer(out: &mut Vec<u8>, d: &DsaLayerState) {
    out.extend_from_slice(&(d.len as u64).to_le_bytes());
    out.extend_from_slice(&(d.head_dim as u32).to_le_bytes());
    out.extend_from_slice(&(d.idx_head_dim as u32).to_le_bytes());
    out.push(if d.kv_bf16 { 1 } else { 0 });
    push_f32_slice(out, &d.k_cache);
    push_f32_slice(out, &d.v_cache);
    out.extend_from_slice(&(d.k_cache_bf16.len() as u64).to_le_bytes());
    for &b in &d.k_cache_bf16 {
        out.extend_from_slice(&b.to_le_bytes());
    }
    out.extend_from_slice(&(d.v_cache_bf16.len() as u64).to_le_bytes());
    for &b in &d.v_cache_bf16 {
        out.extend_from_slice(&b.to_le_bytes());
    }
    push_f32_slice(out, &d.idx_k_cache);
}

pub(super) fn deserialize_dsa_layer(buf: &[u8], pos: &mut usize) -> Result<DsaLayerState> {
    let len = read_u64_le(buf, pos)? as usize;
    let head_dim = read_u32_le(buf, pos)? as usize;
    let idx_head_dim = read_u32_le(buf, pos)? as usize;
    let kv_bf16 = read_bytes(buf, pos, 1)?[0] != 0;
    let k_cache = read_f32_slice(buf, pos)?;
    let v_cache = read_f32_slice(buf, pos)?;
    let kb_len = read_u64_le(buf, pos)? as usize;
    let kb_bytes = read_bytes(
        buf,
        pos,
        kb_len
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("HiState bf16 len overflow"))?,
    )?;
    let mut k_cache_bf16 = memory::try_vec_with_capacity(kb_len, "HiState bf16 K restore")?;
    for ch in kb_bytes.as_chunks::<2>().0 {
        k_cache_bf16.push(u16::from_le_bytes([ch[0], ch[1]]));
    }
    let vb_len = read_u64_le(buf, pos)? as usize;
    let vb_bytes = read_bytes(
        buf,
        pos,
        vb_len
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("HiState bf16 len overflow"))?,
    )?;
    let mut v_cache_bf16 = memory::try_vec_with_capacity(vb_len, "HiState bf16 V restore")?;
    for ch in vb_bytes.as_chunks::<2>().0 {
        v_cache_bf16.push(u16::from_le_bytes([ch[0], ch[1]]));
    }
    let idx_k_cache = read_f32_slice(buf, pos)?;
    Ok(DsaLayerState {
        len,
        head_dim,
        idx_head_dim,
        kv_bf16,
        k_cache,
        v_cache,
        k_cache_bf16,
        v_cache_bf16,
        idx_k_cache,
        charged_bytes: 0,
    })
}

#[cfg(test)]
pub(super) fn serialize_snapshot(prefix_ids: &[u32], snap: &StateSnapshot) -> Vec<u8> {
    let mut out = Vec::with_capacity(48 * 1024 * 1024);
    out.extend_from_slice(b"MISTHS02");
    out.extend_from_slice(&(prefix_ids.len() as u64).to_le_bytes());
    for &t in prefix_ids {
        out.extend_from_slice(&t.to_le_bytes());
    }
    out.extend_from_slice(&(snap.pos as u64).to_le_bytes());
    out.extend_from_slice(&(snap.gdp.len() as u64).to_le_bytes());
    for g in &snap.gdp {
        out.extend_from_slice(&(g.conv_len as u32).to_le_bytes());
        out.extend_from_slice(&(g.q_head as u32).to_le_bytes());
        out.extend_from_slice(&(g.k_head as u32).to_le_bytes());
        out.extend_from_slice(&(g.v_head as u32).to_le_bytes());
        push_f32_slice(&mut out, &g.q_conv);
        push_f32_slice(&mut out, &g.k_conv);
        push_f32_slice(&mut out, &g.v_conv);
        push_f32_slice(&mut out, &g.ssm);
    }
    out.extend_from_slice(&(snap.dsa.len() as u64).to_le_bytes());
    for d in &snap.dsa {
        serialize_dsa_layer(&mut out, d);
    }
    push_f32_slice(&mut out, &snap.last_hidden_pre_norm);
    serialize_dsa_layer(&mut out, &snap.mtp_dsa);
    out
}

pub(super) fn deserialize_snapshot(buf: &[u8], expected_prefix: &[u32]) -> Result<StateSnapshot> {
    anyhow::ensure!(buf.len() >= 16);
    let version = match &buf[0..8] {
        b"MISTHS01" => 1u8,
        b"MISTHS02" => 2u8,
        _ => anyhow::bail!("unsupported HiState snapshot magic"),
    };
    let mut pos = 8usize;
    let plen = read_u64_le(buf, &mut pos)? as usize;
    anyhow::ensure!(plen == expected_prefix.len());
    for &want in expected_prefix {
        let got = read_u32_le(buf, &mut pos)?;
        anyhow::ensure!(got == want);
    }
    let state_pos = read_u64_le(buf, &mut pos)? as usize;
    let n_gdp = read_u64_le(buf, &mut pos)? as usize;
    let mut gdp = memory::try_vec_with_capacity(n_gdp, "HiState GDP restore")?;
    for _ in 0..n_gdp {
        let conv_len = read_u32_le(buf, &mut pos)? as usize;
        let q_head = read_u32_le(buf, &mut pos)? as usize;
        let k_head = read_u32_le(buf, &mut pos)? as usize;
        let v_head = read_u32_le(buf, &mut pos)? as usize;
        let q_conv = read_f32_slice(buf, &mut pos)?;
        let k_conv = read_f32_slice(buf, &mut pos)?;
        let v_conv = read_f32_slice(buf, &mut pos)?;
        let ssm = read_f32_slice(buf, &mut pos)?;
        gdp.push(GdpLayerState {
            conv_len,
            q_head,
            k_head,
            v_head,
            q_conv,
            k_conv,
            v_conv,
            ssm,
            charged_bytes: 0,
        });
    }
    let n_dsa = read_u64_le(buf, &mut pos)? as usize;
    let mut dsa = memory::try_vec_with_capacity(n_dsa, "HiState DSA restore")?;
    for _ in 0..n_dsa {
        dsa.push(deserialize_dsa_layer(buf, &mut pos)?);
    }
    let last_hidden_pre_norm = read_f32_slice(buf, &mut pos)?;
    let mtp_dsa = if version >= 2 {
        deserialize_dsa_layer(buf, &mut pos)?
    } else {
        DsaLayerState {
            len: 0,
            head_dim: dsa.first().map(|d| d.head_dim).unwrap_or(256),
            idx_head_dim: dsa.first().map(|d| d.idx_head_dim).unwrap_or(128),
            kv_bf16: dsa.first().map(|d| d.kv_bf16).unwrap_or(false),
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_cache_bf16: Vec::new(),
            v_cache_bf16: Vec::new(),
            idx_k_cache: Vec::new(),
            charged_bytes: 0,
        }
    };
    Ok(StateSnapshot {
        pos: state_pos,
        gdp,
        dsa,
        mtp_dsa,
        last_hidden_pre_norm,
    })
}
