//! Greedy / top-p / min-p sampling and Bayes-SVIP speculative rejection verification.

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
        }
    }
}

/// Exact draft proposal returned by MTP for mathematically lossless (`L-Dist`) speculative
/// rejection sampling (Leviathan et al., ICML '23).
#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub token: u32,
    /// Exact probability `q(token)` under the proposal distribution `q`.
    pub prob: f32,
    /// Exact peak probability `max_x q(x)` of the draft distribution `q` (a deterministic function
    /// of the draft logits BEFORE sampling `token` — safe for strictly `L-Dist` confidence gating).
    pub confidence: f32,
    /// Sparse normalized support `(token_id, q(token_id))` sorted by `token_id` (empty for greedy
    /// Dirac-delta proposal where `q(x) = 1[x == token]`).
    pub support: Vec<(u32, f32)>,
}

impl DraftProposal {
    #[inline]
    pub fn greedy(token: u32) -> Self {
        Self {
            token,
            prob: 1.0,
            confidence: 1.0,
            support: Vec::new(),
        }
    }

    /// Greedy argmax proposal with exact softmax peak probability `q_max = 1 / sum(exp(v - max))`
    /// computed over all tokens within 8.0 logits of `max` (`exp(-8) < 3.4e-4`, ~15 us on 32K vocab).
    #[inline]
    pub fn greedy_from_logits(logits: &[f32]) -> Self {
        debug_assert!(!logits.is_empty());
        let max_v = max_f32(logits);
        let floor = max_v - 8.0;
        let mut best_id = 0u32;
        let mut found = false;
        let mut sum_exp = 0.0f32;
        for (i, &v) in logits.iter().enumerate() {
            if v >= floor {
                if !found && v == max_v {
                    best_id = i as u32;
                    found = true;
                }
                sum_exp += (v - max_v).exp();
            }
        }
        let conf = (1.0 / sum_exp.max(1.0)).clamp(0.0, 1.0);
        Self {
            token: best_id,
            prob: 1.0,
            confidence: conf,
            support: Vec::new(),
        }
    }

    #[inline]
    pub fn prob_of(&self, id: u32) -> f32 {
        if self.support.is_empty() {
            if id == self.token {
                1.0
            } else {
                0.0
            }
        } else {
            self.support
                .binary_search_by_key(&id, |&(tid, _)| tid)
                .map(|idx| self.support[idx].1)
                .unwrap_or(0.0)
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng: ChaCha8Rng,
    candidates: Vec<(u32, f32)>,
}

/// NEON-accelerated max over f32 slice (Stage 7: 3x faster than scalar scan on 262K vocab).
#[inline]
pub fn max_f32(slice: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = slice.len();
        let p = slice.as_ptr();
        let (mut m0, mut m1, mut m2, mut m3) = (
            vdupq_n_f32(f32::NEG_INFINITY),
            vdupq_n_f32(f32::NEG_INFINITY),
            vdupq_n_f32(f32::NEG_INFINITY),
            vdupq_n_f32(f32::NEG_INFINITY),
        );
        let mut i = 0;
        while i + 16 <= n {
            m0 = vmaxq_f32(m0, vld1q_f32(p.add(i)));
            m1 = vmaxq_f32(m1, vld1q_f32(p.add(i + 4)));
            m2 = vmaxq_f32(m2, vld1q_f32(p.add(i + 8)));
            m3 = vmaxq_f32(m3, vld1q_f32(p.add(i + 12)));
            i += 16;
        }
        m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        while i + 4 <= n {
            m0 = vmaxq_f32(m0, vld1q_f32(p.add(i)));
            i += 4;
        }
        let mut best = vmaxvq_f32(m0);
        while i < n {
            let v = *p.add(i);
            if v > best {
                best = v;
            }
            i += 1;
        }
        best
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        slice.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        Self {
            cfg,
            rng: ChaCha8Rng::seed_from_u64(cfg.seed),
            candidates: Vec::with_capacity(4096),
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.cfg.temperature <= 0.0
    }

    /// Logit margin below max_logit needed for exact screened sampling (`0.0` for greedy,
    /// `-min_p.ln() * temp` when `min_p in (0, 1)`, or `INFINITY` when no min_p truncation is active).
    pub fn exact_screen_margin(&self) -> f32 {
        if self.cfg.temperature <= 0.0 {
            0.0
        } else if self.cfg.min_p > 0.0 && self.cfg.min_p < 1.0 {
            -self.cfg.min_p.ln() * self.cfg.temperature
        } else {
            f32::INFINITY
        }
    }

    /// Sample from a pre-screened exact list of `(token_id, exact_logit)` pairs (Stage 7 Screened LM-Head).
    pub fn sample_from_candidates(&mut self, exact_cands: &[(u32, f32)]) -> u32 {
        debug_assert!(!exact_cands.is_empty());
        if self.cfg.temperature <= 0.0 {
            return exact_cands
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
        }
        let inv_temp = 1.0 / self.cfg.temperature;
        let max_logit = exact_cands
            .iter()
            .map(|c| c.1)
            .fold(f32::NEG_INFINITY, f32::max);
        let logit_floor = max_logit - self.exact_screen_margin();
        self.candidates.clear();
        for &(id, v) in exact_cands {
            if v >= logit_floor {
                self.candidates
                    .push((id, ((v - max_logit) * inv_temp).exp()));
            }
        }
        self.finalize_candidates(exact_cands[0].0)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        debug_assert!(!logits.is_empty());

        if self.cfg.temperature <= 0.0 {
            let max_v = max_f32(logits);
            for (i, &v) in logits.iter().enumerate() {
                if v == max_v {
                    return i as u32;
                }
            }
            return 0;
        }

        let inv_temp = 1.0 / self.cfg.temperature;
        let max_logit = max_f32(logits);
        let logit_floor = max_logit - self.exact_screen_margin();

        self.candidates.clear();
        for (i, &v) in logits.iter().enumerate() {
            if v >= logit_floor {
                self.candidates
                    .push((i as u32, ((v - max_logit) * inv_temp).exp()));
            }
        }
        if self.candidates.is_empty() {
            let max_v = max_f32(logits);
            for (i, &v) in logits.iter().enumerate() {
                if v == max_v {
                    return i as u32;
                }
            }
            return 0;
        }
        self.finalize_candidates(0)
    }

    /// Build exact filtered + normalized probability distribution `(token_id, p(token_id))`
    /// into `self.candidates`, matching `temperature`, `min_p`, `top_k`, and `top_p`.
    fn build_filtered_dist(&mut self, logits: &[f32]) {
        let inv_temp = 1.0 / self.cfg.temperature;
        let max_logit = max_f32(logits);
        let logit_floor = max_logit - self.exact_screen_margin();

        self.candidates.clear();
        for (i, &v) in logits.iter().enumerate() {
            if v >= logit_floor {
                self.candidates
                    .push((i as u32, ((v - max_logit) * inv_temp).exp()));
            }
        }
        if self.candidates.is_empty() {
            let mut best_id = 0u32;
            for (i, &v) in logits.iter().enumerate() {
                if v == max_logit {
                    best_id = i as u32;
                    break;
                }
            }
            self.candidates.push((best_id, 1.0));
            return;
        }
        self.normalize_candidates();
    }

    fn normalize_candidates(&mut self) {
        self.candidates
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if self.cfg.top_k > 0 && self.candidates.len() > self.cfg.top_k {
            self.candidates.truncate(self.cfg.top_k);
        }
        let mut sum: f32 = self.candidates.iter().map(|c| c.1).sum();
        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let cutoff = self.cfg.top_p * sum;
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for c in &self.candidates {
                cum += c.1;
                keep += 1;
                if cum >= cutoff {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
            sum = cum;
        }
        let inv_sum = 1.0 / sum.max(1e-12);
        for c in &mut self.candidates {
            c.1 *= inv_sum;
        }
    }

    /// Sample an exact draft proposal `(token, q(token), sparse q support)` from `draft_logits`
    /// for mathematically lossless (`L-Dist`) speculative decoding at any temperature!
    pub fn sample_draft(&mut self, draft_logits: &[f32]) -> DraftProposal {
        debug_assert!(!draft_logits.is_empty());
        if self.cfg.temperature <= 0.0 {
            return DraftProposal::greedy_from_logits(draft_logits);
        }
        self.build_filtered_dist(draft_logits);
        let q_max = self.candidates.first().map(|c| c.1).unwrap_or(1.0);
        let r: f32 = self.rng.gen::<f32>();
        let mut cum = 0.0f32;
        let mut chosen = self.candidates.last().copied().unwrap_or((0, 1.0));
        for &(id, p) in &self.candidates {
            cum += p;
            if cum >= r {
                chosen = (id, p);
                break;
            }
        }
        let mut support = self.candidates.clone();
        support.sort_unstable_by_key(|&(id, _)| id);
        DraftProposal {
            token: chosen.0,
            prob: chosen.1,
            confidence: q_max,
            support,
        }
    }

    /// Sample an exact draft proposal from pre-screened exact candidates (CPU Screened LM-Head).
    pub fn sample_draft_from_candidates(&mut self, exact_cands: &[(u32, f32)]) -> DraftProposal {
        debug_assert!(!exact_cands.is_empty());
        if self.cfg.temperature <= 0.0 {
            let max_v = exact_cands
                .iter()
                .map(|c| c.1)
                .fold(f32::NEG_INFINITY, f32::max);
            let floor = max_v - 8.0;
            let mut best = exact_cands[0].0;
            let mut found = false;
            let mut sum_exp = 0.0f32;
            for &(id, v) in exact_cands {
                if v >= floor {
                    if !found && v == max_v {
                        best = id;
                        found = true;
                    }
                    sum_exp += (v - max_v).exp();
                }
            }
            return DraftProposal {
                token: best,
                prob: 1.0,
                confidence: (1.0 / sum_exp.max(1.0)).clamp(0.0, 1.0),
                support: Vec::new(),
            };
        }
        let inv_temp = 1.0 / self.cfg.temperature;
        let max_logit = exact_cands
            .iter()
            .map(|c| c.1)
            .fold(f32::NEG_INFINITY, f32::max);
        let logit_floor = max_logit - self.exact_screen_margin();
        self.candidates.clear();
        for &(id, v) in exact_cands {
            if v >= logit_floor {
                self.candidates
                    .push((id, ((v - max_logit) * inv_temp).exp()));
            }
        }
        if self.candidates.is_empty() {
            let best = exact_cands
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .unwrap()
                .0;
            return DraftProposal::greedy(best);
        }
        self.normalize_candidates();
        let q_max = self.candidates.first().map(|c| c.1).unwrap_or(1.0);
        let r: f32 = self.rng.gen::<f32>();
        let mut cum = 0.0f32;
        let mut chosen = self.candidates.last().copied().unwrap_or((0, 1.0));
        for &(id, p) in &self.candidates {
            cum += p;
            if cum >= r {
                chosen = (id, p);
                break;
            }
        }
        let mut support = self.candidates.clone();
        support.sort_unstable_by_key(|&(id, _)| id);
        DraftProposal {
            token: chosen.0,
            prob: chosen.1,
            confidence: q_max,
            support,
        }
    }

    /// Stage 6: Strictly lossless speculative rejection sampling (Leviathan et al., ICML '23).
    /// - When `temp <= 0` (greedy): accepts iff `draft.token == argmax(target_logits)`.
    /// - When `temp > 0` (stochastic): computes exact filtered target distribution `p(x)`,
    ///   accepts `draft.token` with `min(1, p(d) / q(d))`, and on rejection samples from the
    ///   EXACT residual distribution `norm(max(0, p(x) - q(x)))` -> provably identical to
    ///   sampling directly from `p(x)`!
    pub fn verify_draft_proposal(
        &mut self,
        draft: &DraftProposal,
        target_logits: &[f32],
    ) -> Result<u32, u32> {
        if self.cfg.temperature <= 0.0 {
            let target_tok = self.sample(target_logits);
            if target_tok == draft.token {
                return Ok(draft.token);
            } else {
                return Err(target_tok);
            }
        }

        // Exact normalized target distribution `p(x)` over filtered support.
        self.build_filtered_dist(target_logits);
        let p_draft = self
            .candidates
            .iter()
            .find(|&&(id, _)| id == draft.token)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);

        let q_draft = draft.prob;
        let accept_prob = if q_draft <= 0.0 {
            if p_draft > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            (p_draft / q_draft).min(1.0)
        };

        if self.rng.gen::<f32>() < accept_prob {
            return Ok(draft.token);
        }

        // Exact residual distribution: r(x) = max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y))
        let mut res_sum = 0.0f32;
        for &(id, p_val) in &self.candidates {
            let q_val = draft.prob_of(id);
            let diff = p_val - q_val;
            if diff > 0.0 {
                res_sum += diff;
            }
        }
        if res_sum > 1e-12 {
            let r: f32 = self.rng.gen::<f32>() * res_sum;
            let mut cum = 0.0f32;
            let mut last_pos = self.candidates[0].0;
            for &(id, p_val) in &self.candidates {
                let q_val = draft.prob_of(id);
                let diff = p_val - q_val;
                if diff > 0.0 {
                    last_pos = id;
                    cum += diff;
                    if cum >= r {
                        return Err(id);
                    }
                }
            }
            return Err(last_pos);
        }

        // Degenerate float-rounding fallback when p == q everywhere
        let r: f32 = self.rng.gen::<f32>();
        let mut cum = 0.0f32;
        for &(id, p_val) in &self.candidates {
            cum += p_val;
            if cum >= r {
                return Err(id);
            }
        }
        Err(self.candidates.last().map(|c| c.0).unwrap_or(0))
    }

    #[allow(dead_code)]
    pub fn next_seed(&mut self) -> u32 {
        self.rng.gen::<u32>()
    }

    fn finalize_candidates(&mut self, fallback: u32) -> u32 {
        if self.candidates.is_empty() {
            return fallback;
        }
        self.candidates
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if self.cfg.top_k > 0 && self.candidates.len() > self.cfg.top_k {
            self.candidates.truncate(self.cfg.top_k);
        }
        let mut sum: f32 = self.candidates.iter().map(|c| c.1).sum();
        if self.cfg.top_p > 0.0 && self.cfg.top_p < 1.0 {
            let cutoff = self.cfg.top_p * sum;
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for c in &self.candidates {
                cum += c.1;
                keep += 1;
                if cum >= cutoff {
                    break;
                }
            }
            self.candidates.truncate(keep.max(1));
            sum = cum;
        }
        let r: f32 = self.rng.gen::<f32>() * sum;
        let mut cum = 0.0f32;
        for &(id, p) in &self.candidates {
            cum += p;
            if cum >= r {
                return id;
            }
        }
        self.candidates.last().unwrap().0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        assert_eq!(s.sample(&[-1.0, 2.5, 2.4, 0.0]), 1);
    }

    #[test]
    fn min_p_filters_tail() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.1,
            top_k: 0,
            seed: 7,
        });
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.0, 0.0, 10.0, 0.0]), 2);
        }
    }

    #[test]
    fn speculative_rejection_sampling_is_distributionally_exact() {
        // Test BOTH a mismatched stochastic drafter (q != p) AND a Dirac-delta drafter!
        // Under exact Leviathan et al. residual sampling, the empirical output distribution
        // must match target p(x) within Monte Carlo error (< 0.008 over 120k draws).
        let target_logits = [2.0f32, 1.5, 0.8, 0.1, -0.5, -2.0];
        let draft_logits = [0.2f32, 2.4, -0.3, 1.6, 0.5, -1.0];
        let cfg = SamplerConfig {
            temperature: 0.85,
            top_p: 0.95,
            min_p: 0.01,
            top_k: 0,
            seed: 12345,
        };
        let mut ref_s = Sampler::new(cfg);
        ref_s.build_filtered_dist(&target_logits);
        let mut expected = [0.0f64; 6];
        for &(id, p) in &ref_s.candidates {
            expected[id as usize] = p as f64;
        }

        // Case 1: Stochastic drafter q != p
        let mut s = Sampler::new(cfg);
        let n = 120_000usize;
        let mut counts = [0usize; 6];
        for _ in 0..n {
            let prop = s.sample_draft(&draft_logits);
            let out = match s.verify_draft_proposal(&prop, &target_logits) {
                Ok(t) | Err(t) => t,
            };
            counts[out as usize] += 1;
        }
        for i in 0..6 {
            let emp = counts[i] as f64 / n as f64;
            assert!(
                (emp - expected[i]).abs() < 0.008,
                "stochastic mismatch at tok {i}: emp={emp:.5} vs expected={:.5}",
                expected[i]
            );
        }

        // Case 2: Deterministic Dirac-delta drafter (proposes token 0 always!)
        let mut counts2 = [0usize; 6];
        let dirac = DraftProposal::greedy(0);
        for _ in 0..n {
            let out = match s.verify_draft_proposal(&dirac, &target_logits) {
                Ok(t) | Err(t) => t,
            };
            counts2[out as usize] += 1;
        }
        for i in 0..6 {
            let emp = counts2[i] as f64 / n as f64;
            assert!(
                (emp - expected[i]).abs() < 0.008,
                "dirac mismatch at tok {i}: emp={emp:.5} vs expected={:.5}",
                expected[i]
            );
        }
    }
}
