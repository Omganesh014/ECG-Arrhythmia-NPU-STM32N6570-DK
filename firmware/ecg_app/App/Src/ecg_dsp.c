/**
  * @file ecg_dsp.c
  * @brief On-board 0.5-40 Hz IIR Butterworth biquad cascade, Pan-Tompkins QRS
  *        detector, circular z-score window extractor, and R-R feature builder.
  */
#include "ecg_dsp.h"
#include <math.h>
#include <string.h>

/* Exact 4th-order 0.5-40 Hz Butterworth bandpass SOS coefficients at fs=360 Hz
 * (scipy.signal.butter(4, [0.5, 40.0], btype="bandpass", fs=360, output="sos"))
 * Columns: { b0, b1, b2, -a1, -a2 } */
static const float s_bp_sos[4][5] = {
  { 6.6048756713e-03f,  1.3209751343e-02f, 6.6048756713e-03f, 9.7894906924e-01f, -2.6401065276e-01f },
  { 1.0000000000e+00f,  2.0000000000e+00f, 1.0000000000e+00f, 1.2374771035e+00f, -6.1247881993e-01f },
  { 1.0000000000e+00f, -2.0000000000e+00f, 1.0000000000e+00f, 1.9836536735e+00f, -9.8373240690e-01f },
  { 1.0000000000e+00f, -2.0000000000e+00f, 1.0000000000e+00f, 1.9933805831e+00f, -9.9345700282e-01f },
};

static float clampf(float v, float lo, float hi)
{
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

void ecg_compute_rr_features(
    float pre_rr_ms,
    float post_rr_ms,
    float local_mean_rr_ms,
    float out_feats[4])
{
  float pre_c   = clampf(pre_rr_ms, 200.0f, 2500.0f);
  float post_c  = clampf(post_rr_ms, 200.0f, 2500.0f);
  float loc_c   = clampf(local_mean_rr_ms, 250.0f, 2200.0f);
  float ratio_c = clampf(pre_c / (loc_c + 1e-6f), 0.25f, 2.50f);

  out_feats[0] = (pre_c - 800.0f) / 300.0f;
  out_feats[1] = (post_c - 800.0f) / 300.0f;
  out_feats[2] = (loc_c - 800.0f) / 300.0f;
  out_feats[3] = (ratio_c - 1.0f) / 0.25f;
}

void ecg_dsp_init(EcgDspState *st)
{
  memset(st, 0, sizeof(*st));
  st->spki = 0.05f;
  st->npki = 0.005f;
  st->thresh = 0.015f;
}

static float apply_biquad_bandpass(EcgDspState *st, float x)
{
  float y = x;
  for (uint32_t s = 0; s < 4U; s++) {
    float b0 = s_bp_sos[s][0];
    float b1 = s_bp_sos[s][1];
    float b2 = s_bp_sos[s][2];
    float neg_a1 = s_bp_sos[s][3];
    float neg_a2 = s_bp_sos[s][4];

    float w = b0 * y + st->sos_z1[s];
    st->sos_z1[s] = b1 * y + neg_a1 * w + st->sos_z2[s];
    st->sos_z2[s] = b2 * y + neg_a2 * w;
    y = w;
  }
  return y;
}

uint8_t ecg_dsp_push_sample(
    EcgDspState *st,
    float raw_mv,
    float out_ctx[3][ECG_DSP_WIN_LEN],
    float out_rr_feats[4],
    float *out_rr_ms)
{
  float y = apply_biquad_bandpass(st, raw_mv);
  uint32_t n = st->sample_idx;
  st->filt_ring[n & ECG_DSP_RING_MASK] = y;
  st->sample_idx = n + 1U;

  /* 5-point derivative approximation on filtered signal */
  for (uint32_t k = 0; k < ECG_DSP_DERIV_LEN - 1U; k++) {
    st->filt_hist[k] = st->filt_hist[k + 1U];
  }
  st->filt_hist[ECG_DSP_DERIV_LEN - 1U] = y;

  float deriv = (2.0f * st->filt_hist[4] + st->filt_hist[3] -
                 st->filt_hist[1] - 2.0f * st->filt_hist[0]) * 0.125f;
  float sq = deriv * deriv;

  /* 150 ms moving-window integrator */
  st->mwi_sum -= st->mwi_ring[st->mwi_pos];
  st->mwi_ring[st->mwi_pos] = sq;
  st->mwi_sum += sq;
  st->mwi_pos = (st->mwi_pos + 1U) % ECG_DSP_MWI_LEN;
  if (st->mwi_sum < 0.0f) {
    st->mwi_sum = 0.0f;
  }
  float mwi = st->mwi_sum / (float)ECG_DSP_MWI_LEN;

  st->mwi_prev2 = st->mwi_prev1;
  st->mwi_prev1 = st->mwi_cur;
  st->mwi_cur   = mwi;

  /* Ignore initial filter settling transient (< 0.5 s = 180 samples) */
  if (n > 180U && !st->has_pending_r) {
    /* Local peak in MWI at (n - 1) */
    if (st->mwi_prev1 > st->mwi_prev2 && st->mwi_prev1 >= st->mwi_cur) {
      float peak_val = st->mwi_prev1;
      uint32_t refractory = 72U; /* 200 ms at 360 Hz */
      if (peak_val > st->thresh && (st->last_qrs_sample == 0U || (n - st->last_qrs_sample) >= refractory)) {
        st->spki = 0.125f * peak_val + 0.875f * st->spki;

        /* Refine R-peak by locating max |filtered_ecg| in [n-54, n] */
        uint32_t best_r = n - 1U;
        float best_abs = -1.0f;
        uint32_t lookback = (n > 54U) ? (n - 54U) : 0U;
        for (uint32_t idx = lookback; idx <= n; idx++) {
          float av = fabsf(st->filt_ring[idx & ECG_DSP_RING_MASK]);
          if (av > best_abs) {
            best_abs = av;
            best_r = idx;
          }
        }
        st->has_pending_r = 1U;
        st->pending_r_sample = best_r;
        st->last_qrs_sample = best_r;
      } else {
        st->npki = 0.125f * peak_val + 0.875f * st->npki;
      }
      st->thresh = st->npki + 0.25f * (st->spki - st->npki);
    }
  }

  /* When +160 samples after detected R-peak arrive, slice [R-96, R+160) & z-score */
  if (st->has_pending_r && st->sample_idx >= st->pending_r_sample + ECG_DSP_POST_SAMPLES) {
    uint32_t r = st->pending_r_sample;
    st->has_pending_r = 0U;
    if (r < ECG_DSP_PRE_SAMPLES) {
      return 0U;
    }

    float raw_win[ECG_DSP_WIN_LEN];
    double sum = 0.0;
    for (uint32_t k = 0; k < ECG_DSP_WIN_LEN; k++) {
      float v = st->filt_ring[(r - ECG_DSP_PRE_SAMPLES + k) & ECG_DSP_RING_MASK];
      raw_win[k] = v;
      sum += (double)v;
    }
    float mean = (float)(sum / (double)ECG_DSP_WIN_LEN);
    double var_sum = 0.0;
    for (uint32_t k = 0; k < ECG_DSP_WIN_LEN; k++) {
      float d = raw_win[k] - mean;
      var_sum += (double)(d * d);
    }
    float std = sqrtf((float)(var_sum / (double)ECG_DSP_WIN_LEN));

    float norm_win[ECG_DSP_WIN_LEN];
    for (uint32_t k = 0; k < ECG_DSP_WIN_LEN; k++) {
      norm_win[k] = (raw_win[k] - mean) / (std + 1e-6f);
    }

    if (st->beat_count < 3U) {
      memcpy(st->beats[st->beat_count], norm_win, sizeof(norm_win));
      st->r_samples[st->beat_count] = r;
      st->beat_count++;
    } else {
      memcpy(st->beats[0], st->beats[1], sizeof(norm_win));
      memcpy(st->beats[1], st->beats[2], sizeof(norm_win));
      memcpy(st->beats[2], norm_win, sizeof(norm_win));
      st->r_samples[0] = st->r_samples[1];
      st->r_samples[1] = st->r_samples[2];
      st->r_samples[2] = r;
    }

    /* Once 3 beats [prev, cur, next] are populated, classify middle beat [1] */
    if (st->beat_count == 3U) {
      float pre_rr_ms  = 1000.0f * (float)(st->r_samples[1] - st->r_samples[0]) / (float)ECG_DSP_FS_HZ;
      float post_rr_ms = 1000.0f * (float)(st->r_samples[2] - st->r_samples[1]) / (float)ECG_DSP_FS_HZ;

      if (pre_rr_ms >= 200.0f && pre_rr_ms <= 2500.0f) {
        st->rr_hist[st->rr_hist_pos] = pre_rr_ms;
        st->rr_hist_pos = (st->rr_hist_pos + 1U) % 8U;
        if (st->rr_hist_count < 8U) st->rr_hist_count++;
      }
      float loc_sum = 0.0f;
      for (uint8_t j = 0; j < st->rr_hist_count; j++) {
        loc_sum += st->rr_hist[j];
      }
      float local_mean_rr = (st->rr_hist_count > 0U) ? (loc_sum / (float)st->rr_hist_count) : pre_rr_ms;

      memcpy(out_ctx[0], st->beats[0], sizeof(norm_win));
      memcpy(out_ctx[1], st->beats[1], sizeof(norm_win));
      memcpy(out_ctx[2], st->beats[2], sizeof(norm_win));
      ecg_compute_rr_features(pre_rr_ms, post_rr_ms, local_mean_rr, out_rr_feats);
      if (out_rr_ms) {
        *out_rr_ms = pre_rr_ms;
      }
      return 1U;
    }
  }
  return 0U;
}
