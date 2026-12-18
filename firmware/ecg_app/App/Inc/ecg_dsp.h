/**
  * @file ecg_dsp.h
  * @brief On-board 0.5-40 Hz IIR biquad filter, Pan-Tompkins QRS detector,
  *        and circular z-score 3-beat context + R-R feature builder for STM32N6570-DK.
  */
#ifndef ECG_DSP_H
#define ECG_DSP_H

#include <stdint.h>

#define ECG_DSP_FS_HZ        360U
#define ECG_DSP_PRE_SAMPLES  96U
#define ECG_DSP_POST_SAMPLES 160U
#define ECG_DSP_WIN_LEN      (ECG_DSP_PRE_SAMPLES + ECG_DSP_POST_SAMPLES) /* 256 */
#define ECG_DSP_RING_SIZE    1024U
#define ECG_DSP_RING_MASK    (ECG_DSP_RING_SIZE - 1U)
#define ECG_DSP_DERIV_LEN    5U
#define ECG_DSP_MWI_LEN      54U   /* 150 ms integration window at 360 Hz */

typedef struct {
  /* 4-stage DF2T second-order sections (0.5-40 Hz 4th-order Butterworth bandpass) */
  float sos_z1[4];
  float sos_z2[4];

  /* Circular filtered-signal buffer indexed by absolute sample_idx */
  float filt_ring[ECG_DSP_RING_SIZE];
  uint32_t sample_idx;

  /* Pan-Tompkins derivative, squaring, MWI buffers */
  float filt_hist[ECG_DSP_DERIV_LEN];
  float mwi_ring[ECG_DSP_MWI_LEN];
  uint32_t mwi_pos;
  float mwi_sum;

  /* Adaptive peak / noise thresholding */
  float spki;
  float npki;
  float thresh;
  float mwi_prev2;
  float mwi_prev1;
  float mwi_cur;
  uint8_t rising_ok;
  uint32_t last_qrs_sample;

  /* Pending R-peak waiting for +160 post samples */
  uint8_t  has_pending_r;
  uint32_t pending_r_sample;

  /* 3-beat context FIFO ([0]=prev, [1]=cur, [2]=next) + R-R history */
  float    beats[3][ECG_DSP_WIN_LEN];
  uint32_t r_samples[3];
  uint8_t  beat_count;
  float    rr_hist[8];
  uint8_t  rr_hist_count;
  uint8_t  rr_hist_pos;
} EcgDspState;

void ecg_dsp_init(EcgDspState *st);

/**
  * @brief Push one raw 360 Hz ECG sample (in mV) into DSP + QRS pipeline.
  * @return 1 when a complete 3-beat context + 4 R-R feature vector is ready.
  */
uint8_t ecg_dsp_push_sample(
    EcgDspState *st,
    float raw_mv,
    float out_ctx[3][ECG_DSP_WIN_LEN],
    float out_rr_feats[4],
    float *out_rr_ms);

/**
  * @brief Shared fixed R-R feature standardization matching offline Python pipeline.
  */
void ecg_compute_rr_features(
    float pre_rr_ms,
    float post_rr_ms,
    float local_mean_rr_ms,
    float out_feats[4]);

#endif /* ECG_DSP_H */
