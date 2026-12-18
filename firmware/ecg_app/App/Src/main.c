/**
  * @file main.c
  * @brief ECG Arrhythmia Detection & Alert Prototype on STM32N6570-DK (Neural-ART NPU).
  *        Supports AAMI 3-class (N/S/V) inference with 3-beat context + R-R branch,
  *        physiological R-R pacing on unseen test beats, and live 360 Hz UART DSP+QRS streaming.
  *        Academic prototype only - NOT a medical device and NOT for clinical diagnosis.
  */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "main.h"
#include "stm32n6xx_it.h"
#include "stm32n6570_discovery.h"
#include "stm32n6570_discovery_xspi.h"
#include "stm32n6570_discovery_lcd.h"
#include "stm32n6570_discovery_ts.h"
#include "npu_cache.h"
#include "ll_aton_runtime.h"
#include "demo_beats.h"
#include "ecg_dsp.h"
#include "network_weights_ram5.h"
#include "ui_gfx.h"

LL_ATON_DECLARE_NAMED_NN_INSTANCE_AND_INTERFACE(network)

#define TRACE_X         20U
#define TRACE_Y         152U
#define TRACE_W         760U
#define TRACE_H         224U
#define BEAT_PLOT_PTS   128U   /* 256 samples downsampled 2:1 for smooth scrolling strip */
#define RR_MIN_PACE_MS  300U
#define RR_MAX_PACE_MS  1800U
#define RR_DEFAULT_MS   750U
#define RX_RING_SIZE    2048U
#define RX_RING_MASK    (RX_RING_SIZE - 1U)

typedef struct {
  uint16_t x;
  uint16_t y;
  uint16_t w;
  uint16_t h;
  const char *label;
} UiButton;

static const UiButton s_buttons[4] = {
  {  20U, 400U, 178U, 64U, "PLAY/PAUSE" },
  { 214U, 400U, 178U, 64U, "NEXT REC"   },
  { 408U, 400U, 178U, 64U, "ACK ALERT"  },
  { 602U, 400U, 178U, 64U, "RESET"      },
};

UART_HandleTypeDef UartHandle;
RTC_HandleTypeDef hrtc;

/* Lock-free UART RX ring buffer populated by USART1_IRQHandler */
static volatile uint8_t  s_rx_ring[RX_RING_SIZE];
static volatile uint16_t s_rx_head = 0U;
static volatile uint16_t s_rx_tail = 0U;
static char              s_rx_line[96];
static uint32_t          s_rx_line_len = 0U;

/* Scrolling ECG trace ring buffer (pixel Y values and predicted AAMI class 0=N, 1=S, 2=V) */
static int16_t s_trace_y[TRACE_W];
static uint8_t s_trace_cls[TRACE_W];

/* On-board 0.5-40 Hz DSP + Pan-Tompkins QRS state + staging buffer for live stream */
static EcgDspState s_dsp;
static float s_cur_ctx[DEMO_CTX_CH][DEMO_BEAT_LEN];

/* Application state */
static uint32_t s_beat_idx = 0U;
static uint32_t s_total_cnt = 0U;
static uint32_t s_norm_cnt = 0U;
static uint32_t s_supra_cnt = 0U;
static uint32_t s_vent_cnt = 0U;
static uint8_t  s_playing = 1U;
static uint8_t  s_stream_mode = 0U;
static uint32_t s_stream_samples = 0U;
static uint32_t s_stream_beats = 0U;
static uint32_t s_step_delay_ms = RR_DEFAULT_MS;

static uint8_t  s_alert_latched = 0U;
static char     s_alert_cls = 'V';
static uint16_t s_alert_rec = 0U;
static uint32_t s_alert_beat = 0U;
static float    s_hr_bpm = 70.0f;

static uint8_t  s_last_pred_aami = 0U; /* 0=N, 1=S, 2=V */
static float    s_last_conf = 0.0f;
static float    s_last_p_abn = 0.0f;
static uint32_t s_last_inf_us = 0U;
static uint8_t  s_ts_ready = 0U;

void USART1_IRQHandler(void)
{
  uint32_t isr = USART1->ISR;
  if (isr & (USART_ISR_ORE | USART_ISR_FE | USART_ISR_NE | USART_ISR_PE)) {
    USART1->ICR = USART_ICR_ORECF | USART_ICR_FECF | USART_ICR_NECF | USART_ICR_PECF;
  }
  while (USART1->ISR & USART_ISR_RXNE_RXFNE) {
    uint8_t ch = (uint8_t)(USART1->RDR & 0xFFU);
    uint16_t nxt = (uint16_t)((s_rx_head + 1U) & RX_RING_MASK);
    if (nxt != s_rx_tail) {
      s_rx_ring[s_rx_head] = ch;
      s_rx_head = nxt;
    }
  }
}

static void Error_Loop(void)
{
  while (1) {
    BSP_LED_Toggle(LED_RED);
    HAL_Delay(200);
  }
}

static void system_init_post(void)
{
  __HAL_RCC_SYSCFG_CLK_ENABLE();
  __HAL_RCC_CRC_CLK_ENABLE();

  /* Enable NPU RAMs (AXISRAM3..6) + CACHEAXI */
  RCC->MEMENR |= RCC_MEMENR_AXISRAM3EN | RCC_MEMENR_AXISRAM4EN |
                 RCC_MEMENR_AXISRAM5EN | RCC_MEMENR_AXISRAM6EN |
                 RCC_MEMENR_CACHEAXIRAMEN;

  RAMCFG_SRAM2_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM3_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM5_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM6_AXI->CR &= ~RAMCFG_CR_SRAMSD;

  MEMSYSCTL->MSCR |= MEMSYSCTL_MSCR_DCACTIVE_Msk | MEMSYSCTL_MSCR_ICACTIVE_Msk;
}

static uint32_t s_ram_vtor[256] __attribute__((aligned(1024)));

static void relocate_vtor_to_ram(void)
{
  memcpy(s_ram_vtor, (const void *)SCB->VTOR, sizeof(s_ram_vtor));
  SCB_CleanDCache_by_Addr(s_ram_vtor, (int32_t)sizeof(s_ram_vtor));
  __DSB();
  __ISB();
  SCB->VTOR = (uint32_t)s_ram_vtor;
  __DSB();
  __ISB();
}

static uint32_t get_risaf_max_addr(RISAF_TypeDef *risaf)
{
  if      ((risaf == RISAF2_S)  || (risaf == RISAF2_NS))  return RISAF2_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF3_S)  || (risaf == RISAF3_NS))  return RISAF3_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF4_S)  || (risaf == RISAF4_NS))  return RISAF4_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF5_S)  || (risaf == RISAF5_NS))  return RISAF5_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF6_S)  || (risaf == RISAF6_NS))  return RISAF6_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF7_S)  || (risaf == RISAF7_NS))  return RISAF7_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF8_S)  || (risaf == RISAF8_NS))  return RISAF8_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF11_S) || (risaf == RISAF11_NS)) return RISAF11_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF12_S) || (risaf == RISAF12_NS)) return RISAF12_LIMIT_ADDRESS_SPACE_SIZE;
  else if ((risaf == RISAF15_S) || (risaf == RISAF15_NS)) return RISAF15_LIMIT_ADDRESS_SPACE_SIZE;
  return 0U;
}

static void set_risaf_region(RISAF_TypeDef *risaf, uint32_t region, uint32_t sec_attr)
{
  RISAF_BaseRegionConfig_t cfg;
  cfg.StartAddress   = 0x0U;
  cfg.EndAddress     = get_risaf_max_addr(risaf);
  cfg.Filtering      = RISAF_FILTER_ENABLE;
  cfg.PrivWhitelist  = RIF_CID_NONE;
  cfg.ReadWhitelist  = RIF_CID_MASK;
  cfg.WriteWhitelist = RIF_CID_MASK;
  cfg.Secure         = sec_attr;
  HAL_RIF_RISAF_ConfigBaseRegion(risaf, region, &cfg);
}

static void set_risaf_open(RISAF_TypeDef *risaf)
{
  set_risaf_region(risaf, RISAF_REGION_1, RIF_ATTRIBUTE_SEC);
  set_risaf_region(risaf, RISAF_REGION_2, RIF_ATTRIBUTE_NSEC);
}

static void set_clk_sleep_mode(void)
{
  volatile uint32_t tmp;
  RCC_S->BUSLPENR = 0xffffffffU;
  RCC_S->BUSLPENSR = 0xffffffffU;
  tmp = RCC_S->BUSLPENR;
  RCC_S->MISCLPENR = 0xffffffffU;
  RCC_S->MEMLPENR = 0xffffffffU;
  RCC_S->MEMLPENSR = 0xffffffffU;
  tmp = RCC_S->MEMLPENR;
  RCC_S->AHB1LPENR = 0xffffffffU;
  RCC_S->AHB2LPENR = 0xffffffffU;
  RCC_S->AHB3LPENR = 0xffffffffU;
  RCC_S->AHB4LPENR = 0xffffffffU;
  RCC_S->AHB5LPENR = 0xffffffffU;
  RCC_S->AHB5LPENSR = 0xffffffffU;
  tmp = RCC_S->AHB5LPENR;
  RCC_S->APB1LPENR1 = 0xffffffffU;
  RCC_S->APB1LPENSR1 = 0xffffffffU;
  RCC_S->APB1LPENR2 = 0xffffffffU;
  RCC_S->APB2LPENR = 0xffffffffU;
  RCC_S->APB3LPENR = 0xffffffffU;
  RCC_S->APB4LPENR1 = 0xffffffffU;
  RCC_S->APB4LPENR2 = 0xffffffffU;
  RCC_S->APB5LPENR = 0xffffffffU;
  tmp = RCC_S->APB5LPENR;
  (void)tmp;
}

static void NPU_and_RISAF_Config(void)
{
  __HAL_RCC_RISAF_CLK_ENABLE();
  __HAL_RCC_RIFSC_CLK_ENABLE();
  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();
  __HAL_RCC_NPU_CLK_SLEEP_ENABLE();

  __HAL_RCC_CACHEAXI_CLK_ENABLE();
  __HAL_RCC_CACHEAXI_FORCE_RESET();
  __HAL_RCC_CACHEAXI_RELEASE_RESET();
  __HAL_RCC_CACHEAXI_CLK_SLEEP_ENABLE();
  npu_cache_enable();

  RIMC_MasterConfig_t master_conf;
  master_conf.MasterCID = RIF_CID_1;
  master_conf.SecPriv   = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV;
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &master_conf);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU,
                                        RIF_ATTRIBUTE_PRIV | RIF_ATTRIBUTE_SEC);

  set_risaf_region(RISAF2_S,  RISAF_REGION_1, RIF_ATTRIBUTE_SEC);   /* AXISRAM1 */
  set_risaf_open(RISAF3_S);   /* AXISRAM2 (LCD framebuffer, allows unprivileged LTDC) */
  set_risaf_region(RISAF4_S,  RISAF_REGION_1, RIF_ATTRIBUTE_SEC);   /* NPU MST0 */
  set_risaf_region(RISAF5_S,  RISAF_REGION_1, RIF_ATTRIBUTE_SEC);   /* NPU MST1 */
  set_risaf_region(RISAF6_S,  RISAF_REGION_1, RIF_ATTRIBUTE_SEC);   /* NPURAM3..6 */
  set_risaf_open(RISAF7_S);   /* FLEXMEM */
  set_risaf_region(RISAF8_S,  RISAF_REGION_1, RIF_ATTRIBUTE_SEC);   /* NPU_CACHE */
  set_risaf_region(RISAF15_S, RISAF_REGION_1, RIF_ATTRIBUTE_SEC);   /* CACHEAXI config */
}

static void UART_Config(void)
{
  GPIO_InitTypeDef gpio = {0};

  __HAL_RCC_USART1_CLK_ENABLE();
  __HAL_RCC_USART1_FORCE_RESET();
  __HAL_RCC_USART1_RELEASE_RESET();
  __HAL_RCC_GPIOE_CLK_ENABLE();

  /* PE5 = USART1_TX, PE6 = USART1_RX (STLINK-V3EC VCP) */
  gpio.Pin       = GPIO_PIN_5;
  gpio.Mode      = GPIO_MODE_AF_PP;
  gpio.Pull      = GPIO_NOPULL;
  gpio.Speed     = GPIO_SPEED_FREQ_LOW;
  gpio.Alternate = GPIO_AF7_USART1;
  HAL_GPIO_Init(GPIOE, &gpio);

  gpio.Pin       = GPIO_PIN_6;
  gpio.Pull      = GPIO_PULLUP;
  HAL_GPIO_Init(GPIOE, &gpio);

  UartHandle.Instance            = USART1;
  UartHandle.Init.BaudRate       = 115200;
  UartHandle.Init.WordLength     = UART_WORDLENGTH_8B;
  UartHandle.Init.StopBits       = UART_STOPBITS_1;
  UartHandle.Init.Parity         = UART_PARITY_NONE;
  UartHandle.Init.Mode           = UART_MODE_TX_RX;
  UartHandle.Init.HwFlowCtl      = UART_HWCONTROL_NONE;
  UartHandle.Init.OverSampling   = UART_OVERSAMPLING_16;
  UartHandle.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
  UartHandle.Init.ClockPrescaler = UART_PRESCALER_DIV1;
  UartHandle.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
  if (HAL_UART_Init(&UartHandle) != HAL_OK) {
    Error_Loop();
  }

  USART1->CR1 |= USART_CR1_RXNEIE_RXFNEIE;
  HAL_NVIC_SetPriority(USART1_IRQn, 5, 0);
  HAL_NVIC_EnableIRQ(USART1_IRQn);
}

static void uart_print(const char *msg)
{
  HAL_UART_Transmit(&UartHandle, (const uint8_t *)msg, (uint16_t)strlen(msg), 100);
}

int _write(int file, char *ptr, int len)
{
  (void)file;
  if (UartHandle.Instance == USART1 && len > 0) {
    HAL_UART_Transmit(&UartHandle, (const uint8_t *)ptr, (uint16_t)len, 100);
  }
  return len;
}

static void init_dwt_timer(void)
{
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0U;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static void reset_trace_buffer(void)
{
  int16_t mid_y = (int16_t)(TRACE_Y + TRACE_H / 2U);
  for (uint32_t i = 0; i < TRACE_W; i++) {
    s_trace_y[i] = mid_y;
    s_trace_cls[i] = 0U;
  }
}

static void push_beat_to_trace(const float *beat, uint8_t pred_aami)
{
  memmove(&s_trace_y[0], &s_trace_y[BEAT_PLOT_PTS],
          (TRACE_W - BEAT_PLOT_PTS) * sizeof(int16_t));
  memmove(&s_trace_cls[0], &s_trace_cls[BEAT_PLOT_PTS],
          (TRACE_W - BEAT_PLOT_PTS) * sizeof(uint8_t));

  int16_t base_y = (int16_t)(TRACE_Y + (TRACE_H * 58U) / 100U);
  float scale_px = 26.0f;
  for (uint32_t k = 0; k < BEAT_PLOT_PTS; k++) {
    float v = 0.5f * (beat[2U * k] + beat[2U * k + 1U]);
    int32_t py = (int32_t)(base_y - v * scale_px);
    if (py < (int32_t)(TRACE_Y + 4U)) py = (int32_t)(TRACE_Y + 4U);
    if (py > (int32_t)(TRACE_Y + TRACE_H - 5U)) py = (int32_t)(TRACE_Y + TRACE_H - 5U);
    s_trace_y[TRACE_W - BEAT_PLOT_PTS + k] = (int16_t)py;
    s_trace_cls[TRACE_W - BEAT_PLOT_PTS + k] = pred_aami;
  }
}

static void draw_banner(void)
{
  char buf[80];
  if (s_alert_latched) {
    ui_fill_rect(0, 0, UI_WIDTH, 54, COL_DARK_RED);
    ui_draw_rect(0, 0, UI_WIDTH, 54, COL_RED);
    if (s_stream_mode) {
      snprintf(buf, sizeof(buf), "! ALERT (%c) ! UART DSP BEAT %lu",
               s_alert_cls, (unsigned long)s_alert_beat);
    } else {
      snprintf(buf, sizeof(buf), "! ALERT (%c) ! REC %u BEAT %lu",
               s_alert_cls, (unsigned)s_alert_rec, (unsigned long)s_alert_beat);
    }
    ui_draw_text(20, 18, buf, COL_WHITE, COL_DARK_RED, 2);
  } else if (s_stream_mode) {
    ui_fill_rect(0, 0, UI_WIDTH, 54, COL_PANEL);
    ui_draw_rect(0, 0, UI_WIDTH, 54, COL_CYAN);
    ui_draw_text(18, 10, "LIVE 360Hz UART STREAM (ON-BOARD DSP+QRS+NPU)", COL_CYAN, COL_PANEL, 2);
    ui_draw_text(18, 34, "AAMI N/S/V prototype replay - NOT a medical device", COL_GRAY, COL_PANEL, 1);
  } else {
    ui_fill_rect(0, 0, UI_WIDTH, 54, COL_PANEL);
    ui_draw_rect(0, 0, UI_WIDTH, 54, COL_BORDER);
    ui_draw_text(18, 10, "ECG AAMI N/S/V NPU MONITOR (STM32N6570-DK)", COL_CYAN, COL_PANEL, 2);
    ui_draw_text(18, 34, "Prototype replay of MIT-BIH test beats - NOT a medical device",
                 COL_GRAY, COL_PANEL, 1);
  }
}

static void draw_status_panel(void)
{
  char line[72];
  ui_fill_rect(20, 62, 760, 82, COL_PANEL);
  ui_draw_rect(20, 62, 760, 82, COL_BORDER);

  uint16_t pred_col = COL_GREEN;
  const char *pred_lbl = "NORM(N)";
  if (s_last_pred_aami == 1U) {
    pred_col = COL_AMBER;
    pred_lbl = "SUPR(S)";
  } else if (s_last_pred_aami == 2U) {
    pred_col = COL_RED;
    pred_lbl = "VENT(V)";
  }

  snprintf(line, sizeof(line), "%s %4.1f%%", pred_lbl, s_last_conf * 100.0f);
  ui_draw_text(28, 72, line, pred_col, COL_PANEL, 3);

  const char *mode_txt = s_stream_mode ? "[STREAM] " : (s_playing ? "[PLAYING]" : "[PAUSED] ");
  snprintf(line, sizeof(line), "HR:%5.1f BPM %s", s_hr_bpm, mode_txt);
  ui_draw_text(426, 72, line, COL_WHITE, COL_PANEL, 2);

  snprintf(line, sizeof(line), "TOT:%3lu N:%3lu S:%2lu V:%2lu",
           (unsigned long)s_total_cnt, (unsigned long)s_norm_cnt,
           (unsigned long)s_supra_cnt, (unsigned long)s_vent_cnt);
  ui_draw_text(28, 112, line, COL_WHITE, COL_PANEL, 2);

  if (s_stream_mode) {
    snprintf(line, sizeof(line), "QRS:%3lu SMP:%lu %luus",
             (unsigned long)s_stream_beats, (unsigned long)s_stream_samples,
             (unsigned long)s_last_inf_us);
  } else {
    uint16_t rec = demo_records[s_beat_idx];
    char sym = demo_symbols[s_beat_idx];
    snprintf(line, sizeof(line), "REC:%u %3lu/%u T:%c %luus",
             (unsigned)rec, (unsigned long)(s_beat_idx + 1U),
             (unsigned)DEMO_NUM_BEATS, sym, (unsigned long)s_last_inf_us);
  }
  ui_draw_text(418, 112, line, COL_GRAY, COL_PANEL, 2);
}

static void draw_trace_panel(void)
{
  ui_fill_rect(TRACE_X, TRACE_Y, TRACE_W, TRACE_H, COL_BG);
  ui_draw_rect(TRACE_X, TRACE_Y, TRACE_W, TRACE_H, COL_BORDER);

  for (uint16_t gx = TRACE_X + 38U; gx < TRACE_X + TRACE_W; gx += 38U) {
    ui_fill_rect(gx, TRACE_Y + 1U, 1U, TRACE_H - 2U, COL_GRID);
  }
  for (uint16_t gy = TRACE_Y + 32U; gy < TRACE_Y + TRACE_H; gy += 32U) {
    ui_fill_rect(TRACE_X + 1U, gy, TRACE_W - 2U, 1U, COL_GRID);
  }

  for (uint32_t x = 1U; x < TRACE_W; x++) {
    uint16_t col = COL_GREEN;
    if (s_trace_cls[x] == 1U) col = COL_AMBER;
    else if (s_trace_cls[x] == 2U) col = COL_RED;
    ui_draw_line((int16_t)(TRACE_X + x - 1U), s_trace_y[x - 1U],
                 (int16_t)(TRACE_X + x), s_trace_y[x], col);
  }
}

static void draw_buttons(void)
{
  for (uint32_t i = 0; i < 4U; i++) {
    const UiButton *b = &s_buttons[i];
    uint16_t bg = (i == 0U && s_playing && !s_stream_mode) ? COL_BTN_ACTIVE : COL_BTN_BG;
    if (i == 2U && s_alert_latched) bg = COL_DARK_RED;
    ui_fill_rect(b->x, b->y, b->w, b->h, bg);
    ui_draw_rect(b->x, b->y, b->w, b->h, COL_WHITE);
    uint16_t text_w = (uint16_t)(strlen(b->label) * 12U);
    uint16_t tx = (uint16_t)(b->x + (b->w - text_w) / 2U);
    uint16_t ty = (uint16_t)(b->y + (b->h - 16U) / 2U);
    ui_draw_text(tx, ty, b->label, COL_WHITE, bg, 2);
  }
}

static void redraw_all(void)
{
  draw_banner();
  draw_status_panel();
  draw_trace_panel();
  draw_buttons();
  ui_flush();
}

static void update_leds(void)
{
  if (s_last_pred_aami == 0U) {
    BSP_LED_On(LED_GREEN);
  } else {
    BSP_LED_Off(LED_GREEN);
  }
  if (s_alert_latched) {
    BSP_LED_On(LED_RED);
  } else {
    BSP_LED_Off(LED_RED);
  }
}

static int8_t quantize_f32_to_i8(float val, float scale, int32_t zp)
{
  int32_t q = (int32_t)lroundf(val / scale) + zp;
  if (q < -128) q = -128;
  if (q > 127)  q = 127;
  return (int8_t)q;
}

static uint32_t clamp_pace_ms(float rr_ms)
{
  if (rr_ms <= 1.0f) return RR_DEFAULT_MS;
  if (rr_ms < (float)RR_MIN_PACE_MS) return RR_MIN_PACE_MS;
  if (rr_ms > (float)RR_MAX_PACE_MS) return RR_MAX_PACE_MS;
  return (uint32_t)(rr_ms + 0.5f);
}

static void classify_context_beat(
    const float ecg_ctx[DEMO_CTX_CH][DEMO_BEAT_LEN],
    const float rr_feats[DEMO_RR_DIM],
    float rr_ms,
    uint16_t rec_id,
    char true_sym,
    const char *src_tag)
{
  const LL_Buffer_InfoTypeDef *in_info  = NN_Interface_network.input_buffers_info();
  const LL_Buffer_InfoTypeDef *out_info = NN_Interface_network.output_buffers_info();
  int8_t *buf_ecg = (int8_t *)LL_Buffer_addr_start(&in_info[0]);
  int8_t *buf_rr  = (int8_t *)LL_Buffer_addr_start(&in_info[1]);
  int8_t *buf_out = (int8_t *)LL_Buffer_addr_start(&out_info[0]);

  /* in_info[0] has CHPos_First (1, 3, 1, 256): [prev(256), cur(256), next(256)] */
  for (uint32_t ch = 0U; ch < DEMO_CTX_CH; ch++) {
    for (uint32_t i = 0U; i < DEMO_BEAT_LEN; i++) {
      buf_ecg[ch * DEMO_BEAT_LEN + i] = quantize_f32_to_i8(ecg_ctx[ch][i], DEMO_ECG_SCALE, DEMO_ECG_ZP);
    }
  }
  for (uint32_t j = 0U; j < DEMO_RR_DIM; j++) {
    buf_rr[j] = quantize_f32_to_i8(rr_feats[j], DEMO_RR_SCALE, DEMO_RR_ZP);
  }

  uintptr_t clean_start = (uintptr_t)buf_ecg & ~31UL;
  uintptr_t clean_end   = (((uintptr_t)buf_rr + 32UL) + 31UL) & ~31UL;
  SCB_CleanDCache_by_Addr((uint32_t *)clean_start, (int32_t)(clean_end - clean_start));

  uint32_t c0 = DWT->CYCCNT;
  LL_ATON_RT_Reset_Network(&NN_Instance_network);
  LL_ATON_RT_RetValues_t ret;
  do {
    ret = LL_ATON_RT_RunEpochBlock(&NN_Instance_network);
  } while (ret != LL_ATON_RT_DONE);
  uint32_t cycles = DWT->CYCCNT - c0;

  SCB_InvalidateDCache_by_Addr((uint32_t *)((uintptr_t)buf_out & ~31UL), 64);

  float logits[3];
  float max_l = -1e9f;
  for (uint32_t k = 0U; k < 3U; k++) {
    logits[k] = ((float)buf_out[k] - (float)DEMO_OUT_ZP) * DEMO_OUT_SCALE;
    if (logits[k] > max_l) max_l = logits[k];
  }
  float e0 = expf(logits[0] - max_l);
  float e1 = expf(logits[1] - max_l);
  float e2 = expf(logits[2] - max_l);
  float esum = e0 + e1 + e2;
  float p0 = e0 / esum;
  float p1 = e1 / esum;
  float p2 = e2 / esum;
  float p_abn = p1 + p2;

  uint8_t pred_aami = 0U;
  if (p_abn >= DEMO_ABN_THRESH) {
    pred_aami = (p1 >= p2) ? 1U : 2U;
  }

  s_last_pred_aami = pred_aami;
  s_last_p_abn = p_abn;
  s_last_conf = (pred_aami == 0U) ? p0 : ((pred_aami == 1U) ? p1 : p2);

  uint64_t mhz = SystemCoreClock / 1000000ULL;
  if (mhz == 0ULL) mhz = 1ULL;
  s_last_inf_us = (uint32_t)((uint64_t)cycles / mhz);

  s_total_cnt++;
  if (pred_aami == 0U) {
    s_norm_cnt++;
  } else {
    if (pred_aami == 1U) s_supra_cnt++;
    else s_vent_cnt++;
    s_alert_latched = 1U;
    s_alert_cls = (pred_aami == 1U) ? 'S' : 'V';
    s_alert_rec = rec_id;
    s_alert_beat = s_stream_mode ? s_stream_beats : (s_beat_idx + 1U);
  }

  if (rr_ms > 250.0f && rr_ms < 2500.0f) {
    float inst_bpm = 60000.0f / rr_ms;
    s_hr_bpm = 0.7f * s_hr_bpm + 0.3f * inst_bpm;
  }
  s_step_delay_ms = clamp_pace_ms(rr_ms);

  push_beat_to_trace(ecg_ctx[1], pred_aami);
  update_leds();
  redraw_all();

  const char *cls_name = (pred_aami == 0U) ? "N" : ((pred_aami == 1U) ? "S" : "V");
  const char *bin_name = (pred_aami == 0U) ? "NORMAL" : "ABNORMAL";
  printf("BEAT %03lu/%u src=%s rec=%u true=%c pred=%s(%s) conf=%.1f%% p_abn=%.3f hr=%.1fbpm inf_us=%lu\r\n",
         (unsigned long)(s_stream_mode ? s_stream_beats : (s_beat_idx + 1U)),
         (unsigned)DEMO_NUM_BEATS, src_tag, (unsigned)rec_id, true_sym,
         bin_name, cls_name, s_last_conf * 100.0f, p_abn, s_hr_bpm,
         (unsigned long)s_last_inf_us);
}

static void classify_demo_beat(void)
{
  for (uint32_t ch = 0U; ch < DEMO_CTX_CH; ch++) {
    for (uint32_t i = 0U; i < DEMO_BEAT_LEN; i++) {
      s_cur_ctx[ch][i] = (float)demo_beats_q10[s_beat_idx][ch][i] * DEMO_Q10_INV;
    }
  }
  classify_context_beat(
      s_cur_ctx,
      demo_rr_feats[s_beat_idx],
      demo_rr_ms[s_beat_idx],
      demo_records[s_beat_idx],
      demo_symbols[s_beat_idx],
      "DEMO");
}

static void jump_to_next_record(void)
{
  uint16_t cur = demo_records[s_beat_idx];
  uint32_t nxt = (s_beat_idx + 1U) % DEMO_NUM_BEATS;
  while (nxt != s_beat_idx && demo_records[nxt] == cur) {
    nxt = (nxt + 1U) % DEMO_NUM_BEATS;
  }
  s_beat_idx = nxt;
  reset_trace_buffer();
}

static void reset_session_counters(void)
{
  s_beat_idx = 0U;
  s_total_cnt = 0U;
  s_norm_cnt = 0U;
  s_supra_cnt = 0U;
  s_vent_cnt = 0U;
  s_alert_latched = 0U;
  s_hr_bpm = 70.0f;
  s_stream_samples = 0U;
  s_stream_beats = 0U;
  ecg_dsp_init(&s_dsp);
  reset_trace_buffer();
}

static void handle_uart_line(const char *line)
{
  if (strcmp(line, "CMD:DEMO") == 0) {
    s_stream_mode = 0U;
    s_playing = 1U;
    reset_session_counters();
    classify_demo_beat();
    return;
  }
  if (strcmp(line, "CMD:RESET") == 0) {
    reset_session_counters();
    if (!s_stream_mode) {
      classify_demo_beat();
    } else {
      update_leds();
      redraw_all();
    }
    return;
  }

  const char *num_str = NULL;
  if (strncmp(line, "S:", 2) == 0) {
    num_str = line + 2;
  } else if ((line[0] >= '0' && line[0] <= '9') || line[0] == '-' || line[0] == '+' || line[0] == '.') {
    num_str = line;
  }
  if (num_str != NULL) {
    float raw_mv = strtof(num_str, NULL);
    if (!s_stream_mode) {
      s_stream_mode = 1U;
      reset_session_counters();
      redraw_all();
    }
    s_stream_samples++;
    float rr_feats[DEMO_RR_DIM];
    float rr_ms = 0.0f;
    if (ecg_dsp_push_sample(&s_dsp, raw_mv, s_cur_ctx, rr_feats, &rr_ms)) {
      s_stream_beats++;
      classify_context_beat(s_cur_ctx, rr_feats, rr_ms, 0U, '?', "UART");
    }
  }
}

static void process_uart_rx(void)
{
  while (s_rx_tail != s_rx_head) {
    uint8_t ch = s_rx_ring[s_rx_tail];
    s_rx_tail = (uint16_t)((s_rx_tail + 1U) & RX_RING_MASK);
    if (ch == '\n' || ch == '\r') {
      if (s_rx_line_len > 0U) {
        s_rx_line[s_rx_line_len] = '\0';
        handle_uart_line(s_rx_line);
        s_rx_line_len = 0U;
      }
    } else if (s_rx_line_len < sizeof(s_rx_line) - 1U) {
      s_rx_line[s_rx_line_len++] = (char)ch;
    }
  }
}

static void handle_touch(void)
{
  static uint8_t was_pressed = 0U;
  TS_State_t ts = {0};

  if (!s_ts_ready || BSP_TS_GetState(0, &ts) != BSP_ERROR_NONE) {
    return;
  }
  if (ts.TouchDetected == 0U) {
    was_pressed = 0U;
    return;
  }
  if (was_pressed) {
    return;
  }
  was_pressed = 1U;
  printf("TOUCH x=%lu y=%lu\r\n", (unsigned long)ts.TouchX, (unsigned long)ts.TouchY);

  for (uint32_t i = 0; i < 4U; i++) {
    const UiButton *b = &s_buttons[i];
    if (ts.TouchX >= b->x && ts.TouchX <= (b->x + b->w) &&
        ts.TouchY >= b->y && ts.TouchY <= (b->y + b->h)) {
      if (i == 0U) {
        if (s_stream_mode) {
          s_stream_mode = 0U;
          s_playing = 1U;
        } else {
          s_playing = !s_playing;
        }
        redraw_all();
      } else if (i == 1U) {
        s_stream_mode = 0U;
        jump_to_next_record();
        classify_demo_beat();
      } else if (i == 2U) {
        s_alert_latched = 0U;
        update_leds();
        redraw_all();
      } else if (i == 3U) {
        s_stream_mode = 0U;
        reset_session_counters();
        classify_demo_beat();
      }
      break;
    }
  }
}

int main(void)
{
  SCB_EnableICache();
  SCB_EnableDCache();
  SCB->SHCSR |= (SCB_SHCSR_BUSFAULTENA_Msk | SCB_SHCSR_SECUREFAULTENA_Msk);

  HAL_Init();
  relocate_vtor_to_ram();
  SystemCoreClockUpdate();
  system_init_post();

  NPU_and_RISAF_Config();
  set_clk_sleep_mode();
  UART_Config();
  init_dwt_timer();
  ecg_dsp_init(&s_dsp);
  uart_print("ECG AAMI N/S/V Monitor Booting...\r\n");

  BSP_LED_Init(LED_GREEN);
  BSP_LED_Init(LED_RED);

  if (BSP_LCD_Init(0, LCD_ORIENTATION_LANDSCAPE) != BSP_ERROR_NONE) {
    Error_Loop();
  }
  BSP_LCD_DisplayOn(0);

  TS_Init_t ts_init = {
    .Width = UI_WIDTH,
    .Height = UI_HEIGHT,
    .Orientation = TS_SWAP_NONE,
    .Accuracy = 5U
  };
  s_ts_ready = (BSP_TS_Init(0, &ts_init) == BSP_ERROR_NONE) ? 1U : 0U;

  ui_init((uint16_t *)LCD_LAYER_0_ADDRESS);
  reset_trace_buffer();
  redraw_all();

  memcpy((void *)NETWORK_RAM5_WEIGHTS_ADDR, network_atonbuf_axisram5, NETWORK_RAM5_WEIGHTS_SIZE);
  SCB_CleanDCache_by_Addr((uint32_t *)NETWORK_RAM5_WEIGHTS_ADDR,
                          (int32_t)(((NETWORK_RAM5_WEIGHTS_SIZE + 31U) / 32U) * 32U));
  __DSB();
  LL_ATON_RT_RuntimeInit();
  LL_ATON_RT_Init_Network(&NN_Instance_network);

  printf("ECG AAMI N/S/V Ready (ts_ready=%u, CoreClock=%lu Hz, thr=%.2f, prototype only)\r\n",
         (unsigned)s_ts_ready, (unsigned long)SystemCoreClock, (double)DEMO_ABN_THRESH);

  classify_demo_beat();
  uint32_t last_step_tick = HAL_GetTick();

  while (1) {
    process_uart_rx();
    handle_touch();
    uint32_t now = HAL_GetTick();
    if (!s_stream_mode && s_playing && (now - last_step_tick >= s_step_delay_ms)) {
      last_step_tick = now;
      s_beat_idx = (s_beat_idx + 1U) % DEMO_NUM_BEATS;
      classify_demo_beat();
    }
    HAL_Delay(2);
  }
}
