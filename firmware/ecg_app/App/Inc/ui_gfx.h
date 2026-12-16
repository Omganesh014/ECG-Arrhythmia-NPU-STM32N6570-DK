/**
  * @file ui_gfx.h
  * @brief Minimal RGB565 framebuffer graphics and 8x8 bitmap font for 800x480 LCD.
  */
#ifndef UI_GFX_H
#define UI_GFX_H

#include <stdint.h>

#define UI_WIDTH   800U
#define UI_HEIGHT  480U

/* RGB565 color palette */
#define COL_BG         0x0842U  /* Dark navy/charcoal */
#define COL_PANEL      0x10A4U  /* Slate panel */
#define COL_GRID       0x1906U  /* Subtle ECG grid */
#define COL_BORDER     0x39E7U  /* Slate border */
#define COL_WHITE      0xFFFFU
#define COL_GRAY       0xBDF7U
#define COL_GREEN      0x07E0U
#define COL_DARK_GREEN 0x0320U
#define COL_RED        0xF800U
#define COL_DARK_RED   0x7800U
#define COL_AMBER      0xFD20U
#define COL_CYAN       0x07FFU
#define COL_BTN_BG     0x2147U
#define COL_BTN_ACTIVE 0x0410U

void ui_init(uint16_t *framebuffer);
void ui_fill_rect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);
void ui_draw_rect(uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint16_t color);
void ui_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1, uint16_t color);
void ui_draw_char(uint16_t x, uint16_t y, char c, uint16_t fg, uint16_t bg, uint8_t scale);
void ui_draw_text(uint16_t x, uint16_t y, const char *s, uint16_t fg, uint16_t bg, uint8_t scale);
void ui_flush(void);

#endif /* UI_GFX_H */
