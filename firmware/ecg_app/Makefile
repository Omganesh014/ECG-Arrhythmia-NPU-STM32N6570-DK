# Makefile for ECG Arrhythmia Monitor on STM32N6570-DK (FSBL + Secure App)
# Override tool paths cleanly for portability across workstations / CI:
#   make STEDGEAI_DIR=/path/to/STEdgeAI/4.1 GCC_PATH=/path/to/arm-gnu/bin
STEDGEAI_DIR ?= /opt/ST/STEdgeAI/4.1
CUBEIDE_GNU_TOOLS ?= /opt/st/stm32cubeide_1.19.0/plugins/com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.13.3.rel1.linux64_1.0.0.202410170706/tools/bin
GCC_PATH ?= $(if $(wildcard $(CUBEIDE_GNU_TOOLS)/arm-none-eabi-gcc),$(CUBEIDE_GNU_TOOLS),)
CC := $(if $(GCC_PATH),$(GCC_PATH)/arm-none-eabi-gcc,arm-none-eabi-gcc)
AS := $(if $(GCC_PATH),$(GCC_PATH)/arm-none-eabi-gcc,arm-none-eabi-gcc) -x assembler-with-cpp
CP := $(if $(GCC_PATH),$(GCC_PATH)/arm-none-eabi-objcopy,arm-none-eabi-objcopy)
SZ := $(if $(GCC_PATH),$(GCC_PATH)/arm-none-eabi-size,arm-none-eabi-size)

BUILD := build
CPU := -mcpu=cortex-m55 -mcmse -mthumb -mfpu=auto -mfloat-abi=hard
COMMON_FLAGS := $(CPU) -std=c11 -Os -g3 -MMD -MP -fdata-sections -ffunction-sections -Wall -Wno-unused-parameter

# ---------------- FSBL ----------------
FSBL_DEFS := -DSTM32 -DSTM32N6 -DSTM32N6xx -DSTM32N657xx -DUSE_HAL_DRIVER -DUSE_FULL_LL_DRIVER -DNO_OTP_FUSE -DSTM32N6570_DK_REV=STM32N6570_DK_A01
FSBL_INC := \
  -IFSBL/Inc \
  -IDrivers/STM32N6xx_HAL_Driver/Inc \
  -IDrivers/CMSIS/Core/Include \
  -IDrivers/CMSIS/Device/ST/STM32N6xx/Include \
  -IMiddlewares/ST/STM32_ExtMem_Manager \
  -IMiddlewares/ST/STM32_ExtMem_Manager/boot

FSBL_SRCS := \
  FSBL/Src/main.c \
  FSBL/Src/extmem.c \
  FSBL/Src/stm32n6xx_hal_msp.c \
  FSBL/Src/stm32n6xx_it.c \
  FSBL/sysmem.c \
  Drivers/CMSIS/Device/ST/STM32N6xx/Source/Templates/system_stm32n6xx_fsbl.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_cortex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_dma.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_exti.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_gpio.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_pwr.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_pwr_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rcc.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rcc_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_xspi.c \
  Middlewares/ST/STM32_ExtMem_Manager/stm32_extmem.c \
  Middlewares/ST/STM32_ExtMem_Manager/boot/stm32_boot_xip.c \
  Middlewares/ST/STM32_ExtMem_Manager/nor_sfdp/stm32_sfdp_driver.c \
  Middlewares/ST/STM32_ExtMem_Manager/nor_sfdp/stm32_sfdp_data.c \
  Middlewares/ST/STM32_ExtMem_Manager/sal/stm32_sal_xspi.c

FSBL_ASM := FSBL/startup_stm32n657x0hxq.s
FSBL_OBJS := $(patsubst %.c,$(BUILD)/fsbl/%.o,$(FSBL_SRCS)) $(BUILD)/fsbl/startup.o

# ---------------- APP ----------------
APP_DEFS := \
  -DSTM32 -DSTM32N6 -DSTM32N6xx -DSTM32N657xx \
  -DUSE_HAL_DRIVER -DUSE_FULL_LL_DRIVER -DUSE_STM32N6570_DK \
  -DSTM32N6570_DK_REV=STM32N6570_DK_C01 \
  -DUSER_VECT_TAB_ADDRESS -DVECT_TAB_BASE_ADDRESS=0x70100000U -DVECT_TAB_OFFSET=0x00000400U \
  -DLL_ATON_PLATFORM=LL_ATON_PLAT_STM32N6 \
  -DLL_ATON_OSAL=LL_ATON_OSAL_BARE_METAL \
  -DLL_ATON_RT_MODE=LL_ATON_RT_POLLING \
  -DLL_ATON_DBG_BUFFER_INFO_EXCLUDED=1

APP_INC := \
  -IApp/Inc \
  -IDrivers/STM32N6xx_HAL_Driver/Inc \
  -IDrivers/CMSIS/Core/Include \
  -IDrivers/CMSIS/Device/ST/STM32N6xx/Include \
  -IDrivers/BSP/STM32N6570-DK \
  -IDrivers/BSP/Components/Common \
  -IDrivers/BSP/Components/aps256xx \
  -IDrivers/BSP/Components/rk050hr18 \
  -IDrivers/BSP/Components/gt911 \
  -IMiddlewares/ST/AI/Inc \
  -IMiddlewares/ST/AI/Npu/ll_aton \
  -IMiddlewares/ST/AI/Npu/Devices/STM32N6xx

APP_SRCS := \
  App/Src/main.c \
  App/Src/ecg_dsp.c \
  App/Src/ui_gfx.c \
  App/Src/network.c \
  App/Src/stm32n6xx_it.c \
  App/sysmem.c \
  Drivers/CMSIS/Device/ST/STM32N6xx/Source/Templates/system_stm32n6xx_s.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_cacheaxi.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_cortex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_crc.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_crc_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_dma.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_dma2d.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_exti.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_gpio.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_i2c.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_i2c_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_ltdc.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_ltdc_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_pwr.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_pwr_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rcc.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rcc_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rif.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rtc.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_rtc_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_uart.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_uart_ex.c \
  Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_xspi.c \
  Drivers/BSP/STM32N6570-DK/stm32n6570_discovery.c \
  Drivers/BSP/STM32N6570-DK/stm32n6570_discovery_bus.c \
  Drivers/BSP/STM32N6570-DK/stm32n6570_discovery_lcd.c \
  Drivers/BSP/STM32N6570-DK/stm32n6570_discovery_ts.c \
  Drivers/BSP/STM32N6570-DK/stm32n6570_discovery_xspi.c \
  Drivers/BSP/Components/aps256xx/aps256xx.c \
  Drivers/BSP/Components/gt911/gt911.c \
  Drivers/BSP/Components/gt911/gt911_reg.c \
  Middlewares/ST/AI/Npu/Devices/STM32N6xx/mcu_cache.c \
  Middlewares/ST/AI/Npu/Devices/STM32N6xx/npu_cache.c \
  Middlewares/ST/AI/Npu/ll_aton/ecloader.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_cipher.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_dbgtrc.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_debug.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_lib.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_lib_sw_operators.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_rt_main.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_runtime.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_aton_util.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_sw_float.c \
  Middlewares/ST/AI/Npu/ll_aton/ll_sw_integer.c

APP_ASM := App/startup_stm32n657x0hxq.s
APP_OBJS := $(patsubst %.c,$(BUILD)/app/%.o,$(APP_SRCS)) $(BUILD)/app/startup.o

.PHONY: all clean
all: $(BUILD)/fsbl.bin $(BUILD)/ecg_app.bin

$(BUILD)/fsbl/%.o: %.c Makefile
	@mkdir -p $(dir $@)
	$(CC) $(COMMON_FLAGS) $(FSBL_DEFS) $(FSBL_INC) -c $< -o $@

$(BUILD)/fsbl/startup.o: $(FSBL_ASM)
	@mkdir -p $(dir $@)
	$(AS) $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/fsbl.elf: $(FSBL_OBJS) FSBL/STM32N657X0HXQ_RAM.ld
	$(CC) $(CPU) -specs=nano.specs -TFSBL/STM32N657X0HXQ_RAM.ld -Wl,--gc-sections -Wl,-Map=$(BUILD)/fsbl.map $(FSBL_OBJS) -lc -lm -lnosys -o $@
	$(SZ) $@

$(BUILD)/fsbl.bin: $(BUILD)/fsbl.elf
	$(CP) -O binary -S $< $@

$(BUILD)/app/%.o: %.c Makefile
	@mkdir -p $(dir $@)
	$(CC) $(COMMON_FLAGS) $(APP_DEFS) $(APP_INC) -c $< -o $@

$(BUILD)/app/startup.o: $(APP_ASM)
	@mkdir -p $(dir $@)
	$(AS) $(COMMON_FLAGS) -c $< -o $@

$(BUILD)/ecg_app.elf: $(APP_OBJS) App/STM32N657X0HXQ_FLASH.ld
	$(CC) $(CPU) -specs=nano.specs -TApp/STM32N657X0HXQ_FLASH.ld -L$(STEDGEAI_DIR)/Middlewares/ST/AI/Lib/GCC/ARMCortexM55 -Wl,--gc-sections -Wl,--print-memory-usage -u _printf_float -Wl,-Map=$(BUILD)/ecg_app.map $(APP_OBJS) -l:NetworkRuntime1210_CM55_GCC.a -lc -lm -lnosys -o $@
	$(SZ) $@

$(BUILD)/ecg_app.bin: $(BUILD)/ecg_app.elf
	$(CP) -O binary -S $< $@

clean:
	rm -rf $(BUILD)

-include $(FSBL_OBJS:.o=.d) $(APP_OBJS:.o=.d)
