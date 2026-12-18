#!/usr/bin/env bash
set -euo pipefail

# Build, sign (Header v2.3 with -align for 0x400 vector offset on Rev B / v2.24+),
# and flash FSBL + ECG Application to STM32N6570-DK MX66UW1G45G Octo-SPI NOR flash.
#
# Portable environment overrides:
#   CUBEPROG_DIR=/path/to/STM32CubeProgrammer/bin
#   STEDGEAI_DIR=/path/to/STEdgeAI/4.1
#   GCC_PATH=/path/to/arm-gnu/bin
#
# Usage (board must be in DEV mode: BOOT0=L, BOOT1=H, then press NRST):
#   ./flash.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STEDGEAI_DIR="${STEDGEAI_DIR:-/opt/ST/STEdgeAI/4.1}"
CUBEPROG_DIR="${CUBEPROG_DIR:-/usr/local/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin}"
SIGN_TOOL="${CUBEPROG_DIR}/STM32_SigningTool_CLI"
PROG_CLI="${CUBEPROG_DIR}/STM32_Programmer_CLI"
EL_PATH="${CUBEPROG_DIR}/ExternalLoader/MX66UW1G45G_STM32N6570-DK.stldr"

cd "${SCRIPT_DIR}"
make STEDGEAI_DIR="${STEDGEAI_DIR}" -j4

rm -f build/fsbl-trusted.bin build/ecg_app-trusted.bin
"${SIGN_TOOL}" -bin build/fsbl.bin    -nk -of 0x80000000 -t fsbl -o build/fsbl-trusted.bin    -hv 2.3 -align
"${SIGN_TOOL}" -bin build/ecg_app.bin -nk -of 0x80000000 -t fsbl -o build/ecg_app-trusted.bin -hv 2.3 -align

"${PROG_CLI}" -c port=SWD mode=HOTPLUG ap=1 -hardRst -el "${EL_PATH}" \
  -d build/fsbl-trusted.bin    0x70000000 -v \
  -d build/ecg_app-trusted.bin 0x70100000 -v

echo
echo "Flash complete! Now set BOOT0=L (left), BOOT1=L (left), and press NRST to boot."
