#!/bin/bash
# Compile bouncer_firmware and upload it to the Teensy 4.1 from the Pi.
#   ./upload_firmware.sh          compile + upload (48 V must be OFF)
#   ./upload_firmware.sh check    compile only
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
CLI=$(command -v arduino-cli || echo "$HOME/.local/bin/arduino-cli")
"$CLI" compile -b teensy:avr:teensy41 --output-dir "$OUT" bouncer_firmware > "$OUT/log" 2>&1 || { cat "$OUT/log"; echo "COMPILE FAILED, nothing uploaded."; exit 1; }
echo "Compiled OK."
[ "${1:-}" = check ] && exit 0
if [ -e /dev/ttyACM0 ] && fuser -s /dev/ttyACM0; then
  echo "Another program is using the Teensy. Close it first (balance.py?)."; exit 1
fi
read -rp "Is the 48 V OFF? Type y to upload: " a
[ "$a" = y ] || { echo "Nothing uploaded."; exit 1; }
timeout 30 teensy_loader_cli --mcu=TEENSY41 -s -w -v "$OUT/bouncer_firmware.ino.hex" || { echo "UPLOAD FAILED. Press the white button on the Teensy and try again."; exit 1; }
for _ in $(seq 20); do [ -w /dev/ttyACM0 ] && break; sleep 0.5; done
python3 - <<'P'
import serial, time
s = serial.Serial('/dev/ttyACM0', 115200, timeout=1); time.sleep(0.3); s.reset_input_buffer()
s.write(b'?\n'); r = s.readline().decode().strip()
print("Teensy answers:", r) if r.startswith("A ") else exit("Uploaded, but the Teensy does not answer.")
P
