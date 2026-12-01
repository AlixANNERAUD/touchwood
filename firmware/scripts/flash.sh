#!/usr/bin/env bash
# Cargo runner: `cargo run --release -p <crate>` lands here with the ELF path.
# Converts it to a raw binary and flashes it through the Arduino bootloader with bossac.
# Linux only: it finds the boards in /sys/class/tty.
#
# Choose the board (when more than one board is plugged in, one of these is necessary):
#   BOARD    chip identifier of the board, or a unique part of it, as the touchwood firmware
#            shows it in /dev/serial/by-id/ (for example BOARD=13623e9c)
#   PORT     serial port of the board: /dev/ttyACMx or a /dev/serial/by-id/ path
# With neither, the script uses the only board plugged in, and stops if there are several.
# `scripts/flash.sh --list` lists the boards.
#
# Other environment variables:
#   BOSSAC   Arduino fork of bossac           (default: bossac on PATH)
#   OBJCOPY  objcopy that understands ARM ELF (default: rust-objcopy, llvm-objcopy or arm-none-eabi-objcopy)
set -euo pipefail

BOOTLOADER="2341:005a" # Arduino Nano 33 BLE bootloader (USB vendor:product)

# One line per USB serial port of a known board: "<tty> <vendor:product> <serial> <product name>".
# 2341 = Arduino (core sketches and bootloader), 1209:0001 = touchwood firmware.
boards() {
  local tty usb id serial
  for tty in /sys/class/tty/ttyACM*; do
    [[ -e "$tty/device" ]] || continue
    usb=$(readlink -f "$tty/device/..")
    [[ -r "$usb/idVendor" ]] || continue
    id="$(cat "$usb/idVendor"):$(cat "$usb/idProduct")"
    case "$id" in
      2341:* | 1209:0001)
        serial=$(cat "$usb/serial" 2>/dev/null || true)
        echo "/dev/$(basename "$tty") $id ${serial:--} $(cat "$usb/product" 2>/dev/null || echo -)"
        ;;
    esac
  done
}

bootloaders() { boards | awk -v id="$BOOTLOADER" '$2 == id { print $1 }'; }

# Number of non-empty lines (0 for an empty string).
count() { grep -c . <<<"$1" || true; }

# USB device directory of a tty: it identifies the physical USB port, not the tty number.
usb_device() { readlink -f "/sys/class/tty/$(basename "$1")/device/.." 2>/dev/null || true; }

if [[ "${1:-}" == "--list" ]]; then
  echo "port          usb id     serial number (touchwood: chip identifier)   product"
  boards | awk '{ printf "%-13s %-10s %-44s", $1, $2, $3; for (i = 4; i <= NF; i++) printf " %s", $i; print "" }'
  exit 0
fi

elf="${1:?usage: flash.sh <elf> | flash.sh --list}"
bin="${elf}.bin"
bossac="${BOSSAC:-bossac}"

if [[ -z "${OBJCOPY:-}" ]]; then
  for candidate in rust-objcopy llvm-objcopy arm-none-eabi-objcopy; do
    if command -v "$candidate" >/dev/null; then OBJCOPY="$candidate"; break; fi
  done
fi
"${OBJCOPY:?no objcopy found, install cargo-binutils or binutils-arm-none-eabi}" -O binary "$elf" "$bin"
echo "image: $bin ($(stat -c %s "$bin") bytes)"

# Find the port of the board to flash.
list=$(boards)
if [[ -z "$list" ]]; then
  echo "No board found. Plug in a board, or double-tap reset (the LED pulses) if it does not respond." >&2
  exit 1
fi
if [[ -n "${PORT:-}" ]]; then
  port=$(readlink -f "$PORT")
  if ! awk '{ print $1 }' <<<"$list" | grep -Fqx "$port"; then
    echo "PORT=$PORT is not a known board. Boards:" >&2
    echo "$list" >&2
    exit 1
  fi
elif [[ -n "${BOARD:-}" ]]; then
  if [[ ! "$BOARD" =~ ^[0-9a-fA-F]+$ ]]; then
    echo "BOARD=$BOARD must be hexadecimal (a chip identifier or a part of it)" >&2
    exit 1
  fi
  matches=$(awk -v b="${BOARD,,}" 'index(tolower($3), b) { print $1 }' <<<"$list")
  if [[ $(count "$matches") -ne 1 ]]; then
    echo "BOARD=$BOARD must match exactly one board. Boards:" >&2
    echo "$list" >&2
    exit 1
  fi
  port=$matches
else
  if [[ $(count "$list") -ne 1 ]]; then
    echo "Found $(count "$list") boards. Set BOARD=<chip identifier> or PORT=<port>. Boards:" >&2
    echo "$list" >&2
    exit 1
  fi
  port=$(awk '{ print $1 }' <<<"$list")
fi

# Open the port at 1200 baud and close it ("1200 baud touch"): both the Arduino core and our
# firmware then reboot into the bootloader. Python opens the port without waiting for the
# carrier signal; `stty` can block forever on some Linux systems, so it only runs as a fallback,
# with a time limit.
touch_1200() {
  if command -v python3 >/dev/null; then
    python3 - "$1" <<'EOF' || true
import os, sys, termios
fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
attributes = termios.tcgetattr(fd)
attributes[2] |= termios.CLOCAL | termios.HUPCL
attributes[4] = attributes[5] = termios.B1200
termios.tcsetattr(fd, termios.TCSANOW, attributes)
os.close(fd)
EOF
  else
    timeout 5 stty -F "$1" 1200 || true
  fi
}

device=$(usb_device "$port")
if grep -Fqx "$port" <<<"$(bootloaders)"; then
  boot=$port # already in the bootloader (for example after a double-tap on reset)
else
  if [[ -n "$(bootloaders)" ]]; then
    echo "Another board is already in its bootloader: $(bootloaders | xargs). Reset it or unplug it first." >&2
    exit 1
  fi
  boot=""
  for _ in 1 2 3; do
    # Touch again only if the same USB device is still on this port: after a reset, the tty
    # number can go to another board.
    if [[ ! -e "$port" || "$(usb_device "$port")" != "$device" ]]; then
      sleep 0.25
    else
      touch_1200 "$port"
    fi
    for _ in $(seq 1 40); do
      boot=$(bootloaders)
      [[ -n "$boot" ]] && break 2
      sleep 0.25
    done
  done
  if [[ -z "$boot" ]]; then
    echo "$port did not enter the bootloader. Double-tap reset (the LED pulses), then run again." >&2
    exit 1
  fi
  sleep 0.5 # let the bootloader port settle
fi
# Exactly one board must be in its bootloader, so that bossac cannot flash another board.
boot=$(bootloaders)
if [[ $(count "$boot") -ne 1 ]]; then
  echo "Expected one board in its bootloader, found: $(xargs <<<"$boot"). Flash one board at a time." >&2
  exit 1
fi
# The bootloader must be on the same physical USB port as the chosen board (the sysfs USB
# device keeps its name across the reset), so that a board reset by hand is never flashed.
if [[ "$(usb_device "$boot")" != "$device" ]]; then
  echo "The board in its bootloader ($boot) is not on the USB port of $port. Nothing flashed." >&2
  exit 1
fi
echo "bootloader: $boot (board on $port)"

"$bossac" -d --port="$(basename "$boot")" -U -i -e -w "$bin" -R
