"""Run a Cortex-M4F image with the flash and RAM sizes of the nRF52840."""

import re
import subprocess
from pathlib import Path

from elftools.elf.elffile import ELFFile
from unicorn import (
    UC_ARCH_ARM,
    UC_HOOK_CODE,
    UC_HOOK_MEM_READ,
    UC_HOOK_MEM_WRITE,
    UC_MODE_MCLASS,
    UC_MODE_THUMB,
    Uc,
)
from unicorn.arm_const import UC_ARM_REG_PC, UC_ARM_REG_SP, UC_CPU_ARM_CORTEX_M4

RAM = 0x20000000
RAM_SIZE = 256 * 1024
PAINT = bytes.fromhex("e15ac3a5")


def packed_instructions(path: Path) -> dict[int, str]:
    """Only count packed instructions in CMSIS-NN functions as evidence of its DSP path."""
    listing = subprocess.check_output(["arm-none-eabi-objdump", "-d", "--no-show-raw-insn", path], text=True)
    function = ""
    instructions = {}
    for line in listing.splitlines():
        if match := re.match(r"^[0-9a-f]+ <(.+)>:$", line):
            function = match[1]
        elif function.startswith("arm_") and (
            match := re.match(r"^\s*([0-9a-f]+):\s+(smladx?|sxtb16|sxtab16|pkhbt|pkhtb|sadd16)\s", line)
        ):
            instructions[int(match[1], 16)] = match[2]
    return instructions


def run(path: Path, profile: bool) -> str:
    cpu = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS, cpu=UC_CPU_ARM_CORTEX_M4)
    cpu.mem_map(0, 1024 * 1024)
    cpu.mem_map(RAM, RAM_SIZE)
    cpu.mem_map(0xE0000000, 1024 * 1024)  # System control registers for startup.
    cpu.mem_write(RAM, PAINT * (RAM_SIZE // 4))
    with path.open("rb") as file:
        elf = ELFFile(file)
        table = elf.get_section_by_name(".symtab")
        symbols = {symbol.name: symbol["st_value"] for symbol in table.iter_symbols()}
        output_size = table.get_symbol_by_name("BENCH_OUTPUT")[0]["st_size"]
        for segment in elf.iter_segments():
            if segment["p_type"] == "PT_LOAD" and segment["p_filesz"]:
                cpu.mem_write(segment["p_paddr"], segment.data())

    status = 0

    def stop(cpu, access, address, size, value, user):
        nonlocal status
        if value:  # Ignore the startup code that clears the static data.
            status = value
            cpu.emu_stop()

    address = symbols["BENCH_STATUS"]
    cpu.hook_add(UC_HOOK_MEM_WRITE, stop, begin=address, end=address)
    if profile:
        instructions = 0
        packed = packed_instructions(path)
        executed = set()

        def instruction(cpu, address, size, user):
            nonlocal instructions
            instructions += 1
            if address in packed:
                executed.add(packed[address])

        def read_count(cpu, access, address, size, value, user):
            cpu.mem_write(address, instructions.to_bytes(4, "little"))

        address = symbols["BENCH_COUNT"]
        cpu.hook_add(UC_HOOK_CODE, instruction)
        cpu.hook_add(UC_HOOK_MEM_READ, read_count, begin=address, end=address)

    top = int.from_bytes(cpu.mem_read(0, 4), "little")
    reset = int.from_bytes(cpu.mem_read(4, 4), "little")
    cpu.reg_write(UC_ARM_REG_SP, top)
    cpu.emu_start(reset, 0xFFFFFFFF, timeout=180_000_000)
    text = bytes(cpu.mem_read(symbols["BENCH_OUTPUT"], output_size)).partition(b"\0")[0].decode()
    print(text, end="")
    if status != 1:
        raise SystemExit(f"Firmware status {status} at address {cpu.reg_read(UC_ARM_REG_PC):#x}")
    if profile:
        if not executed:
            raise SystemExit("No packed DSP instruction ran in CMSIS-NN")
        print("CMSIS-NN DSP instructions", *sorted(executed))
    bottom = symbols["__sheap"]
    stack = cpu.mem_read(bottom, top - bottom)
    lowest = next((i for i in range(0, len(stack), 4) if stack[i : i + 4] != PAINT), len(stack))
    if lowest == 0:
        raise SystemExit("Stack reached static data")
    print(f"stack_high_water_bytes={len(stack) - lowest}")
    return text
