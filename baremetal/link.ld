ENTRY(_start)

SECTIONS
{
    . = 0x80000000;

    .text :
    {
        KEEP(*(.text.init))
        *(.text*)
    }

    /*
     * Data starts at a fixed 64 KiB boundary so that its addresses (and therefore the
     * D$ set mapping and conflict misses) do not move when the code size changes between
     * configurations (B0 / X2 / X2-opt / X3 / X4). The code must stay below 64 KiB.
     */
    ASSERT(. <= 0x80010000, "code larger than 64 KiB: data would no longer start at a fixed address")
    . = 0x80010000;

    .rodata :
    {
        *(.rodata*)
    }

    . = ALIGN(16);

    .data :
    {
        *(.data*)
        *(.sdata*)
    }

    /* .bss also starts at a fixed (64 KiB-aligned) address independent of .rodata/.data size jitter */
    . = ALIGN(0x10000);

    .bss :
    {
        *(.bss*)
        *(.sbss*)
        *(COMMON)
    }

    /*
     * HTIF communication area.
     */
    . = ALIGN(64);

    .tohost :
    {
        KEEP(*(.tohost))
    }

    /*
     * Stack is deliberately placed AFTER all program/model data.
     *
     * 64 KiB is more than enough for the current bare-metal
     * verification and benchmark programs.
     */
    . = ALIGN(16);

    _stack_bottom = .;

    . += 0x10000;

    _stack_top = .;
}
