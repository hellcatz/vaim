/* SPDX-License-Identifier: MIT */
/* Copyright (C) 2026 hellcatz */
/* Startup CPU check for x86_64.
 *
 * This file is compiled for the x86-64 baseline. It must not use AVX,
 * BMI, FMA, LZCNT, or MOVBE: an older CPU has to run it. The constructor
 * priority is the earliest allowed for user code, so it runs before C++
 * static constructors in the objects built for x86-64-v3.
 *
 * vaim_cpu_check is also called from Rust. That reference keeps this
 * object in the link. Without it the linker drops an archive member that
 * nothing else calls, and the constructor goes with it.
 */

#include <stdio.h>
#include <stdlib.h>

#if defined(VAIM_CPU_LEVEL_V3) || defined(VAIM_NEED_AVX2) || defined(VAIM_NEED_BMI2) || defined(VAIM_NEED_AVX512)

static void cpuid_regs(unsigned leaf, unsigned sub,
                        unsigned *a, unsigned *b, unsigned *c, unsigned *d)
{
    __asm__ volatile("cpuid"
                     : "=a"(*a), "=b"(*b), "=c"(*c), "=d"(*d)
                     : "a"(leaf), "c"(sub));
}

static unsigned max_leaf(unsigned query)
{
    unsigned a, b, c, d;
    cpuid_regs(query, 0, &a, &b, &c, &d);
    return a;
}

static int reg_bit(unsigned leaf, unsigned sub, int reg, unsigned bit)
{
    unsigned a, b, c, d, value;
    if (max_leaf(leaf & 0x80000000u) < leaf) {
        return 0;
    }
    cpuid_regs(leaf, sub, &a, &b, &c, &d);
    value = a;
    if (reg == 1) {
        value = b;
    } else if (reg == 2) {
        value = c;
    } else if (reg == 3) {
        value = d;
    }
    return (value & (1u << bit)) != 0;
}

static void fail(const char *text)
{
    fprintf(stderr, "%s\n", text);
    fflush(stderr);
    _Exit(1);
}

#if defined(VAIM_CPU_LEVEL_V3) || defined(VAIM_NEED_AVX2)
/* OSXSAVE plus XCR0 XMM and YMM. xgetbv is illegal when OSXSAVE is clear. */
static int os_ymm(void)
{
    unsigned eax, edx;
    if (!reg_bit(1, 0, 2, 27)) {
        return 0;
    }
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (eax & 0x6u) == 0x6u;
}
#endif

#if defined(VAIM_CPU_LEVEL_V3)

static int v3_ok(void)
{
    /* FMA, MOVBE, and AVX are leaf 1. AVX2, BMI1, and BMI2 are leaf 7.
     * LZCNT is the extended ABM bit. */
    if (!reg_bit(1, 0, 2, 12) || !reg_bit(1, 0, 2, 22) || !reg_bit(1, 0, 2, 28)) {
        return 0;
    }
    if (!os_ymm()) {
        return 0;
    }
    if (!reg_bit(7, 0, 1, 3) || !reg_bit(7, 0, 1, 5) || !reg_bit(7, 0, 1, 8)) {
        return 0;
    }
    if (!reg_bit(0x80000001u, 0, 2, 5)) {
        return 0;
    }
    return 1;
}

void vaim_cpu_check(void)
{
    if (!v3_ok()) {
        fail("This build needs an x86-64-v3 CPU (AVX2, BMI1, BMI2, FMA, LZCNT, MOVBE, and OS YMM support). An older CPU needs a build from source.");
    }
}

#else

static void add_name(char *buf, size_t cap, size_t *used, const char *name)
{
    size_t len = 0;
    size_t extra;
    size_t i;
    while (name[len] != '\0') {
        len++;
    }
    extra = (*used == 0) ? len : len + 2;
    if (*used + extra + 1 >= cap) {
        return;
    }
    if (*used != 0) {
        buf[(*used)++] = ',';
        buf[(*used)++] = ' ';
    }
    for (i = 0; i < len; i++) {
        buf[(*used)++] = name[i];
    }
    buf[*used] = '\0';
}

#if defined(VAIM_NEED_AVX512)
static int os_avx512(void)
{
    unsigned eax, edx;
    if (!reg_bit(1, 0, 2, 27)) {
        return 0;
    }
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    /* XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM. */
    return (eax & 0xe6u) == 0xe6u;
}
#endif

void vaim_cpu_check(void)
{
    char missing[160];
    size_t used = 0;
    missing[0] = '\0';
#if defined(VAIM_NEED_AVX2)
    if (!reg_bit(7, 0, 1, 5)) {
        add_name(missing, sizeof missing, &used, "AVX2");
    }
#endif
#if defined(VAIM_NEED_BMI2)
    if (!reg_bit(7, 0, 1, 8)) {
        add_name(missing, sizeof missing, &used, "BMI2");
    }
#endif
#if defined(VAIM_NEED_AVX512)
    if (!reg_bit(7, 0, 1, 16) || !os_avx512()) {
        add_name(missing, sizeof missing, &used, "AVX-512");
    }
#endif
#if defined(VAIM_NEED_AVX2)
    if (!os_ymm()) {
        add_name(missing, sizeof missing, &used, "OS YMM support");
    }
#endif
    if (used != 0) {
        char text[256];
        snprintf(text, sizeof text,
                 "This build needs CPU features this machine does not have: %s. An older CPU needs a build from source.",
                 missing);
        fail(text);
    }
}

#endif

#endif

#if !defined(VAIM_CPU_LEVEL_V3) && !defined(VAIM_NEED_AVX2) && !defined(VAIM_NEED_BMI2) && !defined(VAIM_NEED_AVX512)
void vaim_cpu_check(void)
{
}
#endif

#if defined(__x86_64__)
static void vaim_cpu_check_startup(void) __attribute__((constructor(101)));

static void vaim_cpu_check_startup(void)
{
    vaim_cpu_check();
}
#endif
