.globl _start
_start:
    li s0, 0x30000
    li t0, 0x1ff8
    add s1, s0, t0
    addi s2, s1, -8
    li t0, 109 * 8
    add s3, s0, t0
    ld t0, 0(s2)
    bnez t0, fail
    li t0, 1
    sd t0, 0(s1)
    ld s4, 0(s2)
    ld s5, 0(s3)
    beqz s4, fail
    beqz s5, fail
    li t0, 40
1:  addi t0, t0, -1
    bnez t0, 1b
    ld t1, 0(s2)
    bne t1, s4, fail
    ld t1, 0(s3)
    bne t1, s5, fail
    li t0, 1
    sd t0, 0(s1)
    ld t1, 0(s2)
    bgeu s4, t1, fail
    ld t2, 0(s3)
    bgeu s5, t2, fail
    rdcycle t3
    bltu t3, t1, fail
    li a0, 0
    j finish
fail:
    li a0, 1
finish:
    li t0, 0x83ffffc0
    li t1, 0xcafe0001
    sd t1, 0(t0)
    sd a0, 8(t0)
    fence w,w
    li t1, 0xdead0001
    sd t1, 16(t0)
2:  j 2b
