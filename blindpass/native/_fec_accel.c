/*
 * fec_accel.c — High-throughput C99 DSP & Concatenated Space FEC Accelerator
 *
 * Implements:
 *   1. Exact float32 Soft-Decision K=7, r=1/2 Viterbi Decoder (arbitrary signed
 *      polynomials e.g. CCSDS [79,-109], NASA-DSN [-109,79], U482C [109,79],
 *      both streaming and CC_TERMINATED block modes, periodic metric normalization).
 *   2. CCSDS 255-bit Additive Scrambler / Derandomizer (h(x) = x^8 + x^7 + x^5 + x^3 + 1).
 *   3. Exact CCSDS Reed-Solomon RS(255,223) Decoder over GF(2^8) (poly 0x187, FCR=112,
 *      PRIM=11, NROOTS=32) supporting both Conventional and Dual (Berlekamp) bases,
 *      arbitrary shortened block padding (pad = 0..222), arbitrary interleaving depth I,
 *      strict phantom-pad-location rejection, and explicit post-correction 32-root
 *      zero-syndrome mathematical verification.
 *   4. Extended Golay(24,12) Algebraic Syndrome Decoder (for GomSpace U482C headers).
 *   5. Cubic-Farrow Complex Gardner Symbol Synchronizer + 2nd-Order BPSK/QPSK Costas Loop.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * 1. Soft-Decision K=7, r=1/2 Viterbi Decoder
 * ========================================================================== */

static inline int parity7(int x) {
    x ^= (x >> 4);
    x ^= (x >> 2);
    x ^= (x >> 1);
    return x & 1;
}

float viterbi_k7_soft(
    const float* soft_syms,
    int n_bits,
    int p0,
    int p1,
    int start_state,
    int end_state,
    uint8_t* out_bits
) {
    if (n_bits <= 0 || !soft_syms || !out_bits) {
        return -1e30f;
    }

    int abs_p0 = p0 < 0 ? -p0 : p0;
    int abs_p1 = p1 < 0 ? -p1 : p1;
    int inv_p0 = p0 < 0 ? 1 : 0;
    int inv_p1 = p1 < 0 ? 1 : 0;

    /* Precompute antipodal expected symbols (+1.0f for bit 1, -1.0f for bit 0)
     * for all 128 7-bit shift-register values reg = (prev_state << 1) | u */
    float exp0[128];
    float exp1[128];
    for (int reg = 0; reg < 128; ++reg) {
        int c0 = inv_p0 ^ parity7(reg & abs_p0);
        int c1 = inv_p1 ^ parity7(reg & abs_p1);
        exp0[reg] = c0 ? 1.0f : -1.0f;
        exp1[reg] = c1 ? 1.0f : -1.0f;
    }

    /* Allocate 1 byte per state per step for clean, fast traceback (64 * n_bits bytes).
     * Even for 1,000,000 bits, 64 MB is trivial and cache-sequential! */
    uint8_t* decisions = (uint8_t*)malloc((size_t)n_bits * 64u);
    if (!decisions) {
        return -1e30f;
    }

    float m_old[64];
    float m_new[64];
    if (start_state >= 0 && start_state < 64) {
        for (int s = 0; s < 64; ++s) m_old[s] = -1e12f;
        m_old[start_state] = 0.0f;
    } else {
        for (int s = 0; s < 64; ++s) m_old[s] = 0.0f;
    }

    double total_norm = 0.0;

    for (int t = 0; t < n_bits; ++t) {
        float s0 = soft_syms[2 * t];
        float s1 = soft_syms[2 * t + 1];
        uint8_t* dec_t = decisions + ((size_t)t << 6);

        for (int next_s = 0; next_s < 64; ++next_s) {
            int prev0 = next_s >> 1;
            int prev1 = prev0 | 32;
            int reg0 = next_s;
            int reg1 = next_s | 64;

            float cand0 = m_old[prev0] + (s0 * exp0[reg0] + s1 * exp1[reg0]);
            float cand1 = m_old[prev1] + (s0 * exp0[reg1] + s1 * exp1[reg1]);

            if (cand1 > cand0) {
                m_new[next_s] = cand1;
                dec_t[next_s] = 1;
            } else {
                m_new[next_s] = cand0;
                dec_t[next_s] = 0;
            }
        }

        if ((t & 63) == 63) {
            float ref = m_new[0];
            for (int s = 1; s < 64; ++s) {
                if (m_new[s] > ref) ref = m_new[s];
            }
            for (int s = 0; s < 64; ++s) {
                m_old[s] = m_new[s] - ref;
            }
            total_norm += (double)ref;
        } else {
            memcpy(m_old, m_new, sizeof(m_old));
        }
    }

    int best_s = 0;
    if (end_state >= 0 && end_state < 64) {
        best_s = end_state;
    } else {
        float best_v = m_old[0];
        for (int s = 1; s < 64; ++s) {
            if (m_old[s] > best_v) {
                best_v = m_old[s];
                best_s = s;
            }
        }
    }
    float final_metric = (float)(total_norm + (double)m_old[best_s]);

    /* Traceback */
    int cur_s = best_s;
    for (int t = n_bits - 1; t >= 0; --t) {
        out_bits[t] = (uint8_t)(cur_s & 1);
        uint8_t d = decisions[((size_t)t << 6) + cur_s];
        cur_s = (cur_s >> 1) | ((int)d << 5);
    }

    free(decisions);
    return final_metric;
}

/* ==========================================================================
 * 2. CCSDS 255-bit Additive Derandomizer (h(x) = x^8 + x^7 + x^5 + x^3 + 1)
 * ========================================================================== */

void ccsds_descramble_bytes(uint8_t* data, int n_bytes) {
    uint8_t x[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint8_t seq[255];
    memset(seq, 0, sizeof(seq));
    for (int i = 0; i < 255 * 8; ++i) {
        if ((i / 8) < 255) {
            seq[i / 8] |= (uint8_t)((x[1] << 7) >> (i % 8));
        }
        uint8_t fb = (x[8] ^ x[6] ^ x[4] ^ x[1]) & 1;
        for (int k = 1; k < 8; ++k) x[k] = x[k + 1];
        x[8] = fb;
    }
    /* Note: 255 bits = 31.875 bytes, so period in bytes is 255 bytes (2040 bits = 8 * 255)! */
    uint8_t y[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    for (int b = 0; b < n_bytes; ++b) {
        uint8_t mask = 0;
        for (int bit = 0; bit < 8; ++bit) {
            mask = (uint8_t)((mask << 1) | y[1]);
            uint8_t fb = (y[8] ^ y[6] ^ y[4] ^ y[1]) & 1;
            for (int k = 1; k < 8; ++k) y[k] = y[k + 1];
            y[8] = fb;
        }
        data[b] ^= mask;
    }
}

/* ==========================================================================
 * 3. CCSDS Reed-Solomon RS(255,223) Conventional & Dual Basis Decoder
 * ========================================================================== */

static int rs_tables_initialized = 0;
static uint8_t rs_alpha_to[256];
static uint8_t rs_index_of[256];

static const uint8_t TALTAB[256] = {
    0x00, 0x7b, 0xaf, 0xd4, 0x99, 0xe2, 0x36, 0x4d, 0xfa, 0x81, 0x55, 0x2e, 0x63, 0x18,
    0xcc, 0xb7, 0x86, 0xfd, 0x29, 0x52, 0x1f, 0x64, 0xb0, 0xcb, 0x7c, 0x07, 0xd3, 0xa8,
    0xe5, 0x9e, 0x4a, 0x31, 0xec, 0x97, 0x43, 0x38, 0x75, 0x0e, 0xda, 0xa1, 0x16, 0x6d,
    0xb9, 0xc2, 0x8f, 0xf4, 0x20, 0x5b, 0x6a, 0x11, 0xc5, 0xbe, 0xf3, 0x88, 0x5c, 0x27,
    0x90, 0xeb, 0x3f, 0x44, 0x09, 0x72, 0xa6, 0xdd, 0xef, 0x94, 0x40, 0x3b, 0x76, 0x0d,
    0xd9, 0xa2, 0x15, 0x6e, 0xba, 0xc1, 0x8c, 0xf7, 0x23, 0x58, 0x69, 0x12, 0xc6, 0xbd,
    0xf0, 0x8b, 0x5f, 0x24, 0x93, 0xe8, 0x3c, 0x47, 0x0a, 0x71, 0xa5, 0xde, 0x03, 0x78,
    0xac, 0xd7, 0x9a, 0xe1, 0x35, 0x4e, 0xf9, 0x82, 0x56, 0x2d, 0x60, 0x1b, 0xcf, 0xb4,
    0x85, 0xfe, 0x2a, 0x51, 0x1c, 0x67, 0xb3, 0xc8, 0x7f, 0x04, 0xd0, 0xab, 0xe6, 0x9d,
    0x49, 0x32, 0x8d, 0xf6, 0x22, 0x59, 0x14, 0x6f, 0xbb, 0xc0, 0x77, 0x0c, 0xd8, 0xa3,
    0xee, 0x95, 0x41, 0x3a, 0x0b, 0x70, 0xa4, 0xdf, 0x92, 0xe9, 0x3d, 0x46, 0xf1, 0x8a,
    0x5e, 0x25, 0x68, 0x13, 0xc7, 0xbc, 0x61, 0x1a, 0xcf ^ 0x01, 0xb5, 0xf8, 0x83, 0x57, 0x2c,
    0x9b, 0xe0, 0x34, 0x4f, 0x02, 0x79, 0xad, 0xd6, 0xe7, 0x9c, 0x48, 0x33, 0x7e, 0x05,
    0xd1, 0xaa, 0x1d, 0x66, 0xb2, 0xc9, 0x84, 0xff, 0x2b, 0x50, 0x62, 0x19, 0xcd, 0xb6,
    0xfb, 0x80, 0x54, 0x2f, 0x98, 0xe3, 0x37, 0x4c, 0x01, 0x7a, 0xae, 0xd5, 0xe4, 0x9f,
    0x4b, 0x30, 0x7d, 0x06, 0xd2, 0xa9, 0x1e, 0x65, 0xb1, 0xca, 0x87, 0xfc, 0x28, 0x53,
    0x8e, 0xf5, 0x21, 0x5a, 0x17, 0x6c, 0xb8, 0xc3, 0x74, 0x0f, 0xdb, 0xa0, 0xed, 0x96,
    0x42, 0x39, 0x08, 0x73, 0xa7, 0xdc, 0x91, 0xea, 0x3e, 0x45, 0xf2, 0x89, 0x5d, 0x26,
    0x6b, 0x10, 0xc4, 0xbf
};

static uint8_t TAL1TAB[256];

static inline int mod255(int x) {
    while (x >= 255) {
        x -= 255;
        x = (x >> 8) + (x & 255);
    }
    return x;
}

static void init_ccsds_rs_tables(void) {
    if (rs_tables_initialized) return;
    rs_index_of[0] = 255;
    rs_alpha_to[255] = 0;
    int sr = 1;
    for (int i = 0; i < 255; ++i) {
        rs_index_of[sr] = (uint8_t)i;
        rs_alpha_to[i] = (uint8_t)sr;
        sr <<= 1;
        if (sr & 0x100) sr ^= 0x187;
        sr &= 0xFF;
    }
    for (int i = 0; i < 256; ++i) {
        TAL1TAB[TALTAB[i]] = (uint8_t)i;
    }
    rs_tables_initialized = 1;
}

int compute_rs255_223_syndromes(const uint8_t* data, int len, uint8_t* synd_out) {
    init_ccsds_rs_tables();
    if (len < 33 || len > 255) return -1;
    uint8_t s[32];
    for (int i = 0; i < 32; ++i) s[i] = data[0];
    for (int j = 1; j < len; ++j) {
        uint8_t dj = data[j];
        for (int i = 0; i < 32; ++i) {
            if (s[i] == 0) {
                s[i] = dj;
            } else {
                s[i] = dj ^ rs_alpha_to[mod255((int)rs_index_of[s[i]] + (112 + i) * 11)];
            }
        }
    }
    int nonzero = 0;
    for (int i = 0; i < 32; ++i) {
        if (s[i] != 0) nonzero++;
        if (synd_out) synd_out[i] = s[i];
    }
    return nonzero;
}

/*
 * Decodes a single (possibly shortened) RS(255-pad, 223-pad) block of length `len` = 255 - pad.
 * Modifies `block` in-place.
 * Returns >= 0 (number of byte errors corrected, verified with zero post-correction syndrome!)
 * or -1 on uncorrectable block / phantom error in shortened zero prefix.
 */
int decode_rs255_223_single(uint8_t* block, int len, int dual_basis) {
    init_ccsds_rs_tables();
    if (len < 33 || len > 255) return -1;
    int pad = 255 - len;
    const int NROOTS = 32;
    const int NN = 255;
    const int A0 = 255;
    const int FCR = 112;
    const int PRIM = 11;
    const int IPRIM = 116;

    uint8_t data[255];
    if (dual_basis) {
        for (int i = 0; i < len; ++i) data[i] = TAL1TAB[block[i]];
    } else {
        memcpy(data, block, (size_t)len);
    }

    uint8_t s[32];
    for (int i = 0; i < NROOTS; ++i) s[i] = data[0];
    for (int j = 1; j < len; ++j) {
        uint8_t dj = data[j];
        for (int i = 0; i < NROOTS; ++i) {
            if (s[i] == 0) {
                s[i] = dj;
            } else {
                s[i] = dj ^ rs_alpha_to[mod255((int)rs_index_of[s[i]] + (FCR + i) * PRIM)];
            }
        }
    }

    int syn_error = 0;
    for (int i = 0; i < NROOTS; ++i) {
        syn_error |= s[i];
        s[i] = rs_index_of[s[i]];
    }

    if (!syn_error) {
        return 0;
    }

    uint8_t lambda[33], b[33], t[33], omega[33], reg[33];
    uint8_t root[32], loc[32];
    memset(lambda, 0, sizeof(lambda));
    lambda[0] = 1;
    for (int i = 0; i <= NROOTS; ++i) b[i] = rs_index_of[lambda[i]];

    int r = 0, el = 0;
    while (++r <= NROOTS) {
        uint8_t discr_r = 0;
        for (int i = 0; i < r; ++i) {
            if (lambda[i] != 0 && s[r - i - 1] != A0) {
                discr_r ^= rs_alpha_to[mod255((int)rs_index_of[lambda[i]] + (int)s[r - i - 1])];
            }
        }
        discr_r = rs_index_of[discr_r];
        if (discr_r == A0) {
            memmove(&b[1], b, NROOTS * sizeof(b[0]));
            b[0] = A0;
        } else {
            t[0] = lambda[0];
            for (int i = 0; i < NROOTS; ++i) {
                if (b[i] != A0) {
                    t[i + 1] = lambda[i + 1] ^ rs_alpha_to[mod255((int)discr_r + (int)b[i])];
                } else {
                    t[i + 1] = lambda[i + 1];
                }
            }
            if (2 * el <= r - 1) {
                el = r - el;
                for (int i = 0; i <= NROOTS; ++i) {
                    b[i] = (lambda[i] == 0) ? A0 : (uint8_t)mod255((int)rs_index_of[lambda[i]] - (int)discr_r + NN);
                }
            } else {
                memmove(&b[1], b, NROOTS * sizeof(b[0]));
                b[0] = A0;
            }
            memcpy(lambda, t, (NROOTS + 1) * sizeof(t[0]));
        }
    }

    int deg_lambda = 0;
    for (int i = 0; i <= NROOTS; ++i) {
        lambda[i] = rs_index_of[lambda[i]];
        if (lambda[i] != A0) deg_lambda = i;
    }
    if (deg_lambda == 0 || deg_lambda > 16) return -1;

    memcpy(&reg[1], &lambda[1], NROOTS * sizeof(reg[0]));
    int count = 0;
    for (int i = 1, k = IPRIM - 1; i <= NN; ++i, k = mod255(k + IPRIM)) {
        uint8_t q = 1;
        for (int j = deg_lambda; j > 0; --j) {
            if (reg[j] != A0) {
                reg[j] = (uint8_t)mod255((int)reg[j] + j);
                q ^= rs_alpha_to[reg[j]];
            }
        }
        if (q != 0) continue;
        root[count] = (uint8_t)i;
        loc[count] = (uint8_t)k;
        if (++count == deg_lambda) break;
    }
    if (deg_lambda != count) return -1;

    int deg_omega = deg_lambda - 1;
    for (int i = 0; i <= deg_omega; ++i) {
        uint8_t tmp = 0;
        for (int j = i; j >= 0; --j) {
            if (s[i - j] != A0 && lambda[j] != A0) {
                tmp ^= rs_alpha_to[mod255((int)s[i - j] + (int)lambda[j])];
            }
        }
        omega[i] = rs_index_of[tmp];
    }

    for (int j = count - 1; j >= 0; --j) {
        /* Reject phantom error in shortened zero-padding region! */
        if ((int)loc[j] < pad) return -1;

        uint8_t num1 = 0;
        for (int i = deg_omega; i >= 0; --i) {
            if (omega[i] != A0) {
                num1 ^= rs_alpha_to[mod255((int)omega[i] + i * (int)root[j])];
            }
        }
        uint8_t num2 = rs_alpha_to[mod255((int)root[j] * (FCR - 1) + NN)];
        uint8_t den = 0;
        for (int i = ((deg_lambda < NROOTS - 1 ? deg_lambda : NROOTS - 1) & ~1); i >= 0; i -= 2) {
            if (lambda[i + 1] != A0) {
                den ^= rs_alpha_to[mod255((int)lambda[i + 1] + i * (int)root[j])];
            }
        }
        if (den == 0) return -1;
        if (num1 != 0) {
            data[(int)loc[j] - pad] ^= rs_alpha_to[mod255((int)rs_index_of[num1] + (int)rs_index_of[num2] + NN - (int)rs_index_of[den])];
        }
    }

    /* Strict post-correction zero-syndrome mathematical check */
    if (compute_rs255_223_syndromes(data, len, NULL) != 0) {
        return -1;
    }

    if (dual_basis) {
        for (int i = 0; i < len; ++i) block[i] = TALTAB[data[i]];
    } else {
        memcpy(block, data, (size_t)len);
    }
    return count;
}

int decode_rs_interleaved(
    const uint8_t* frame_in,
    int total_len,
    int interleave,
    int dual_basis,
    uint8_t* payload_out,
    int* per_branch_errors
) {
    if (interleave <= 0 || total_len % interleave != 0) return -1;
    int sub_len = total_len / interleave;
    if (sub_len < 33 || sub_len > 255) return -1;
    int data_sub = sub_len - 32;
    int total_errors = 0;

    uint8_t sub_block[255];
    for (int b = 0; b < interleave; ++b) {
        for (int k = 0; k < sub_len; ++k) {
            sub_block[k] = frame_in[b + k * interleave];
        }
        int errs = decode_rs255_223_single(sub_block, sub_len, dual_basis);
        if (errs < 0) return -1;
        if (per_branch_errors) per_branch_errors[b] = errs;
        total_errors += errs;
        for (int k = 0; k < data_sub; ++k) {
            payload_out[b + k * interleave] = sub_block[k];
        }
    }
    return total_errors;
}

/* ==========================================================================
 * 4. Extended Golay(24,12) Algebraic Syndrome Decoder (GomSpace U482C)
 * ========================================================================== */

int decode_golay24_word(uint32_t* word_inout) {
    static const uint32_t H[12] = {
        0x8008ed, 0x4001db, 0x2003b5, 0x100769, 0x080ed1, 0x040da3,
        0x020b47, 0x01068f, 0x008d1d, 0x004a3b, 0x002477, 0x001ffe
    };
    uint32_t r = (*word_inout) & 0xFFFFFFu;
    uint32_t s = 0;
    for (int i = 0; i < 12; ++i) {
        s = (s << 1) | (uint32_t)__builtin_parity(H[i] & r);
    }
    if (__builtin_popcount(s) <= 3) {
        uint32_t e = s << 12;
        *word_inout = r ^ e;
        return __builtin_popcount(e);
    }
    for (int i = 0; i < 12; ++i) {
        uint32_t b_i = H[i] & 0xFFFu;
        if (__builtin_popcount(s ^ b_i) <= 2) {
            uint32_t e = ((s ^ b_i) << 12) | (1u << (11 - i));
            *word_inout = r ^ e;
            return __builtin_popcount(e);
        }
    }
    uint32_t q = 0;
    for (int i = 0; i < 12; ++i) {
        q = (q << 1) | (uint32_t)__builtin_parity((H[i] & 0xFFFu) & s);
    }
    if (__builtin_popcount(q) <= 3) {
        uint32_t e = q;
        *word_inout = r ^ e;
        return __builtin_popcount(e);
    }
    for (int i = 0; i < 12; ++i) {
        uint32_t b_i = H[i] & 0xFFFu;
        if (__builtin_popcount(q ^ b_i) <= 2) {
            uint32_t e = (1u << (23 - i)) | (q ^ b_i);
            *word_inout = r ^ e;
            return __builtin_popcount(e);
        }
    }
    return -1;
}

/* ==========================================================================
 * 5. Cubic-Farrow Complex Gardner + 2nd-Order BPSK/QPSK Costas Synchronizer
 * ========================================================================== */

static inline void interp_cubic_cf32(
    const float* re, const float* im, int n, double idx,
    float* out_re, float* out_im
) {
    int i1 = (int)floor(idx);
    double mu = idx - (double)i1;
    if (i1 < 1) { i1 = 1; mu = 0.0; }
    if (i1 > n - 3) { i1 = n - 3; mu = 1.0; }

    double r0 = re[i1 - 1], r1 = re[i1], r2 = re[i1 + 1], r3 = re[i1 + 2];
    double i_0 = im[i1 - 1], i_1 = im[i1], i_2 = im[i1 + 1], i_3 = im[i1 + 2];

    /* Catmull-Rom / 4-tap Lagrange cubic interpolation */
    double c0 = -mu * (mu - 1.0) * (mu - 2.0) / 6.0;
    double c1 = (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0;
    double c2 = -(mu + 1.0) * mu * (mu - 2.0) / 2.0;
    double c3 = (mu + 1.0) * mu * (mu - 1.0) / 6.0;

    *out_re = (float)(c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3);
    *out_im = (float)(c0 * i_0 + c1 * i_1 + c2 * i_2 + c3 * i_3);
}

int gardner_costas_sync_cf32(
    const float* in_re,
    const float* in_im,
    int n_samples,
    double sps_nom,
    double clk_bw,
    double costas_bw_rad,
    int order, /* 2 for BPSK, 4 for QPSK */
    float* out_i,
    float* out_q,
    float* out_diff_re,
    int max_out
) {
    if (n_samples < 16 || max_out <= 0) return 0;

    /* 2nd-order Gardner timing loop gains */
    double damp = 1.0;
    double ted_gain = 1.47;
    double d_clk = 1.0 + 2.0 * damp * clk_bw + clk_bw * clk_bw;
    double alpha_clk = (4.0 * damp * clk_bw) / (d_clk * ted_gain);
    double beta_clk = (4.0 * clk_bw * clk_bw) / (d_clk * ted_gain);
    double omega = sps_nom;
    double omega_min = sps_nom * 0.992;
    double omega_max = sps_nom * 1.008;

    /* 2nd-order Costas carrier phase/Doppler loop gains */
    double damp_c = 0.70710678;
    double d_cos = 1.0 + 2.0 * damp_c * costas_bw_rad + costas_bw_rad * costas_bw_rad;
    double alpha_cos = (4.0 * damp_c * costas_bw_rad) / d_cos;
    double beta_cos = (4.0 * costas_bw_rad * costas_bw_rad) / d_cos;

    double tau = sps_nom + 2.0;
    double phase = 0.0;
    double freq = 0.0;
    double freq_lim = 0.35; /* rad/symbol max pull (~ +/- 530 Hz at 9600 baud) */

    float prev_re = 0.0f, prev_im = 0.0f;
    float prev_raw_re = 1.0f, prev_raw_im = 0.0f;
    int count = 0;

    while (tau + 3.0 < (double)n_samples && count < max_out) {
        float cur_re, cur_im, mid_re, mid_im;
        interp_cubic_cf32(in_re, in_im, n_samples, tau, &cur_re, &cur_im);
        interp_cubic_cf32(in_re, in_im, n_samples, tau - 0.5 * omega, &mid_re, &mid_im);

        /* Normalize instantaneous symbol envelope slowly or use AGC'd input */
        double mag = sqrt((double)cur_re * cur_re + (double)cur_im * cur_im) + 1e-6;
        float n_cur_re = (float)(cur_re / mag);
        float n_cur_im = (float)(cur_im / mag);

        double mag_m = sqrt((double)mid_re * mid_re + (double)mid_im * mid_im) + 1e-6;
        float n_mid_re = (float)(mid_re / mag_m);
        float n_mid_im = (float)(mid_im / mag_m);

        /* Carrier-independent Complex Gardner TED: Re((cur - prev) * conj(mid))
         * Note sign convention: if tau is late, slope*(cur) > 0 -> step back! */
        double gardner_err = (double)(n_cur_re - prev_re) * (double)n_mid_re
                           + (double)(n_cur_im - prev_im) * (double)n_mid_im;

        prev_re = n_cur_re;
        prev_im = n_cur_im;

        /* Differential DBPSK soft output BEFORE Costas: Re(cur * conj(prev_raw)) */
        if (out_diff_re) {
            out_diff_re[count] = cur_re * prev_raw_re + cur_im * prev_raw_im;
        }
        prev_raw_re = cur_re;
        prev_raw_im = cur_im;

        /* Coherent Costas rotation */
        double c = cos(phase);
        double sn = -sin(phase);
        float rot_i = (float)(cur_re * c - cur_im * sn);
        float rot_q = (float)(cur_re * sn + cur_im * c);

        out_i[count] = rot_i;
        if (out_q) out_q[count] = rot_q;
        count++;

        /* Costas phase detector */
        double p_err = 0.0;
        double env = mag;
        double ri = rot_i / env;
        double rq = rot_q / env;
        if (order == 4) {
            p_err = (ri >= 0.0 ? rq : -rq) - (rq >= 0.0 ? ri : -ri);
        } else {
            p_err = (ri >= 0.0 ? rq : -rq);
        }
        freq += beta_cos * p_err;
        if (freq > freq_lim) freq = freq_lim;
        if (freq < -freq_lim) freq = -freq_lim;
        phase += freq + alpha_cos * p_err;
        if (phase > 3.141592653589793) phase -= 6.283185307179586;
        if (phase < -3.141592653589793) phase += 6.283185307179586;

        /* Update symbol timing: if gardner_err > 0 when sampling early/late?
         * Check: for transition -1 -> +1 with mid near 0:
         *   If sampled EARLY, mid < 0, (cur - prev) > 0 => err < 0 => tau should INCREASE (+ -err * gain)!
         *   If sampled LATE,  mid > 0, (cur - prev) > 0 => err > 0 => tau should DECREASE (- err * gain)!
         * Yes! Standard Gardner update subtracts alpha * err! */
        omega -= beta_clk * gardner_err;
        if (omega < omega_min) omega = omega_min;
        if (omega > omega_max) omega = omega_max;
        tau += omega - alpha_clk * gardner_err;
    }

    return count;
}
