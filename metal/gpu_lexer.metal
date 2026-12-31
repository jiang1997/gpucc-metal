#include <metal_stdlib>
#include "metal_common.metal"
using namespace metal;

static constant uint LEX_CHUNK_M     = 64u;
static constant uint LEX_BLOCK_M     = 128u;
static constant uint LEX_SMEM_TOKS_M = 2048u;
static constant uint LEX_PAD_W_M     = (LEX_CHUNK_M / 4u) + 1u; // 17 words/chunk
static constant uint LEX_PAD_B_M     = LEX_PAD_W_M * 4u;        // 68 bytes/chunk

// Precomputed 12-state char transition functions (indexed by byte).
static constant ulong LEX_DFA_CHAR_TBL[256] = {
    0x999999999999UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xA99295939299UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xBA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA3236530213UL, 0xAAA206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA5255033215UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0826533810UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA7016533217UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAB0205634210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
    0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL, 0xAA0206533210UL,
};

// ============================================================
// Pass 0: Bank-conflict-free 64B/chunk DFA reduction
// ============================================================
kernel void k_dfa_chunk_reduce(device const uchar* src [[buffer(0)]],
                               constant uint& n [[buffer(1)]],
                               device ulong* chunk_trans [[buffer(2)]],
                               constant uint& num_chunks [[buffer(3)]],
                               device const ulong* pair_trans [[buffer(4)]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_src4[LEX_BLOCK_M * LEX_PAD_W_M];
    threadgroup ulong s_ctbl[256];

    for (uint k = tid; k < 256u; k += LEX_BLOCK_M) {
        s_ctbl[k] = LEX_DFA_CHAR_TBL[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_base = bid * (LEX_CHUNK_M * LEX_BLOCK_M);
    uint block_end  = block_base + (LEX_CHUNK_M * LEX_BLOCK_M);
    if (block_end > n) block_end = n;
    uint block_len  = (block_end > block_base) ? (block_end - block_base) : 0u;

    uint n4 = block_len >> 2u;
    device const uint* g4 = reinterpret_cast<device const uint*>(src + block_base);
    for (uint k = tid; k < n4; k += LEX_BLOCK_M) {
        s_src4[(k >> 4) * LEX_PAD_W_M + (k & 15u)] = g4[k];
    }
    uint tail_s = n4 << 2u;
    if (tail_s < block_len) {
        threadgroup uchar* s_src = reinterpret_cast<threadgroup uchar*>(s_src4);
        for (uint k = tail_s + tid; k < block_len; k += LEX_BLOCK_M) {
            s_src[(k >> 6) * LEX_PAD_B_M + (k & 63u)] = src[block_base + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cid = bid * LEX_BLOCK_M + tid;
    if (cid >= num_chunks) return;
    uint c_start = tid * LEX_CHUNK_M;
    uint c_end   = c_start + LEX_CHUNK_M;
    if (c_end > block_len) c_end = block_len;
    uint clen = (c_end > c_start) ? (c_end - c_start) : 0u;

    ulong acc = DFA_IDENTITY_M;
    uint wbase = tid * LEX_PAD_W_M;
    uint full_w = clen >> 2u;
    for (uint w = 0u; w < full_w; w++) {
        uint v = s_src4[wbase + w];
        acc = dfa_compose(acc, pair_trans[v & 0xFFFFu]);
        acc = dfa_compose(acc, pair_trans[(v >> 16) & 0xFFFFu]);
    }
    if (clen & 3u) {
        threadgroup const uchar* s_src = reinterpret_cast<threadgroup const uchar*>(s_src4);
        uint bbase = tid * LEX_PAD_B_M;
        for (uint i = full_w << 2u; i < clen; i++) {
            acc = dfa_compose(acc, s_ctbl[s_src[bbase + i]]);
        }
    }
    chunk_trans[cid] = acc;
}

// ============================================================
// Pass 1a: Safe-boundary snap per chunk
// ============================================================
// Snap a raw chunk boundary forward to a line/TU start in S_CODE state.
// Starting chunks at line boundaries guarantees that `#` line-marker
// skipping (which is only recognized at line starts) never overlaps a
// following chunk, while strings/comments spanning lines keep S_CODE false
// so they are never split.
inline uint find_chunk_safe_start(device const uchar* src, uint n, uint pos, uchar st) {
    if (pos == 0u) return 0u;
    while (pos < n) {
        uchar c = src[pos];
        // TU separator is always a safe start, in any DFA state.
        if (c == 0u) return pos;
        // Whitespace-level snapping in code state.
        if ((st == S_CODE || st == S_SLASH || st == S_BOL) && lex_is_space(c)) return pos;
        // Safe start of a directive line.
        if (st == S_BOL && c == '#') return pos;
        // End of a line comment / directive line.
        if (st == S_LCOM && c == '\n') return pos;
        if (st == S_DIR && c == '\n') return pos;
        // Right after a block comment close "*/".
        if (st == S_BSTAR && c == '/') return pos + 1u;
        st = lex_step(st, c);
        pos++;
    }
    return n;
}

kernel void k_lex_find_starts(device const uchar* src [[buffer(0)]],
                              constant uint& n [[buffer(1)]],
                              device const ulong* chunk_prefix [[buffer(2)]],
                              device uint* chunk_starts [[buffer(3)]],
                              constant uint& num_chunks [[buffer(4)]],
                              uint gid [[thread_position_in_grid]])
{
    if (gid >= num_chunks) return;
    if (gid == 0u) {
        chunk_starts[0] = 0u;
        return;
    }
    uchar entry_st = dfa_apply(chunk_prefix[gid], (uchar)S_BOL);
    chunk_starts[gid] = find_chunk_safe_start(src, n, gid * LEX_CHUNK_M, entry_st);
}

// Skips a non-pragma '#' directive line starting at src[i]=='#'. Mirrors the
// S_DIR / S_DIR_E DFA states: backslash line continuations work for both
// LF ("\\\n") and CRLF ("\\\r\n"). Leaves the terminating newline
// (or a NUL) for the normal lexer.
inline uint lex_skip_directive(device const uchar* src, uint n, uint i) {
    bool esc = false;
    while (i < n) {
        uchar cc = src[i];
        if (cc == 0u) break;
        if (cc == '\n') {
            if (!esc) break;
            i++;
            esc = false;
            continue;
        }
        if (cc == '\\') esc = true;
        else if (cc != '\r') esc = false;
        i++;
    }
    return i;
}

// ============================================================
// Pass 1b: Token counter (exact maximal-munch rules)
// ============================================================
kernel void k_lex_count_chunks(device const uchar* src [[buffer(0)]],
                               constant uint& n [[buffer(1)]],
                               device const uint* chunk_starts [[buffer(2)]],
                               device uint* chunk_counts [[buffer(3)]],
                               constant uint& num_chunks [[buffer(4)]],
                               uint gid [[thread_position_in_grid]])
{
    if (gid >= num_chunks) return;
    uint s = chunk_starts[gid];
    uint e = (gid + 1u < num_chunks) ? chunk_starts[gid + 1u] : n;
    if (s >= e) { chunk_counts[gid] = 0u; return; }

    uint count = 0u;
    uint i = s;
    while (i < e) {
        uchar c = src[i];
        if (lex_is_space(c)) { i++; while (i < e && lex_is_space(src[i])) i++; continue; }

        if (lex_is_id_s(c)) {
            if (c == 'L' && i + 1u < e) {
                uchar c1 = src[i + 1u];
                if (c1 == '"' || c1 == '\'') {
                    i += 2u;
                    while (i < e) {
                        uchar cc = src[i];
                        if (cc == c1 || cc == '\n' || cc == 0u) {
                            if (cc == c1) i++;
                            break;
                        }
                        if (cc == '\\' && i + 1u < e && src[i + 1u] != 0u && src[i + 1u] != '\n') i += 2u;
                        else i++;
                    }
                    count++;
                    continue;
                }
            }
            i++;
            while (i < e && lex_is_id_c(src[i])) i++;
            count++;
            continue;
        }

        if (c == '(' || c == ')' || c == ',' || c == ';' || c == '{' || c == '}' ||
            c == '[' || c == ']' || c == ':' || c == '?' || c == '~' || c == 0u) {
            i++;
            count++;
            continue;
        }

        if (lex_is_digit(c) || (c == '.' && i + 1u < e && lex_is_digit(src[i + 1u]))) {
            uchar c1 = (i + 1u < e) ? src[i + 1u] : 0u;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < e) {
                uchar nc = src[i];
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) ||
                        (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < e) {
                            uchar sc = src[i];
                            if (sc == '+' || sc == '-') i++;
                        }
                        continue;
                    }
                    i++;
                } else {
                    break;
                }
            }
            count++;
            continue;
        }

        if (c == '"' || c == '\'') {
            i++;
            while (i < e) {
                uchar cc = src[i];
                if (cc == c || cc == '\n' || cc == 0u) {
                    if (cc == c) i++;
                    break;
                }
                if (cc == '\\' && i + 1u < e && src[i + 1u] != 0u && src[i + 1u] != '\n') i += 2u;
                else i++;
            }
            count++;
            continue;
        }

        if (c == '/' && i + 1u < e) {
            uchar c1 = src[i + 1u];
            if (c1 == '/') {
                i += 2u;
                while (i < e) {
                    uchar cc = src[i];
                    if (cc == '\n' || cc == 0u) break;
                    i++;
                }
                continue;
            }
            if (c1 == '*') {
                i += 2u;
                while (i < e) {
                    uchar cc = src[i];
                    if (cc == 0u) break;
                    if (i + 1u < e && cc == '*' && src[i + 1u] == '/') { i += 2u; break; }
                    i++;
                }
                continue;
            }
        }

        if (c == '#') {
            uchar prev = (i > 0u) ? src[i - 1u] : 0u;
            if (prev == '\n' || prev == 0u) {
                uint j = i + 1u;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6u <= e &&
                    src[j] == 'p' && src[j + 1u] == 'r' && src[j + 2u] == 'a' &&
                    src[j + 3u] == 'g' && src[j + 4u] == 'm' && src[j + 5u] == 'a' &&
                    (j + 6u == e || !lex_is_id_c(src[j + 6u])));
                if (!is_pragma) {
                    i = lex_skip_directive(src, e, i);
                    continue;
                }
            }
        }

        // Remaining multi-char operators
        i++;
        uchar c2 = (i < e) ? src[i] : 0u;
        if (c == '.') {
            if (c2 == '.' && i + 1u < e && src[i + 1u] == '.') i += 2u;
            count++;
        } else if (c == '-') {
            if (c2 == '>' || c2 == '-' || c2 == '=') i++;
            count++;
        } else if (c == '+') {
            if (c2 == '+' || c2 == '=') i++;
            count++;
        } else if (c == '*' || c == '/' || c == '%' || c == '^' || c == '!' || c == '=') {
            if (c2 == '=') i++;
            count++;
        } else if (c == '&' || c == '|') {
            if (c2 == c || c2 == '=') i++;
            count++;
        } else if (c == '<' || c == '>') {
            if (c2 == c) {
                i += (i + 1u < e && src[i + 1u] == '=') ? 2u : 1u;
            } else if (c2 == '=') {
                i++;
            }
            count++;
        } else if (c == '#') {
            if (c2 == '#') i++;
            count++;
        }
        // else stray byte ignored (no count++)
    }
    chunk_counts[gid] = count;
}

// ============================================================
// Pass 2: SMEM-coalesced token emitter (+ global fallback)
// ============================================================
inline void tokenize_range_emit(
    device const uchar* src, uint n,
    uint p_start, uint p_end, uint out_base,
    device uchar* d_kind, device uint* d_off, device uint* d_len, device ushort* d_flags,
    uint b_src_base, bool use_smem,
    threadgroup uint* s_ol, threadgroup ushort* s_kf)
{
    uint count = 0u;
    uint i = p_start;
    while (i < p_end) {
        uchar c = src[i];
        if (lex_is_space(c)) { i++; while (i < p_end && lex_is_space(src[i])) i++; continue; }
        if (c == 0u) {
            uint idx = out_base + count;
            if (use_smem) {
                s_ol[idx] = ((i - b_src_base) << 16) | 1u;
                s_kf[idx] = (ushort)TK_EOF;
            } else {
                d_kind[idx]  = (uchar)TK_EOF;
                d_off[idx]   = i;
                d_len[idx]   = 1u;
                d_flags[idx] = 0u;
            }
            count++;
            i++;
            continue;
        }
        if (c == '/' && i + 1u < p_end) {
            uchar c1 = src[i + 1u];
            if (c1 == '/') {
                i += 2u;
                while (i < p_end) {
                    uchar cc = src[i];
                    if (cc == '\n' || cc == 0u) break;
                    i++;
                }
                continue;
            }
            if (c1 == '*') {
                i += 2u;
                while (i < p_end) {
                    uchar cc = src[i];
                    if (cc == 0u) break;
                    if (i + 1u < p_end && cc == '*' && src[i + 1u] == '/') { i += 2u; break; }
                    i++;
                }
                continue;
            }
        }
        if (c == '#') {
            uchar prev = (i > 0u) ? src[i - 1u] : 0u;
            if (prev == '\n' || prev == 0u) {
                uint j = i + 1u;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6u <= p_end &&
                    src[j] == 'p' && src[j + 1u] == 'r' && src[j + 2u] == 'a' &&
                    src[j + 3u] == 'g' && src[j + 4u] == 'm' && src[j + 5u] == 'a' &&
                    (j + 6u == p_end || !lex_is_id_c(src[j + 6u])));
                if (!is_pragma) {
                    i = lex_skip_directive(src, p_end, i);
                    continue;
                }
            }
        }

        uint tstart = i;
        uint kind = TK_EOF;
        uint flags = 0u;

        if (c == 'L' && i + 1u < p_end) {
            uchar c1 = src[i + 1u];
            if (c1 == '"' || c1 == '\'') {
                flags = TF_WIDE;
                i++;
                c = c1;
            }
        }

        if (c == '"') {
            kind = TK_STR;
            i++;
            while (i < p_end) {
                uchar cc = src[i];
                if (cc == '"' || cc == '\n' || cc == 0u) {
                    if (cc == '"') i++;
                    break;
                }
                if (cc == '\\' && i + 1u < p_end && src[i + 1u] != 0u && src[i + 1u] != '\n') i += 2u;
                else i++;
            }
        } else if (c == '\'') {
            kind = TK_CHAR;
            i++;
            while (i < p_end) {
                uchar cc = src[i];
                if (cc == '\'' || cc == '\n' || cc == 0u) {
                    if (cc == '\'') i++;
                    break;
                }
                if (cc == '\\' && i + 1u < p_end && src[i + 1u] != 0u && src[i + 1u] != '\n') i += 2u;
                else i++;
            }
        } else if (lex_is_id_s(c)) {
            kind = TK_IDENT;
            i++;
            while (i < p_end && lex_is_id_c(src[i])) i++;
        } else if (lex_is_digit(c) || (c == '.' && i + 1u < p_end && lex_is_digit(src[i + 1u]))) {
            kind = TK_INT;
            uchar c1 = (i + 1u < p_end) ? src[i + 1u] : 0u;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < p_end) {
                uchar nc = src[i];
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) ||
                        (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < p_end) {
                            uchar sc = src[i];
                            if (sc == '+' || sc == '-') i++;
                        }
                        continue;
                    }
                    i++;
                } else {
                    break;
                }
            }
        } else {
            i++;
            switch ((int)c) {
                case '(': kind = TK_LPAREN; break;
                case ')': kind = TK_RPAREN; break;
                case '[': kind = TK_LBRACK; break;
                case ']': kind = TK_RBRACK; break;
                case '{': kind = TK_LBRACE; break;
                case '}': kind = TK_RBRACE; break;
                case ';': kind = TK_SEMI; break;
                case ',': kind = TK_COMMA; break;
                case '?': kind = TK_QUEST; break;
                case ':': kind = TK_COLON; break;
                case '~': kind = TK_TILDE; break;
                default: {
                    uchar c2 = (i < p_end) ? src[i] : 0u;
                    switch ((int)c) {
                        case '.':
                            if (c2 == '.' && i + 1u < p_end && src[i + 1u] == '.') { kind = TK_ELLIPSIS; i += 2u; }
                            else kind = TK_DOT;
                            break;
                        case '-':
                            if (c2 == '>') { kind = TK_ARROW; i++; }
                            else if (c2 == '-') { kind = TK_DEC; i++; }
                            else if (c2 == '=') { kind = TK_SUB_ASSIGN; i++; }
                            else kind = TK_MINUS;
                            break;
                        case '+':
                            if (c2 == '+') { kind = TK_INC; i++; }
                            else if (c2 == '=') { kind = TK_ADD_ASSIGN; i++; }
                            else kind = TK_PLUS;
                            break;
                        case '*':
                            if (c2 == '=') { kind = TK_MUL_ASSIGN; i++; }
                            else kind = TK_STAR;
                            break;
                        case '/':
                            if (c2 == '=') { kind = TK_DIV_ASSIGN; i++; }
                            else kind = TK_SLASH;
                            break;
                        case '%':
                            if (c2 == '=') { kind = TK_MOD_ASSIGN; i++; }
                            else kind = TK_PERCENT;
                            break;
                        case '&':
                            if (c2 == '&') { kind = TK_LAND; i++; }
                            else if (c2 == '=') { kind = TK_AND_ASSIGN; i++; }
                            else kind = TK_AMP;
                            break;
                        case '|':
                            if (c2 == '|') { kind = TK_LOR; i++; }
                            else if (c2 == '=') { kind = TK_OR_ASSIGN; i++; }
                            else kind = TK_PIPE;
                            break;
                        case '^':
                            if (c2 == '=') { kind = TK_XOR_ASSIGN; i++; }
                            else kind = TK_CARET;
                            break;
                        case '!':
                            if (c2 == '=') { kind = TK_NE; i++; }
                            else kind = TK_BANG;
                            break;
                        case '=':
                            if (c2 == '=') { kind = TK_EQ; i++; }
                            else kind = TK_ASSIGN;
                            break;
                        case '<':
                            if (c2 == '<') {
                                if (i + 1u < p_end && src[i + 1u] == '=') { kind = TK_SHL_ASSIGN; i += 2u; }
                                else { kind = TK_SHL; i++; }
                            } else if (c2 == '=') { kind = TK_LE; i++; }
                            else kind = TK_LT;
                            break;
                        case '>':
                            if (c2 == '>') {
                                if (i + 1u < p_end && src[i + 1u] == '=') { kind = TK_SHR_ASSIGN; i += 2u; }
                                else { kind = TK_SHR; i++; }
                            } else if (c2 == '=') { kind = TK_GE; i++; }
                            else kind = TK_GT;
                            break;
                        case '#':
                            if (c2 == '#') { kind = TK_HASHHASH; i++; }
                            else kind = TK_HASH;
                            break;
                        default:
                            continue; // ignore stray byte
                    }
                    break;
                }
            }
        }

        uint idx = out_base + count;
        if (use_smem) {
            s_ol[idx] = ((tstart - b_src_base) << 16) | ((i - tstart) & 0xFFFFu);
            s_kf[idx] = (ushort)(kind | (flags << 8));
        } else {
            d_kind[idx]  = (uchar)kind;
            d_off[idx]   = tstart;
            d_len[idx]   = i - tstart;
            d_flags[idx] = (ushort)flags;
        }
        count++;
    }
}

kernel void k_lex_emit_chunks(device const uchar* src [[buffer(0)]],
                              constant uint& n [[buffer(1)]],
                              device const uint* chunk_starts [[buffer(2)]],
                              device const uint* chunk_offsets [[buffer(3)]],
                              constant uint& num_chunks [[buffer(4)]],
                              device uchar* d_kind [[buffer(5)]],
                              device uint* d_off [[buffer(6)]],
                              device uint* d_len [[buffer(7)]],
                              device ushort* d_flags [[buffer(8)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint bid [[threadgroup_position_in_grid]])
{
    threadgroup uint s_ol[LEX_SMEM_TOKS_M];
    threadgroup ushort s_kf[LEX_SMEM_TOKS_M];

    uint cid0 = bid * LEX_BLOCK_M;
    uint cid_end = cid0 + LEX_BLOCK_M;
    if (cid_end > num_chunks) cid_end = num_chunks;
    if (cid0 >= num_chunks) return;

    uint b_base_src = chunk_starts[cid0];
    uint b_end_src  = (cid_end < num_chunks) ? chunk_starts[cid_end] : n;
    uint b_base_tok = chunk_offsets[cid0];
    uint b_toks     = chunk_offsets[cid_end] - b_base_tok;
    if (b_toks == 0u) return;

    uint cid = cid0 + tid;
    bool use_smem_out = (b_toks <= LEX_SMEM_TOKS_M && b_end_src >= b_base_src &&
                         (b_end_src - b_base_src) < 65000u);

    if (use_smem_out) {
        if (cid < cid_end) {
            uint s = chunk_starts[cid];
            uint e = (cid + 1u < num_chunks) ? chunk_starts[cid + 1u] : n;
            if (s < e) {
                uint lbase = chunk_offsets[cid] - b_base_tok;
                tokenize_range_emit(src, n, s, e, lbase,
                                    d_kind, d_off, d_len, d_flags,
                                    b_base_src, true, s_ol, s_kf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = tid; t < b_toks; t += LEX_BLOCK_M) {
            uint gidx = b_base_tok + t;
            uint ol = s_ol[t];
            ushort kf = s_kf[t];
            d_kind[gidx]  = (uchar)(kf & 0xFFu);
            d_flags[gidx] = (ushort)(kf >> 8);
            d_off[gidx]   = b_base_src + (ol >> 16);
            d_len[gidx]   = ol & 0xFFFFu;
        }
    } else {
        if (cid < cid_end) {
            uint s = chunk_starts[cid];
            uint e = (cid + 1u < num_chunks) ? chunk_starts[cid + 1u] : n;
            if (s < e) {
                uint base = chunk_offsets[cid];
                tokenize_range_emit(src, n, s, e, base,
                                    d_kind, d_off, d_len, d_flags,
                                    0u, false, s_ol, s_kf);
            }
        }
    }
}

// ============================================================
// Keyword classifier (FNV-1a hash switch + Bloom filter)
// ============================================================
inline int classify_underscore_kw(ulong h, uint len) {
    if (len < 5u || len > 30u) return TK_IDENT;
    switch (h) {
        case 0xD9DAA9CCD28A3322UL: return (len == 5u)  ? TK_BOOL : TK_IDENT;
        case 0x65ED1C7C3F2ABECFUL: return (len == 8u)  ? TK_GENERIC : TK_IDENT;
        case 0x665F94EA6319E2EDUL: return (len == 11u) ? TK_AUTO_TYPE : TK_IDENT;
        case 0xDF0DB049EB3CF7BEUL: return (len == 8u)  ? TK_COMPLEX : TK_IDENT;
        case 0x594D329ABC5F6292UL: return (len == 8u)  ? TK_ALIGNOF : TK_IDENT;
        case 0x597D4F9ABC88B79BUL: return (len == 8u)  ? TK_ALIGNAS : TK_IDENT;
        case 0x3CEA097745E3F8E7UL: return (len == 9u)  ? TK_NORETURN : TK_IDENT;
        case 0xCD47CCF774D8A325UL: return (len == 8u)  ? TK_FLOAT32 : TK_IDENT;
        case 0xCD36C8F774CA2926UL: return (len == 8u)  ? TK_FLOAT64 : TK_IDENT;
        case 0xA9A4A57B8C1D9707UL: return (len == 9u)  ? TK_FLOAT32X : TK_IDENT;
        case 0x7E40DA7B73844ABAUL: return (len == 9u)  ? TK_FLOAT64X : TK_IDENT;
        case 0x35BE516825DF7E8FUL: return (len == 14u) ? TK_STATIC_ASSERT : TK_IDENT;
        case 0xD4CAA3900A493BDEUL: return (len == 13u) ? TK_THREAD : TK_IDENT;
        case 0x85F245B159D8AD47UL: return (len == 13u) ? TK_ATTRIBUTE : TK_IDENT;
        case 0xA13258963E92A5E9UL: return (len == 11u) ? TK_ATTRIBUTE : TK_IDENT;
        case 0xEE2158933B69B23AUL: return (len == 13u) ? TK_EXTENSION : TK_IDENT;
        case 0x2E54DE0BE012CB93UL: return (len == 10u) ? TK_RESTRICT : TK_IDENT;
        case 0x492B76BD25511B81UL: return (len == 12u) ? TK_RESTRICT : TK_IDENT;
        case 0x82459FB519AE536AUL: return (len == 8u)  ? TK_INLINE : TK_IDENT;
        case 0x47F4BC23571DC0F0UL: return (len == 10u) ? TK_INLINE : TK_IDENT;
        case 0xCA0A010FBFE28EEEUL: return (len == 7u)  ? TK_CONST : TK_IDENT;
        case 0x2D980170BD318B14UL: return (len == 9u)  ? TK_CONST : TK_IDENT;
        case 0x596670491D98ED2BUL: return (len == 10u) ? TK_VOLATILE : TK_IDENT;
        case 0xBE836B2632F425D9UL: return (len == 12u) ? TK_VOLATILE : TK_IDENT;
        case 0x2FFA249AD4D3258FUL: return (len == 8u)  ? TK_SIGNED : TK_IDENT;
        case 0x593B70299BF80FDDUL: return (len == 10u) ? TK_SIGNED : TK_IDENT;
        case 0xB2C7F0F658EB0F26UL: return (len == 5u)  ? TK_ASM : TK_IDENT;
        case 0xA5321922CB500B0CUL: return (len == 7u)  ? TK_ASM : TK_IDENT;
        case 0xE499D936BD1683CEUL: return (len == 8u)  ? TK_TYPEOF : TK_IDENT;
        case 0x3DCB6C9C466662F4UL: return (len == 10u) ? TK_TYPEOF : TK_IDENT;
        case 0x97BD425DEB4D8439UL: return (len == 9u)  ? TK_ALIGNOF : TK_IDENT;
        case 0x13D71E4B749C3117UL: return (len == 11u) ? TK_ALIGNOF : TK_IDENT;
        case 0x43CFC8B676310BCBUL: return (len == 8u)  ? TK_THREAD : TK_IDENT;
        case 0xF1BEE3EE654D5095UL: return (len == 8u)  ? TK_INT128 : TK_IDENT;
        case 0x841A379C699922BEUL: return (len == 10u) ? TK_INT128 : TK_IDENT;
        case 0xD5AAA2EA7DDF943BUL: return (len == 17u) ? TK_BUILTIN_VA_LIST : TK_IDENT;
        case 0xEE0115FF7911B981UL: return (len == 18u) ? TK_BUILTIN_VA_START : TK_IDENT;
        case 0x59C934271F589011UL: return (len == 16u) ? TK_BUILTIN_VA_ARG : TK_IDENT;
        case 0x7DA7C52734022860UL: return (len == 16u) ? TK_BUILTIN_VA_END : TK_IDENT;
        case 0x46AD6F6DE7299B3AUL: return (len == 17u) ? TK_BUILTIN_VA_COPY : TK_IDENT;
        case 0x9783492EF58D8F35UL: return (len == 18u) ? TK_BUILTIN_OFFSETOF : TK_IDENT;
        case 0xD7E3AA29C8C7691EUL: return (len == 16u) ? TK_BUILTIN_EXPECT : TK_IDENT;
        case 0xB7EE479837C34984UL: return (len == 20u) ? TK_BUILTIN_CONSTANT_P : TK_IDENT;
        case 0x96BC66ABD5053587UL: return (len == 21u) ? TK_BUILTIN_UNREACHABLE : TK_IDENT;
        case 0xCEF163ACD25B140FUL: return (len == 17u) ? TK_BUILTIN_BSWAP16 : TK_IDENT;
        case 0xCEF7EFACD2606DA1UL: return (len == 17u) ? TK_BUILTIN_BSWAP32 : TK_IDENT;
        case 0xCF0263ACD2698742UL: return (len == 17u) ? TK_BUILTIN_BSWAP64 : TK_IDENT;
        case 0xC7DBA1C8502EFA76UL: return (len == 13u) ? TK_BUILTIN_CLZ : TK_IDENT;
        case 0xC92E01603FD2FA2EUL: return (len == 14u) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case 0xAC26988C737F3E26UL: return (len == 15u) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case 0xC78AA1C84FEAA34EUL: return (len == 13u) ? TK_BUILTIN_CTZ : TK_IDENT;
        case 0xFB34095FCBB332C6UL: return (len == 14u) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case 0x8C9E97C7217F16DEUL: return (len == 15u) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case 0xDEBE7069AB286579UL: return (len == 18u) ? TK_BUILTIN_POPCOUNT : TK_IDENT;
        case 0xA5FE188DD5A3C2AFUL: return (len == 19u) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case 0xB2867C020543F159UL: return (len == 20u) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case 0x94D097C833890B46UL: return (len == 13u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0x677D092F91DDE760UL: return (len == 14u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0xA4345A3289778364UL: return (len == 18u) ? TK_BUILTIN_INF : TK_IDENT;
        case 0x695BD2C81AE155F8UL: return (len == 13u) ? TK_BUILTIN_NAN : TK_IDENT;
        case 0xE85CC805ACE47B7AUL: return (len == 14u) ? TK_BUILTIN_NAN : TK_IDENT;
        case 0x0C62CBD138F1470CUL: return (len == 21u) ? TK_BUILTIN_CHOOSE_EXPR : TK_IDENT;
        case 0x1DB42E6E1D2E3300UL: return (len == 28u) ? TK_BUILTIN_TYPES_COMPAT : TK_IDENT;
        case 0x0D6F18D5DC8AEEE8UL: return (len == 14u) ? TK_BUILTIN_TRAP : TK_IDENT;
        case 0x110623D4A3C7C150UL: return (len == 18u) ? TK_BUILTIN_PREFETCH : TK_IDENT;
        case 0x4C4624E213D9ED87UL: return (len == 29u) ? TK_BUILTIN_EXTRACT_RET : TK_IDENT;
        case 0xAEB227C8422A743CUL: return (len == 13u) ? TK_BUILTIN_FFS : TK_IDENT;
        case 0x032DE9486E23A3F0UL: return (len == 14u) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case 0x8AA70213268F0214UL: return (len == 15u) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case 0x78E53609D9BEDCE8UL: return (len == 21u) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case 0x9843EDCF6C311F82UL: return (len == 29u) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case 0x20AA2328055008EEUL: return (len == 24u) ? TK_BUILTIN_RET_ADDR : TK_IDENT;
        case 0x2168DC1F0209F77FUL: return (len == 23u) ? TK_BUILTIN_FRAME_ADDR : TK_IDENT;
        case 0xFA816C06EA7E6BAAUL: return (len == 16u) ? TK_BUILTIN_MEMCPY : TK_IDENT;
        case 0x838BFB0737AD5904UL: return (len == 16u) ? TK_BUILTIN_MEMSET : TK_IDENT;
        case 0xEE051B49C5E16139UL: return (len == 17u) ? TK_BUILTIN_MEMMOVE : TK_IDENT;
        case 0xFA8B5706EA869C80UL: return (len == 16u) ? TK_BUILTIN_MEMCMP : TK_IDENT;
        case 0x4A87A4D355173F9DUL: return (len == 16u) ? TK_BUILTIN_STRLEN : TK_IDENT;
        case 0xA36CC88298CB6835UL: return (len == 22u) ? TK_BUILTIN_ADD_OVF : TK_IDENT;
        case 0x7C19A2058E475E82UL: return (len == 22u) ? TK_BUILTIN_SUB_OVF : TK_IDENT;
        case 0xBC7B5E5DFEB5C176UL: return (len == 22u) ? TK_BUILTIN_MUL_OVF : TK_IDENT;
        case 0xCB1DD26C7AD60F0FUL: return (len == 16u) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case 0x45DB88DA912FD5D7UL: return (len == 30u) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case 0x594B8891F890A73FUL: return (len == 11u) ? TK_INT128 : TK_IDENT;
        case 0x7414BD2D6BAA2A11UL: return (len == 17u) ? TK_TYPEOF : TK_IDENT;
        default: return TK_IDENT;
    }
}

inline int classify_keyword_hash_fast(uchar c0, ulong h, uint len) {
    if (c0 == '_') return classify_underscore_kw(h, len);
    if (len < 2u || len > 13u || c0 < 'a' || c0 > 'w' ||
        !((0x007E097Fu >> (uint)(c0 - 'a')) & 1u)) return TK_IDENT;
    if (!((0x69DB4171A0332261UL >> (uint)(h & 63UL)) & 1UL) ||
        !((0x40022272EBC9EF58UL >> (uint)((h >> 13) & 63UL)) & 1UL) ||
        !((0x2340E363F2190C3AUL >> (uint)((h >> 27) & 63UL)) & 1UL)) {
        return TK_IDENT;
    }
    switch (h) {
        case 0x6188E0AFCC81A8C9UL: return (len == 13u) ? TK_TYPEOF : TK_IDENT;
        case 0x5DC77784260A7236UL: return (len == 4u)  ? TK_AUTO : TK_IDENT;
        case 0xE7599C190572C560UL: return (len == 3u)  ? TK_ASM : TK_IDENT;
        case 0x93B7591DEBC7CE38UL: return (len == 5u)  ? TK_BREAK : TK_IDENT;
        case 0xB55E6190E8792FD1UL: return (len == 4u)  ? TK_CASE : TK_IDENT;
        case 0xF2A393910B5B3EBDUL: return (len == 4u)  ? TK_CHAR_KW : TK_IDENT;
        case 0x65C9718E19E3DF34UL: return (len == 5u)  ? TK_CONST : TK_IDENT;
        case 0xD2BFD5ACCD1966A4UL: return (len == 8u)  ? TK_CONTINUE : TK_IDENT;
        case 0x08915907B53BB494UL: return (len == 2u)  ? TK_DO : TK_IDENT;
        case 0xA0880A9CE131DEA8UL: return (len == 6u)  ? TK_DOUBLE : TK_IDENT;
        case 0xEBADA5168620C5FEUL: return (len == 7u)  ? TK_DEFAULT : TK_IDENT;
        case 0x7F2B6C605332DD30UL: return (len == 4u)  ? TK_ELSE : TK_IDENT;
        case 0x915EA6605DC15D80UL: return (len == 4u)  ? TK_ENUM : TK_IDENT;
        case 0x05CC53B62EA063F7UL: return (len == 6u)  ? TK_EXTERN : TK_IDENT;
        case 0xDCB27818FED9DA90UL: return (len == 3u)  ? TK_FOR : TK_IDENT;
        case 0xA00A62A942B20165UL: return (len == 5u)  ? TK_FLOAT_KW : TK_IDENT;
        case 0x9D40D1720EEAE746UL: return (len == 4u)  ? TK_GOTO : TK_IDENT;
        case 0x08B73007B55C3E26UL: return (len == 2u)  ? TK_IF : TK_IDENT;
        case 0x2B9FFF192BD4C83EUL: return (len == 3u)  ? TK_INT_KW : TK_IDENT;
        case 0x0E43C3B14F8FD3D4UL: return (len == 6u)  ? TK_INLINE : TK_IDENT;
        case 0xCDE8C9AD70D16733UL: return (len == 4u)  ? TK_LONG : TK_IDENT;
        case 0xC5C7B983377CAD5FUL: return (len == 6u)  ? TK_RETURN : TK_IDENT;
        case 0x134DCF77C0B3EEA0UL: return (len == 8u)  ? TK_REGISTER : TK_IDENT;
        case 0x10B91A2BC6CB7785UL: return (len == 8u)  ? TK_RESTRICT : TK_IDENT;
        case 0xF6915548F781CD55UL: return (len == 5u)  ? TK_SHORT : TK_IDENT;
        case 0x5055C58F7A753B55UL: return (len == 6u)  ? TK_SIGNED : TK_IDENT;
        case 0x8A4A6236192E319DUL: return (len == 6u)  ? TK_SIZEOF : TK_IDENT;
        case 0xC534816D6D11E97BUL: return (len == 6u)  ? TK_STATIC : TK_IDENT;
        case 0xC318A9D898991720UL: return (len == 6u)  ? TK_STRUCT : TK_IDENT;
        case 0xA5A87AC5B0B379B1UL: return (len == 6u)  ? TK_SWITCH : TK_IDENT;
        case 0xE51F408EA2730BE4UL: return (len == 7u)  ? TK_TYPEDEF : TK_IDENT;
        case 0x6904003F4C35B8C0UL: return (len == 6u)  ? TK_TYPEOF : TK_IDENT;
        case 0x4B2A584E9A909034UL: return (len == 5u)  ? TK_UNION : TK_IDENT;
        case 0xB7B1A6ED402882E6UL: return (len == 8u)  ? TK_UNSIGNED : TK_IDENT;
        case 0x3173C900E37AE1DFUL: return (len == 4u)  ? TK_VOID : TK_IDENT;
        case 0x9575F08FB5A48F0DUL: return (len == 8u)  ? TK_VOLATILE : TK_IDENT;
        case 0xCE87A3885811296EUL: return (len == 5u)  ? TK_WHILE : TK_IDENT;
        default: return TK_IDENT;
    }
}

// ============================================================
// Literal helpers
// ============================================================
struct EscResult { int val; uint next_i; };

inline EscResult decode_escape_char(device const uchar* s, uint i, uint end) {
    if (i >= end) { EscResult r; r.val = 0; r.next_i = i; return r; }
    uchar c = s[i++];
    EscResult r;
    switch ((int)c) {
        case 'a':  r.val = 7;  r.next_i = i; return r;
        case 'b':  r.val = 8;  r.next_i = i; return r;
        case 'f':  r.val = 12; r.next_i = i; return r;
        case 'n':  r.val = 10; r.next_i = i; return r;
        case 'r':  r.val = 13; r.next_i = i; return r;
        case 't':  r.val = 9;  r.next_i = i; return r;
        case 'v':  r.val = 11; r.next_i = i; return r;
        case '\\': r.val = 92; r.next_i = i; return r;
        case '\'': r.val = 39; r.next_i = i; return r;
        case '"':  r.val = 34; r.next_i = i; return r;
        case '?':  r.val = 63; r.next_i = i; return r;
        case 'e':  r.val = 27; r.next_i = i; return r;
        case 'x': {
            int val = 0;
            while (i < end && lex_is_xdigit(s[i])) {
                uchar d = s[i++];
                int v = (d >= '0' && d <= '9') ? ((int)d - '0') :
                        (d >= 'a' && d <= 'f') ? ((int)d - 'a' + 10) :
                                                 ((int)d - 'A' + 10);
                val = (val << 4) | v;
            }
            r.val = val; r.next_i = i; return r;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = (int)c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | ((int)s[i] - '0');
                    i++;
                }
                r.val = val; r.next_i = i; return r;
            }
            r.val = (int)c; r.next_i = i; return r;
    }
}

struct IntParseResult { ulong val; ushort flags; };

inline IntParseResult parse_int_token(device const uchar* s, uint len, bool is_hex) {
    ushort fl = is_hex ? (ushort)TF_HEX : (ushort)0;
    ulong v = 0;
    uint i = 0;
    if (is_hex) {
        i = 2;
        while (i < len && lex_is_xdigit(s[i])) {
            uchar c = s[i++];
            uint d = (c >= '0' && c <= '9') ? ((uint)c - '0') :
                     (c >= 'a' && c <= 'f') ? ((uint)c - 'a' + 10u) :
                                               ((uint)c - 'A' + 10u);
            v = (v << 4) | (ulong)d;
        }
    } else if (len >= 2u && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
        i = 2;
        while (i < len && (s[i] == '0' || s[i] == '1')) {
            v = (v << 1) | (ulong)((int)s[i] - '0');
            i++;
        }
    } else if (s[0] == '0' && len > 1u) {
        i = 1;
        while (i < len && s[i] >= '0' && s[i] <= '7') {
            v = (v << 3) | (ulong)((int)s[i] - '0');
            i++;
        }
    } else {
        while (i < len && lex_is_digit(s[i])) {
            v = v * 10UL + (ulong)((int)s[i] - '0');
            i++;
        }
    }
    int lcnt = 0;
    while (i < len) {
        uchar c = s[i++];
        if (c == 'u' || c == 'U') fl |= (ushort)TF_UNSIGNED;
        else if (c == 'l' || c == 'L') lcnt++;
    }
    if (lcnt >= 2) fl |= (ushort)TF_LLONG;
    else if (lcnt == 1) fl |= (ushort)TF_LONG;
    IntParseResult r;
    r.val = v;
    r.flags = fl;
    return r;
}

// ============================================================
// Pass 3: Parallel token classifier
// ============================================================
kernel void k_lex_classify_tokens(device const uchar* src [[buffer(0)]],
                                  device uchar* d_kind [[buffer(1)]],
                                  device const uint* d_off [[buffer(2)]],
                                  device const uint* d_len [[buffer(3)]],
                                  device ulong* d_val [[buffer(4)]],
                                  device ushort* d_flags [[buffer(5)]],
                                  constant uint& total_tokens [[buffer(6)]],
                                  device uint* d_float_tok_ids [[buffer(7)]],
                                  device atomic_uint* d_float_count [[buffer(8)]],
                                  constant uint& float_cap [[buffer(9)]],
                                  uint gid [[thread_position_in_grid]])
{
    if (gid >= total_tokens) return;

    uchar k = d_kind[gid];
    if (k != TK_IDENT && k != TK_INT && k != TK_CHAR) {
        return;
    }

    uint off = d_off[gid];
    uint len = d_len[gid];
    device const uchar* s = src + off;

    if (k == TK_IDENT) {
        uchar c0 = s[0];
        ulong h = 14695981039346656037UL;
        h ^= (ulong)c0;
        h *= 1099511628211UL;
        for (uint q = 1u; q < len; q++) {
            h ^= (ulong)s[q];
            h *= 1099511628211UL;
        }
        if (h == 0UL) h = 1UL;
        int kw = classify_keyword_hash_fast(c0, h, len);
        if (kw != TK_IDENT) {
            d_kind[gid] = (uchar)kw;
        } else {
            d_val[gid] = h;
        }
    } else if (k == TK_INT) {
        if (len == 1u) {
            d_val[gid] = (ulong)((uint)s[0] - (uint)'0');
            return;
        }
        bool is_hex = (len >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
        bool is_float = false;
        for (uint q = 0u; q < len; q++) {
            uchar c = s[q];
            if (c == '.') { is_float = true; break; }
            if (!is_hex && (c == 'e' || c == 'E')) { is_float = true; break; }
            if (is_hex && (c == 'p' || c == 'P')) { is_float = true; break; }
        }
        if (is_float) {
            d_kind[gid] = (uchar)TK_FLOAT;
            ushort fl = 0u;
            uchar last = s[len - 1u];
            if (last == 'f' || last == 'F') fl = (ushort)TF_FLOAT32;
            else if (last == 'l' || last == 'L') fl = (ushort)TF_LDOUBLE;
            d_flags[gid] = fl;
            d_val[gid] = 0UL;
            uint pos = atomic_fetch_add_explicit(d_float_count, 1u, memory_order_relaxed);
            if (pos < float_cap) d_float_tok_ids[pos] = gid;
        } else {
            IntParseResult ip = parse_int_token(s, len, is_hex);
            d_val[gid] = ip.val;
            if (ip.flags != 0u) d_flags[gid] = ip.flags;
        }
    } else { // TK_CHAR
        uint ci = ((d_flags[gid] & (ushort)TF_WIDE) != 0u) ? 2u : 1u;
        uint cend = (len > 0u) ? (len - 1u) : 0u;
        ulong ch = 0UL;
        while (ci < cend) {
            int cv;
            if (s[ci] == '\\') {
                EscResult er = decode_escape_char(s, ci + 1u, cend);
                ci = er.next_i;
                cv = er.val;
            } else {
                cv = (int)s[ci];
                ci++;
            }
            ch = (ch << 8) | (ulong)(cv & 0xFF);
        }
        d_val[gid] = ch;
    }
}
