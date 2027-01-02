#ifdef __METAL_VERSION__
#include <metal_stdlib>
#endif
#include "decl_common.metal"
#ifdef __METAL_VERSION__
using namespace metal;
#endif

constant uint DECL_MAX_WORKERS = 512u;

// ============================================================
// Per-TU scratch layout (device memory, explicit stacks, NO recursion)
// ============================================================
struct DeclEnv;
struct DeclScratch;

struct ParamTask {
    uint start;
    uint end;
    uint out_idx;
};

struct DeclChunk {
    uchar op;      // 0 = PTR, 1 = ARRAY, 2 = FUNC
    uchar flag;    // ptr: is_const
    ushort _pad;
    uint a;        // array len / params start
    uint b;        // func: params_count | variadic<<31
};

struct DeclLevel {
    uchar ptr_count;
    uchar state;   // 0 = start (pointers+direct), 1 = suffix loop
    uchar _pad0;
    uchar _pad1;
    uchar ptr_quals[8];
};

struct DeclResult {
    uint tid;
    uint end_pos;
    uint name_off;
    uint name_len;
    ulong name_hash;
    uint have_name;
    uint sec_off;
    uint sec_len;
    uint aligned;
    uint weak;
};

struct ExprVal {
    ulong u;
    uint str_len;
    uchar is_unsigned;
    uchar is_float;
    uchar is_str;
    uchar width;
};

struct ExprOp {
    uchar kind;
    uchar unary;
    ushort prec;
    uint tid;
    ExprVal a;
    ExprVal b;
};

struct InitFrame {
    uint type_id;
    uint base_off;
    uint next_idx;
    uint max_idx;
    uint range_count;   // number of extra copies (hi - lo) for [lo ... hi]
    uint range_stride;  // element stride in bytes
    uchar expect_sep;
    uchar is_union;
    uchar _pad0;
    uchar _pad1;
    uchar has_range;
    uchar _rpad0;
    uchar _rpad1;
    uchar _rpad2;
};

struct ParserCtx {
    uint kind;          // 0 = top level, 1 = struct/union body
    uint is_union;
    uint type_id;
    uint fields_start;
    uint fields_count;
    uint pos;
    uint end_tok;
    uint phase;         // 0 = need decl, 1 = specifiers, 2 = declarators
    uint storage;
    uint quals;
    uint attr_packed;
    uint attr_weak;
    uint attr_aligned;
    uint attr_sec_off;
    uint attr_sec_len;
    uint spec_flags;
    uint base_tid;      // UINT_MAX if not resolved
    uint pending_packed;
    uint pending_aligned;
    uint slot;
};

struct DeclAttrs {
    uint packed;
    uint weak;
    uint aligned;
    uint alias_off;
    uint alias_len;
    uint sec_off;
    uint sec_len;
    uint transparent;
};

struct DeclEnv {
    device const uchar* src;
    device const uchar* tok_kind;
    device const uint*  tok_off;
    device const uint*  tok_len;
    device const ulong* tok_val;
    device const ushort* tok_flags;
    device const uint*  tok_match;
    device TypeRec*     types;
    device FieldRec*    fields;
    device FuncParamRec* params;
    device SymRec*      syms;
    device uchar*       synth;
    device uchar*       rodata;
    device uchar*       data;
    device DeclDataReloc* drel;
    device FuncJob*     jobs;
    device int32_t*     sym_hash;
    device int32_t*     tag_hash;
    device DeclTuSlice* sl;
    device DeclScratch* sc;
    uint tu_id;
    uint tok_start;
    uint tok_end;
    uint num_synth_syms;
};

struct DeclScratch {
    DeclEnv env;
    ParamTask tasks[512];
    uint task_head;
    uint task_tail;
    DeclChunk chunks[24];
    uint nchunks;
    DeclLevel levels[16];
    DeclResult dres;
    ExprVal ex_vals[128];
    ExprOp ex_ops[128];
    InitFrame iframes[32];
    ParserCtx ctxs[16];
    FieldRec pending_fields[1024];
    ushort pending_field_align[1024];
    DeclDataReloc range_tmpl[64];
    uint pending_field_top;
    ushort pack_align;
    ushort pack_sp;
    ushort pack_stack[8];
};


static_assert(sizeof(DeclScratch) <= DECL_TU_SCRATCH_BYTES, "DeclScratch too large");

// Forward declarations (all helpers form a strict DAG: no recursion)
inline uint lst_looks_like_type_start(device DeclEnv* E, uint pos);
inline uint parse_type_name_leaf(device DeclEnv* E, uint pos, thread uint* out_end);
inline uint parse_type_name_light(device DeclEnv* E, uint pos, thread uint* out_end);
inline ExprVal eval_const_expr(device DeclEnv* E, uint start, thread uint* out_end);
inline ExprVal eval_const_expr_until(device DeclEnv* E, uint start, uint limit, thread uint* out_end);
inline void decl_drain_tasks(device DeclEnv* E);
inline void decl_parse_param_task(device DeclEnv* E, ParamTask t);
inline uint decl_parse_declarator(device DeclEnv* E, uint start, uint limit, uint base_tid);
inline uint decl_typeof_infer(device DeclEnv* E, uint start, uint end_pos);
inline uint decl_emit_global_init(device DeclEnv* E, uint type_id, uint start_pos,
                                  uint align_override, thread uint* out_off,
                                  thread uint* out_size, thread uint* out_is_bss);

// ============================================================
// Token helpers
// ============================================================
inline uchar dtk(device DeclEnv* E, uint i) {
    if (i >= E->tok_end) return (uchar)TK_EOF;
    return E->tok_kind[i];
}
inline uint decl_tok_int128_unsigned(device DeclEnv* E, uint pos) {
    if (pos >= E->tok_end || E->tok_kind[pos] != (uchar)TK_INT128) return 0u;
    if (E->tok_len[pos] >= 3u && E->src[E->tok_off[pos] + 2u] == (uchar)'u') return 1u;
    return 0u;
}

inline uint dtok_src_off(device DeclEnv* E, uint i) {
    if (i >= E->tok_end) return 0u;
    return E->tok_off[i];
}

inline uint dtok_src_len(device DeclEnv* E, uint i) {
    if (i >= E->tok_end) return 0u;
    return E->tok_len[i];
}

inline ulong dtok_hash(device DeclEnv* E, uint i) {
    return E->tok_val[i];
}

inline void decl_err(device DeclEnv* E, int code, uint tok) {
    device DeclTuSlice* sl = E->sl;
    if (sl->error_code == 0) {
        sl->error_code = code;
        sl->error_tok = tok;
    }
}

inline uint decl_find_match(device DeclEnv* E, uint open_pos) {
    uchar k0 = dtk(E, open_pos);
    if (k0 == (uchar)TK_EOF) return open_pos;
    if (k0 == (uchar)TK_LBRACE) {
        uint m = E->tok_match[open_pos];
        if (m != 0xFFFFFFFFu && m > open_pos && m < E->tok_end) return m;
    }
    int depth = 1;
    uint i = open_pos + 1u;
    while (i < E->tok_end) {
        uchar k = E->tok_kind[i];
        if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) depth++;
        else if (k == (uchar)TK_RPAREN || k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE) {
            depth--;
            if (depth == 0) return i;
        }
        i++;
    }
    return open_pos;
}

inline void decl_skip_balanced(device DeclEnv* E, thread uint* io_pos) {
    uint p = *io_pos;
    uchar k = dtk(E, p);
    if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) {
        uint m = decl_find_match(E, p);
        *io_pos = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
    }
}
inline uint decl_is_pragma_ident(device DeclEnv* E, uint pos) {
    if (pos >= E->tok_end || dtk(E, pos) != (uchar)TK_IDENT) return 0u;
    if (E->tok_len[pos] != 7u) return 0u;
    uint o = E->tok_off[pos];
    return (E->src[o] == '_' && E->src[o+1] == 'P' && E->src[o+2] == 'r' &&
            E->src[o+3] == 'a' && E->src[o+4] == 'g' && E->src[o+5] == 'm' &&
            E->src[o+6] == 'a') ? 1u : 0u;
}
inline uint decl_skip_pragma_stmt(device DeclEnv* E, uint pos) {
    uint q = pos + 1u;
    if (q < E->tok_end && dtk(E, q) == (uchar)TK_LPAREN) {
        uint m = decl_find_match(E, q);
        q = (m > q && m + 1u < E->tok_end) ? (m + 1u) : ((m > q) ? E->tok_end : q + 1u);
    }
    if (q < E->tok_end && dtk(E, q) == (uchar)TK_SEMI) q++;
    return q;
}

// Attribute parsing: returns flags in attrs and advances *io_pos past the
// attribute / _Alignas construct.
inline void decl_parse_attributes(device DeclEnv* E, thread uint* io_pos, thread DeclAttrs* attrs) {
    uint p = *io_pos;
    while (p < E->tok_end) {
        if (decl_is_pragma_ident(E, p) != 0u) { p = decl_skip_pragma_stmt(E, p); continue; }
        uchar k = dtk(E, p);
        if (k == (uchar)TK_ATTRIBUTE) {
            p++;
            if (dtk(E, p) != (uchar)TK_LPAREN) break;
            uint m1 = decl_find_match(E, p);
            p++;
            if (dtk(E, p) == (uchar)TK_LPAREN) {
                uint m2 = decl_find_match(E, p);
                // scan top-level tokens inside inner parens
                uint q = p + 1u;
                while (q < m2) {
                    uchar qk = dtk(E, q);
                    if (qk == (uchar)TK_IDENT) {
                        ulong h = E->tok_val[q];
                        if (h == 0x7c0eb75a95a7af41UL || h == 0xec2336d63884368dUL) { // packed / __packed__
                            attrs->packed = 1u;
                            q++;
                        } else if (h == 0xd8a1f5836414229fUL || h == 0x9872d07c366c6967UL) { // aligned / __aligned__
                            uint al = 16u;
                            q++;
                            if (dtk(E, q) == (uchar)TK_LPAREN) {
                                uint am = decl_find_match(E, q);
                                uint q0 = q + 1u;
                                if (q0 < am) {
                                    uint ep = q0;
                                    ExprVal av = eval_const_expr(E, q0, &ep);
                                    long val = (long)av.u;
                                    if (av.is_float != 0u || val < 1L || val > 4096L ||
                                        ((val & (val - 1L)) != 0L)) {
                                        decl_err(E, DECL_ERR_SYNTAX, q0);
                                        al = 1u;
                                    } else {
                                        al = (uint)val;
                                    }
                                }
                                q = am + 1u;
                            }
                            if (al > attrs->aligned) attrs->aligned = al;
                        } else if (h == 0x3d7317f619e1ab29UL || h == 0x1d093bef2d9da0cdUL) { // weak / __weak__
                            attrs->weak = 1u; q++;
                        } else if (h == 0xa699eae1563fe6ecUL || h == 0x7a48c1cb52a9cdfcUL) { // section / __section__
                            q++;
                            if (dtk(E, q) == (uchar)TK_LPAREN) {
                                uint sm = decl_find_match(E, q);
                                uint sq = q + 1u;
                                uint nstr = 0u;
                                uint first_off = 0u, first_len = 0u;
                                uint total_len = 0u;
                                for (uint r = sq; r < sm; r++) {
                                    if (dtk(E, r) == (uchar)TK_STR) {
                                        uint so = E->tok_off[r], slen = E->tok_len[r];
                                        uint qoff = so;
                                        while (slen > 0u && E->src[qoff] != (uchar)'"') { qoff++; slen--; }
                                        if (slen >= 2u) {
                                            if (nstr == 0u) { first_off = qoff + 1u; first_len = slen - 2u; }
                                            total_len += slen - 2u;
                                            nstr++;
                                        }
                                    }
                                }
                                if (nstr == 1u && first_len > 0u) {
                                    attrs->sec_off = first_off;
                                    attrs->sec_len = first_len;
                                } else if (nstr > 1u && total_len > 0u) {
                                    uint dst_off = E->sl->synth_size;
                                    if (dst_off + total_len <= E->sl->synth_cap) {
                                        uint cur = dst_off;
                                        for (uint r = sq; r < sm; r++) {
                                            if (dtk(E, r) == (uchar)TK_STR) {
                                                uint so = E->tok_off[r], slen = E->tok_len[r];
                                                uint qoff = so;
                                                while (slen > 0u && E->src[qoff] != (uchar)'"') { qoff++; slen--; }
                                                if (slen >= 2u) {
                                                    uint pl = slen - 2u;
                                                    for (uint k2 = 0u; k2 < pl; k2++) E->synth[cur++] = E->src[qoff + 1u + k2];
                                                }
                                            }
                                        }
                                        E->sl->synth_size = cur;
                                        attrs->sec_off = dst_off | 0x80000000u;
                                        attrs->sec_len = total_len;
                                    }
                                }
                                q = sm + 1u;
                            }
                        } else if (h == 0x44ee386af95d3c39UL || h == 0x13c4d3dd0d528a55UL) { // transparent_union / __transparent_union__
                            attrs->transparent = 1u;
                            q++;
                        } else if (h == 0x509220bb65a646b7UL || h == 0x7f5dfe6f8779321bUL) { // alias / __alias__
                            q++;
                            if (dtk(E, q) == (uchar)TK_LPAREN) {
                                uint sm = decl_find_match(E, q);
                                uint sq = q + 1u;
                                while (sq < sm) {
                                    if (dtk(E, sq) == (uchar)TK_STR) {
                                        uint so = E->tok_off[sq], slen = E->tok_len[sq];
                                        uint qoff = so;
                                        while (slen > 0u && E->src[qoff] != (uchar)'"') { qoff++; slen--; }
                                        if (slen >= 2u) { attrs->alias_off = qoff + 1u; attrs->alias_len = slen - 2u; }
                                        break;
                                    }
                                    sq++;
                                }
                                q = sm + 1u;
                            }
                        } else {
                            q++;
                            if (dtk(E, q) == (uchar)TK_LPAREN) {
                                uint sm = decl_find_match(E, q);
                                q = sm + 1u;
                            }
                        }
                    } else if (qk == (uchar)TK_LPAREN || qk == (uchar)TK_LBRACK || qk == (uchar)TK_LBRACE) {
                        uint sm = decl_find_match(E, q);
                        q = sm + 1u;
                    } else {
                        q++;
                    }
                }
                p = m2 + 1u;
                if (p < E->tok_end && dtk(E, p) == (uchar)TK_RPAREN) p++;
                if (m1 >= m2) p = m1 + 1u;
            } else {
                p = m1 + 1u;
            }
            continue;
        }
        if (k == (uchar)TK_ALIGNAS) {
            p++;
            if (dtk(E, p) == (uchar)TK_LPAREN) {
                uint am = decl_find_match(E, p);
                uint q = p + 1u;
                uint al = 0u;
                if (lst_looks_like_type_start(E, q) != 0u) {
                    uint ep = q;
                    uint tid = parse_type_name_light(E, q, &ep);
                    if (tid != 0xFFFFFFFFu && tid < E->sl->num_types) al = E->types[tid].align;
                } else {
                    uint ep = q;
                    ExprVal v = eval_const_expr(E, q, &ep);
                    long val = (long)v.u;
                    if (v.is_float != 0u || val < 1L || val > 4096L ||
                        ((val & (val - 1L)) != 0L)) {
                        decl_err(E, DECL_ERR_SYNTAX, q);
                        al = 1u;
                    } else {
                        al = (uint)val;
                    }
                }
                if (al > attrs->aligned) attrs->aligned = al;
                p = am + 1u;
            }
            continue;
        }
        break;
    }
    *io_pos = p;
}

// ============================================================
// Pure integer helpers
// ============================================================
inline uint decl_mask_width(uint w) {
    if (w >= 8u) return 8u;
    if (w == 0u) return 1u;
    return w;
}

inline ulong decl_width_mask(uint width_bytes) {
    uint w = decl_mask_width(width_bytes);
    if (w >= 8u) return 0xFFFFFFFFFFFFFFFFUL;
    return (1UL << (w * 8u)) - 1UL;
}

union DeclMaskU { ulong u; long i; };

inline ulong decl_sign_extend(ulong v, uint width_bytes) {
    uint w = decl_mask_width(width_bytes);
    if (w >= 8u) return v;
    uint bits = w * 8u;
    ulong m = (1UL << bits) - 1UL;
    v &= m;
    if ((v & (1UL << (bits - 1u))) != 0UL) v |= ~m;
    return v;
}

inline ExprVal decl_ex_int(ulong bits, uint width_bytes, uint is_unsigned) {
    ExprVal v;
    uint w = decl_mask_width(width_bytes);
    if (w < 4u) { w = 4u; is_unsigned = 0u; } // integer promotion
    if (is_unsigned) bits &= decl_width_mask(w);
    else bits = decl_sign_extend(bits, w);
    v.u = bits;
    v.str_len = 0u;
    v.is_unsigned = (uchar)is_unsigned;
    v.is_float = 0u;
    v.is_str = 0u;
    v.width = (uchar)w;
    return v;
}

inline ExprVal decl_ex_int_raw(ulong bits, uint width_bytes, uint is_unsigned) {
    ExprVal v;
    uint w = decl_mask_width(width_bytes);
    if (is_unsigned) bits &= decl_width_mask(w);
    else bits = decl_sign_extend(bits, w);
    v.u = bits;
    v.str_len = 0u;
    v.is_unsigned = (uchar)is_unsigned;
    v.is_float = 0u;
    v.is_str = 0u;
    v.width = (uchar)w;
    return v;
}

inline int decl_ex_truth(ExprVal v) {
    if (v.is_float != 0u) {
        // zero if exponent+mantissa bits all zero (ignore sign)
        return ((v.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL) ? 1 : 0;
    }
    return (v.u != 0UL) ? 1 : 0;
}

inline ExprVal decl_ex_convert(ExprVal v, uint width_bytes, uint is_unsigned) {
    uint w = decl_mask_width(width_bytes);
    if (v.is_float != 0u) {
        ulong bits = v.u;
        if (is_unsigned != 0u) {
            ulong uv = f64_bits_to_u64(bits);
            return decl_ex_int_raw(uv, w, 1u);
        }
        long iv = f64_bits_to_i64(bits);
        return decl_ex_int_raw((ulong)iv, w, 0u);
    }
    if (is_unsigned != 0u) {
        ulong val = v.u;
        if (v.is_unsigned == 0u && v.width < w) val = (ulong)(long)v.u; // sign extended already
        return decl_ex_int_raw(val, w, 1u);
    }
    if (v.is_unsigned != 0u && v.width < w) {
        // zero-extend small unsigned
        ulong val = v.u & decl_width_mask(v.width);
        return decl_ex_int_raw(val, w, 0u);
    }
    return decl_ex_int_raw(v.u, w, 0u);
}

inline ExprVal decl_ex_promote(ExprVal v) {
    if (v.is_float != 0u) return v;
    if (v.width < 4u) return decl_ex_int_raw(v.u, 4u, 0u);
    return v;
}

inline ExprVal decl_ex_make_float(ulong bits64) {
    ExprVal r;
    r.u = bits64;
    r.str_len = 0u;
    r.is_unsigned = 0u;
    r.is_float = 1u;
    r.is_str = 0u;
    r.width = 8u;
    return r;
}

inline ExprVal decl_ex_to_float64(ExprVal v) {
    if (v.is_float != 0u) return v;
    ulong bits;
    if (v.is_unsigned != 0u) {
        bits = u64_to_f64_bits(v.u & decl_width_mask(v.width));
    } else {
        bits = i64_to_f64_bits((long)v.u);
    }
    return decl_ex_make_float(bits);
}

// -2 = unordered (NaN), -1 = a<b, 0 = equal, 1 = a>b.
inline int decl_f64_cmp_bits(ulong a, ulong b) {
    ulong absmask = 0x7FFFFFFFFFFFFFFFUL;
    ulong amag = a & absmask;
    ulong bmag = b & absmask;
    uint a_nan = ((amag >> 52) == 0x7FFUL) && ((amag & 0xFFFFFFFFFFFFFUL) != 0UL);
    uint b_nan = ((bmag >> 52) == 0x7FFUL) && ((bmag & 0xFFFFFFFFFFFFFUL) != 0UL);
    if (a_nan != 0u || b_nan != 0u) return -2;
    if (amag == 0UL && bmag == 0UL) return 0; // +0 == -0
    if (a == b) return 0;
    uint aneg = (uint)(a >> 63);
    uint bneg = (uint)(b >> 63);
    if (aneg != bneg) return (aneg != 0u) ? -1 : 1;
    int mag = (amag < bmag) ? -1 : 1;
    return (aneg != 0u) ? -mag : mag;
}

inline ExprVal decl_ex_cast(device DeclEnv* E, ExprVal v, uint tid) {
    if (tid >= E->sl->num_types) return v;
    TypeRec t = E->types[tid];
    if (v.is_str == 2u) {
        // Symbolic function/object address remains a non-null pointer constant
        // through pointer / 64-bit integer casts.
        if (t.kind == (uchar)TY_PTR || t.kind == (uchar)TY_VA_LIST ||
            ((t.kind == (uchar)TY_U64 || t.kind == (uchar)TY_I64) && t.size >= 8u)) {
            v.width = 8u;
            v.is_unsigned = 1u;
            return v;
        }
        if (t.kind == (uchar)TY_BOOL) return decl_ex_int_raw(1UL, 1u, 1u);
        return v;
    }
    if (t.kind == (uchar)TY_BOOL) {
        long b = 0;
        if (v.is_float != 0u) b = decl_ex_truth(v);
        else b = (v.u != 0UL) ? 1 : 0;
        return decl_ex_int_raw((ulong)b, 1u, 1u);
    }
    if (t.kind == (uchar)TY_F32 || t.kind == (uchar)TY_F64 || t.kind == (uchar)TY_F80) {
        uint target_f32 = (t.kind == (uchar)TY_F32) ? 1u : 0u;
        if (v.is_float != 0u) {
            uint f32 = f64_bits_to_f32_bits(v.u);
            return decl_ex_make_float(target_f32 ? f32_bits_to_f64_bits(f32) : v.u);
        }
        if (target_f32 != 0u) {
            uint f32;
            if (v.is_unsigned != 0u) f32 = u64_to_f32_bits(v.u & decl_width_mask(v.width));
            else f32 = i64_to_f32_bits((long)v.u);
            return decl_ex_make_float(f32_bits_to_f64_bits(f32));
        }
        ulong bits;
        if (v.is_unsigned != 0u) bits = u64_to_f64_bits(v.u & decl_width_mask(v.width));
        else bits = i64_to_f64_bits((long)v.u);
        return decl_ex_make_float(bits);
    }
    if (t.kind == (uchar)TY_PTR || t.kind == (uchar)TY_VA_LIST) {
        return decl_ex_convert(v, 8u, 1u);
    }
    if (t.kind == (uchar)TY_I128 || t.kind == (uchar)TY_U128) {
        if (v.is_float != 0u || v.width > 8u) {
            decl_err(E, DECL_ERR_UNSUPPORTED, 0u);
            return decl_ex_int_raw(0UL, 4u, 0u);
        }
        ExprVal r = decl_ex_int_raw(v.u, 8u, t.is_unsigned != 0u ? 1u : 0u);
        r.width = 16u; // marker: 128-bit value (ops rejected as unsupported)
        return r;
    }
    if (t.kind == (uchar)TY_ENUM) {
        uint ew = (t.size == 1u) ? 1u : (t.size == 2u) ? 2u : (t.size >= 8u) ? 8u : 4u;
        return decl_ex_convert(v, ew, t.is_unsigned != 0u ? 1u : 0u);
    }
    // integer
    uint w = (t.size == 1u) ? 1u : (t.size == 2u) ? 2u : (t.size >= 8u) ? 8u : 4u;
    return decl_ex_convert(v, w, t.is_unsigned != 0u ? 1u : 0u);
}

inline ExprVal decl_ex_unary(device DeclEnv* E, uchar kind, ExprVal v);

inline ExprVal decl_ex_binary(device DeclEnv* E, uchar kind, ExprVal a, ExprVal b) {
    if (kind == (uchar)TK_COMMA) return b;
    if (a.is_str == 2u || b.is_str == 2u) {
        if (kind == (uchar)TK_EQ || kind == (uchar)TK_NE) {
            uint eq = 0u;
            if (a.is_str == 2u && b.is_str == 2u) {
                eq = (a.str_len == b.str_len) ? 1u : 0u;
            } else {
                ExprVal o = (a.is_str == 2u) ? b : a;
                uint other_zero = (o.is_str == 0u && o.is_float == 0u && o.u == 0UL) ? 1u : 0u;
                // A symbol address is non-null; comparing against integer 0 is false.
                eq = other_zero ? 0u : 0u;
            }
            uint r = (kind == (uchar)TK_NE) ? (eq ? 0u : 1u) : (eq ? 1u : 0u);
            return decl_ex_int_raw((ulong)r, 4u, 0u);
        }
        // Non-comparison arithmetic on a symbol pointer is not constant.
        if (kind == (uchar)TK_PLUS || kind == (uchar)TK_MINUS) return (a.is_str == 2u) ? a : b;
        return a;
    }
    if (kind == (uchar)TK_LAND) {
        int r = (decl_ex_truth(a) != 0 && decl_ex_truth(b) != 0) ? 1 : 0;
        return decl_ex_int_raw((ulong)r, 4u, 0u);
    }
    if (kind == (uchar)TK_LOR) {
        int r = (decl_ex_truth(a) != 0 || decl_ex_truth(b) != 0) ? 1 : 0;
        return decl_ex_int_raw((ulong)r, 4u, 0u);
    }
    if (a.is_float != 0u || b.is_float != 0u) {
        ExprVal fa = decl_ex_to_float64(a);
        ExprVal fb = decl_ex_to_float64(b);
        if (kind == (uchar)TK_PLUS)  return decl_ex_make_float(f64_bits_add(fa.u, fb.u));
        if (kind == (uchar)TK_MINUS) return decl_ex_make_float(f64_bits_sub(fa.u, fb.u));
        if (kind == (uchar)TK_STAR)  return decl_ex_make_float(f64_bits_mul(fa.u, fb.u));
        if (kind == (uchar)TK_SLASH) return decl_ex_make_float(f64_bits_div(fa.u, fb.u));
        if (kind == (uchar)TK_EQ || kind == (uchar)TK_NE ||
            kind == (uchar)TK_LT || kind == (uchar)TK_LE ||
            kind == (uchar)TK_GT || kind == (uchar)TK_GE) {
            int cmp = decl_f64_cmp_bits(fa.u, fb.u);
            int r = 0;
            if (kind == (uchar)TK_EQ) r = (cmp == 0) ? 1 : 0;
            else if (kind == (uchar)TK_NE) r = (cmp != 0) ? 1 : 0;
            else if (cmp == -2) r = 0;
            else if (kind == (uchar)TK_LT) r = (cmp < 0) ? 1 : 0;
            else if (kind == (uchar)TK_LE) r = (cmp <= 0) ? 1 : 0;
            else if (kind == (uchar)TK_GT) r = (cmp > 0) ? 1 : 0;
            else if (kind == (uchar)TK_GE) r = (cmp >= 0) ? 1 : 0;
            return decl_ex_int_raw((ulong)r, 4u, 0u);
        }
        decl_err(E, DECL_ERR_UNSUPPORTED, 0u);
        return decl_ex_int_raw(0UL, 4u, 0u);
    }
    ExprVal pa = decl_ex_promote(a);
    ExprVal pb = decl_ex_promote(b);
    if (pa.width > 8u || pb.width > 8u) {
        decl_err(E, DECL_ERR_UNSUPPORTED, 0u);
        return decl_ex_int_raw(0UL, 4u, 0u);
    }
    if (kind == (uchar)TK_SHL || kind == (uchar)TK_SHR) {
        // Shifts: result has the promoted LHS type ONLY.
        uint w = pa.width;
        uint uns = pa.is_unsigned;
        uint sh = (uint)(pb.u & 63UL);
        ulong ua = pa.u;
        ulong mask = decl_width_mask(w);
        ulong res = 0UL;
        if (kind == (uchar)TK_SHL) {
            if (sh < w * 8u) res = (ua << sh) & mask;
            else res = 0UL;
        } else {
            if (sh >= w * 8u) {
                if (uns == 0u && (long)ua < 0L) res = ~0UL;
                else res = 0UL;
            } else if (uns != 0u) {
                res = (ua & mask) >> sh;
            } else {
                res = (ulong)((long)ua >> sh);
            }
        }
        return decl_ex_int_raw(res, w, uns);
    }
    uint wa = pa.width;
    uint wb = pb.width;
    uint w = (wa > wb) ? wa : wb;
    uint uns;
    if (pa.is_unsigned == pb.is_unsigned) uns = pa.is_unsigned;
    else if (wa == wb) uns = 1u;
    else if (wa > wb) uns = pa.is_unsigned;
    else uns = pb.is_unsigned;
    ExprVal ca = decl_ex_convert(pa, w, uns);
    ExprVal cb = decl_ex_convert(pb, w, uns);
    ulong ua = ca.u;
    ulong ub = cb.u;
    long la = (long)ua;
    long lb = (long)ub;
    ulong res = 0UL;
    switch (kind) {
        case TK_PLUS: res = ua + ub; break;
        case TK_MINUS: res = ua - ub; break;
        case TK_STAR: res = ua * ub; break;
        case TK_SLASH:
            if (ub == 0UL) res = 0UL;
            else if (uns != 0u) res = ua / ub;
            else {
                if (la == (long)0x8000000000000000UL && lb == -1L) res = (ulong)la;
                else res = (ulong)(la / lb);
            }
            break;
        case TK_PERCENT:
            if (ub == 0UL) res = 0UL;
            else if (uns != 0u) res = ua % ub;
            else {
                if (la == (long)0x8000000000000000UL && lb == -1L) res = 0UL;
                else res = (ulong)(la % lb);
            }
            break;
        case TK_AMP: res = ua & ub; break;
        case TK_PIPE: res = ua | ub; break;
        case TK_CARET: res = ua ^ ub; break;
        case TK_EQ: return decl_ex_int_raw((ua == ub) ? 1UL : 0UL, 4u, 0u);
        case TK_NE: return decl_ex_int_raw((ua != ub) ? 1UL : 0UL, 4u, 0u);
        case TK_LT: return decl_ex_int_raw((uns != 0u ? (ua < ub) : (la < lb)) ? 1UL : 0UL, 4u, 0u);
        case TK_LE: return decl_ex_int_raw((uns != 0u ? (ua <= ub) : (la <= lb)) ? 1UL : 0UL, 4u, 0u);
        case TK_GT: return decl_ex_int_raw((uns != 0u ? (ua > ub) : (la > lb)) ? 1UL : 0UL, 4u, 0u);
        case TK_GE: return decl_ex_int_raw((uns != 0u ? (ua >= ub) : (la >= lb)) ? 1UL : 0UL, 4u, 0u);
        default: res = 0UL; break;
    }
    return decl_ex_int_raw(res, w, uns);
}

inline ExprVal decl_ex_unary(device DeclEnv* E, uchar kind, ExprVal v) {
    if (kind == (uchar)TK_PLUS) {
        if (v.is_float != 0u) return v;
        return decl_ex_promote(v);
    }
    if (kind == (uchar)TK_MINUS) {
        if (v.is_float != 0u) { v.u = f64_bits_neg(v.u); return v; }
        ExprVal p = decl_ex_promote(v);
        if (p.width > 8u) { decl_err(E, DECL_ERR_UNSUPPORTED, 0u); return p; }
        ulong r = (~p.u) + 1UL;
        return decl_ex_int_raw(r, p.width, p.is_unsigned);
    }
    if (kind == (uchar)TK_TILDE) {
        ExprVal p = decl_ex_promote(v);
        if (p.width > 8u) { decl_err(E, DECL_ERR_UNSUPPORTED, 0u); return p; }
        return decl_ex_int_raw(~p.u, p.width, p.is_unsigned);
    }
    if (kind == (uchar)TK_BANG) {
        int t = decl_ex_truth(v);
        return decl_ex_int_raw(t ? 0UL : 1UL, 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_CLZ) {
        uint x = (uint)(v.u & 0xFFFFFFFFUL);
        return decl_ex_int_raw((ulong)((x == 0u) ? 32u : (uint)clz(x)), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_CLZLL) {
        ulong x = v.u;
        return decl_ex_int_raw((ulong)((x == 0UL) ? 64u : (uint)clz(x)), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_CTZ) {
        uint x = (uint)(v.u & 0xFFFFFFFFUL);
        return decl_ex_int_raw((ulong)((x == 0u) ? 32u : (uint)ctz(x)), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_CTZLL) {
        ulong x = v.u;
        return decl_ex_int_raw((ulong)((x == 0UL) ? 64u : (uint)ctz(x)), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_POPCOUNT) {
        uint x = (uint)(v.u & 0xFFFFFFFFUL);
        return decl_ex_int_raw((ulong)popcount(x), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_POPCOUNTLL) {
        return decl_ex_int_raw((ulong)popcount(v.u), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_FFS) {
        uint x = (uint)(v.u & 0xFFFFFFFFUL);
        return decl_ex_int_raw((ulong)((x == 0u) ? 0u : ((uint)ctz(x) + 1u)), 4u, 0u);
    }
    if (kind == (uchar)TK_BUILTIN_FFSLL) {
        ulong x = v.u;
        return decl_ex_int_raw((ulong)((x == 0UL) ? 0u : ((uint)ctz(x) + 1u)), 4u, 0u);
    }
    return v;
}

inline ExprVal decl_ex_ternary(device DeclEnv* E, ExprVal cond, ExprVal a, ExprVal b) {
    int truth = (decl_ex_truth(cond) != 0) ? 1 : 0;
    if (a.is_str != 0u || b.is_str != 0u) return (truth != 0) ? a : b;
    if (a.is_float != 0u || b.is_float != 0u) {
        ExprVal ca = decl_ex_to_float64(a);
        ExprVal cb = decl_ex_to_float64(b);
        return (truth != 0) ? ca : cb;
    }
    ExprVal pa = decl_ex_promote(a);
    ExprVal pb = decl_ex_promote(b);
    if (pa.width > 8u || pb.width > 8u) {
        decl_err(E, DECL_ERR_UNSUPPORTED, 0u);
        return decl_ex_int_raw(0UL, 4u, 0u);
    }
    uint wa = pa.width;
    uint wb = pb.width;
    uint w = (wa > wb) ? wa : wb;
    uint uns;
    if (pa.is_unsigned == pb.is_unsigned) uns = pa.is_unsigned;
    else if (wa == wb) uns = 1u;
    else if (wa > wb) uns = pa.is_unsigned;
    else uns = pb.is_unsigned;
    ExprVal ca = decl_ex_convert(pa, w, uns);
    ExprVal cb = decl_ex_convert(pb, w, uns);
    return (truth != 0) ? ca : cb;
}

// ============================================================
// Light type-name parser (casts, sizeof, _Alignof, offsetof)
// ============================================================
inline uint lst_looks_like_type_start(device DeclEnv* E, uint pos);

inline uint decl_resolve_spec_flags(uint spec, uint opts_flags) {
    // spec bits: 1 void, 2 bool, 4 char, 8 short, 16 int, 32 long, 64 llong,
    // 128 float, 256 double, 512 signed, 1024 unsigned, 2048 int128,
    // 4096 va_list, 8192 longdouble inferred by long+double
    const uint S_VOID = 1u << 0, S_BOOL = 1u << 1, S_CHAR = 1u << 2,
               S_SHORT = 1u << 3, S_INT = 1u << 4, S_LONG = 1u << 5,
               S_LLONG = 1u << 6, S_FLOAT = 1u << 7, S_DOUBLE = 1u << 8,
               S_SIGNED = 1u << 9, S_UNSIGNED = 1u << 10, S_I128 = 1u << 11,
               S_VALIST = 1u << 12;
    uint uns = (spec & S_UNSIGNED) ? 1u : 0u;
    if (spec & S_VALIST) return TID_VA_LIST;
    if (spec & S_VOID) return TID_VOID;
    if (spec & S_BOOL) return TID_BOOL;
    if (spec & S_FLOAT) return TID_F32;
    if (spec & S_DOUBLE) {
        if (spec & (S_LONG | S_LLONG)) return TID_F80;
        return TID_F64;
    }
    if (spec & S_CHAR) {
        if (spec & S_UNSIGNED) return TID_U8;
        if (spec & S_SIGNED) return TID_I8;
        return ((opts_flags & 1u) != 0u) ? TID_U8 : TID_I8;
    }
    if (spec & S_I128) return uns ? TID_U128 : TID_I128;
    if (spec & (S_LLONG)) return uns ? TID_U64 : TID_I64;
    if (spec & S_LONG) return uns ? TID_U64 : TID_I64;
    if (spec & S_SHORT) return uns ? TID_U16 : TID_I16;
    if (spec & (S_INT | S_SIGNED | S_UNSIGNED)) return uns ? TID_U32 : TID_I32;
    if (spec == 0u) return 0xFFFFFFFFu;
    return TID_I32;
}

inline uint lst_parse_specs(device DeclEnv* E, uint pos, thread uint* out_pos) {
    uint spec = 0u;
    uint base = 0xFFFFFFFFu;
    uint p = pos;
    while (p < E->tok_end) {
        uchar k = dtk(E, p);
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT ||
            k == (uchar)TK_EXTENSION || k == (uchar)TK_NORETURN || k == (uchar)TK_REGISTER ||
            k == (uchar)TK_AUTO || k == (uchar)TK_INLINE || k == (uchar)TK_THREAD) {
            p++; continue;
        }
        if (k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_ALIGNAS) {
            DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
            decl_parse_attributes(E, &p, &at);
            continue;
        }
        if (k == (uchar)TK_VOID) { spec |= 1u << 0; p++; continue; }
        if (k == (uchar)TK_BOOL) { spec |= 1u << 1; p++; continue; }
        if (k == (uchar)TK_CHAR_KW) { spec |= 1u << 2; p++; continue; }
        if (k == (uchar)TK_SHORT) { spec |= 1u << 3; p++; continue; }
        if (k == (uchar)TK_INT_KW) { spec |= 1u << 4; p++; continue; }
        if (k == (uchar)TK_LONG) {
            if ((spec & (1u << 5)) != 0u) spec |= 1u << 6;
            else spec |= 1u << 5;
            p++; continue;
        }
        if (k == (uchar)TK_FLOAT_KW) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_DOUBLE) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_SIGNED) { spec |= 1u << 9; p++; continue; }
        if (k == (uchar)TK_UNSIGNED) { spec |= 1u << 10; p++; continue; }
        if (k == (uchar)TK_INT128) {
            spec |= 1u << 11;
            if (decl_tok_int128_unsigned(E, p) != 0u) spec |= 1u << 10;
            p++; continue;
        }
        if (k == (uchar)TK_BUILTIN_VA_LIST) { spec |= 1u << 12; p++; continue; }
        if (k == (uchar)TK_FLOAT32) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_FLOAT64) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_FLOAT32X) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_FLOAT64X) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_TYPEOF) {
            p++;
            if (dtk(E, p) == (uchar)TK_LPAREN) {
                uint m = decl_find_match(E, p);
                if (lst_looks_like_type_start(E, p + 1u) != 0u) {
                    uint ep = p + 1u;
                    uint ty = parse_type_name_light(E, p + 1u, &ep);
                    if (ty != 0xFFFFFFFFu) base = ty;
                } else {
                    base = decl_typeof_infer(E, p + 1u, m);
                }
                p = (m + 1u < E->tok_end) ? (m + 1u) : E->tok_end;
            }
            continue;
        }
        if (k == (uchar)TK_STRUCT || k == (uchar)TK_UNION || k == (uchar)TK_ENUM) {
            p++;
            if (dtk(E, p) == (uchar)TK_IDENT) {
                uint noff = E->tok_off[p];
                uint nlen = E->tok_len[p];
                ulong h = decl_hash_src(E->src, noff, nlen);
                uint tid = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, h, E->src, noff, nlen);
                if (tid != 0xFFFFFFFFu) base = tid;
                p++;
            }
            if (dtk(E, p) == (uchar)TK_LBRACE) {
                // inline struct definition in a light type name: skip body
                uint m = decl_find_match(E, p);
                p = m + 1u;
            }
            if (base == 0xFFFFFFFFu) {
                // create a placeholder tag type if not found
                uint kind = (k == (uchar)TK_UNION) ? (uchar)TY_UNION : (k == (uchar)TK_ENUM) ? (uchar)TY_ENUM : (uchar)TY_STRUCT;
                uint nid = tu_alloc_type(E->sl, E->types, kind);
                if (kind == (uchar)TY_ENUM) { E->types[nid].size = 4u; E->types[nid].align = 4u; E->types[nid].is_unsigned = 0u; }
                base = nid;
            }
            continue;
        }
        if (k == (uchar)TK_IDENT) {
            uint noff = E->tok_off[p];
            uint nlen = E->tok_len[p];
            ulong h = decl_hash_src(E->src, noff, nlen);
            uint tid = tu_find_typedef_tid(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, noff, nlen);
            if (tid != 0xFFFFFFFFu) { base = tid; p++; continue; }
            break;
        }
        break;
    }
    if (base == 0xFFFFFFFFu) base = decl_resolve_spec_flags(spec, E->sl->opts_flags);
    *out_pos = p;
    return base;
}

inline uint lst_looks_like_type_start(device DeclEnv* E, uint pos) {
    uchar k = dtk(E, pos);
    if (k == (uchar)TK_VOID || k == (uchar)TK_BOOL || k == (uchar)TK_CHAR_KW ||
        k == (uchar)TK_SHORT || k == (uchar)TK_INT_KW || k == (uchar)TK_LONG ||
        k == (uchar)TK_FLOAT_KW || k == (uchar)TK_DOUBLE || k == (uchar)TK_SIGNED ||
        k == (uchar)TK_UNSIGNED || k == (uchar)TK_STRUCT || k == (uchar)TK_UNION ||
        k == (uchar)TK_ENUM || k == (uchar)TK_BUILTIN_VA_LIST || k == (uchar)TK_INT128 ||
        k == (uchar)TK_FLOAT32 || k == (uchar)TK_FLOAT64 || k == (uchar)TK_FLOAT32X ||
        k == (uchar)TK_FLOAT64X || k == (uchar)TK_TYPEOF) return 1u;
    if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT ||
        k == (uchar)TK_EXTENSION) {
        // look further for a type keyword / typedef
        uint q = pos + 1u;
        uint guard = 0u;
        while (q < E->tok_end && guard < 4u &&
               (dtk(E, q) == (uchar)TK_CONST || dtk(E, q) == (uchar)TK_VOLATILE ||
                dtk(E, q) == (uchar)TK_RESTRICT || dtk(E, q) == (uchar)TK_EXTENSION)) {
            q++; guard++;
        }
        return lst_looks_like_type_start(E, q);
    }
    if (k == (uchar)TK_IDENT) {
        uint noff = E->tok_off[pos];
        uint nlen = E->tok_len[pos];
        ulong h = decl_hash_src(E->src, noff, nlen);
        uint tid = tu_find_typedef_tid(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, noff, nlen);
        return (tid != 0xFFFFFFFFu) ? 1u : 0u;
    }
    return 0u;
}

inline uint decl_types_compatible(device DeclEnv* E, uint ta, uint tb) {
    uint guard = 0u;
    while (guard < 16u) {
        guard++;
        if (ta == tb) return 1u;
        if (ta >= E->sl->num_types || tb >= E->sl->num_types) return 0u;
        TypeRec ra = E->types[ta];
        TypeRec rb = E->types[tb];
        if (ra.kind != rb.kind) return 0u;
        if (ra.kind == (uchar)TY_STRUCT || ra.kind == (uchar)TY_UNION) {
            return (ta == tb) ? 1u : 0u;
        }
        if (ra.kind == (uchar)TY_PTR) {
            ta = ra.base; tb = rb.base; continue;
        }
        if (ra.kind == (uchar)TY_ARRAY) {
            if (ra.array_len != 0u && rb.array_len != 0u && ra.array_len != rb.array_len) return 0u;
            ta = ra.base; tb = rb.base; continue;
        }
        if (ra.kind == (uchar)TY_FUNC) {
            if (ra.members_count != rb.members_count || ra.is_variadic != rb.is_variadic) return 0u;
            ta = ra.base; tb = rb.base; continue;
        }
        return (ra.is_unsigned == rb.is_unsigned && ra.size == rb.size) ? 1u : 0u;
    }
    return 0u;
}
inline uint parse_type_name_leaf(device DeclEnv* E, uint pos, thread uint* out_end) {
    uint p = pos;
    uint base = lst_parse_specs(E, p, &p);
    if (base == 0xFFFFFFFFu) { *out_end = p; return 0xFFFFFFFFu; }
    // abstract declarator: zero or more pointers, optional parenthesized,
    // arrays and function suffixes.
    uint ptr_count = 0u;
    while (dtk(E, p) == (uchar)TK_STAR) {
        p++;
        ptr_count++;
        while (dtk(E, p) == (uchar)TK_CONST || dtk(E, p) == (uchar)TK_VOLATILE ||
               dtk(E, p) == (uchar)TK_RESTRICT || dtk(E, p) == (uchar)TK_ATTRIBUTE ||
               dtk(E, p) == (uchar)TK_ALIGNAS) {
            if (dtk(E, p) == (uchar)TK_ATTRIBUTE || dtk(E, p) == (uchar)TK_ALIGNAS) {
                DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
                at.alias_off = 0u; at.alias_len = 0u; at.sec_off = 0u; at.sec_len = 0u;
                decl_parse_attributes(E, &p, &at);
                continue;
            }
            p++;
        }
    }
    uint tid = base;
    // suffix loop (arrays/function), nested parens handled iteratively
    uchar chunk_kind[8];
    uint chunk_a[8];
    uint chunk_b[8];
    int nch = 0;
    int lv_stack[8];
    int lsp = 0;
    uint ptr_stack[8];
    uint ptr_group = 0u;
    uint pos_cur = p;
    // simple iterative abstract declarator suffix scan
    uint guard = 0u;
    while (pos_cur < E->tok_end && guard < 64u) {
        guard++;
        uchar k = dtk(E, pos_cur);
        if (k == (uchar)TK_LBRACK) {
            uint m = decl_find_match(E, pos_cur);
            uint inner = pos_cur + 1u;
            while (inner < m && (dtk(E, inner) == (uchar)TK_CONST || dtk(E, inner) == (uchar)TK_VOLATILE ||
                   dtk(E, inner) == (uchar)TK_RESTRICT || dtk(E, inner) == (uchar)TK_STATIC)) inner++;
            uint len = 0u;
            if (inner < m) {
                if (dtk(E, inner) == (uchar)TK_INT) len = (uint)E->tok_val[inner];
                else if (dtk(E, inner) == (uchar)TK_CHAR) len = (uint)(E->tok_val[inner] & 0xFFu);
                else if (dtk(E, inner) == (uchar)TK_IDENT) {
                    ulong h = decl_hash_src(E->src, E->tok_off[inner], E->tok_len[inner]);
                    int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src,
                                         E->tok_off[inner], E->tok_len[inner]);
                    if (si >= 0 && E->syms[si].kind == (uchar)SYM_ENUMVAL) len = (uint)E->syms[si].val;
                }
            }
            if (nch < 8) { chunk_kind[nch] = 1u; chunk_a[nch] = len; chunk_b[nch] = 0u; nch++; }
            pos_cur = m + 1u;
            continue;
        }
        if (k == (uchar)TK_LPAREN) {
            // If we've just seen a type start after '(' then this is a suffix
            // function parameter list only when a direct declarator exists;
            // in abstract declarator a leading '(' may wrap a pointer
            // declarator like (*)(int). Distinguish by content.
            uint m = decl_find_match(E, pos_cur);
            uchar nextk = dtk(E, pos_cur + 1u);
            // parenthesized abstract declarator if next token is '*' or '('
            if (nextk == (uchar)TK_STAR) {
                // count extra pointers inside, skip nested groups
                uint q = pos_cur + 1u;
                uint pc = 0u;
                while (q < m && dtk(E, q) == (uchar)TK_STAR) { pc++; q++; }
                // skip to matching close; treat inner pointers as wrapping outside
                // (sufficient for common sizeof(int (*)(...)) patterns)
                ptr_group += pc;
                pos_cur = m + 1u;
                continue;
            }
            // function suffix
            if (nch < 8) { chunk_kind[nch] = 2u; chunk_a[nch] = 0u; chunk_b[nch] = 0u; nch++; }
            pos_cur = m + 1u;
            continue;
        }
        break;
    }
    for (uint i = 0u; i < ptr_count; i++) tid = tu_make_ptr(E->sl, E->types, tid);
    for (int i = nch - 1; i >= 0; i--) {
        if (chunk_kind[i] == 1u) tid = tu_make_array(E->sl, E->types, tid, chunk_a[i]);
        else if (chunk_kind[i] == 2u) tid = tu_make_func(E->sl, E->types, tid, 0u, 0u, 0u);
    }
    for (uint i = 0u; i < ptr_group; i++) tid = tu_make_ptr(E->sl, E->types, tid);
    (void)lv_stack; (void)lsp; (void)ptr_stack;
    *out_end = pos_cur;
    return tid;
}

inline uint parse_type_name_light(device DeclEnv* E, uint pos, thread uint* out_end) {
    uint p = pos;
    uint base = lst_parse_specs(E, p, &p);
    if (base == 0xFFFFFFFFu) { *out_end = p; return 0xFFFFFFFFu; }
    // abstract declarator: zero or more pointers, optional parenthesized,
    // arrays and function suffixes.
    uint ptr_count = 0u;
    while (dtk(E, p) == (uchar)TK_STAR) {
        p++;
        ptr_count++;
        while (dtk(E, p) == (uchar)TK_CONST || dtk(E, p) == (uchar)TK_VOLATILE ||
               dtk(E, p) == (uchar)TK_RESTRICT || dtk(E, p) == (uchar)TK_ATTRIBUTE ||
               dtk(E, p) == (uchar)TK_ALIGNAS) {
            if (dtk(E, p) == (uchar)TK_ATTRIBUTE || dtk(E, p) == (uchar)TK_ALIGNAS) {
                DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
                at.alias_off = 0u; at.alias_len = 0u; at.sec_off = 0u; at.sec_len = 0u;
                decl_parse_attributes(E, &p, &at);
                continue;
            }
            p++;
        }
    }
    uint tid = base;
    // suffix loop (arrays/function), nested parens handled iteratively
    uchar chunk_kind[8];
    uint chunk_a[8];
    uint chunk_b[8];
    int nch = 0;
    int lv_stack[8];
    int lsp = 0;
    uint ptr_stack[8];
    uint ptr_group = 0u;
    uint pos_cur = p;
    // simple iterative abstract declarator suffix scan
    uint guard = 0u;
    while (pos_cur < E->tok_end && guard < 64u) {
        guard++;
        uchar k = dtk(E, pos_cur);
        if (k == (uchar)TK_LBRACK) {
            uint m = decl_find_match(E, pos_cur);
            uint inner = pos_cur + 1u;
            while (inner < m && (dtk(E, inner) == (uchar)TK_CONST || dtk(E, inner) == (uchar)TK_VOLATILE ||
                   dtk(E, inner) == (uchar)TK_RESTRICT || dtk(E, inner) == (uchar)TK_STATIC)) inner++;
            uint len = 0u;
            if (inner < m && dtk(E, inner) != (uchar)TK_RBRACK) {
                if (dtk(E, inner) == (uchar)TK_STAR) {
                    len = 0u; // VLA / unspecified
                } else {
                    uint ep = inner;
                    ExprVal av = eval_const_expr_until(E, inner, m, &ep);
                    ulong val64 = 0UL;
                    bool bad = false;
                    if (av.is_float != 0u) {
                        bad = true;
                    } else if (av.is_unsigned != 0u) {
                        val64 = av.u & decl_width_mask(av.width);
                    } else {
                        long sv = (long)av.u;
                        if (sv < 0L) bad = true;
                        else val64 = (ulong)sv;
                    }
                    if (bad || val64 > 0xFFFFFFFFUL) {
                        decl_err(E, DECL_ERR_BAD_INIT, inner);
                        len = 0u;
                    } else {
                        len = (uint)val64;
                    }
                }
            }
            if (nch < 8) { chunk_kind[nch] = 1u; chunk_a[nch] = len; chunk_b[nch] = 0u; nch++; }
            pos_cur = m + 1u;
            continue;
        }
        if (k == (uchar)TK_LPAREN) {
            // If we've just seen a type start after '(' then this is a suffix
            // function parameter list only when a direct declarator exists;
            // in abstract declarator a leading '(' may wrap a pointer
            // declarator like (*)(int). Distinguish by content.
            uint m = decl_find_match(E, pos_cur);
            uchar nextk = dtk(E, pos_cur + 1u);
            // parenthesized abstract declarator if next token is '*' or '('
            if (nextk == (uchar)TK_STAR) {
                // count extra pointers inside, skip nested groups
                uint q = pos_cur + 1u;
                uint pc = 0u;
                while (q < m && dtk(E, q) == (uchar)TK_STAR) { pc++; q++; }
                // skip to matching close; treat inner pointers as wrapping outside
                // (sufficient for common sizeof(int (*)(...)) patterns)
                ptr_group += pc;
                pos_cur = m + 1u;
                continue;
            }
            // function suffix
            if (nch < 8) { chunk_kind[nch] = 2u; chunk_a[nch] = 0u; chunk_b[nch] = 0u; nch++; }
            pos_cur = m + 1u;
            continue;
        }
        break;
    }
    for (uint i = 0u; i < ptr_count; i++) tid = tu_make_ptr(E->sl, E->types, tid);
    for (int i = nch - 1; i >= 0; i--) {
        if (chunk_kind[i] == 1u) tid = tu_make_array(E->sl, E->types, tid, chunk_a[i]);
        else if (chunk_kind[i] == 2u) tid = tu_make_func(E->sl, E->types, tid, 0u, 0u, 0u);
    }
    for (uint i = 0u; i < ptr_group; i++) tid = tu_make_ptr(E->sl, E->types, tid);
    (void)lv_stack; (void)lsp; (void)ptr_stack;
    *out_end = pos_cur;
    return tid;
}

// ============================================================
// Iterative constant expression evaluator
// ============================================================
inline int decl_tok_prec(uchar k) {
    switch (k) {
        case TK_COMMA: return 1;
        case TK_QUEST: case TK_COLON: return 2;
        case TK_LOR: return 3;
        case TK_LAND: return 4;
        case TK_PIPE: return 5;
        case TK_CARET: return 6;
        case TK_AMP: return 7;
        case TK_EQ: case TK_NE: return 8;
        case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 9;
        case TK_SHL: case TK_SHR: return 10;
        case TK_PLUS: case TK_MINUS: return 11;
        case TK_STAR: case TK_SLASH: case TK_PERCENT: return 12;
        default: return 0;
    }
}

// Token kinds used internally by the expression op stack (above TK_COUNT;
// we mirror token kind numbers in decl_common/metal_common, so use 250+).
constant uchar OP_LPAREN = 250u;
constant uchar OP_QUESTION = 251u;
constant uchar OP_COLON = 252u;
constant uchar OP_CAST = 253u;

inline uint decl_sizeof_simple_expr(device DeclEnv* E, uint s, uint e) {
    uint p = s;
    // Strip parentheses that enclose the whole operand expression.
    uint guard = 0u;
    while (p < e && dtk(E, p) == (uchar)TK_LPAREN && decl_find_match(E, p) == e - 1u && guard < 16u) {
        p++; e--; guard++;
    }
    if (p >= e) return 0u;
    if (dtk(E, p) == (uchar)TK_STR) {
        uint total = 0u;
        uint q = p;
        while (q < e && dtk(E, q) == (uchar)TK_STR) {
            total += decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0u, 0);
            q++;
        }
        return total + 1u;
    }
    if (dtk(E, p) == (uchar)TK_AMP) return 8u;
    uint deref = 0u;
    while (p < e && dtk(E, p) == (uchar)TK_STAR) { deref++; p++; }
    // Cast expression: (Type)expr -> type of cast
    if (p < e && dtk(E, p) == (uchar)TK_LPAREN && lst_looks_like_type_start(E, p + 1u) != 0u) {
        uint ep = p + 1u;
        uint ctid = parse_type_name_leaf(E, p + 1u, &ep);
        if (ctid != 0xFFFFFFFFu && ep < e && dtk(E, ep) == (uchar)TK_RPAREN) {
            while (deref > 0u && ctid < E->sl->num_types) {
                TypeRec tr = E->types[ctid];
                if (tr.kind == (uchar)TY_PTR || tr.kind == (uchar)TY_ARRAY) ctid = tr.base;
                else break;
                deref--;
            }
            if (ctid < E->sl->num_types) return E->types[ctid].size;
            return 8u;
        }
    }
    // Skip grouping parentheses around the base primary expression.
    while (p < e && dtk(E, p) == (uchar)TK_LPAREN) p++;
    if (p >= e) return 4u;
    uint tid = 0xFFFFFFFFu;
    uchar k = dtk(E, p);
    if (k == (uchar)TK_IDENT) {
        uint off = E->tok_off[p], len = E->tok_len[p];
        ulong h = decl_hash_src(E->src, off, len);
        int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, off, len);
        if (si >= 0) tid = E->syms[si].type_id;
        p++;
    } else if (k == (uchar)TK_INT) {
        ushort fl = E->tok_flags[p];
        tid = ((fl & ((ushort)TF_LONG | (ushort)TF_LLONG)) != 0u) ? TID_I64 : TID_I32;
        p++;
    } else if (k == (uchar)TK_CHAR) {
        tid = TID_I32;
        p++;
    } else if (k == (uchar)TK_FLOAT) {
        ushort fl = E->tok_flags[p];
        tid = ((fl & (ushort)TF_FLOAT32) != 0u) ? TID_F32 : TID_F64;
        p++;
    } else if (k == (uchar)TK_STR) {
        uint total = 0u;
        while (p < e && (dtk(E, p) == (uchar)TK_STR || dtk(E, p) == (uchar)TK_RPAREN)) {
            if (dtk(E, p) == (uchar)TK_STR)
                total += decl_decode_str_token(E->src, E->tok_off[p], E->tok_len[p], 0, 0u, 0);
            p++;
        }
        return total + 1u;
    } else {
        return 4u;
    }
    // Walk postfix member / subscript / call suffixes (including any closing
    // grouping parens around the base).
    uint g2 = 0u;
    while (p < e && g2 < 32u) {
        g2++;
        uchar sk = dtk(E, p);
        if (sk == (uchar)TK_RPAREN) { p++; continue; }
        if (sk == (uchar)TK_LBRACK) {
            uint m = decl_find_match(E, p);
            if (m <= p || m >= e) break;
            if (tid < E->sl->num_types) {
                TypeRec t = E->types[tid];
                if ((t.kind == (uchar)TY_ARRAY || t.kind == (uchar)TY_PTR) && t.base < E->sl->num_types)
                    tid = t.base;
            }
            p = m + 1u;
            continue;
        }
        if (sk == (uchar)TK_DOT || sk == (uchar)TK_ARROW) {
            if (sk == (uchar)TK_ARROW && tid < E->sl->num_types) {
                TypeRec t = E->types[tid];
                if ((t.kind == (uchar)TY_PTR || t.kind == (uchar)TY_ARRAY) && t.base < E->sl->num_types)
                    tid = t.base;
            }
            p++;
            if (p < e && dtk(E, p) == (uchar)TK_IDENT) {
                uint no = E->tok_off[p], nl = E->tok_len[p];
                ulong nh = decl_hash_src(E->src, no, nl);
                uint fo = 0u, fi = 0u, ti = 0u;
                if (tid < E->sl->num_types &&
                    tu_find_field(E->types, E->fields, tid, nh, E->src, no, nl, &fo, &fi, &ti) != 0u)
                    tid = E->fields[fi].type_id;
                p++;
            }
            continue;
        }
        if (sk == (uchar)TK_LPAREN) {
            uint m = decl_find_match(E, p);
            if (m <= p || m >= e) break;
            if (tid < E->sl->num_types) {
                TypeRec t = E->types[tid];
                if (t.kind == (uchar)TY_FUNC) tid = t.base;
            }
            p = m + 1u;
            continue;
        }
        break;
    }
    while (deref > 0u && tid < E->sl->num_types) {
        TypeRec tr = E->types[tid];
        if (tr.kind == (uchar)TY_PTR || tr.kind == (uchar)TY_ARRAY) tid = tr.base;
        else break;
        deref--;
    }
    if (tid < E->sl->num_types) return E->types[tid].size;
    return 4u;
}

inline uint decl_sizeof_operand(device DeclEnv* E, uint pos, thread uint* out_next) {
    uint p = pos;
    if (dtk(E, p) == (uchar)TK_SIZEOF) p++;
    if (dtk(E, p) == (uchar)TK_LPAREN) {
        if (lst_looks_like_type_start(E, p + 1u) != 0u) {
            uint ep = p + 1u;
            uint tid = parse_type_name_leaf(E, p + 1u, &ep);
            if (dtk(E, ep) == (uchar)TK_RPAREN) ep++;
            *out_next = ep;
            if (tid != 0xFFFFFFFFu && tid < E->sl->num_types) return E->types[tid].size;
            return 0u;
        }
        uint m = decl_find_match(E, p);
        uint sz = decl_sizeof_simple_expr(E, p + 1u, m);
        *out_next = m + 1u;
        return sz;
    }
    if (dtk(E, p) == (uchar)TK_STR) {
        uint total = 0u;
        uint q = p;
        while (dtk(E, q) == (uchar)TK_STR) {
            total += decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0u, 0);
            q++;
        }
        *out_next = q;
        return total + 1u;
    }
    uint sz = decl_sizeof_simple_expr(E, p, p + 1u);
    *out_next = p + 1u;
    return sz;
}

inline uint decl_alignof_operand(device DeclEnv* E, uint pos, thread uint* out_next) {
    uint p = pos;
    if (dtk(E, p) == (uchar)TK_ALIGNOF) p++;
    if (dtk(E, p) == (uchar)TK_LPAREN) {
        if (lst_looks_like_type_start(E, p + 1u) != 0u) {
            uint ep = p + 1u;
            uint tid = parse_type_name_leaf(E, p + 1u, &ep);
            if (dtk(E, ep) == (uchar)TK_RPAREN) ep++;
            *out_next = ep;
            if (tid != 0xFFFFFFFFu && tid < E->sl->num_types) return E->types[tid].align;
            return 1u;
        }
        uint m = decl_find_match(E, p);
        *out_next = m + 1u;
        uint sz = decl_sizeof_simple_expr(E, p + 1u, m);
        if (sz >= 8u) return 8u;
        if (sz >= 4u) return 4u;
        if (sz >= 2u) return 2u;
        return 1u;
    }
    *out_next = p + 1u;
    uint sz = decl_sizeof_simple_expr(E, p, p + 1u);
    if (sz >= 8u) return 8u;
    if (sz >= 4u) return 4u;
    if (sz >= 2u) return 2u;
    return 1u;
}

inline ExprVal eval_const_expr(device DeclEnv* E, uint start, thread uint* out_end);
inline ExprVal eval_const_expr_until(device DeclEnv* E, uint start, uint limit, thread uint* out_end);

inline uint decl_ex_reduce_one(device DeclEnv* E, device DeclScratch* S, int* vsp, int* osp) {
    if (*osp <= 0) { decl_err(E, DECL_ERR_SYNTAX, 0u); return 0u; }
    ExprOp op = S->ex_ops[*osp - 1];
    if (op.kind == OP_CAST) {
        if (*vsp < 1) { decl_err(E, DECL_ERR_SYNTAX, 0u); return 0u; }
        *osp = *osp - 1;
        ExprVal v = S->ex_vals[--(*vsp)];
        S->ex_vals[(*vsp)++] = decl_ex_cast(E, v, op.tid);
        return 1u;
    }
    if (op.kind == OP_COLON) {
        if (*vsp < 1) { decl_err(E, DECL_ERR_SYNTAX, 0u); return 0u; }
        *osp = *osp - 1;
        ExprVal ev = S->ex_vals[--(*vsp)];
        ExprVal res = decl_ex_ternary(E, op.a, op.b, ev);
        S->ex_vals[(*vsp)++] = res;
        return 1u;
    }
    if (op.kind == OP_LPAREN || op.kind == OP_QUESTION) {
        decl_err(E, DECL_ERR_SYNTAX, 0u);
        return 0u;
    }
    *osp = *osp - 1;
    if (op.unary != 0u) {
        if (*vsp < 1) { decl_err(E, DECL_ERR_SYNTAX, 0u); return 0u; }
        ExprVal v = S->ex_vals[--(*vsp)];
        S->ex_vals[(*vsp)++] = decl_ex_unary(E, op.kind, v);
        return 1u;
    }
    if (*vsp < 2) { decl_err(E, DECL_ERR_SYNTAX, 0u); return 0u; }
    ExprVal b = S->ex_vals[--(*vsp)];
    ExprVal a = S->ex_vals[--(*vsp)];
    S->ex_vals[(*vsp)++] = decl_ex_binary(E, op.kind, a, b);
    return 1u;
}

inline uint decl_tok_is_nondecimal(device DeclEnv* E, uint pos) {
    if ((E->tok_flags[pos] & (ushort)TF_HEX) != 0u) return 1u;
    uint off = E->tok_off[pos];
    uint len = E->tok_len[pos];
    if (len >= 2u && E->src[off] == (uchar)'0') {
        uchar c = E->src[off + 1u];
        if ((c >= (uchar)'0' && c <= (uchar)'9') || c == (uchar)'b' || c == (uchar)'B') return 1u;
    }
    return 0u;
}

inline void decl_classify_int_literal(device DeclEnv* E, uint pos, ulong v,
                                      thread uint* out_width, thread uint* out_uns) {
    ushort fl = E->tok_flags[pos];
    uint has_u = ((fl & (ushort)TF_UNSIGNED) != 0u) ? 1u : 0u;
    uint has_l = ((fl & ((ushort)TF_LONG | (ushort)TF_LLONG)) != 0u) ? 1u : 0u;
    if (has_u != 0u) {
        if (has_l == 0u && v <= 0xFFFFFFFFUL) { *out_width = 4u; *out_uns = 1u; }
        else { *out_width = 8u; *out_uns = 1u; }
        return;
    }
    if (has_l != 0u) {
        *out_width = 8u;
        *out_uns = (v > 0x7FFFFFFFFFFFFFFFUL) ? 1u : 0u;
        return;
    }
    if (decl_tok_is_nondecimal(E, pos) == 0u) {
        if (v <= 0x7FFFFFFFUL) { *out_width = 4u; *out_uns = 0u; }
        else if (v <= 0x7FFFFFFFFFFFFFFFUL) { *out_width = 8u; *out_uns = 0u; }
        else { *out_width = 8u; *out_uns = 1u; }
    } else {
        if (v <= 0x7FFFFFFFUL) { *out_width = 4u; *out_uns = 0u; }
        else if (v <= 0xFFFFFFFFUL) { *out_width = 4u; *out_uns = 1u; }
        else if (v <= 0x7FFFFFFFFFFFFFFFUL) { *out_width = 8u; *out_uns = 0u; }
        else { *out_width = 8u; *out_uns = 1u; }
    }
}

inline ExprVal eval_const_expr_until(device DeclEnv* E, uint start, uint limit, thread uint* out_end) {
    device DeclScratch* S = E->sc;
    ExprVal zero;
    zero.u = 0UL; zero.str_len = 0u; zero.is_unsigned = 0u; zero.is_float = 0u; zero.is_str = 0u; zero.width = 4u;
    int vsp = 0, osp = 0;
    uint pos = start;
    if (limit > E->tok_end) limit = E->tok_end;
    bool expect_operand = true;
    bool failed = false;
    int guard = 0;
    while (pos < limit && guard < 4096) {
        guard++;
        if (failed) break;
        uchar k = dtk(E, pos);
        if (expect_operand) {
            if (k == (uchar)TK_INT) {
                ulong val = E->tok_val[pos];
                uint lw = 4u, lu = 0u;
                decl_classify_int_literal(E, pos, val, &lw, &lu);
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int(val, lw, lu);
                pos++; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_CHAR) {
                ulong val = E->tok_val[pos];
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int(val, 4u, 0u);
                pos++; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_FLOAT) {
                ulong bits = E->tok_val[pos];
                ushort fl = E->tok_flags[pos];
                if ((fl & (ushort)TF_FLOAT32) != 0u) {
                    uint f32 = f64_bits_to_f32_bits(bits);
                    bits = f32_bits_to_f64_bits(f32);
                }
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_make_float(bits);
                pos++; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_STR) {
                uint total = 0u;
                uint q = pos;
                while (dtk(E, q) == (uchar)TK_STR) {
                    total += decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0u, 0);
                    q++;
                }
                ExprVal v; v.u = 0UL; v.str_len = total; v.is_unsigned = 0u; v.is_float = 0u; v.is_str = 1u; v.width = 8u;
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = v;
                pos = q; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_IDENT) {
                uint off = E->tok_off[pos], len = E->tok_len[pos];
                ulong h = decl_hash_src(E->src, off, len);
                int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, off, len);
                ExprVal v = zero;
                if (si >= 0 && E->syms[si].kind == (uchar)SYM_ENUMVAL) {
                    uint ew = 4u, eu = 0u;
                    if (E->syms[si].type_id < E->sl->num_types) {
                        TypeRec et = E->types[E->syms[si].type_id];
                        if (et.size == 8u) ew = 8u;
                    }
                    v = decl_ex_int((ulong)E->syms[si].val, ew, eu);
                } else if (si >= 0 && (E->syms[si].kind == (uchar)SYM_FUNC ||
                                       E->syms[si].kind == (uchar)SYM_VAR)) {
                    // Known function/global symbol address as a non-null pointer constant.
                    v.u = 1UL;
                    v.str_len = (uint)si;
                    v.is_unsigned = 1u;
                    v.is_float = 0u;
                    v.is_str = 2u;
                    v.width = 8u;
                } else {
                    decl_err(E, DECL_ERR_SYNTAX, pos);
                    failed = true;
                    break;
                }
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = v;
                pos++; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_LPAREN) {
                if (lst_looks_like_type_start(E, pos + 1u) != 0u) {
                    uint ep = pos + 1u;
                    uint tid = parse_type_name_leaf(E, pos + 1u, &ep);
                    if (dtk(E, ep) == (uchar)TK_RPAREN) ep++;
                    if (tid == 0xFFFFFFFFu) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, pos); failed = true; break; }
                    if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                    ExprOp op;
                    op.kind = OP_CAST; op.unary = 1u; op.prec = 13u; op.tid = tid;
                    op.a = zero; op.b = zero;
                    S->ex_ops[osp++] = op;
                    pos = ep;
                    expect_operand = true;
                    continue;
                }
                if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                ExprOp op;
                op.kind = OP_LPAREN; op.unary = 0u; op.prec = 0u; op.tid = 0u;
                op.a = zero; op.b = zero;
                S->ex_ops[osp++] = op;
                pos++; expect_operand = true;
                continue;
            }
            if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS || k == (uchar)TK_TILDE || k == (uchar)TK_BANG) {
                if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                ExprOp op;
                op.kind = k; op.unary = 1u; op.prec = 13u; op.tid = 0u;
                op.a = zero; op.b = zero;
                S->ex_ops[osp++] = op;
                pos++; expect_operand = true;
                continue;
            }
            if (k == (uchar)TK_SIZEOF) {
                uint next = pos;
                uint sz = decl_sizeof_operand(E, pos, &next);
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int((ulong)sz, 8u, 1u);
                pos = next; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_ALIGNOF) {
                uint next = pos;
                uint al = decl_alignof_operand(E, pos, &next);
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int((ulong)al, 8u, 1u);
                pos = next; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_BUILTIN_OFFSETOF) {
                uint p = pos + 1u;
                if (dtk(E, p) != (uchar)TK_LPAREN) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                uint ep = p + 1u;
                uint tid = parse_type_name_leaf(E, p + 1u, &ep);
                if (tid == 0xFFFFFFFFu) tid = TID_I32;
                if (dtk(E, ep) != (uchar)TK_COMMA) { decl_err(E, DECL_ERR_SYNTAX, ep); failed = true; break; }
                uint q = ep + 1u;
                uint cur_tid = tid;
                ulong off_total = 0UL;
                bool ofail = false;
                while (q < E->tok_end) {
                    uchar qk = dtk(E, q);
                    if (qk == (uchar)TK_RPAREN) { q++; break; }
                    if (qk == (uchar)TK_DOT || qk == (uchar)TK_IDENT) {
                        if (qk == (uchar)TK_DOT) {
                            q++;
                            if (dtk(E, q) != (uchar)TK_IDENT) { decl_err(E, DECL_ERR_SYNTAX, q); ofail = true; break; }
                        }
                        uint no = E->tok_off[q], nl = E->tok_len[q];
                        ulong nh = decl_hash_src(E->src, no, nl);
                        uint foff = 0u, fidx = 0u, tidx = 0u;
                        if (tu_find_field(E->types, E->fields, cur_tid, nh, E->src, no, nl, &foff, &fidx, &tidx) == 0u) {
                            decl_err(E, DECL_ERR_SYNTAX, q);
                            ofail = true;
                            break;
                        }
                        off_total += (ulong)foff;
                        FieldRec f = E->fields[fidx];
                        cur_tid = f.type_id;
                        q++;
                        continue;
                    }
                    if (qk == (uchar)TK_LBRACK) {
                        q++;
                        ulong idx = 0UL;
                        if (dtk(E, q) == (uchar)TK_INT) { idx = E->tok_val[q]; q++; }
                        else { while (q < E->tok_end && dtk(E, q) != (uchar)TK_RBRACK) q++; }
                        if (dtk(E, q) == (uchar)TK_RBRACK) q++;
                        if (cur_tid < E->sl->num_types) {
                            TypeRec t = E->types[cur_tid];
                            if (t.kind == (uchar)TY_ARRAY && t.base < E->sl->num_types) {
                                off_total += idx * (ulong)E->types[t.base].size;
                                cur_tid = t.base;
                            } else if (t.kind == (uchar)TY_PTR && t.base < E->sl->num_types) {
                                off_total += idx * (ulong)E->types[t.base].size;
                                cur_tid = t.base;
                            }
                        }
                        continue;
                    }
                    decl_err(E, DECL_ERR_SYNTAX, q);
                    ofail = true;
                    break;
                }
                if (ofail) { failed = true; break; }
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int(off_total, 8u, 1u);
                pos = q; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_BUILTIN_CLZ || k == (uchar)TK_BUILTIN_CLZLL ||
                k == (uchar)TK_BUILTIN_CTZ || k == (uchar)TK_BUILTIN_CTZLL ||
                k == (uchar)TK_BUILTIN_POPCOUNT || k == (uchar)TK_BUILTIN_POPCOUNTLL ||
                k == (uchar)TK_BUILTIN_FFS || k == (uchar)TK_BUILTIN_FFSLL) {
                uint p = pos + 1u;
                if (dtk(E, p) != (uchar)TK_LPAREN) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                uint rp = decl_find_match(E, p);
                if (rp <= p || rp >= E->tok_end) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                ExprOp op;
                op.kind = k; op.unary = 1u; op.prec = 13u; op.tid = 0u;
                op.a = zero; op.b = zero;
                S->ex_ops[osp++] = op;
                pos = p; expect_operand = true;
                continue;
            }
            if (k == (uchar)TK_BUILTIN_TYPES_COMPAT) {
                uint p = pos + 1u;
                if (dtk(E, p) != (uchar)TK_LPAREN) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                uint rp = decl_find_match(E, p);
                if (rp <= p || rp >= E->tok_end) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                // Find top-level comma separating type1 and type2
                uint comma = 0xFFFFFFFFu;
                int dp = 0, db = 0, dc = 0;
                for (uint q = p + 1u; q < rp; q++) {
                    uchar qk = dtk(E, q);
                    if (qk == (uchar)TK_LPAREN) dp++;
                    else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                    else if (qk == (uchar)TK_LBRACK) db++;
                    else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                    else if (qk == (uchar)TK_LBRACE) dc++;
                    else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                    else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) { comma = q; break; }
                }
                if (comma == 0xFFFFFFFFu) { decl_err(E, DECL_ERR_SYNTAX, p); failed = true; break; }
                uint ep1 = p + 1u, ep2 = comma + 1u;
                uint t1 = parse_type_name_leaf(E, p + 1u, &ep1);
                uint t2 = parse_type_name_leaf(E, comma + 1u, &ep2);
                uint compat = (t1 != 0xFFFFFFFFu && t2 != 0xFFFFFFFFu) ? decl_types_compatible(E, t1, t2) : 0u;
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int((ulong)compat, 4u, 0u);
                pos = rp + 1u; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_BUILTIN_CONSTANT_P) {
                uint p = pos + 1u;
                if (dtk(E, p) != (uchar)TK_LPAREN) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                uint rp = decl_find_match(E, p);
                if (rp <= p || rp >= E->tok_end) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                // File-scope __builtin_constant_p(e): 1 if purely constant (no non-enum var/fn refs)
                uint is_c = 1u;
                for (uint q = p + 1u; q < rp; q++) {
                    uchar qk = dtk(E, q);
                    if (qk == (uchar)TK_SIZEOF || qk == (uchar)TK_ALIGNOF || qk == (uchar)TK_BUILTIN_OFFSETOF ||
                        qk == (uchar)TK_BUILTIN_TYPES_COMPAT) {
                        if (q + 1u < rp && dtk(E, q + 1u) == (uchar)TK_LPAREN) q = decl_find_match(E, q + 1u);
                        continue;
                    }
                    if (qk == (uchar)TK_IDENT) {
                        ulong h = decl_hash_src(E->src, E->tok_off[q], E->tok_len[q]);
                        int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, E->tok_off[q], E->tok_len[q]);
                        if (si >= 0 && (E->syms[si].kind == (uchar)SYM_ENUMVAL || E->syms[si].kind == (uchar)SYM_TYPEDEF)) continue;
                        is_c = 0u;
                        break;
                    }
                }
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int((ulong)is_c, 4u, 0u);
                pos = rp + 1u; expect_operand = false;
                continue;
            }
            if (k == (uchar)TK_BUILTIN_EXPECT) {
                // __builtin_expect(expr, c) -> evaluate expr
                uint p = pos + 1u;
                if (dtk(E, p) != (uchar)TK_LPAREN) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                uint rp = decl_find_match(E, p);
                if (rp <= p || rp >= E->tok_end) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                // Push '(' and skip to inner expr? No, comma in __builtin_expect is second arg (discarded).
                // Just evaluate simple sub-expression up to top-level comma!
                if (vsp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                S->ex_vals[vsp++] = decl_ex_int(0UL, 8u, 0u);
                pos = rp + 1u; expect_operand = false;
                continue;
            }
            decl_err(E, DECL_ERR_SYNTAX, pos);
            failed = true;
            break;
        } else {
            if (k == (uchar)TK_RPAREN) {
                bool found_lp = false;
                for (int i = osp - 1; i >= 0; i--) {
                    if (S->ex_ops[i].kind == OP_LPAREN) { found_lp = true; break; }
                    if (S->ex_ops[i].kind == OP_QUESTION) break;
                }
                if (!found_lp) break;
                while (osp > 0 && S->ex_ops[osp - 1].kind != OP_LPAREN) {
                    if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
                }
                if (failed) break;
                if (osp > 0 && S->ex_ops[osp - 1].kind == OP_LPAREN) osp--;
                pos++;
                continue;
            }
            if (k == (uchar)TK_COMMA) {
                bool inside_paren = false;
                for (int i = osp - 1; i >= 0; i--) {
                    if (S->ex_ops[i].kind == OP_LPAREN) { inside_paren = true; break; }
                    if (S->ex_ops[i].kind == OP_QUESTION) break;
                }
                if (!inside_paren) break;
                while (osp > 0) {
                    uchar tkop = S->ex_ops[osp - 1].kind;
                    if (tkop == OP_LPAREN || tkop == OP_QUESTION) break;
                    if ((int)S->ex_ops[osp - 1].prec >= 1) {
                        if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
                    } else break;
                }
                if (failed) break;
                if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                ExprOp op;
                op.kind = TK_COMMA; op.unary = 0u; op.prec = 1u; op.tid = 0u;
                op.a = zero; op.b = zero;
                S->ex_ops[osp++] = op;
                pos++; expect_operand = true;
                continue;
            }
            if (k == (uchar)TK_QUEST) {
                while (osp > 0) {
                    uchar tkop = S->ex_ops[osp - 1].kind;
                    if (tkop == OP_LPAREN || tkop == OP_QUESTION || tkop == OP_COLON) break;
                    if ((int)S->ex_ops[osp - 1].prec > 2) {
                        if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
                    } else break;
                }
                if (failed) break;
                if (vsp < 1) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                ExprVal cond = S->ex_vals[--vsp];
                if (decl_ex_truth(cond) == 0) {
                    // Short-circuit dead true branch ONLY if it contains a non-enum ident or '{'
                    // (e.g. Linux _IOC_TYPECHECK / BUILD_BUG_ON); otherwise evaluate both arms so
                    // C99 §6.5.15 usual arithmetic conversions (e.g. 0 ? 1u : -1) are exact.
                    uint q = pos + 1u;
                    int dp = 0, db = 0, dc = 0, qd = 0;
                    uint found_col = limit;
                    bool has_unsafe = false;
                    while (q < limit) {
                        uchar qk = dtk(E, q);
                        if (qk == (uchar)TK_LPAREN) dp++;
                        else if (qk == (uchar)TK_RPAREN) { if (dp == 0) break; dp--; }
                        else if (qk == (uchar)TK_LBRACK) db++;
                        else if (qk == (uchar)TK_RBRACK) { if (db == 0) break; db--; }
                        else if (qk == (uchar)TK_LBRACE) { dc++; has_unsafe = true; }
                        else if (qk == (uchar)TK_RBRACE) { if (dc == 0) break; dc--; }
                        else if (dp == 0 && db == 0 && dc == 0) {
                            if (qk == (uchar)TK_QUEST) qd++;
                            else if (qk == (uchar)TK_COLON) {
                                if (qd == 0) { found_col = q; break; }
                                qd--;
                            }
                        }
                        if (qk == (uchar)TK_IDENT) {
                            ulong ih = decl_hash_src(E->src, E->tok_off[q], E->tok_len[q]);
                            int isi = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, ih, E->src, E->tok_off[q], E->tok_len[q]);
                            if (isi < 0 || E->syms[isi].kind != (uchar)SYM_ENUMVAL) has_unsafe = true;
                        }
                        q++;
                    }
                    if (has_unsafe && found_col < limit) {
                        pos = found_col + 1u;
                        expect_operand = true;
                        continue;
                    }
                }
                if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                ExprOp op;
                op.kind = OP_QUESTION; op.unary = 0u; op.prec = 2u; op.tid = 0u;
                op.a = cond; op.b = zero;
                S->ex_ops[osp++] = op;
                pos++; expect_operand = true;
                continue;
            }
            if (k == (uchar)TK_COLON) {
                bool have_q = false;
                int qidx = -1;
                for (int i = osp - 1; i >= 0; i--) {
                    if (S->ex_ops[i].kind == OP_LPAREN) break;
                    if (S->ex_ops[i].kind == OP_QUESTION) { have_q = true; qidx = i; break; }
                }
                if (!have_q) break;
                while (osp - 1 > qidx) {
                    if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
                }
                if (failed) break;
                if (vsp < 1) { decl_err(E, DECL_ERR_SYNTAX, pos); failed = true; break; }
                ExprVal cond_q = S->ex_ops[osp - 1].a;
                if (decl_ex_truth(cond_q) != 0) {
                    // Check if dead false branch has non-enum ident or '{' (Linux dead-branch guard)
                    uint q = pos + 1u;
                    int dp = 0, db = 0, dc = 0, qd = 0;
                    bool has_unsafe = false;
                    while (q < limit) {
                        uchar qk = dtk(E, q);
                        if (qk == (uchar)TK_LPAREN) dp++;
                        else if (qk == (uchar)TK_RPAREN) { if (dp == 0) break; dp--; }
                        else if (qk == (uchar)TK_LBRACK) db++;
                        else if (qk == (uchar)TK_RBRACK) { if (db == 0) break; db--; }
                        else if (qk == (uchar)TK_LBRACE) { dc++; has_unsafe = true; }
                        else if (qk == (uchar)TK_RBRACE) { if (dc == 0) break; dc--; }
                        else if (dp == 0 && db == 0 && dc == 0) {
                            if (qk == (uchar)TK_QUEST) qd++;
                            else if (qk == (uchar)TK_COLON) {
                                if (qd == 0) break;
                                qd--;
                            } else if (qk == (uchar)TK_COMMA || qk == (uchar)TK_SEMI || qk == (uchar)TK_ASSIGN) {
                                break;
                            }
                        }
                        if (qk == (uchar)TK_IDENT) {
                            ulong ih = decl_hash_src(E->src, E->tok_off[q], E->tok_len[q]);
                            int isi = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, ih, E->src, E->tok_off[q], E->tok_len[q]);
                            if (isi < 0 || E->syms[isi].kind != (uchar)SYM_ENUMVAL) has_unsafe = true;
                        }
                        q++;
                    }
                    if (has_unsafe) {
                        osp--; // pop OP_QUESTION; true-branch value stays on top of ex_vals
                        pos = q;
                        expect_operand = false;
                        continue;
                    }
                }
                ExprVal tv = S->ex_vals[--vsp];
                S->ex_ops[osp - 1].kind = OP_COLON;
                S->ex_ops[osp - 1].b = tv;
                pos++; expect_operand = true;
                continue;
            }
            if (k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE || k == (uchar)TK_SEMI ||
                k == (uchar)TK_ASSIGN) {
                break;
            }
            int prec = decl_tok_prec(k);
            if (prec > 0) {
                while (osp > 0) {
                    uchar tkop = S->ex_ops[osp - 1].kind;
                    if (tkop == OP_LPAREN || tkop == OP_QUESTION) break;
                    int tprec = (int)S->ex_ops[osp - 1].prec;
                    if (tkop == OP_COLON || S->ex_ops[osp - 1].unary != 0u) {
                        if (tprec > prec) {
                            if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
                        } else break;
                    } else {
                        if (tprec >= prec) {
                            if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
                        } else break;
                    }
                }
                if (failed) break;
                if (osp >= 128) { decl_err(E, DECL_ERR_TOO_DEEP, pos); failed = true; break; }
                ExprOp op;
                op.kind = k; op.unary = 0u; op.prec = (ushort)prec; op.tid = 0u;
                op.a = zero; op.b = zero;
                S->ex_ops[osp++] = op;
                pos++; expect_operand = true;
                continue;
            }
            break;
        }
    }
    if (!failed) {
        while (osp > 0) {
            uchar top = S->ex_ops[osp - 1].kind;
            if (top == OP_LPAREN || top == OP_QUESTION) {
                decl_err(E, DECL_ERR_SYNTAX, pos);
                failed = true;
                break;
            }
            if (decl_ex_reduce_one(E, S, &vsp, &osp) == 0u) { failed = true; break; }
        }
    }
    *out_end = pos;
    if (failed) return zero;
    if (vsp <= 0) return zero;
    return S->ex_vals[vsp - 1];
}

inline ExprVal eval_const_expr(device DeclEnv* E, uint start, thread uint* out_end) {
    return eval_const_expr_until(E, start, E->tok_end, out_end);
}

// ============================================================
// Iterative C99 declarator parser (leaf function: no callbacks)
// Writes result to E->sc->dres, returns 0 on success.
// ============================================================
inline uint decl_param_task_push(device DeclEnv* E, uint start, uint end, uint out_idx) {
    device DeclScratch* S = E->sc;
    if (S->task_tail >= 512u) {
        E->sl->overflow_flags |= DECL_OVF_SCRATCH;
        return 0u;
    }
    S->tasks[S->task_tail].start = start;
    S->tasks[S->task_tail].end = end;
    S->tasks[S->task_tail].out_idx = out_idx;
    S->task_tail++;
    return 1u;
}

inline void decl_chunk_append(device DeclEnv* E, uchar op, uchar flag, uint a, uint b) {
    device DeclScratch* S = E->sc;
    if (S->nchunks >= 24u) {
        E->sl->overflow_flags |= DECL_OVF_SCRATCH;
        decl_err(E, DECL_ERR_TOO_DEEP, 0u);
        return;
    }
    DeclChunk c;
    c.op = op; c.flag = flag; c._pad = 0u; c.a = a; c.b = b;
    S->chunks[S->nchunks++] = c;
}

inline void decl_level_push_ptr(device DeclEnv* E, int lv) {
    device DeclScratch* S = E->sc;
    DeclLevel* L = &S->levels[lv];
    if (L->ptr_count < 8u) {
        uchar q = 0u;
        uint p = E->sc->levels[lv].state; (void)p;
        L->ptr_quals[L->ptr_count] = q;
        L->ptr_count++;
    }
}

inline void decl_parse_array_suffix(device DeclEnv* E, uint bracket_pos, thread uint* out_next) {
    uint m = decl_find_match(E, bracket_pos);
    uint len = 0u;
    uint inner = bracket_pos + 1u;
    while (inner < m) {
        uchar k = dtk(E, inner);
        if (k == (uchar)TK_STATIC || k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE ||
            k == (uchar)TK_RESTRICT) { inner++; continue; }
        break;
    }
    if (inner < m && dtk(E, inner) != (uchar)TK_RBRACK) {
        if (dtk(E, inner) == (uchar)TK_STAR) {
            len = 0u; // VLA / unspecified
        } else {
            uint ep = inner;
            ExprVal v = eval_const_expr_until(E, inner, m, &ep);
            ulong val64 = 0UL;
            bool bad = false;
            if (v.is_float != 0u) {
                bad = true;
            } else if (v.is_unsigned != 0u) {
                val64 = v.u & decl_width_mask(v.width);
            } else {
                long sv = (long)v.u;
                if (sv < 0L) bad = true;
                else val64 = (ulong)sv;
            }
            if (bad || val64 > 0xFFFFFFFFUL) {
                decl_err(E, DECL_ERR_BAD_INIT, inner);
                len = 0u;
            } else {
                len = (uint)val64;
            }
        }
    }
    decl_chunk_append(E, 1u, 0u, len, 0u);
    *out_next = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
}

inline void decl_parse_func_suffix(device DeclEnv* E, uint lparen_pos, thread uint* out_next, uint enqueue) {
    uint m = decl_find_match(E, lparen_pos);
    uint p = lparen_pos + 1u;
    uint param_count = 0u;
    uint is_variadic = 0u;
    // First check empty () or (void)
    bool is_void_single = false;
    if (p >= m) {
        param_count = 0u;
    } else {
        // scan top-level params
        uint i = p;
        uint first_start = p;
        uint count_tokens_ignoring = 0u;
        uint nparams = 0u;
        uint pstarts[32];
        uint pends[32];
        while (i < m) {
            uchar k = dtk(E, i);
            if (k == (uchar)TK_ELLIPSIS) { is_variadic = 1u; i++; if (i < m && dtk(E, i) == (uchar)TK_COMMA) i++; continue; }
            uint pstart = i;
            uint j = i;
            while (j < m) {
                uchar jk = dtk(E, j);
                if (jk == (uchar)TK_LPAREN || jk == (uchar)TK_LBRACK || jk == (uchar)TK_LBRACE) {
                    uint mm = decl_find_match(E, j);
                    j = mm + 1u;
                    continue;
                }
                if (jk == (uchar)TK_COMMA) break;
                j++;
            }
            if (j > pstart) {
                if (nparams < 32u) { pstarts[nparams] = pstart; pends[nparams] = j; }
                nparams++;
            }
            if (j < m && dtk(E, j) == (uchar)TK_COMMA) i = j + 1u;
            else i = j;
            if (i == pstart) break;
        }
        (void)first_start; (void)count_tokens_ignoring;
        if (nparams == 1u) {
            // detect (void)
            uint a = pstarts[0], b = pends[0];
            uint q = a;
            while (q < b && (dtk(E, q) == (uchar)TK_VOID || dtk(E, q) == (uchar)TK_CONST ||
                             dtk(E, q) == (uchar)TK_VOLATILE || dtk(E, q) == (uchar)TK_ATTRIBUTE)) {
                if (dtk(E, q) == (uchar)TK_ATTRIBUTE) {
                    DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
                    decl_parse_attributes(E, &q, &at);
                } else q++;
            }
            if (q == b) {
                // must have seen at least one VOID token
                bool saw_void = false;
                for (uint r = a; r < b; r++) if (dtk(E, r) == (uchar)TK_VOID) saw_void = true;
                if (saw_void) is_void_single = true;
            }
        }
        if (is_void_single) {
            nparams = 0u;
        }
        param_count = (nparams > 32u) ? 32u : nparams;
        if (nparams > 32u) {
            decl_err(E, DECL_ERR_TOO_DEEP, lparen_pos);
            param_count = 0u;
        }
        device DeclTuSlice* sl = E->sl;
        uint pbase = sl->num_params;
        uint avail = (pbase < sl->param_cap) ? (sl->param_cap - pbase) : 0u;
        uint alloc_n = param_count;
        if (alloc_n > avail) {
            sl->overflow_flags |= DECL_OVF_PARAMS;
            alloc_n = avail;
        }
        // reserve region (zero placeholders)
        for (uint r = 0u; r < alloc_n; r++) {
            FuncParamRec pr;
            pr.name_hash = 0UL; pr.name_off = 0u; pr.name_len = 0u;
            pr.type_id = TID_I32; pr._pad = 0u;
            E->params[pbase + r] = pr;
        }
        sl->num_params = pbase + alloc_n;
        if (enqueue != 0u) {
            for (uint r = 0u; r < alloc_n; r++) {
                if (decl_param_task_push(E, pstarts[r], pends[r], pbase + r) == 0u) break;
            }
        }
        // record chunk with actual param count (types.members_count)
        uint bval = alloc_n | (is_variadic ? 0x80000000u : 0u);
        decl_chunk_append(E, 2u, 0u, pbase, bval);
        *out_next = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
        return;
    }
    // empty parameter list
    device DeclTuSlice* sl = E->sl;
    uint pbase = sl->num_params;
    uint bval = 0u | (is_variadic ? 0x80000000u : 0u);
    decl_chunk_append(E, 2u, 0u, pbase, bval);
    *out_next = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
}

inline uint decl_parse_declarator(device DeclEnv* E, uint start, uint limit, uint base_tid) {
    device DeclScratch* S = E->sc;
    S->nchunks = 0u;
    S->dres.tid = base_tid;
    S->dres.end_pos = start;
    S->dres.name_off = 0u;
    S->dres.name_len = 0u;
    S->dres.name_hash = 0UL;
    S->dres.have_name = 0u;
    S->dres.sec_off = 0u;
    S->dres.sec_len = 0u;
    S->dres.aligned = 0u;
    S->dres.weak = 0u;
    int level = 0;
    // initialize levels
    for (int i = 0; i < 16; i++) {
        S->levels[i].ptr_count = 0u;
        S->levels[i].state = 0u;
        S->levels[i]._pad0 = 0u;
        S->levels[i]._pad1 = 0u;
    }
    uint pos = start;
    uint guard = 0u;
    while (guard < 512u) {
        guard++;
        if (level < 0 || level >= 16) { E->sl->overflow_flags |= DECL_OVF_SCRATCH; decl_err(E, DECL_ERR_TOO_DEEP, pos); break; }
        if (S->levels[level].state == 0u) {
            // pointer prefixes (also handle __attribute__ before or after '*')
            while (pos < limit && decl_is_pragma_ident(E, pos) != 0u) {
                pos = decl_skip_pragma_stmt(E, pos);
            }
            while (pos < limit && (dtk(E, pos) == (uchar)TK_STAR ||
                   dtk(E, pos) == (uchar)TK_ATTRIBUTE || dtk(E, pos) == (uchar)TK_ALIGNAS)) {
                if (dtk(E, pos) == (uchar)TK_ATTRIBUTE || dtk(E, pos) == (uchar)TK_ALIGNAS) {
                    DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
                    at.alias_off = 0u; at.alias_len = 0u; at.sec_off = 0u; at.sec_len = 0u;
                    decl_parse_attributes(E, &pos, &at);
                    if (at.sec_len != 0u) { S->dres.sec_off = at.sec_off; S->dres.sec_len = at.sec_len; }
                    if (at.aligned > S->dres.aligned) S->dres.aligned = at.aligned;
                    if (at.weak != 0u) S->dres.weak = 1u;
                    continue;
                }
                pos++;
                uchar q = 0u;
                while (pos < limit && (dtk(E, pos) == (uchar)TK_CONST || dtk(E, pos) == (uchar)TK_VOLATILE ||
                                       dtk(E, pos) == (uchar)TK_RESTRICT ||
                                       dtk(E, pos) == (uchar)TK_ATTRIBUTE || dtk(E, pos) == (uchar)TK_ALIGNAS)) {
                    if (dtk(E, pos) == (uchar)TK_ATTRIBUTE || dtk(E, pos) == (uchar)TK_ALIGNAS) {
                        DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
                        at.alias_off = 0u; at.alias_len = 0u; at.sec_off = 0u; at.sec_len = 0u;
                        decl_parse_attributes(E, &pos, &at);
                        if (at.sec_len != 0u) { S->dres.sec_off = at.sec_off; S->dres.sec_len = at.sec_len; }
                        if (at.aligned > S->dres.aligned) S->dres.aligned = at.aligned;
                        if (at.weak != 0u) S->dres.weak = 1u;
                        continue;
                    }
                    if (dtk(E, pos) == (uchar)TK_CONST) q |= 1u;
                    pos++;
                }
                DeclLevel* L = &S->levels[level];
                if (L->ptr_count < 8u) {
                    L->ptr_quals[L->ptr_count] = q;
                    L->ptr_count++;
                }
            }
            if (pos < limit && dtk(E, pos) == (uchar)TK_IDENT) {
                if (S->dres.have_name == 0u) {
                    S->dres.name_off = E->tok_off[pos];
                    S->dres.name_len = E->tok_len[pos];
                    S->dres.name_hash = decl_hash_src(E->src, S->dres.name_off, S->dres.name_len);
                    S->dres.have_name = 1u;
                }
                pos++;
                S->levels[level].state = 1u;
                continue;
            }
            if (pos < limit && dtk(E, pos) == (uchar)TK_LPAREN) {
                // Could be parenthesized declarator or (abstract) function suffix.
                uchar nextk = (pos + 1u < limit) ? dtk(E, pos + 1u) : (uchar)TK_EOF;
                bool treat_as_suffix = false;
                if (S->dres.have_name == 0u && level == 0 && S->levels[level].ptr_count == 0u) {
                    if (nextk == (uchar)TK_RPAREN || nextk == (uchar)TK_ELLIPSIS ||
                        lst_looks_like_type_start(E, pos + 1u) != 0u) {
                        treat_as_suffix = true;
                    }
                }
                if (treat_as_suffix) {
                    // handle as function suffix at state 1
                    S->levels[level].state = 1u;
                    continue;
                }
                // parenthesized declarator: save parent and enter inner level
                if (level + 1 >= 16) { E->sl->overflow_flags |= DECL_OVF_SCRATCH; decl_err(E, DECL_ERR_TOO_DEEP, pos); break; }
                S->levels[level].state = 1u;
                level++;
                S->levels[level].ptr_count = 0u;
                S->levels[level].state = 0u;
                pos++; // consume '('
                continue;
            }
            // abstract/no direct declarator
            S->levels[level].state = 1u;
            continue;
        }
        // state 1: suffix loop for current level
        if (pos < limit && dtk(E, pos) == (uchar)TK_LBRACK) {
            uint next = pos;
            decl_parse_array_suffix(E, pos, &next);
            pos = next;
            continue;
        }
        if (pos < limit && dtk(E, pos) == (uchar)TK_LPAREN) {
            uint next = pos;
            decl_parse_func_suffix(E, pos, &next, 1u);
            pos = next;
            continue;
        }
        // no more suffixes: emit pointer chunks for this level in reverse
        DeclLevel* L = &S->levels[level];
        for (int k = (int)L->ptr_count - 1; k >= 0; k--) {
            decl_chunk_append(E, 0u, L->ptr_quals[k], 0u, 0u);
        }
        L->ptr_count = 0u;
        if (level > 0) {
            if (pos < limit && dtk(E, pos) == (uchar)TK_RPAREN) {
                pos++;
                level--;
                S->levels[level].state = 1u;
                continue;
            } else {
                decl_err(E, DECL_ERR_SYNTAX, pos);
                break;
            }
        }
        break;
    }
    // Build type from chunks in reverse (base -> outermost)
    uint tid = base_tid;
    for (int ci = (int)S->nchunks - 1; ci >= 0; ci--) {
        DeclChunk c = S->chunks[ci];
        if (c.op == 0u) {
            tid = tu_make_ptr(E->sl, E->types, tid);
        } else if (c.op == 1u) {
            tid = tu_make_array(E->sl, E->types, tid, c.a);
        } else if (c.op == 2u) {
            uint pc = c.b & 0x7FFFFFFFu;
            uint var = (c.b >> 31) & 1u;
            tid = tu_make_func(E->sl, E->types, tid, c.a, pc, var);
        }
    }
    S->dres.tid = tid;
    S->dres.end_pos = pos;
    return 0u;
}

// ============================================================
// Deferred parameter declaration tasks
// ============================================================
inline uint decl_specs_simple(device DeclEnv* E, uint pos, uint limit, thread uint* out_pos) {
    uint spec = 0u;
    uint base = 0xFFFFFFFFu;
    uint p = pos;
    while (p < limit) {
        uchar k = dtk(E, p);
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT ||
            k == (uchar)TK_REGISTER || k == (uchar)TK_EXTENSION || k == (uchar)TK_THREAD) {
            p++; continue;
        }
        if (k == (uchar)TK_ATTRIBUTE) {
            DeclAttrs at; at.packed = 0u; at.weak = 0u; at.aligned = 0u; at.transparent = 0u;
            uint q = p;
            decl_parse_attributes(E, &q, &at);
            p = q; continue;
        }
        if (k == (uchar)TK_VOID) { spec |= 1u << 0; p++; continue; }
        if (k == (uchar)TK_BOOL) { spec |= 1u << 1; p++; continue; }
        if (k == (uchar)TK_CHAR_KW) { spec |= 1u << 2; p++; continue; }
        if (k == (uchar)TK_SHORT) { spec |= 1u << 3; p++; continue; }
        if (k == (uchar)TK_INT_KW) { spec |= 1u << 4; p++; continue; }
        if (k == (uchar)TK_LONG) {
            if ((spec & (1u << 5)) != 0u) spec |= 1u << 6; else spec |= 1u << 5;
            p++; continue;
        }
        if (k == (uchar)TK_FLOAT_KW) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_DOUBLE) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_SIGNED) { spec |= 1u << 9; p++; continue; }
        if (k == (uchar)TK_UNSIGNED) { spec |= 1u << 10; p++; continue; }
        if (k == (uchar)TK_INT128) {
            spec |= 1u << 11;
            if (decl_tok_int128_unsigned(E, p) != 0u) spec |= 1u << 10;
            p++; continue;
        }
        if (k == (uchar)TK_BUILTIN_VA_LIST) { spec |= 1u << 12; p++; continue; }
        if (k == (uchar)TK_FLOAT32) { spec |= 1u << 7; p++; continue; }
        if (k == (uchar)TK_FLOAT64) { spec |= 1u << 8; p++; continue; }
        if (k == (uchar)TK_TYPEOF) {
            p++;
            if (dtk(E, p) == (uchar)TK_LPAREN) {
                uint m = decl_find_match(E, p);
                if (lst_looks_like_type_start(E, p + 1u) != 0u) {
                    uint ep = p + 1u;
                    uint ty = parse_type_name_light(E, p + 1u, &ep);
                    if (ty != 0xFFFFFFFFu) base = ty;
                } else {
                    base = decl_typeof_infer(E, p + 1u, m);
                }
                p = (m + 1u < E->tok_end) ? (m + 1u) : E->tok_end;
            }
            continue;
        }
        if (k == (uchar)TK_STRUCT || k == (uchar)TK_UNION || k == (uchar)TK_ENUM) {
            p++;
            if (dtk(E, p) == (uchar)TK_IDENT) {
                uint noff = E->tok_off[p], nlen = E->tok_len[p];
                ulong h = decl_hash_src(E->src, noff, nlen);
                uint tid = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, h, E->src, noff, nlen);
                if (tid != 0xFFFFFFFFu) base = tid;
                p++;
            }
            if (base == 0xFFFFFFFFu) {
                uint kind = (k == (uchar)TK_UNION) ? (uchar)TY_UNION : (k == (uchar)TK_ENUM) ? (uchar)TY_ENUM : (uchar)TY_STRUCT;
                base = tu_alloc_type(E->sl, E->types, kind);
            }
            continue;
        }
        if (k == (uchar)TK_IDENT && base == 0xFFFFFFFFu && spec == 0u) {
            uint noff = E->tok_off[p], nlen = E->tok_len[p];
            ulong h = decl_hash_src(E->src, noff, nlen);
            uint tid = tu_find_typedef_tid(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, noff, nlen);
            if (tid != 0xFFFFFFFFu) { base = tid; p++; continue; }
            break;
        }
        break;
    }
    if (base == 0xFFFFFFFFu) base = decl_resolve_spec_flags(spec, E->sl->opts_flags);
    if (base == 0xFFFFFFFFu) base = TID_I32;
    *out_pos = p;
    return base;
}

inline void decl_parse_param_task(device DeclEnv* E, ParamTask t) {
    uint pos = t.start;
    uint base = decl_specs_simple(E, t.start, t.end, &pos);
    uint limit = t.end;
    if (pos < limit && (dtk(E, pos) == (uchar)TK_IDENT || dtk(E, pos) == (uchar)TK_STAR ||
                        dtk(E, pos) == (uchar)TK_LPAREN)) {
        decl_parse_declarator(E, pos, limit, base);
        base = E->sc->dres.tid;
        pos = E->sc->dres.end_pos;
        uint pnoff = E->sc->dres.name_off;
        uint pnlen = E->sc->dres.name_len;
        ulong pnh = E->sc->dres.name_hash;
        uint have = E->sc->dres.have_name;
        if (have != 0u && t.out_idx < E->sl->param_cap) {
            FuncParamRec* pr = &E->params[t.out_idx];
            pr->name_hash = pnh;
            pr->name_off = pnoff;
            pr->name_len = pnlen;
            pr->type_id = base;
            pr->_pad = 0u;
        } else if (t.out_idx < E->sl->param_cap) {
            FuncParamRec* pr = &E->params[t.out_idx];
            pr->name_hash = 0UL; pr->name_off = 0u; pr->name_len = 0u;
            pr->type_id = base; pr->_pad = 0u;
        }
    } else if (t.out_idx < E->sl->param_cap) {
        FuncParamRec* pr = &E->params[t.out_idx];
        pr->name_hash = 0UL; pr->name_off = 0u; pr->name_len = 0u;
        pr->type_id = base; pr->_pad = 0u;
    } else {
        // nothing
    }
    // C99 parameter adjustment: array -> pointer, function -> pointer to function
    if (t.out_idx < E->sl->num_params) {
        uint tid = E->params[t.out_idx].type_id;
        if (tid < E->sl->num_types) {
            uchar k = E->types[tid].kind;
            if (k == (uchar)TY_ARRAY) {
                E->params[t.out_idx].type_id = tu_make_ptr(E->sl, E->types, E->types[tid].base);
            } else if (k == (uchar)TY_FUNC) {
                E->params[t.out_idx].type_id = tu_make_ptr(E->sl, E->types, tid);
            }
        }
    }
}

inline void decl_drain_tasks(device DeclEnv* E) {
    device DeclScratch* S = E->sc;
    uint guard = 0u;
    while (S->task_head < S->task_tail && guard < 4096u) {
        guard++;
        ParamTask t = S->tasks[S->task_head];
        S->task_head++;
        decl_parse_param_task(E, t);
    }
    if (S->task_head >= S->task_tail) {
        S->task_head = 0u;
        S->task_tail = 0u;
    }
}

// ============================================================
// Struct / union layout finalization (AAPCS64 bitfields)
// ============================================================
inline ulong decl_align_bits64(ulong v, ulong a_bits) {
    if (a_bits <= 1UL) return v;
    ulong rem = v % a_bits;
    return (rem == 0UL) ? v : (v + (a_bits - rem));
}

inline ulong decl_align_up64(ulong v, ulong a) {
    if (a <= 1UL) return v;
    ulong rem = v % a;
    return (rem == 0UL) ? v : (v + (a - rem));
}

inline void decl_finalize_struct(device DeclEnv* E, uint pf_start, uint fields_count,
                                 uint type_id, uint is_union, uint packed, uint manual_align) {
    device TypeRec* types = E->types;
    device FieldRec* fields = E->fields;
    device DeclScratch* S = E->sc;
    device DeclTuSlice* sl = E->sl;
    uint fields_start = sl->num_fields;
    uint avail = (fields_start < sl->field_cap) ? (sl->field_cap - fields_start) : 0u;
    uint ncopy = fields_count;
    if (ncopy > avail) { sl->overflow_flags |= DECL_OVF_FIELDS; ncopy = avail; }
    if (pf_start + ncopy > 1024u) { sl->overflow_flags |= DECL_OVF_FIELDS; ncopy = (pf_start < 1024u) ? (1024u - pf_start) : 0u; }
    for (uint ci = 0u; ci < ncopy; ci++) {
        fields[fields_start + ci] = S->pending_fields[pf_start + ci];
    }
    sl->num_fields = fields_start + ncopy;
    fields_count = ncopy;
    uint align = 1u;
    ulong bytes64 = 0UL;
    if (is_union != 0u) {
        ulong max_bytes = 0UL;
        for (uint i = 0u; i < fields_count; i++) {
            uint fi = fields_start + i;
            if (fi >= sl->field_cap) break;
            FieldRec f = fields[fi];
            TypeRec ft = (f.type_id < sl->num_types) ? types[f.type_id] : types[TID_I32];
            uint natA = (ft.align != 0u) ? (uint)ft.align : 1u;
            uint expA = (uint)S->pending_field_align[pf_start + i];
            uint fpacked = (((f._pad & 1u) != 0u) ? 1u : 0u);
            f.offset = 0u;
            f.bit_offset = 0u;
            if (f.bit_width != 0u) {
                if (f.name_len != 0u) {
                    ulong contrib;
                    uint A;
                    if (packed != 0u || fpacked != 0u) {
                        contrib = ((ulong)f.bit_width + 7UL) / 8UL;
                        A = 1u;
                        if (expA > A) A = expA;
                    } else {
                        contrib = (ulong)ft.size;
                        A = natA;
                        if (expA > A) A = expA;
                    }
                    if (contrib > max_bytes) max_bytes = contrib;
                    if (A > align) align = A;
                } else {
                    ulong bsz = ((ulong)f.bit_width + 7UL) / 8UL;
                    if (bsz > max_bytes) max_bytes = bsz;
                }
            } else if (f.name_len == 0u && f.is_anon == 0u) {
                // zero-width bitfield in a union: no contribution
            } else {
                ulong contrib = (ulong)ft.size;
                if (contrib > max_bytes) max_bytes = contrib;
                uint A;
                if (expA != 0u) {
                    if (packed != 0u) A = expA;
                    else A = (natA > expA) ? natA : expA;
                } else {
                    A = (packed != 0u) ? 1u : natA;
                    if (fpacked != 0u) A = 1u;
                }
                if (S->pack_align != 0u && expA == 0u && A > (uint)S->pack_align) {
                    A = (uint)S->pack_align;
                }
                if (A > align) align = A;
            }
            fields[fi] = f;
        }
        bytes64 = max_bytes;
    } else {
        ulong cur_bits = 0UL;
        for (uint i = 0u; i < fields_count; i++) {
            uint fi = fields_start + i;
            if (fi >= sl->field_cap) break;
            FieldRec f = fields[fi];
            TypeRec ft = (f.type_id < sl->num_types) ? types[f.type_id] : types[TID_I32];
            uint natA = (ft.align != 0u) ? (uint)ft.align : 1u;
            uint expA = (uint)S->pending_field_align[pf_start + i];
            uint fpacked = (((f._pad & 1u) != 0u) ? 1u : 0u);
            bool zero_width_bf = (f.bit_width == 0u && f.name_len == 0u && f.is_anon == 0u);
            bool nonzero_bf = (f.bit_width != 0u);
            uint A = 1u;
            if (!zero_width_bf) {
                if (expA != 0u) {
                    if (packed != 0u) A = expA;
                    else A = (natA > expA) ? natA : expA;
                } else {
                    A = (packed != 0u) ? 1u : natA;
                    if (fpacked != 0u) A = 1u;
                }
                if (S->pack_align != 0u && expA == 0u && A > (uint)S->pack_align) {
                    A = (uint)S->pack_align;
                }
                if (A == 0u) A = 1u;
            }
            if (zero_width_bf) {
                uint ZA = natA;
                if (expA > ZA) ZA = expA;
                cur_bits = decl_align_bits64(cur_bits, (ulong)ZA * 8UL);
                f.offset = (uint)(cur_bits >> 3);
                f.bit_offset = 0u;
            } else if (nonzero_bf) {
                if (packed != 0u || fpacked != 0u) {
                    if (expA != 0u) cur_bits = decl_align_bits64(cur_bits, (ulong)A * 8UL);
                    f.offset = (uint)(cur_bits >> 3);
                    f.bit_offset = (uchar)(cur_bits & 7UL);
                    cur_bits += (ulong)f.bit_width;
                } else {
                    ulong C = (ulong)ft.size * 8UL;
                    if (C == 0UL) C = 32UL;
                    ulong base = (cur_bits / C) * C;
                    if (cur_bits + (ulong)f.bit_width > base + C) cur_bits = base + C;
                    f.offset = (uint)(cur_bits >> 3);
                    f.bit_offset = (uchar)(cur_bits & 7UL);
                    cur_bits += (ulong)f.bit_width;
                    if (f.name_len != 0u && A > align) align = A;
                }
            } else {
                cur_bits = decl_align_bits64(cur_bits, (ulong)A * 8UL);
                f.offset = (uint)(cur_bits >> 3);
                cur_bits += (ulong)ft.size * 8UL;
                if (A > align) align = A;
            }
            if (cur_bits > 0x7FFFFFFF8UL) {
                decl_err(E, DECL_ERR_BAD_INIT, 0u);
                cur_bits = 0x7FFFFFFF8UL;
            }
            fields[fi] = f;
        }
        bytes64 = (cur_bits + 7UL) >> 3;
    }
    if (manual_align > align) align = manual_align;
    if (align == 0u) align = 1u;
    if (bytes64 > 0xFFFFFFFFUL) {
        decl_err(E, DECL_ERR_BAD_INIT, 0u);
        bytes64 = 0xFFFFFFFFUL;
    }
    ulong size64 = decl_align_up64(bytes64, (ulong)align);
    if (size64 > 0xFFFFFFFFUL) {
        decl_err(E, DECL_ERR_BAD_INIT, 0u);
        size64 = 0xFFFFFFFFUL;
    }
    TypeRec t = types[type_id];
    t.members_start = fields_start;
    t.members_count = fields_count;
    t.is_complete = 1u;
    t.is_packed = (uchar)(packed ? 1u : 0u);
    t.align = (ushort)align;
    t.size = (uint)size64;
    types[type_id] = t;
}

// ============================================================
// Symbol / reloc / string-literal helpers
// ============================================================
inline void decl_set_sym_referenced(device DeclEnv* E, int sym_idx) {
    if (sym_idx >= 0 && sym_idx < (int)E->sl->num_syms) E->syms[sym_idx].is_referenced = 1u;
}

inline uint decl_add_dreloc(device DeclEnv* E, uint data_off, uint sym_idx, int addend) {
    device DeclTuSlice* sl = E->sl;
    uint idx = sl->num_data_relocs;
    if (idx >= sl->drel_cap) {
        sl->overflow_flags |= DECL_OVF_DRELOCS;
        return 0xFFFFFFFFu;
    }
    DeclDataReloc d;
    d.tu_id = E->tu_id;
    d.data_off = data_off;
    d.sym_idx = sym_idx;
    d.addend = addend;
    E->drel[idx] = d;
    sl->num_data_relocs = idx + 1u;
    return idx;
}

inline void decl_invalidate_drelocs(device DeclEnv* E, uint off, uint len) {
    if (len == 0u) return;
    device DeclTuSlice* sl = E->sl;
    ulong w0 = (ulong)off;
    ulong w1 = (ulong)off + (ulong)len;
    uint out = 0u;
    uint n = sl->num_data_relocs;
    for (uint i = 0u; i < n; i++) {
        DeclDataReloc r = E->drel[i];
        ulong r0 = (ulong)r.data_off;
        ulong r1 = r0 + 8UL;
        if (r1 > w0 && r0 < w1) continue;
        if (out != i) E->drel[out] = r;
        out++;
    }
    sl->num_data_relocs = out;
}

inline void decl_zero_data_range(device DeclEnv* E, uint off, uint len) {
    if (len == 0u) return;
    decl_invalidate_drelocs(E, off, len);
    device DeclTuSlice* sl = E->sl;
    tu_data_ensure(sl, E->data, off, len);
    ulong end = (ulong)off + (ulong)len;
    if (off >= sl->data_cap) return;
    if (end > (ulong)sl->data_cap) end = (ulong)sl->data_cap;
    for (uint i = off; i < (uint)end; i++) E->data[i] = 0u;
}

// Replicate a fully-initialized element at lo_off across [1..count] copies
// with the given stride (used by array range designators [lo ... hi]).
inline void decl_replicate_static_range(device DeclEnv* E, uint lo_off, uint elem_size,
                                        uint stride, uint count) {
    if (count == 0u || stride == 0u) return;
    device DeclTuSlice* sl = E->sl;
    device DeclScratch* S = E->sc;
    uint tmpl_n = 0u;
    for (uint i = 0u; i < sl->num_data_relocs; i++) {
        DeclDataReloc r = E->drel[i];
        if (r.data_off >= lo_off && r.data_off < lo_off + elem_size) {
            if (tmpl_n < 64u) S->range_tmpl[tmpl_n++] = r;
        }
    }
    for (uint k = 1u; k <= count; k++) {
        ulong d64 = (ulong)lo_off + (ulong)k * (ulong)stride;
        if (d64 > 0xFFFFFFFFUL) { sl->overflow_flags |= DECL_OVF_DATA; break; }
        uint dest = (uint)d64;
        decl_zero_data_range(E, dest, elem_size);
        tu_data_ensure(sl, E->data, dest, elem_size);
        for (uint j = 0u; j < elem_size; j++) {
            if (dest + j < sl->data_cap && lo_off + j < sl->data_cap)
                E->data[dest + j] = E->data[lo_off + j];
        }
        for (uint t = 0u; t < tmpl_n; t++) {
            DeclDataReloc r = S->range_tmpl[t];
            uint delta = r.data_off - lo_off;
            decl_add_dreloc(E, dest + delta, r.sym_idx, r.addend);
        }
    }
}

inline uint decl_str_adjacent_end(device DeclEnv* E, uint pos) {
    uint q = pos;
    while (dtk(E, q) == (uchar)TK_STR) q++;
    return q;
}

inline uint decl_str_total_len(device DeclEnv* E, uint pos, uint end_pos) {
    uint total = 0u;
    uint q = pos;
    while (q < end_pos) {
        total += decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0u, 0);
        q++;
    }
    return total;
}

// Writes decoded bytes from adjacent TK_STR tokens [pos, end_pos) into the
// TU data arena at dst_off (writes at most max_bytes bytes). NUL terminator is
// appended if append_nul != 0 and cap permits.
inline void decl_str_write_data(device DeclEnv* E, uint pos, uint end_pos, uint dst_off,
                                uint max_bytes, uint append_nul) {
    device DeclTuSlice* sl = E->sl;
    uint q = pos;
    uint written = 0u;
    while (q < end_pos) {
        uint w = 0u;
        uint need_len = decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0u, 0);
        if (written < max_bytes) {
            uint can = max_bytes - written;
            uint dst_cap = (dst_off + written < sl->data_cap) ? (sl->data_cap - (dst_off + written)) : 0u;
            if (can > dst_cap) can = dst_cap;
            if (can > 0u) {
                decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q],
                                      E->data + dst_off + written, can, &w);
            }
        }
        written += need_len;
        q++;
    }
    if (append_nul != 0u) {
        if (written < max_bytes) decl_data_w8(sl, E->data, dst_off + written, 0u);
    }
}

inline void decl_str_write_rodata(device DeclEnv* E, uint pos, uint end_pos, uint dst_off, uint total_len) {
    device DeclTuSlice* sl = E->sl;
    uint q = pos;
    uint written = 0u;
    while (q < end_pos) {
        uint need_len = decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q], 0, 0u, 0);
        if (written < total_len) {
            uint can = total_len - written;
            uint dst_cap = (dst_off + written < sl->rodata_cap) ? (sl->rodata_cap - (dst_off + written)) : 0u;
            if (can > dst_cap) can = dst_cap;
            if (can > 0u) {
                uint w = 0u;
                decl_decode_str_token(E->src, E->tok_off[q], E->tok_len[q],
                                      E->rodata + dst_off + written, can, &w);
            }
        }
        written += need_len;
        q++;
    }
    if (total_len < sl->rodata_cap && dst_off + total_len < sl->rodata_cap) {
        E->rodata[dst_off + total_len] = 0u;
    }
}

inline uint decl_make_str_sym(device DeclEnv* E, uint rodata_off) {
    device DeclTuSlice* sl = E->sl;
    // build ".str.N" in synth buffer (O(1) counter maintained per TU)
    uint nidx = E->num_synth_syms;
    char prefix[5] = { '.', 's', 't', 'r', '.' };
    uint off = sl->synth_size;
    if (off + 32u > sl->synth_cap) {
        sl->overflow_flags |= DECL_OVF_SYMS;
        return 0xFFFFFFFFu;
    }
    uint len = 0u;
    for (uint i = 0u; i < 5u; i++) E->synth[off + len++] = (uchar)prefix[i];
    uchar digits[16];
    uint nd = 0u;
    uint v = nidx;
    if (v == 0u) digits[nd++] = 0u;
    while (v > 0u && nd < 16u) { digits[nd++] = (uchar)(v % 10u); v /= 10u; }
    while (nd > 0u) { nd--; E->synth[off + len++] = (uchar)('0' + digits[nd]); }
    sl->synth_size = off + len;
    ulong h = decl_hash_bytes(E->synth + off, len);
    SymRec rec;
    rec.name_hash = h;
    rec.val = (long)rodata_off;
    rec.name_off = off;
    rec.name_len = len;
    rec.type_id = TID_CHAR_PTR;
    rec.next_hash = -1;
    rec.func_job_idx = 0xFFFFFFFFu;
    rec.asm_name_off = 0u;
    rec.asm_name_len = 0u;
    rec.kind = (uchar)SYM_VAR;
    rec.linkage = (uchar)LINK_LOCAL;
    rec.section = (uchar)SEC_CONST;
    rec.is_defined = 1u;
    rec.is_referenced = 0u;
    rec.is_weak = 0u;
    rec.is_synth_name = 1u;
    rec.is_tentative = 0u;
    rec.align = 0u;
    rec.is_alias = 0u;
    rec._pad = 0u;
    rec.sec_name_off = 0u;
    rec.sec_name_len = 0u;
    uint inserted = tu_insert_sym(sl, E->syms, E->sym_hash, sl->hash_cap, h, rec);
    if (inserted != 0xFFFFFFFFu) E->num_synth_syms = nidx + 1u;
    return inserted;
}

inline uint decl_find_or_add_strsym(device DeclEnv* E, uint rodata_off) {
    return decl_make_str_sym(E, rodata_off);
}

inline int decl_lookup_sym_src(device DeclEnv* E, uint tok_idx) {
    uint off = E->tok_off[tok_idx];
    uint len = E->tok_len[tok_idx];
    ulong h = decl_hash_src(E->src, off, len);
    return tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, off, len);
}

inline uint decl_is_char_array(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return 0u;
    TypeRec t = E->types[tid];
    if (t.kind != (uchar)TY_ARRAY) return 0u;
    if (t.base >= E->sl->num_types) return 0u;
    uchar ek = E->types[t.base].kind;
    return (ek == (uchar)TY_I8 || ek == (uchar)TY_U8) ? 1u : 0u;
}

// Writes a scalar ExprVal into a data slot of type tid at byte offset off.
inline void decl_write_scalar_value(device DeclEnv* E, uint tid, uint off, ExprVal v) {
    device DeclTuSlice* sl = E->sl;
    if (tid >= sl->num_types) return;
    TypeRec t = E->types[tid];
    if (t.kind == (uchar)TY_F32) {
        decl_invalidate_drelocs(E, off, 4u);
        uint f32;
        if (v.is_float != 0u) {
            f32 = f64_bits_to_f32_bits(v.u);
        } else if (v.is_unsigned != 0u) {
            f32 = u64_to_f32_bits(v.u & decl_width_mask(v.width));
        } else {
            f32 = i64_to_f32_bits((long)v.u);
        }
        decl_data_w32(sl, E->data, off, f32);
        return;
    }
    if (t.kind == (uchar)TY_F64 || t.kind == (uchar)TY_F80) {
        decl_invalidate_drelocs(E, off, 8u);
        ulong bits;
        if (v.is_float != 0u) {
            bits = v.u;
        } else if (v.is_unsigned != 0u) {
            bits = u64_to_f64_bits(v.u & decl_width_mask(v.width));
        } else {
            bits = i64_to_f64_bits((long)v.u);
        }
        decl_data_w64(sl, E->data, off, bits);
        return;
    }
    ulong raw;
    if (v.is_float != 0u) {
        if (t.is_unsigned != 0u) raw = f64_bits_to_u64(v.u);
        else raw = (ulong)f64_bits_to_i64(v.u);
    } else {
        raw = v.u;
    }
    if (t.kind == (uchar)TY_BOOL) {
        raw = ((v.is_float != 0u) ? (ulong)decl_ex_truth(v) : ((v.u != 0UL) ? 1UL : 0UL));
    }
    uint sz = t.size;
    decl_invalidate_drelocs(E, off, (sz == 0u) ? 1u : sz);
    if (sz == 1u) decl_data_w8(sl, E->data, off, (uint)(raw & 0xFFUL));
    else if (sz == 2u) decl_data_w16(sl, E->data, off, (uint)(raw & 0xFFFFUL));
    else if (sz == 4u) decl_data_w32(sl, E->data, off, (uint)(raw & 0xFFFFFFFFUL));
    else if (sz == 16u) {
        decl_data_w64(sl, E->data, off, raw);
        ulong hi = 0UL;
        if (v.is_float != 0u) {
            hi = ((v.u >> 63) != 0UL) ? 0xFFFFFFFFFFFFFFFFUL : 0UL;
        } else if (v.is_unsigned == 0u) {
            hi = ((long)v.u < 0L) ? 0xFFFFFFFFFFFFFFFFUL : 0UL;
        }
        decl_data_w64(sl, E->data, off + 8u, hi);
    } else {
        decl_data_w64(sl, E->data, off, raw);
    }
}

inline uint decl_addr_term_end(device DeclEnv* E, uint start, uint limit) {
    uint p = start;
    int depth = 0;
    bool expect = true;
    uint guard = 0u;
    while (p < limit && guard < 4096u) {
        guard++;
        uchar k = dtk(E, p);
        if (depth == 0 && !expect) {
            if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS ||
                k == (uchar)TK_COMMA || k == (uchar)TK_SEMI ||
                k == (uchar)TK_RBRACK || k == (uchar)TK_RPAREN ||
                k == (uchar)TK_RBRACE || k == (uchar)TK_ASSIGN ||
                k == (uchar)TK_QUEST || k == (uchar)TK_COLON) break;
        }
        if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) {
            depth++; p++; expect = true; continue;
        }
        if (k == (uchar)TK_RPAREN || k == (uchar)TK_RBRACK || k == (uchar)TK_RBRACE) {
            if (depth == 0) break;
            depth--; p++; expect = false; continue;
        }
        if (k == (uchar)TK_INT || k == (uchar)TK_CHAR || k == (uchar)TK_FLOAT ||
            k == (uchar)TK_STR || k == (uchar)TK_IDENT) {
            expect = false;
        } else if (k == (uchar)TK_PLUS || k == (uchar)TK_MINUS || k == (uchar)TK_STAR ||
                   k == (uchar)TK_SLASH || k == (uchar)TK_PERCENT ||
                   k == (uchar)TK_TILDE || k == (uchar)TK_BANG ||
                   k == (uchar)TK_SHL || k == (uchar)TK_SHR ||
                   k == (uchar)TK_AMP || k == (uchar)TK_PIPE || k == (uchar)TK_CARET ||
                   k == (uchar)TK_LAND || k == (uchar)TK_LOR ||
                   k == (uchar)TK_EQ || k == (uchar)TK_NE ||
                   k == (uchar)TK_LT || k == (uchar)TK_LE ||
                   k == (uchar)TK_GT || k == (uchar)TK_GE) {
            expect = true;
        } else {
            expect = true;
        }
        p++;
    }
    return p;
}

inline uint decl_expr_extent(device DeclEnv* E, uint start) {
    uint p = start;
    int dp = 0, db = 0, dc = 0;
    uint g = 0u;
    while (p < E->tok_end && g < 131072u) {
        g++;
        uchar k = dtk(E, p);
        if (k == (uchar)TK_LPAREN) dp++;
        else if (k == (uchar)TK_RPAREN) { if (dp == 0) break; dp--; }
        else if (k == (uchar)TK_LBRACK) db++;
        else if (k == (uchar)TK_RBRACK) { if (db == 0) break; db--; }
        else if (k == (uchar)TK_LBRACE) dc++;
        else if (k == (uchar)TK_RBRACE) { if (dc == 0) break; dc--; }
        else if (dp == 0 && db == 0 && dc == 0 &&
                 (k == (uchar)TK_COMMA || k == (uchar)TK_SEMI || k == (uchar)TK_EOF)) break;
        p++;
    }
    return p;
}

// Select the taken branch of a top-level/parenthesized ternary in a scalar
// initializer. Returns 1 if a ternary was resolved, writing the selected
// branch start (in *out_pos) and the end of the entire initializer expression
// (in *out_end). Conditions are evaluated with eval_const_expr_until (which
// handles symbolic symbol == 0 comparisons).
inline uint decl_select_ternary(device DeclEnv* E, uint start,
                                thread uint* out_pos, thread uint* out_end) {
    uint orig_end = decl_expr_extent(E, start);
    uint cur = start;
    uint end = orig_end;
    bool any = false;
    uint guard = 0u;
    while (guard < 16u) {
        guard++;
        bool changed = true;
        uint sguard = 0u;
        while (changed && sguard < 8u) {
            sguard++;
            changed = false;
            while (cur < end && dtk(E, cur) == (uchar)TK_LPAREN) {
                uint m = decl_find_match(E, cur);
                if (m >= end) break;
                if (m + 1u == end) { cur++; end--; changed = true; continue; }
                if (lst_looks_like_type_start(E, cur + 1u) != 0u) {
                    uint ep = cur + 1u;
                    uint tid = parse_type_name_light(E, cur + 1u, &ep);
                    if (tid != 0xFFFFFFFFu && dtk(E, ep) == (uchar)TK_RPAREN) {
                        cur = ep + 1u;
                        changed = true;
                        continue;
                    }
                }
                break;
            }
        }
        if (cur >= end) break;
        uint qm = end;
        int dp = 0, db = 0, dc = 0;
        for (uint p = cur; p < end; p++) {
            uchar qk = dtk(E, p);
            if (qk == (uchar)TK_LPAREN) dp++;
            else if (qk == (uchar)TK_RPAREN) { if (dp > 0) dp--; }
            else if (qk == (uchar)TK_LBRACK) db++;
            else if (qk == (uchar)TK_RBRACK) { if (db > 0) db--; }
            else if (qk == (uchar)TK_LBRACE) dc++;
            else if (qk == (uchar)TK_RBRACE) { if (dc > 0) dc--; }
            else if (dp == 0 && db == 0 && dc == 0 && qk == (uchar)TK_QUEST) { qm = p; break; }
        }
        if (qm >= end) break;
        uint col = end;
        int qd = 1;
        dp = 0; db = 0; dc = 0;
        for (uint p = qm + 1u; p < end; p++) {
            uchar qk = dtk(E, p);
            if (qk == (uchar)TK_LPAREN) dp++;
            else if (qk == (uchar)TK_RPAREN) { if (dp > 0) dp--; }
            else if (qk == (uchar)TK_LBRACK) db++;
            else if (qk == (uchar)TK_RBRACK) { if (db > 0) db--; }
            else if (qk == (uchar)TK_LBRACE) dc++;
            else if (qk == (uchar)TK_RBRACE) { if (dc > 0) dc--; }
            else if (dp == 0 && db == 0 && dc == 0) {
                if (qk == (uchar)TK_QUEST) qd++;
                else if (qk == (uchar)TK_COLON) {
                    qd--;
                    if (qd == 0) { col = p; break; }
                }
            }
        }
        if (col >= end) break;
        device DeclTuSlice* sl = E->sl;
        int sv_err = sl->error_code;
        uint sv_tok = sl->error_tok;
        uint cend = qm;
        ExprVal cv = eval_const_expr_until(E, cur, qm, &cend);
        if (sl->error_code != sv_err) {
            sl->error_code = sv_err;
            sl->error_tok = sv_tok;
            break;
        }
        int truth = decl_ex_truth(cv);
        if (truth != 0) {
            cur = qm + 1u;
            end = col;
        } else {
            cur = col + 1u;
        }
        any = true;
    }
    if (!any) return 0u;
    *out_pos = cur;
    *out_end = orig_end;
    return 1u;
}

inline uint decl_make_clit_sym(device DeclEnv* E, uint data_off, uint type_id, uint align) {
    device DeclTuSlice* sl = E->sl;
    uint nidx = E->num_synth_syms;
    uchar prefix[7] = { '.', 'L', 'c', 'l', 'i', 't', '.' };
    uint off = sl->synth_size;
    if (off + 32u > sl->synth_cap) {
        sl->overflow_flags |= DECL_OVF_SYMS;
        return 0xFFFFFFFFu;
    }
    uint len = 0u;
    for (uint i = 0u; i < 7u; i++) E->synth[off + len++] = prefix[i];
    uchar digits[16];
    uint nd = 0u;
    uint v = nidx;
    if (v == 0u) digits[nd++] = 0u;
    while (v > 0u && nd < 16u) { digits[nd++] = (uchar)(v % 10u); v /= 10u; }
    while (nd > 0u) { nd--; E->synth[off + len++] = (uchar)('0' + digits[nd]); }
    sl->synth_size = off + len;
    ulong h = decl_hash_bytes(E->synth + off, len);
    SymRec rec;
    rec.name_hash = h;
    rec.val = (long)data_off;
    rec.name_off = off;
    rec.name_len = len;
    rec.type_id = type_id;
    rec.next_hash = -1;
    rec.func_job_idx = 0xFFFFFFFFu;
    rec.asm_name_off = 0u;
    rec.asm_name_len = 0u;
    rec.kind = (uchar)SYM_VAR;
    rec.linkage = (uchar)LINK_LOCAL;
    rec.section = (uchar)SEC_DATA;
    rec.is_defined = 1u;
    rec.is_referenced = 0u;
    rec.is_weak = 0u;
    rec.is_synth_name = 1u;
    rec.is_tentative = 0u;
    rec.align = (ushort)align;
    rec.is_alias = 0u;
    rec._pad = 0u;
    rec.sec_name_off = 0u;
    rec.sec_name_len = 0u;
    uint inserted = tu_insert_sym(sl, E->syms, E->sym_hash, sl->hash_cap, h, rec);
    if (inserted != 0xFFFFFFFFu) E->num_synth_syms = nidx + 1u;
    return inserted;
}

// Count the initializer elements in a brace-enclosed array initializer
// (positional and [designator] / [lo ... hi] forms).
inline uint decl_count_array_brace_elems(device DeclEnv* E, uint lbrace) {
    uint close = decl_find_match(E, lbrace);
    if (close <= lbrace) return 0u;
    uint q = lbrace + 1u;
    uint next_idx = 0u, max_idx = 0u;
    uint guard = 0u;
    while (q < close && guard < 4096u) {
        guard++;
        while (q < close && dtk(E, q) == (uchar)TK_COMMA) q++;
        if (q >= close) break;
        uint idx = next_idx;
        if (dtk(E, q) == (uchar)TK_LBRACK) {
            uint m = decl_find_match(E, q);
            if (m <= q || m >= close) break;
            uint ep = q + 1u;
            ExprVal iv = eval_const_expr_until(E, q + 1u, m, &ep);
            uint lo = (iv.is_unsigned != 0u) ? (uint)iv.u : (uint)(long)iv.u;
            uint hi = lo;
            if (dtk(E, ep) == (uchar)TK_ELLIPSIS) {
                uint ep2 = ep + 1u;
                ExprVal hv = eval_const_expr_until(E, ep + 1u, m, &ep2);
                hi = (hv.is_unsigned != 0u) ? (uint)hv.u : (uint)(long)hv.u;
            }
            idx = lo;
            if (hi + 1u > max_idx) max_idx = hi + 1u;
            q = m + 1u;
            next_idx = hi + 1u;
            // skip any nested sub-designators up to '='
            while (q < close && dtk(E, q) != (uchar)TK_ASSIGN && dtk(E, q) != (uchar)TK_COMMA) q++;
        }
        if (idx + 1u > max_idx) max_idx = idx + 1u;
        next_idx = idx + 1u;
        // skip this initializer to top-level comma / close
        int dp = 0, db = 0, dc = 0;
        if (q < close && dtk(E, q) == (uchar)TK_ASSIGN) q++;
        while (q < close) {
            uchar k = dtk(E, q);
            if (k == (uchar)TK_LPAREN) dp++;
            else if (k == (uchar)TK_RPAREN && dp > 0) dp--;
            else if (k == (uchar)TK_LBRACK) db++;
            else if (k == (uchar)TK_RBRACK && db > 0) db--;
            else if (k == (uchar)TK_LBRACE) dc++;
            else if (k == (uchar)TK_RBRACE && dc > 0) dc--;
            else if (k == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) { q++; break; }
            q++;
        }
    }
    return max_idx;
}

inline uint decl_parse_clit_prefix(device DeclEnv* E, uint start,
                                   thread uint* out_tid, thread uint* out_lbrace,
                                   thread uint* out_wrap, thread uint* out_amp) {
    uint p = start;
    uint amp = 0u, wrap = 0u;
    if (dtk(E, p) == (uchar)TK_AMP) { amp = 1u; p++; }
    uint guard = 0u;
    while (guard < 8u && dtk(E, p) == (uchar)TK_LPAREN) {
        guard++;
        uint m = decl_find_match(E, p);
        if (m <= p || m >= E->tok_end) return 0u;
        if (dtk(E, m + 1u) == (uchar)TK_LBRACE && lst_looks_like_type_start(E, p + 1u) != 0u) {
            uint ep = p + 1u;
            uint tid = parse_type_name_light(E, p + 1u, &ep);
            if (tid == 0xFFFFFFFFu) return 0u;
            if (ep > m) return 0u;
            *out_tid = tid;
            *out_lbrace = m + 1u;
            *out_wrap = wrap;
            *out_amp = amp;
            return 1u;
        }
        wrap++;
        p++;
    }
    return 0u;
}

inline uint decl_prepare_clit(device DeclEnv* E, uint tid, uint lbrace,
                              thread uint* out_tid, thread uint* out_off,
                              thread uint* out_sym) {
    device DeclTuSlice* sl = E->sl;
    if (tid >= sl->num_types) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, lbrace); return 0u; }
    TypeRec t = E->types[tid];
    if (t.kind == (uchar)TY_ARRAY && t.array_len == 0u) {
        uint cnt = decl_count_array_brace_elems(E, lbrace);
        uint nid = tu_make_array(sl, E->types, t.base, cnt);
        if (nid == 0u) return 0u;
        tid = nid;
        t = E->types[tid];
    }
    uint sz = t.size;
    if (sz == 0u) sz = 1u;
    uint al = t.align;
    if (al == 0u) al = 1u;
    uint off = tu_data_alloc(sl, E->data, sz, al);
    uint sym = decl_make_clit_sym(E, off, tid, al);
    if (sym == 0xFFFFFFFFu) return 0u;
    *out_tid = tid;
    *out_off = off;
    *out_sym = sym;
    return 1u;
}

inline uint decl_init_scalar(device DeclEnv* E, uint type_id, uint off, uint pos) {
    device DeclTuSlice* sl = E->sl;
    uint ret_override = 0u;
    uchar k = dtk(E, pos);
    if (k == (uchar)TK_STR && type_id < sl->num_types) {
        TypeRec t = E->types[type_id];
        if (t.kind == (uchar)TY_ARRAY && decl_is_char_array(E, type_id) != 0u) {
            uint endp = decl_str_adjacent_end(E, pos);
            uint total = decl_str_total_len(E, pos, endp);
            uint arr_len = t.array_len;
            if (arr_len == 0u) {
                arr_len = total + 1u;
                t.array_len = arr_len;
                t.size = arr_len;
                t.is_complete = 1u;
                E->types[type_id] = t;
            }
            decl_zero_data_range(E, off, arr_len);
            tu_data_ensure(sl, E->data, off, arr_len);
            decl_str_write_data(E, pos, endp, off, arr_len, (total < arr_len) ? 1u : 0u);
            return endp;
        }
        if (t.kind == (uchar)TY_PTR || t.kind == (uchar)TY_VA_LIST) {
            uint endp = decl_str_adjacent_end(E, pos);
            uint total = decl_str_total_len(E, pos, endp);
            uint roff = tu_rodata_alloc(sl, E->rodata, total + 1u, 1u);
            if (roff != 0xFFFFFFFFu) decl_str_write_rodata(E, pos, endp, roff, total);
            int symi = decl_make_str_sym(E, roff);
            decl_zero_data_range(E, off, 8u);
            if (symi >= 0) {
                decl_add_dreloc(E, off, (uint)symi, 0);
            }
            return endp;
        }
    }
    if (type_id < sl->num_types) {
        TypeRec tt = E->types[type_id];
        if ((tt.kind == (uchar)TY_PTR || tt.kind == (uchar)TY_VA_LIST) && k != (uchar)TK_STR) {
            {
                uint sel_pos = pos, sel_end = 0u;
                if (decl_select_ternary(E, pos, &sel_pos, &sel_end) != 0u) {
                    pos = sel_pos;
                    ret_override = sel_end;
                }
            }
            uint p = pos;
            uint cast_pointee = 0xFFFFFFFFu;
            bool have_cast = false;
            uint outer_parens = 0u;
            uint guard = 0u;
            while (guard < 8u) {
                guard++;
                if (dtk(E, p) == (uchar)TK_LPAREN) {
                    if (lst_looks_like_type_start(E, p + 1u) != 0u) {
                        uint ep = p + 1u;
                        uint tid2 = parse_type_name_light(E, p + 1u, &ep);
                        if (tid2 == 0xFFFFFFFFu) break;
                        if (dtk(E, ep) != (uchar)TK_RPAREN) break;
                        if (tid2 < sl->num_types && E->types[tid2].kind == (uchar)TY_PTR) {
                            cast_pointee = E->types[tid2].base;
                        }
                        p = ep + 1u;
                        have_cast = true;
                        continue;
                    }
                    outer_parens++;
                    p++;
                    continue;
                }
                break;
            }
            if (dtk(E, p) == (uchar)TK_STR) {
                uint endp = decl_str_adjacent_end(E, p);
                uint total = decl_str_total_len(E, p, endp);
                uint roff = tu_rodata_alloc(sl, E->rodata, total + 1u, 1u);
                if (roff != 0xFFFFFFFFu) decl_str_write_rodata(E, p, endp, roff, total);
                int ssym = decl_make_str_sym(E, roff);
                decl_zero_data_range(E, off, 8u);
                if (ssym >= 0) decl_add_dreloc(E, off, (uint)ssym, 0);
                while (outer_parens > 0u && dtk(E, endp) == (uchar)TK_RPAREN) { endp++; outer_parens--; }
                return (ret_override != 0u) ? ret_override : endp;
            }
            int symi = -1;
            uint base_pointee = 0xFFFFFFFFu;
            ulong base_add = 0UL;
            uint q = p;
            if (dtk(E, q) == (uchar)TK_AMP) {
                q++;
                uint amp_parens = 0u;
                while (amp_parens < 8u && dtk(E, q) == (uchar)TK_LPAREN &&
                       lst_looks_like_type_start(E, q + 1u) == 0u) {
                    amp_parens++;
                    q++;
                }
                if (dtk(E, q) == (uchar)TK_IDENT) {
                    int si = decl_lookup_sym_src(E, q);
                    if (si >= 0) {
                        symi = si;
                        uint cur_tid = E->syms[si].type_id;
                        q++;
                        uint g2 = 0u;
                        while (g2 < 24u) {
                            g2++;
                            if (amp_parens > 0u && dtk(E, q) == (uchar)TK_RPAREN) {
                                amp_parens--;
                                q++;
                                continue;
                            }
                            if (dtk(E, q) == (uchar)TK_DOT) {
                                q++;
                                if (dtk(E, q) != (uchar)TK_IDENT) break;
                                uint no = E->tok_off[q], nl = E->tok_len[q];
                                ulong nh = decl_hash_src(E->src, no, nl);
                                uint fo = 0u, fi = 0u, ti = 0u;
                                if (tu_find_field(E->types, E->fields, cur_tid, nh, E->src, no, nl, &fo, &fi, &ti) == 0u) break;
                                base_add += (ulong)fo;
                                cur_tid = E->fields[fi].type_id;
                                q++;
                                continue;
                            }
                            if (dtk(E, q) == (uchar)TK_LBRACK) {
                                q++;
                                uint ep = q;
                                ExprVal iv = eval_const_expr_until(E, q, E->tok_end, &ep);
                                if (dtk(E, ep) == (uchar)TK_RBRACK) ep++;
                                if (cur_tid < sl->num_types) {
                                    TypeRec ct = E->types[cur_tid];
                                    if (ct.kind == (uchar)TY_ARRAY && ct.base < sl->num_types) {
                                        ulong esz = (ulong)E->types[ct.base].size;
                                        base_add += ((ulong)iv.u) * esz;
                                        cur_tid = ct.base;
                                    } else if (ct.kind == (uchar)TY_PTR && ct.base < sl->num_types) {
                                        ulong esz = (ulong)E->types[ct.base].size;
                                        base_add += ((ulong)iv.u) * esz;
                                        cur_tid = ct.base;
                                    }
                                }
                                q = ep;
                                continue;
                            }
                            break;
                        }
                        base_pointee = cur_tid;
                    }
                }
            } else if (dtk(E, q) == (uchar)TK_IDENT) {
                int si = decl_lookup_sym_src(E, q);
                if (si >= 0) {
                    SymRec sr = E->syms[si];
                    if (sr.kind == (uchar)SYM_FUNC) {
                        symi = si;
                        base_pointee = 0xFFFFFFFFu;
                        q++;
                    } else if (sr.kind == (uchar)SYM_VAR && sr.type_id < sl->num_types) {
                        uint cur_tid = sr.type_id;
                        q++;
                        uint g2 = 0u;
                        while (g2 < 24u) {
                            g2++;
                            if (dtk(E, q) == (uchar)TK_DOT && cur_tid < sl->num_types) {
                                q++;
                                if (dtk(E, q) != (uchar)TK_IDENT) break;
                                uint no = E->tok_off[q], nl = E->tok_len[q];
                                ulong nh = decl_hash_src(E->src, no, nl);
                                uint fo = 0u, fi = 0u, ti = 0u;
                                if (tu_find_field(E->types, E->fields, cur_tid, nh, E->src, no, nl, &fo, &fi, &ti) == 0u) break;
                                base_add += (ulong)fo;
                                cur_tid = E->fields[fi].type_id;
                                q++;
                                continue;
                            }
                            if (dtk(E, q) == (uchar)TK_LBRACK) {
                                q++;
                                uint ep = q;
                                ExprVal iv = eval_const_expr_until(E, q, E->tok_end, &ep);
                                if (dtk(E, ep) == (uchar)TK_RBRACK) ep++;
                                if (cur_tid < sl->num_types) {
                                    TypeRec ct = E->types[cur_tid];
                                    if (ct.kind == (uchar)TY_ARRAY && ct.base < sl->num_types) {
                                        ulong esz = (ulong)E->types[ct.base].size;
                                        base_add += ((ulong)iv.u) * esz;
                                        cur_tid = ct.base;
                                    } else if (ct.kind == (uchar)TY_PTR && ct.base < sl->num_types) {
                                        ulong esz = (ulong)E->types[ct.base].size;
                                        base_add += ((ulong)iv.u) * esz;
                                        cur_tid = ct.base;
                                    }
                                }
                                q = ep;
                                continue;
                            }
                            break;
                        }
                        if (cur_tid < sl->num_types) {
                            uchar fk = E->types[cur_tid].kind;
                            if (fk == (uchar)TY_ARRAY) {
                                symi = si;
                                base_pointee = E->types[cur_tid].base;
                            } else if (fk == (uchar)TY_FUNC) {
                                symi = si;
                                base_pointee = 0xFFFFFFFFu;
                            }
                        }
                    }
                }
            }
            if (symi >= 0) {
                ulong scale = 1UL;
                uint scale_tid = have_cast ? cast_pointee : base_pointee;
                if (scale_tid != 0xFFFFFFFFu && scale_tid < sl->num_types) {
                    ulong ssz = (ulong)E->types[scale_tid].size;
                    if (ssz != 0UL) scale = ssz;
                }
                long add_signed = (long)base_add;
                uint g3 = 0u;
                while (g3 < 16u) {
                    g3++;
                    uchar opk = dtk(E, q);
                    if (opk != (uchar)TK_PLUS && opk != (uchar)TK_MINUS) break;
                    uint tstart = q + 1u;
                    uint tend = decl_addr_term_end(E, tstart, E->tok_end);
                    if (tend <= tstart) break;
                    uint ep2 = tstart;
                    ExprVal dv = eval_const_expr_until(E, tstart, tend, &ep2);
                    if (dv.is_float != 0u) { decl_err(E, DECL_ERR_UNSUPPORTED, tstart); break; }
                    long delta;
                    if (dv.is_unsigned != 0u) delta = (long)(dv.u & decl_width_mask(dv.width));
                    else delta = (long)dv.u;
                    if (scale != 0UL && delta > (0x7FFFFFFFFFFFFFFFL / (long)scale)) {
                        decl_err(E, DECL_ERR_BAD_INIT, tstart);
                        break;
                    }
                    if (scale != 0UL && delta < (-0x7FFFFFFFFFFFFFFFL / (long)scale)) {
                        decl_err(E, DECL_ERR_BAD_INIT, tstart);
                        break;
                    }
                    long term = delta * (long)scale;
                    if (opk == (uchar)TK_MINUS) term = -term;
                    add_signed += term;
                    q = tend;
                }
                if (add_signed < -2147483648L || add_signed > 2147483647L) {
                    decl_err(E, DECL_ERR_BAD_INIT, pos);
                    add_signed = 0L;
                }
                while (outer_parens > 0u && dtk(E, q) == (uchar)TK_RPAREN) { q++; outer_parens--; }
                decl_zero_data_range(E, off, 8u);
                tu_data_ensure(sl, E->data, off, 8u);
                decl_add_dreloc(E, off, (uint)symi, (int)add_signed);
                decl_set_sym_referenced(E, symi);
                return (ret_override != 0u) ? ret_override : q;
            }
        }
    }
    // Fall back to constant expression
    uint ep = pos;
    ExprVal v = eval_const_expr(E, pos, &ep);
    if (ep == pos) {
        decl_err(E, DECL_ERR_BAD_INIT, pos);
        return pos + 1u;
    }
    if (type_id < sl->num_types) {
        TypeRec tt = E->types[type_id];
        if (tt.kind == (uchar)TY_PTR || tt.kind == (uchar)TY_VA_LIST) {
            tu_data_ensure(sl, E->data, off, 8u);
            decl_invalidate_drelocs(E, off, 8u);
        } else if (tt.size > 0u && tt.size <= 16u) {
            tu_data_ensure(sl, E->data, off, tt.size);
            decl_invalidate_drelocs(E, off, tt.size);
        }
    }
    decl_write_scalar_value(E, type_id, off, v);
    return (ret_override != 0u) ? ret_override : ep;
}

// ============================================================
// Iterative global initializer emitter (InitFrame stack, depth 32)
// ============================================================
inline uint decl_skip_unnamed_fields(device DeclEnv* E, uint type_id, uint idx) {
    if (type_id >= E->sl->num_types) return idx;
    TypeRec at = E->types[type_id];
    uint n = at.members_count;
    while (idx < n) {
        FieldRec f = E->fields[at.members_start + idx];
        if (f.is_anon == 0u && f.name_len == 0u) { idx++; continue; }
        break;
    }
    return idx;
}

inline uint decl_iframe_complete(device DeclEnv* E, InitFrame f) {
    if (f.type_id >= E->sl->num_types) return 1u;
    TypeRec at = E->types[f.type_id];
    if (at.kind == (uchar)TY_ARRAY) {
        if (at.array_len != 0u) return (f.next_idx >= at.array_len) ? 1u : 0u;
        return 0u;
    }
    if (at.kind == (uchar)TY_STRUCT) {
        uint idx = decl_skip_unnamed_fields(E, f.type_id, f.next_idx);
        return (idx >= at.members_count) ? 1u : 0u;
    }
    if (at.kind == (uchar)TY_UNION) {
        return (f.next_idx >= at.members_count) ? 1u : 0u;
    }
    return 1u;
}

inline void decl_finalize_init_array(device DeclEnv* E, InitFrame f) {
    device DeclTuSlice* sl = E->sl;
    if (f.type_id >= sl->num_types) return;
    TypeRec ft = E->types[f.type_id];
    if (ft.kind != (uchar)TY_ARRAY || ft.array_len != 0u) return;
    uint len = f.max_idx;
    uint esz = (ft.base < sl->num_types) ? E->types[ft.base].size : 0u;
    ulong sz = (ulong)esz * (ulong)len;
    if (sz > 0xFFFFFFFFUL) {
        decl_err(E, DECL_ERR_BAD_INIT, 0u);
        return;
    }
    ft.array_len = len;
    ft.size = (uint)sz;
    ft.is_complete = 1u;
    E->types[f.type_id] = ft;
    if (sz > 0UL) tu_data_ensure(sl, E->data, f.base_off, (uint)sz);
}

inline uint decl_emit_global_init(device DeclEnv* E, uint type_id, uint start_pos,
                                  uint align_override, thread uint* out_off,
                                  thread uint* out_size, thread uint* out_is_bss) {
    device DeclTuSlice* sl = E->sl;
    device DeclScratch* S = E->sc;
    uint old_data_size = sl->data_size;
    uint old_drels = sl->num_data_relocs;
    uint align = 1u;
    if (type_id < sl->num_types) align = E->types[type_id].align;
    if (align_override > align) align = align_override;
    if (align == 0u) align = 1u;
    uint data_off = decl_align_up(old_data_size, align);
    uint pos = start_pos;
    uint init_size = (type_id < sl->num_types) ? E->types[type_id].size : 0u;
    if (init_size > 0u) tu_data_ensure(sl, E->data, data_off, init_size);

    uchar k0 = dtk(E, pos);
    bool root_clit = false;
    uint root_clit_tid = 0u, root_clit_lb = 0u, root_clit_wrap = 0u, root_clit_amp = 0u;
    if (type_id < sl->num_types) {
        TypeRec rt0 = E->types[type_id];
        if (rt0.kind == (uchar)TY_PTR || rt0.kind == (uchar)TY_VA_LIST) {
            if (decl_parse_clit_prefix(E, pos, &root_clit_tid, &root_clit_lb,
                                       &root_clit_wrap, &root_clit_amp) != 0u &&
                (root_clit_amp != 0u ||
                 (root_clit_tid < sl->num_types && E->types[root_clit_tid].kind == (uchar)TY_ARRAY))) {
                root_clit = true;
            }
        }
    }
    // Support C99 compound literal global initializers: = (Type){ ... } or = ((Type){ ... })
    uint top_cl_parens = 0u;
    if (!root_clit) {
        uint tp = pos;
        while (top_cl_parens < 4u && dtk(E, tp) == (uchar)TK_LPAREN &&
               lst_looks_like_type_start(E, tp + 1u) == 0u) {
            top_cl_parens++;
            tp++;
        }
        if (dtk(E, tp) == (uchar)TK_LPAREN && lst_looks_like_type_start(E, tp + 1u) != 0u) {
            uint rp = decl_find_match(E, tp);
            if (rp > tp && rp + 1u < E->tok_end && dtk(E, rp + 1u) == (uchar)TK_LBRACE) {
                pos = rp + 1u;
                k0 = (uchar)TK_LBRACE;
            } else {
                top_cl_parens = 0u;
            }
        } else {
            top_cl_parens = 0u;
        }
    } else {
        pos = root_clit_lb;
        k0 = (uchar)TK_LBRACE;
    }
    if (k0 == (uchar)TK_LBRACE) {
        // Incomplete array global/aggregate initializer: reserve the full element storage before
        // walking the braces. Nested compound literals in the initializer are allocated from the
        // same data arena via tu_data_alloc() and would otherwise land inside data_off..data_off+size
        // and be overwritten when the array's own element data is written (cpufeature.c
        // arm64_ftr_regs[] with &(struct arm64_ftr_reg){...} entries).
        if (type_id < sl->num_types) {
            TypeRec rt1 = E->types[type_id];
            if (rt1.kind == (uchar)TY_ARRAY && rt1.array_len == 0u && rt1.base < sl->num_types) {
                uint cnt = decl_count_array_brace_elems(E, pos);
                uint esz = E->types[rt1.base].size;
                ulong need = (ulong)cnt * (ulong)esz;
                if (need > 0xFFFFFFFFUL) {
                    decl_err(E, DECL_ERR_BAD_INIT, 0u);
                    return 0u;
                }
                if (need > 0UL) tu_data_ensure(sl, E->data, data_off, (uint)need);
            }
        }
        int ifsp = 1;
        InitFrame root;
        root.type_id = type_id;
        root.base_off = data_off;
        root.next_idx = 0u;
        root.max_idx = 0u;
        root.expect_sep = 0u;
        root.is_union = (type_id < sl->num_types && E->types[type_id].kind == (uchar)TY_UNION) ? 1u : 0u;
        root._pad0 = 0u; root._pad1 = (uchar)top_cl_parens;
        root.range_count = 0u; root.range_stride = 0u;
        root.has_range = 0u; root._rpad0 = 0u; root._rpad1 = 0u; root._rpad2 = 0u;
        if (root_clit) {
            uint ct2 = 0u, coff = 0u, csym = 0u;
            if (decl_prepare_clit(E, root_clit_tid, root_clit_lb, &ct2, &coff, &csym) == 0u) {
                ifsp = 0;
            } else {
                decl_zero_data_range(E, data_off, 8u);
                tu_data_ensure(sl, E->data, data_off, 8u);
                decl_add_dreloc(E, data_off, csym, 0);
                pos++;
                root._pad0 = 1u;
                S->iframes[0] = root;
                InitFrame cf;
                cf.type_id = ct2;
                cf.base_off = coff;
                cf.next_idx = 0u;
                cf.max_idx = 0u;
                cf.expect_sep = 0u;
                cf.is_union = (ct2 < sl->num_types && E->types[ct2].kind == (uchar)TY_UNION) ? 1u : 0u;
                cf._pad0 = 0u;
                cf._pad1 = (uchar)root_clit_wrap;
                cf.range_count = 0u;
                cf.range_stride = 0u;
                cf.has_range = 0u;
                cf._rpad0 = 0u; cf._rpad1 = 0u; cf._rpad2 = 0u;
                S->iframes[1] = cf;
                ifsp = 2;
            }
        } else {
            pos++;
            S->iframes[0] = root;
            ifsp = 1;
        }
        int guard = 0;
        while (ifsp > 0 && guard < 65536) {
            guard++;
            while (ifsp > 0) {
                InitFrame tf = S->iframes[ifsp - 1];
                if (tf._pad0 == 0u) break;
                if (decl_iframe_complete(E, tf) == 0u) break;
                ifsp--;
            }
            if (ifsp <= 0) break;
            InitFrame f = S->iframes[ifsp - 1];
            uchar k = dtk(E, pos);
            if (f.expect_sep != 0u) {
                if (k == (uchar)TK_COMMA) {
                    pos++;
                    f.expect_sep = 0u;
                    S->iframes[ifsp - 1] = f;
                    continue;
                }
                if (k == (uchar)TK_RBRACE) {
                    if (f._pad0 != 0u) { ifsp--; continue; }
                    pos++;
                    uint close_p = (uint)f._pad1;
                    while (close_p > 0u && dtk(E, pos) == (uchar)TK_RPAREN) { pos++; close_p--; }
                    decl_finalize_init_array(E, f);
                    if (f.has_range != 0u) {
                        uint esz = (f.type_id < sl->num_types) ? E->types[f.type_id].size : 0u;
                        decl_replicate_static_range(E, f.base_off, esz, f.range_stride, f.range_count);
                    }
                    ifsp--;
                    continue;
                }
                decl_err(E, DECL_ERR_BAD_INIT, pos);
                break;
            }
            if (k == (uchar)TK_RBRACE) {
                if (f._pad0 != 0u) { ifsp--; continue; }
                pos++;
                uint close_p = (uint)f._pad1;
                while (close_p > 0u && dtk(E, pos) == (uchar)TK_RPAREN) { pos++; close_p--; }
                decl_finalize_init_array(E, f);
                if (f.has_range != 0u) {
                    uint esz = (f.type_id < sl->num_types) ? E->types[f.type_id].size : 0u;
                    decl_replicate_static_range(E, f.base_off, esz, f.range_stride, f.range_count);
                }
                ifsp--;
                continue;
            }
            if (f.type_id >= sl->num_types) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, pos); break; }
            TypeRec at = E->types[f.type_id];
            if (at.kind != (uchar)TY_ARRAY && at.kind != (uchar)TY_STRUCT &&
                at.kind != (uchar)TY_UNION) {
                if (f.next_idx != 0u) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                decl_zero_data_range(E, f.base_off, at.size);
                pos = decl_init_scalar(E, f.type_id, f.base_off, pos);
                f.next_idx = 1u;
                f.expect_sep = 1u;
                S->iframes[ifsp - 1] = f;
                continue;
            }
            if (at.kind == (uchar)TY_ARRAY && decl_is_char_array(E, f.type_id) != 0u &&
                dtk(E, pos) == (uchar)TK_STR) {
                if (at.size > 0u) decl_zero_data_range(E, f.base_off, at.size);
                pos = decl_init_scalar(E, f.type_id, f.base_off, pos);
                TypeRec at2 = E->types[f.type_id];
                f.next_idx = (at2.array_len != 0u) ? at2.array_len : 1u;
                if (f.next_idx > f.max_idx) f.max_idx = f.next_idx;
                f.expect_sep = 1u;
                S->iframes[ifsp - 1] = f;
                continue;
            }
            uint tgt_tid = 0u;
            uint tgt_off = 0u;
            uint tgt_bitw = 0u;
            uint tgt_bitoff = 0u;
            uint tgt_range_count = 0u;
            uint tgt_range_stride = 0u;
            bool tgt_has_range = false;
            bool have_target = false;

            if (k == (uchar)TK_DOT || k == (uchar)TK_LBRACK) {
                uint cur_tid = f.type_id;
                ulong cur_off = 0UL;
                uint bitw = 0u;
                uint bitoff = 0u;
                bool top = true;
                int g2 = 0;
                bool range_done = false;
                while (g2 < 32) {
                    g2++;
                    uchar dk = dtk(E, pos);
                    if (dk == (uchar)TK_DOT) {
                        pos++;
                        if (dtk(E, pos) != (uchar)TK_IDENT) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                        uint no = E->tok_off[pos], nl = E->tok_len[pos];
                        ulong nh = decl_hash_src(E->src, no, nl);
                        uint fo = 0u, fidx = 0u, tidx = 0u;
                        if (tu_find_field(E->types, E->fields, cur_tid, nh, E->src, no, nl, &fo, &fidx, &tidx) == 0u) {
                            decl_err(E, DECL_ERR_BAD_INIT, pos);
                            break;
                        }
                        FieldRec fld = E->fields[fidx];
                        cur_off += (ulong)fo;
                        cur_tid = fld.type_id;
                        bitw = fld.bit_width;
                        bitoff = fld.bit_offset;
                        if (top) {
                            f.next_idx = tidx + 1u;
                            if (tidx + 1u > f.max_idx) f.max_idx = tidx + 1u;
                            top = false;
                        }
                        pos++;
                        continue;
                    }
                    if (dk == (uchar)TK_LBRACK) {
                        pos++;
                        uint ep = pos;
                        ExprVal iv = eval_const_expr_until(E, pos, E->tok_end, &ep);
                        if (iv.is_float != 0u) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                        if (iv.is_unsigned == 0u && (long)iv.u < 0L) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                        ulong idx64 = (iv.is_unsigned != 0u) ? (iv.u & decl_width_mask(iv.width)) : iv.u;
                        if (idx64 > 0xFFFFFFFFUL) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                        uint idx = (uint)idx64;
                        if (dtk(E, ep) == (uchar)TK_ELLIPSIS) {
                            uint ep2 = ep + 1u;
                            ExprVal hv = eval_const_expr_until(E, ep2, E->tok_end, &ep2);
                            if (hv.is_float != 0u) { decl_err(E, DECL_ERR_BAD_INIT, ep); break; }
                            if (hv.is_unsigned == 0u && (long)hv.u < 0L) { decl_err(E, DECL_ERR_BAD_INIT, ep); break; }
                            ulong hi64 = (hv.is_unsigned != 0u) ? (hv.u & decl_width_mask(hv.width)) : hv.u;
                            if (hi64 > 0xFFFFFFFFUL || hi64 < (ulong)idx) { decl_err(E, DECL_ERR_BAD_INIT, ep); break; }
                            uint hi = (uint)hi64;
                            if (dtk(E, ep2) == (uchar)TK_RBRACK) ep2++;
                            pos = ep2;
                            if (dtk(E, pos) != (uchar)TK_ASSIGN) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            pos++;
                            if (cur_tid >= sl->num_types) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, pos); break; }
                            TypeRec arrt = E->types[cur_tid];
                            if (arrt.kind != (uchar)TY_ARRAY || arrt.base >= sl->num_types) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            if (arrt.array_len != 0u && hi >= arrt.array_len) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            uint elem_tid = arrt.base;
                            uint esz = E->types[elem_tid].size;
                            ulong lo64 = (ulong)f.base_off + cur_off + (ulong)idx * (ulong)esz;
                            if (lo64 > 0xFFFFFFFFUL) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            f.next_idx = hi + 1u;
                            if (hi + 1u > f.max_idx) f.max_idx = hi + 1u;
                            f.expect_sep = 1u;
                            tgt_tid = elem_tid;
                            tgt_off = (uint)lo64;
                            tgt_bitw = 0u;
                            tgt_bitoff = 0u;
                            tgt_has_range = true;
                            tgt_range_count = hi - idx;
                            tgt_range_stride = esz;
                            range_done = true;
                            break;
                        }
                        if (dtk(E, ep) == (uchar)TK_RBRACK) ep++;
                        pos = ep;
                        if (cur_tid >= sl->num_types) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, pos); break; }
                        TypeRec ct = E->types[cur_tid];
                        if (ct.kind == (uchar)TY_ARRAY && ct.base < sl->num_types) {
                            if (ct.array_len != 0u && idx >= ct.array_len) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            ulong add64 = (ulong)idx * (ulong)E->types[ct.base].size;
                            if (cur_off + add64 > 0xFFFFFFFFUL) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            cur_off += add64;
                            cur_tid = ct.base;
                        } else if (ct.kind == (uchar)TY_PTR && ct.base < sl->num_types) {
                            ulong add64 = (ulong)idx * (ulong)E->types[ct.base].size;
                            if (cur_off + add64 > 0xFFFFFFFFUL) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                            cur_off += add64;
                            cur_tid = ct.base;
                        } else {
                            decl_err(E, DECL_ERR_BAD_INIT, pos);
                            break;
                        }
                        bitw = 0u; bitoff = 0u;
                        if (top) {
                            f.next_idx = idx + 1u;
                            if (idx + 1u > f.max_idx) f.max_idx = idx + 1u;
                            top = false;
                        }
                        continue;
                    }
                    break;
                }
                if (range_done) {
                    if (tgt_has_range) {
                        have_target = true;
                    } else {
                        S->iframes[ifsp - 1] = f;
                        continue;
                    }
                } else {
                    if (dtk(E, pos) != (uchar)TK_ASSIGN) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                    pos++;
                    ulong toff64 = (ulong)f.base_off + cur_off;
                    if (toff64 > 0xFFFFFFFFUL) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                    tgt_tid = cur_tid;
                    tgt_off = (uint)toff64;
                    tgt_bitw = bitw;
                    tgt_bitoff = bitoff;
                    have_target = true;
                    f.expect_sep = 1u;
                }
            } else {
                uint idx = f.next_idx;
                if (at.kind == (uchar)TY_ARRAY) {
                    if (at.array_len != 0u && idx >= at.array_len) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                    if (at.base >= sl->num_types) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, pos); break; }
                    ulong off64 = (ulong)f.base_off + (ulong)idx * (ulong)E->types[at.base].size;
                    if (off64 > 0xFFFFFFFFUL) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                    tgt_tid = at.base;
                    tgt_off = (uint)off64;
                    tgt_bitw = 0u; tgt_bitoff = 0u;
                    f.next_idx = idx + 1u;
                    if (idx + 1u > f.max_idx) f.max_idx = idx + 1u;
                } else if (at.kind == (uchar)TY_STRUCT || at.kind == (uchar)TY_UNION) {
                    idx = decl_skip_unnamed_fields(E, f.type_id, idx);
                    if (idx >= at.members_count) { decl_err(E, DECL_ERR_BAD_INIT, pos); break; }
                    FieldRec fld = E->fields[at.members_start + idx];
                    tgt_tid = fld.type_id;
                    tgt_off = f.base_off + fld.offset;
                    tgt_bitw = fld.bit_width;
                    tgt_bitoff = fld.bit_offset;
                    if (at.kind == (uchar)TY_UNION) {
                        f.next_idx = at.members_count;
                        if (at.members_count > f.max_idx) f.max_idx = at.members_count;
                    } else {
                        f.next_idx = idx + 1u;
                        if (idx + 1u > f.max_idx) f.max_idx = idx + 1u;
                    }
                } else {
                    decl_err(E, DECL_ERR_BAD_INIT, pos);
                    break;
                }
                have_target = true;
                f.expect_sep = 1u;
            }
            if (!have_target) break;
            if (tgt_tid >= sl->num_types) { decl_err(E, DECL_ERR_UNKNOWN_TYPE, pos); break; }
            TypeRec tt = E->types[tgt_tid];
            if (f.is_union != 0u) {
                TypeRec ut = E->types[f.type_id];
                decl_zero_data_range(E, f.base_off, ut.size);
            }
            if (tgt_bitw > 0u) {
                uint ep = pos;
                ExprVal v = eval_const_expr(E, pos, &ep);
                pos = ep;
                uint container_sz = tt.size > 0u ? tt.size : 4u;
                decl_invalidate_drelocs(E, tgt_off, container_sz);
                tu_data_ensure(sl, E->data, tgt_off, container_sz);
                decl_data_write_bits(sl, E->data, tgt_off * 8u + tgt_bitoff, tgt_bitw, v.u);
                S->iframes[ifsp - 1] = f;
                continue;
            }
            if (!(tt.kind == (uchar)TY_ARRAY && tt.array_len == 0u)) {
                decl_zero_data_range(E, tgt_off, tt.size);
            }
            if (tt.kind == (uchar)TY_ARRAY && decl_is_char_array(E, tgt_tid) != 0u &&
                dtk(E, pos) == (uchar)TK_STR) {
                pos = decl_init_scalar(E, tgt_tid, tgt_off, pos);
                if (tgt_has_range) decl_replicate_static_range(E, tgt_off, tt.size, tgt_range_stride, tgt_range_count);
                S->iframes[ifsp - 1] = f;
                continue;
            }
            if (tt.kind == (uchar)TY_PTR || tt.kind == (uchar)TY_VA_LIST) {
                uint cl_tid = 0u, cl_lb = 0u, cl_wrap = 0u, cl_amp = 0u;
                if (decl_parse_clit_prefix(E, pos, &cl_tid, &cl_lb, &cl_wrap, &cl_amp) != 0u &&
                    (cl_amp != 0u || (cl_tid < sl->num_types && E->types[cl_tid].kind == (uchar)TY_ARRAY))) {
                    uint ct2 = 0u, coff = 0u, csym = 0u;
                    if (decl_prepare_clit(E, cl_tid, cl_lb, &ct2, &coff, &csym) == 0u) {
                        S->iframes[ifsp - 1] = f;
                        break;
                    }
                    decl_zero_data_range(E, tgt_off, 8u);
                    tu_data_ensure(sl, E->data, tgt_off, 8u);
                    decl_add_dreloc(E, tgt_off, csym, 0);
                    if (ifsp >= 32) { sl->overflow_flags |= DECL_OVF_SCRATCH; decl_err(E, DECL_ERR_TOO_DEEP, pos); break; }
                    S->iframes[ifsp - 1] = f;
                    InitFrame nf;
                    nf.type_id = ct2;
                    nf.base_off = coff;
                    nf.next_idx = 0u;
                    nf.max_idx = 0u;
                    nf.range_count = 0u;
                    nf.range_stride = 0u;
                    nf.expect_sep = 0u;
                    nf.is_union = (ct2 < sl->num_types && E->types[ct2].kind == (uchar)TY_UNION) ? 1u : 0u;
                    nf._pad0 = 0u;
                    nf._pad1 = (uchar)cl_wrap;
                    nf.has_range = 0u;
                    nf._rpad0 = 0u; nf._rpad1 = 0u; nf._rpad2 = 0u;
                    S->iframes[ifsp] = nf;
                    ifsp++;
                    pos = cl_lb + 1u;
                    continue;
                }
            }
            if (tt.kind == (uchar)TY_STRUCT || tt.kind == (uchar)TY_UNION || tt.kind == (uchar)TY_ARRAY) {
                // Nested compound literal initializer: .field = (Type){ ... } or ((Type){ ... })
                uint nest_cl_parens = 0u;
                {
                    uint tp = pos;
                    while (nest_cl_parens < 4u && dtk(E, tp) == (uchar)TK_LPAREN &&
                           lst_looks_like_type_start(E, tp + 1u) == 0u) {
                        nest_cl_parens++;
                        tp++;
                    }
                    if (dtk(E, tp) == (uchar)TK_LPAREN && lst_looks_like_type_start(E, tp + 1u) != 0u) {
                        uint rp = decl_find_match(E, tp);
                        if (rp > tp && rp + 1u < E->tok_end && dtk(E, rp + 1u) == (uchar)TK_LBRACE) {
                            pos = rp + 1u;
                        } else {
                            nest_cl_parens = 0u;
                        }
                    } else {
                        nest_cl_parens = 0u;
                    }
                }
                bool has_brace = (dtk(E, pos) == (uchar)TK_LBRACE);
                if (ifsp >= 32) { sl->overflow_flags |= DECL_OVF_SCRATCH; decl_err(E, DECL_ERR_TOO_DEEP, pos); break; }
                if (has_brace) pos++;
                S->iframes[ifsp - 1] = f;
                InitFrame nf;
                nf.type_id = tgt_tid;
                nf.base_off = tgt_off;
                nf.next_idx = 0u;
                nf.max_idx = 0u;
                nf.expect_sep = 0u;
                nf.is_union = (tt.kind == (uchar)TY_UNION) ? 1u : 0u;
                nf._pad0 = has_brace ? 0u : 1u;
                nf._pad1 = has_brace ? (uchar)nest_cl_parens : 0u;
                nf.has_range = (tgt_has_range && has_brace) ? 1u : 0u;
                nf.range_count = tgt_range_count;
                nf.range_stride = tgt_range_stride;
                nf._rpad0 = 0u; nf._rpad1 = 0u; nf._rpad2 = 0u;
                S->iframes[ifsp] = nf;
                ifsp++;
                continue;
            }
            pos = decl_init_scalar(E, tgt_tid, tgt_off, pos);
            if (tgt_has_range) decl_replicate_static_range(E, tgt_off, tt.size, tgt_range_stride, tgt_range_count);
            S->iframes[ifsp - 1] = f;
        }
        if (ifsp != 0) decl_err(E, DECL_ERR_BAD_INIT, pos);
    } else if (k0 == (uchar)TK_STR &&
               type_id < sl->num_types &&
               (E->types[type_id].kind == (uchar)TY_ARRAY || E->types[type_id].kind == (uchar)TY_PTR ||
                E->types[type_id].kind == (uchar)TY_VA_LIST)) {
        pos = decl_init_scalar(E, type_id, data_off, pos);
    } else {
        pos = decl_init_scalar(E, type_id, data_off, pos);
    }

    uint final_size = (type_id < sl->num_types) ? E->types[type_id].size : 0u;
    if (final_size > 0u) tu_data_ensure(sl, E->data, data_off, final_size);
    bool has_reloc = (sl->num_data_relocs != old_drels);
    bool nonzero = false;
    if (!has_reloc) {
        uint check_len = final_size;
        if (data_off >= sl->data_cap) {
            check_len = 0u;
        } else {
            uint avail = sl->data_cap - data_off;
            if (check_len > avail) check_len = avail;
        }
        for (uint i = 0u; i < check_len; i++) {
            uint p2 = data_off + i;
            if (E->data[p2] != 0u) { nonzero = true; break; }
        }
    }
    if (!has_reloc && !nonzero) {
        sl->data_size = old_data_size;
        uint bss_off = tu_bss_alloc(sl, final_size, align);
        *out_off = bss_off;
        *out_size = final_size;
        *out_is_bss = 1u;
    } else {
        if (align > sl->data_max_align) sl->data_max_align = align;
        *out_off = data_off;
        *out_size = final_size;
        *out_is_bss = 0u;
    }
    return pos;
}

// ============================================================
// Symbol helpers for the main declaration pass
// ============================================================
inline uint decl_upsert_source_sym(device DeclEnv* E, uint name_off, uint name_len, ulong hash) {
    int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, hash, E->src, name_off, name_len);
    if (si >= 0) return (uint)si;
    SymRec rec;
    rec.name_hash = hash;
    rec.val = 0;
    rec.name_off = name_off;
    rec.name_len = name_len;
    rec.type_id = TID_I32;
    rec.next_hash = -1;
    rec.func_job_idx = 0xFFFFFFFFu;
    rec.asm_name_off = 0u;
    rec.asm_name_len = 0u;
    rec.kind = (uchar)SYM_VAR;
    rec.linkage = (uchar)LINK_EXTERN;
    rec.section = (uchar)SEC_UNDEF;
    rec.is_defined = 0u;
    rec.is_referenced = 0u;
    rec.is_weak = 0u;
    rec.is_synth_name = 0u;
    rec.is_tentative = 0u;
    rec.align = 0u;
    rec.is_alias = 0u;
    rec._pad = 0u;
    rec.sec_name_off = 0u;
    rec.sec_name_len = 0u;
    return tu_insert_sym(E->sl, E->syms, E->sym_hash, E->sl->hash_cap, hash, rec);
}

inline uint decl_merge_var_type(device DeclEnv* E, uint old_tid, uint new_tid) {
    if (old_tid >= E->sl->num_types || new_tid >= E->sl->num_types) return new_tid;
    TypeRec ot = E->types[old_tid];
    TypeRec nt = E->types[new_tid];
    if (ot.kind == (uchar)TY_ARRAY && nt.kind == (uchar)TY_ARRAY && ot.base == nt.base) {
        if (ot.array_len != 0u && nt.array_len == 0u) return old_tid;
        if (ot.array_len == 0u && nt.array_len != 0u) return new_tid;
    }
    return new_tid;
}

inline uint decl_sym_merge_linkage(uint old_link, uint storage) {
    if (old_link == (uint)LINK_STATIC) return (uint)LINK_STATIC;
    if ((storage & 4u) != 0u) return (uint)LINK_STATIC;
    if ((storage & 2u) != 0u) return (uint)LINK_EXTERN;
    return (uint)LINK_GLOBAL;
}

inline void decl_sym_note_align(device DeclEnv* E, device SymRec* sr,
                                uint decl_tid, uint attr_aligned) {
    uint al = 1u;
    if (decl_tid < E->sl->num_types) {
        uint ta = (uint)E->types[decl_tid].align;
        if (ta != 0u) al = ta;
    }
    if (attr_aligned > al) al = attr_aligned;
    if ((uint)sr->align > al) al = (uint)sr->align;
    sr->align = (ushort)al;
}

inline void decl_sym_apply_asm_weak(device SymRec* sr, uint asm_off, uint asm_len, uint weak_attr) {
    if (asm_len != 0u) {
        sr->asm_name_off = asm_off;
        sr->asm_name_len = asm_len;
    }
    if (weak_attr != 0u) sr->is_weak = 1u;
}

inline uint decl_clone_incomplete_array(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return tid;
    TypeRec t = E->types[tid];
    if (t.kind != (uchar)TY_ARRAY || t.array_len != 0u) return tid;
    uint nid = tu_alloc_type(E->sl, E->types, (uchar)TY_ARRAY);
    if (nid == 0u) return tid;
    TypeRec nt = E->types[nid];
    nt.kind = (uchar)TY_ARRAY;
    nt.base = t.base;
    nt.array_len = 0u;
    nt.size = 0u;
    nt.is_complete = 0u;
    nt.align = t.align;
    nt.is_unsigned = t.is_unsigned;
    nt.is_packed = 0u;
    nt.is_const = t.is_const;
    nt.is_transparent = t.is_transparent;
    E->types[nid] = nt;
    return nid;
}

inline void decl_finalize_tentatives(device DeclEnv* E) {
    device DeclTuSlice* sl = E->sl;
    for (uint i = 0u; i < sl->num_syms; i++) {
        SymRec sr = E->syms[i];
        if (sr.kind != (uchar)SYM_VAR || sr.is_tentative == 0u) continue;
        uint tid = sr.type_id;
        if (tid < sl->num_types && E->types[tid].kind == (uchar)TY_ARRAY &&
            E->types[tid].array_len == 0u) {
            uint nid = tu_make_array(sl, E->types, E->types[tid].base, 1u);
            if (nid != 0u) {
                tid = nid;
                sr.type_id = tid;
            }
        }
        TypeRec ft = (tid < sl->num_types) ? E->types[tid] : E->types[TID_I32];
        uint sz = ft.size;
        uint al = (ft.align != 0u) ? (uint)ft.align : 1u;
        if ((uint)sr.align > al) al = (uint)sr.align;
        uint boff = tu_bss_alloc(sl, sz, al);
        sr.section = (uchar)SEC_BSS;
        sr.val = (long)boff;
        sr.is_defined = 1u;
        sr.is_tentative = 0u;
        sr.align = (ushort)al;
        E->syms[i] = sr;
        if (al > sl->bss_max_align) sl->bss_max_align = al;
    }
}

inline void decl_add_field(device DeclEnv* E, device ParserCtx* C, uint tid,
                           ulong name_hash, uint name_off, uint name_len,
                           uint bit_width, uint is_anon, uint align_override,
                           uint field_packed) {
    device DeclScratch* S = E->sc;
    if (S->pending_field_top >= 1024u) {
        E->sl->overflow_flags |= DECL_OVF_FIELDS;
        return;
    }
    FieldRec f;
    f.name_hash = name_hash;
    f.name_off = name_off;
    f.name_len = name_len;
    f.type_id = tid;
    f.offset = 0u;
    f.bit_offset = 0u;
    f.bit_width = (uchar)bit_width;
    f.is_anon = (uchar)is_anon;
    f._pad = (uchar)(field_packed ? 1u : 0u);
    uint idx = S->pending_field_top++;
    S->pending_fields[idx] = f;
    S->pending_field_align[idx] = (ushort)align_override;
    C->fields_count = C->fields_count + 1u;
}

inline uint decl_lookup_simple_type_leaf(device DeclEnv* E, uint pos, uint limit, thread uint* out_end) {
    uint p = pos;
    uint seen = 0u, is_uns = 0u, is_sig = 0u, n_long = 0u, is_short = 0u;
    uint is_char = 0u, is_int = 0u, is_void = 0u, is_float = 0u, is_double = 0u, is_bool = 0u;
    uint is_i128 = 0u;
    uint base_tid = 0xFFFFFFFFu;
    while (p < limit) {
        uchar k = dtk(E, p);
        if (k == (uchar)TK_CONST || k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT) { p++; continue; }
        if (k == (uchar)TK_VOID) { is_void = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_BOOL) { is_bool = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_CHAR_KW) { is_char = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_SHORT) { is_short = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_INT_KW) { is_int = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_LONG) { n_long++; seen = 1u; p++; continue; }
        if (k == (uchar)TK_SIGNED) { is_sig = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_UNSIGNED) { is_uns = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_FLOAT_KW) { is_float = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_DOUBLE) { is_double = 1u; seen = 1u; p++; continue; }
        if (k == (uchar)TK_INT128) {
            is_i128 = 1u; seen = 1u;
            if (decl_tok_int128_unsigned(E, p) != 0u) is_uns = 1u;
            p++; continue;
        }
        if ((k == (uchar)TK_STRUCT || k == (uchar)TK_UNION || k == (uchar)TK_ENUM) &&
            seen == 0u && base_tid == 0xFFFFFFFFu && p + 1u < limit && dtk(E, p + 1u) == (uchar)TK_IDENT) {
            uint no = E->tok_off[p + 1u], nl = E->tok_len[p + 1u];
            ulong h = decl_hash_src(E->src, no, nl);
            base_tid = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, h, E->src, no, nl);
            if (base_tid == 0xFFFFFFFFu) return 0xFFFFFFFFu;
            seen = 1u; p += 2u; continue;
        }
        if (k == (uchar)TK_IDENT && seen == 0u && base_tid == 0xFFFFFFFFu) {
            uint no = E->tok_off[p], nl = E->tok_len[p];
            ulong h = decl_hash_src(E->src, no, nl);
            base_tid = tu_find_typedef_tid(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, no, nl);
            if (base_tid == 0xFFFFFFFFu) break;
            seen = 1u; p++; continue;
        }
        break;
    }
    if (seen == 0u) return 0xFFFFFFFFu;
    uint tid = base_tid;
    if (tid == 0xFFFFFFFFu) {
        if (is_void) tid = TID_VOID;
        else if (is_bool) tid = TID_BOOL;
        else if (is_i128) tid = is_uns ? TID_U128 : TID_I128;
        else if (is_float) tid = TID_F32;
        else if (is_double) tid = TID_F64;
        else if (is_char) {
            if (is_uns) tid = TID_U8;
            else if (is_sig) tid = TID_I8;
            else tid = ((E->sl->opts_flags & 1u) != 0u) ? TID_U8 : TID_I8;
        } else if (is_short) tid = is_uns ? TID_U16 : TID_I16;
        else if (n_long >= 1u) tid = is_uns ? TID_U64 : TID_I64;
        else if (is_int || is_uns || is_sig) tid = is_uns ? TID_U32 : TID_I32;
        else return 0xFFFFFFFFu;
    }
    while (p < limit) {
        uchar k = dtk(E, p);
        if (k == (uchar)TK_STAR) {
            tid = tu_make_ptr(E->sl, E->types, tid);
            p++;
            while (p < limit && (dtk(E, p) == (uchar)TK_CONST ||
                   dtk(E, p) == (uchar)TK_VOLATILE || dtk(E, p) == (uchar)TK_RESTRICT)) p++;
            continue;
        }
        break;
    }
    *out_end = p;
    return tid;
}

inline uint decl_ty_is_ptrlike(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return 0u;
    uchar k = E->types[tid].kind;
    return (k == (uchar)TY_PTR || k == (uchar)TY_ARRAY) ? 1u : 0u;
}
inline uint decl_ty_decay_ptr(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return tid;
    TypeRec tr = E->types[tid];
    if (tr.kind == (uchar)TY_ARRAY) return tu_make_ptr(E->sl, E->types, tr.base);
    return tid;
}
inline uint decl_ty_is_void_ptr(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return 0u;
    TypeRec tr = E->types[tid];
    return (tr.kind == (uchar)TY_PTR && tr.base == TID_VOID) ? 1u : 0u;
}
inline uint decl_ty_is_nonvoid_ptr(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return 0u;
    TypeRec tr = E->types[tid];
    if (tr.kind == (uchar)TY_ARRAY) return (tr.base != TID_VOID) ? 1u : 0u;
    return (tr.kind == (uchar)TY_PTR && tr.base != TID_VOID) ? 1u : 0u;
}
inline uint decl_ty_is_arith(device DeclEnv* E, uint tid) {
    if (tid >= E->sl->num_types) return 0u;
    return ty_is_arith(E->types, tid);
}
inline uint decl_typeof_null_const(device DeclEnv* E, uint s, uint e) {
    uint guard = 0u;
    while (guard < 8u && s < e) {
        guard++;
        if (dtk(E, s) == (uchar)TK_LPAREN && decl_find_match(E, s) == e - 1u) { s++; e--; continue; }
        if (dtk(E, s) == (uchar)TK_LPAREN) {
            uint m = decl_find_match(E, s);
            if (m + 1u < e) {
                uint ep = s + 1u;
                uint ctid = decl_lookup_simple_type_leaf(E, s + 1u, m, &ep);
                if (ctid != 0xFFFFFFFFu && ep == m) { s = m + 1u; continue; }
            }
        }
        break;
    }
    if (s + 1u == e) {
        uchar k = dtk(E, s);
        if (k == (uchar)TK_INT && E->tok_val[s] == 0UL) return 1u;
        if (k == (uchar)TK_CHAR && (E->tok_val[s] & 0xFFUL) == 0UL) return 1u;
    }
    return 0u;
}

__attribute__((noinline)) inline uint decl_typeof_infer(device DeclEnv* E, uint s, uint e) {
    if (s >= e) return TID_I32;
    uint t_kind[64]; uint t_s[64]; uint t_e[64]; uint t_op[64];
    uint rv[64]; uchar rn[64];
    int sp = 0, rsp = 0;
    t_kind[0] = 0u; t_s[0] = s; t_e[0] = e; t_op[0] = 0u; sp = 1;
    uint guard = 0u;
    while (sp > 0 && guard < 2048u) {
        guard++;
        sp--;
        uint kind = t_kind[sp];
        uint a = t_s[sp], b = t_e[sp], op = t_op[sp];
        if (kind == 0u) {
            uint rnull = decl_typeof_null_const(E, a, b);
            uint resolved = 0u, pushed = 0u;
            uint res_tid = TID_I32;
            uint ig = 0u;
            while (!resolved && ig < 96u) {
                ig++;
                if (a >= b) { res_tid = TID_I32; rnull = 0u; break; }
                uint unwrapped = 0u;
                while (a < b && dtk(E, a) == (uchar)TK_LPAREN && decl_find_match(E, a) == b - 1u) {
                    if (a + 1u < b - 1u && dtk(E, a + 1u) == (uchar)TK_LBRACE) {
                        uint bm = decl_find_match(E, a + 1u);
                        if (bm > a + 1u && bm < b - 1u) {
                            uint last_s = a + 2u, last_e = bm, cur_s = a + 2u;
                            int dp = 0, db = 0, dc = 0;
                            for (uint q = a + 2u; q < bm; q++) {
                                uchar qk = dtk(E, q);
                                if (qk == (uchar)TK_LPAREN) dp++;
                                else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                                else if (qk == (uchar)TK_LBRACK) db++;
                                else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                                else if (qk == (uchar)TK_LBRACE) dc++;
                                else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                                else if (qk == (uchar)TK_SEMI && dp == 0 && db == 0 && dc == 0) {
                                    if (q > cur_s) { last_s = cur_s; last_e = q; }
                                    cur_s = q + 1u;
                                }
                            }
                            if (bm > cur_s) { last_s = cur_s; last_e = bm; }
                            a = last_s; b = last_e; rnull = 0u; unwrapped = 1u; continue;
                        }
                    }
                    a++; b--; unwrapped = 1u;
                }
                if (unwrapped != 0u) continue;
                uint comma_pos = b, assign_pos = b, qpos = b, colon_pos = b;
                uint bin_pos = b, bin_tok = 0u;
                int bin_prec = 100;
                uint expect = 1u;
                int qdepth = 0;
                uint scan = a, sg = 0u;
                while (scan < b && sg < 384u) {
                    sg++;
                    uchar k = dtk(E, scan);
                    if (k == (uchar)TK_SIZEOF || k == (uchar)TK_ALIGNOF) {
                        scan++;
                        if (scan < b && dtk(E, scan) == (uchar)TK_LPAREN) {
                            uint sm = decl_find_match(E, scan);
                            scan = (sm > scan && sm < b) ? (sm + 1u) : (scan + 1u);
                        } else if (scan < b) scan++;
                        expect = 0u; continue;
                    }
                    if (k == (uchar)TK_LPAREN || k == (uchar)TK_LBRACK || k == (uchar)TK_LBRACE) {
                        uint m = decl_find_match(E, scan);
                        if (m <= scan || m >= b) { scan++; continue; }
                        if (k == (uchar)TK_LPAREN) {
                            uint ep = scan + 1u;
                            uint ctid = decl_lookup_simple_type_leaf(E, scan + 1u, m, &ep);
                            uint is_cast = (ctid != 0xFFFFFFFFu && ep == m) ? 1u : 0u;
                            scan = m + 1u;
                            expect = is_cast ? 1u : 0u;
                            continue;
                        }
                        scan = m + 1u; expect = 0u; continue;
                    }
                    if (k == (uchar)TK_COMMA) {
                        if (expect == 0u) comma_pos = scan;
                        expect = 1u; scan++; continue;
                    }
                    if (k >= (uchar)TK_ASSIGN && k <= (uchar)TK_OR_ASSIGN) {
                        if (expect == 0u && assign_pos == b) assign_pos = scan;
                        expect = 1u; scan++; continue;
                    }
                    if (k == (uchar)TK_QUEST) {
                        if (qpos == b) { qpos = scan; qdepth = 1; }
                        else if (qdepth > 0) qdepth++;
                        expect = 1u; scan++; continue;
                    }
                    if (k == (uchar)TK_COLON) {
                        if (qpos < b && colon_pos == b && qdepth > 0) {
                            qdepth--;
                            if (qdepth == 0) colon_pos = scan;
                        }
                        expect = 1u; scan++; continue;
                    }
                    int prec = decl_tok_prec(k);
                    if (prec > 0 && k != (uchar)TK_COMMA && expect == 0u &&
                        !(k >= (uchar)TK_ASSIGN && k <= (uchar)TK_OR_ASSIGN)) {
                        if (prec < bin_prec || prec == bin_prec) {
                            bin_prec = prec; bin_pos = scan; bin_tok = k;
                        }
                        expect = 1u; scan++; continue;
                    }
                    if ((k == (uchar)TK_PLUS || k == (uchar)TK_MINUS || k == (uchar)TK_AMP ||
                         k == (uchar)TK_STAR || k == (uchar)TK_TILDE || k == (uchar)TK_BANG ||
                         k == (uchar)TK_INC || k == (uchar)TK_DEC) && expect != 0u) {
                        scan++; continue;
                    }
                    if (k == (uchar)TK_INC || k == (uchar)TK_DEC) { scan++; continue; }
                    if (k == (uchar)TK_DOT || k == (uchar)TK_ARROW) { expect = 1u; scan++; continue; }
                    expect = 0u; scan++;
                }
                if (comma_pos < b) {
                    a = comma_pos + 1u; rnull = decl_typeof_null_const(E, a, b);
                    if (a >= b) { res_tid = TID_I32; resolved = 1u; }
                    continue;
                }
                if (assign_pos < b) { b = assign_pos; rnull = 0u; continue; }
                if (qpos < b && colon_pos < b) {
                    if (sp + 2 >= 64) { res_tid = TID_I32; resolved = 1u; break; }
                    t_kind[sp] = 3u; t_s[sp] = 0u; t_e[sp] = 0u; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = colon_pos + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = qpos + 1u; t_e[sp] = colon_pos; t_op[sp] = 0u; sp++;
                    resolved = 1u; pushed = 1u; break;
                }
                if (bin_pos < b) {
                    if (sp + 2 >= 64) { res_tid = TID_I32; resolved = 1u; break; }
                    t_kind[sp] = 1u; t_s[sp] = 0u; t_e[sp] = 0u; t_op[sp] = bin_tok; sp++;
                    t_kind[sp] = 0u; t_s[sp] = bin_pos + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = a; t_e[sp] = bin_pos; t_op[sp] = 0u; sp++;
                    resolved = 1u; pushed = 1u; break;
                }
                // __builtin_choose_expr(c, a, b): resolve to the selected arm's type.
                if (dtk(E, a) == (uchar)TK_BUILTIN_CHOOSE_EXPR && a + 1u < b &&
                    dtk(E, a + 1u) == (uchar)TK_LPAREN && decl_find_match(E, a + 1u) == b - 1u) {
                    uint lp = a + 1u;
                    uint gm = b - 1u;
                    uint c1 = gm, c2 = gm;
                    int dp = 0, db = 0, dc = 0;
                    for (uint q = lp + 1u; q < gm; q++) {
                        uchar qk = dtk(E, q);
                        if (qk == (uchar)TK_LPAREN) dp++;
                        else if (qk == (uchar)TK_RPAREN && dp > 0) dp--;
                        else if (qk == (uchar)TK_LBRACK) db++;
                        else if (qk == (uchar)TK_RBRACK && db > 0) db--;
                        else if (qk == (uchar)TK_LBRACE) dc++;
                        else if (qk == (uchar)TK_RBRACE && dc > 0) dc--;
                        else if (qk == (uchar)TK_COMMA && dp == 0 && db == 0 && dc == 0) {
                            if (c1 == gm) c1 = q; else if (c2 == gm) { c2 = q; break; }
                        }
                    }
                    if (c1 < gm && c2 < gm) {
                        // Evaluate the constant condition without poisoning the
                        // translation unit's error state if it is symbolic.
                        uint save_err = E->sl->error_code;
                        uint save_tok = E->sl->error_tok;
                        uint epc = lp + 1u;
                        ExprVal cv = eval_const_expr_until(E, lp + 1u, c1, &epc);
                        E->sl->error_code = save_err;
                        E->sl->error_tok = save_tok;
                        uint cond_true = (cv.is_float == 0u && cv.u != 0UL) ? 1u : 0u;
                        uint cs = (cond_true != 0u) ? (c1 + 1u) : (c2 + 1u);
                        uint ce = (cond_true != 0u) ? c2 : gm;
                        a = cs; b = ce; rnull = 0u; continue;
                    }
                }
                if (dtk(E, a) == (uchar)TK_LPAREN) {
                    uint m = decl_find_match(E, a);
                    if (m > a && m + 1u < b) {
                        uint ep = a + 1u;
                        uint ctid = decl_lookup_simple_type_leaf(E, a + 1u, m, &ep);
                        if (ctid != 0xFFFFFFFFu && ep == m) { res_tid = ctid; resolved = 1u; break; }
                    }
                }
                uchar ak = dtk(E, a);
                if (ak == (uchar)TK_BANG) { res_tid = TID_I32; rnull = 0u; resolved = 1u; break; }
                if (ak == (uchar)TK_SIZEOF || ak == (uchar)TK_ALIGNOF) { res_tid = TID_U64; rnull = 0u; resolved = 1u; break; }
                if (ak == (uchar)TK_TILDE || ak == (uchar)TK_PLUS || ak == (uchar)TK_MINUS ||
                    ak == (uchar)TK_STAR || ak == (uchar)TK_AMP || ak == (uchar)TK_INC || ak == (uchar)TK_DEC) {
                    if (a + 1u < b) {
                        if (sp + 1 >= 64) { res_tid = TID_I32; resolved = 1u; break; }
                        t_kind[sp] = 2u; t_s[sp] = 0u; t_e[sp] = 0u;
                        t_op[sp] = (ak == (uchar)TK_INC || ak == (uchar)TK_DEC) ? (uint)TK_PLUS : (uint)ak;
                        sp++;
                        t_kind[sp] = 0u; t_s[sp] = a + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                        resolved = 1u; pushed = 1u; break;
                    }
                }
                if (b > a + 1u && (dtk(E, b - 1u) == (uchar)TK_INC || dtk(E, b - 1u) == (uchar)TK_DEC)) {
                    b--; rnull = 0u; continue;
                }
                // Fallback base term
                if (ak == (uchar)TK_INT) {
                    ushort fl = E->tok_flags[a];
                    uint is_u = ((fl & (ushort)TF_UNSIGNED) != 0u) ? 1u : 0u;
                    uint is_l = ((fl & ((ushort)TF_LONG | (ushort)TF_LLONG)) != 0u) ? 1u : 0u;
                    res_tid = is_l ? (is_u ? (uint)TID_U64 : (uint)TID_I64)
                                   : (is_u ? (uint)TID_U32 : (uint)TID_I32);
                    if (a + 1u < b) res_tid = TID_I32;
                } else if (ak == (uchar)TK_CHAR) {
                    res_tid = TID_I32;
                    if (a + 1u < b) res_tid = TID_I32;
                } else if (ak == (uchar)TK_FLOAT) {
                    ushort fl = E->tok_flags[a];
                    res_tid = ((fl & (ushort)TF_FLOAT32) != 0u) ? (uint)TID_F32 :
                              ((fl & (ushort)TF_LDOUBLE) != 0u) ? (uint)TID_F80 : (uint)TID_F64;
                } else if (ak == (uchar)TK_STR) {
                    res_tid = ((E->sl->opts_flags & 1u) != 0u) ? tu_make_ptr(E->sl, E->types, TID_U8)
                                                               : TID_CHAR_PTR;
                } else if (ak == (uchar)TK_IDENT) {
                    uint off = E->tok_off[a], len = E->tok_len[a];
                    ulong h = decl_hash_src(E->src, off, len);
                    int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, off, len);
                    uint tid = (si >= 0) ? E->syms[si].type_id : TID_I32;
                    uint q = a + 1u;
                    uint pg = 0u;
                    while (q < b && pg < 16u) {
                        pg++;
                        uchar pk = dtk(E, q);
                        if (pk == (uchar)TK_DOT || pk == (uchar)TK_ARROW) {
                            if (pk == (uchar)TK_ARROW && tid < E->sl->num_types) {
                                TypeRec tr = E->types[tid];
                                if (tr.kind == (uchar)TY_PTR || tr.kind == (uchar)TY_ARRAY) tid = tr.base;
                            }
                            q++;
                            if (q >= b || dtk(E, q) != (uchar)TK_IDENT) break;
                            uint no = E->tok_off[q], nl = E->tok_len[q];
                            ulong nh = decl_hash_src(E->src, no, nl);
                            uint foff = 0u, fidx = 0u, top_idx = 0u;
                            if (tu_find_field(E->types, E->fields, tid, nh, E->src, no, nl,
                                              &foff, &fidx, &top_idx) == 0u) break;
                            tid = E->fields[fidx].type_id;
                            q++; continue;
                        }
                        if (pk == (uchar)TK_LBRACK) {
                            uint m = decl_find_match(E, q);
                            if (m <= q || m >= b) break;
                            if (tid < E->sl->num_types) {
                                TypeRec tr = E->types[tid];
                                if (tr.kind == (uchar)TY_ARRAY || tr.kind == (uchar)TY_PTR) tid = tr.base;
                            }
                            q = m + 1u; continue;
                        }
                        if (pk == (uchar)TK_LPAREN) {
                            uint m = decl_find_match(E, q);
                            if (m <= q || m >= b) break;
                            if (tid < E->sl->num_types) {
                                TypeRec tr = E->types[tid];
                                if (tr.kind == (uchar)TY_PTR && tr.base < E->sl->num_types) {
                                    TypeRec fr2 = E->types[tr.base];
                                    if (fr2.kind == (uchar)TY_FUNC) tid = fr2.base;
                                } else if (tr.kind == (uchar)TY_FUNC) tid = tr.base;
                            }
                            q = m + 1u; continue;
                        }
                        break;
                    }
                if (q == b) res_tid = tid;
                else res_tid = TID_I32;
            } else if (ak == (uchar)TK_LPAREN) {
                // Parenthesized primary with trailing postfix ops, e.g.
                // (x)->m or (x)->m[i]: typeof(((&(wq)->pwqs)->next)) from
                // READ_ONCE()/list_for_each_entry_rcu() expansions. Resolve
                // the paren group first so inner &/* bind to the inner expr,
                // then apply the outer postfix ops (mirrors the CPU UMA
                // resolver's grouping-paren recursion).
                uint m = decl_find_match(E, a);
                if (m > a && m < b && sp + 2 < 64) {
                    t_kind[sp] = 4u; t_s[sp] = m + 1u; t_e[sp] = b; t_op[sp] = 0u; sp++;
                    t_kind[sp] = 0u; t_s[sp] = a + 1u; t_e[sp] = m; t_op[sp] = 0u; sp++;
                    resolved = 1u; pushed = 1u; break;
                }
                res_tid = TID_I32;
            } else {
                res_tid = TID_I32;
            }
            resolved = 1u; break;
            }
            if (pushed != 0u) continue;
            if (rsp >= 64) return TID_I32;
            rv[rsp] = res_tid; rn[rsp] = (uchar)(rnull ? 1u : 0u); rsp++;
            continue;
        }
        if (kind == 1u) {
            if (rsp < 2) return TID_I32;
            uint tb = rv[--rsp]; uchar nb = rn[rsp];
            uint ta = rv[--rsp]; uchar na = rn[rsp];
            uint rt = TID_I32;
            if (op == (uint)TK_LOR || op == (uint)TK_LAND || op == (uint)TK_EQ || op == (uint)TK_NE ||
                op == (uint)TK_LT || op == (uint)TK_LE || op == (uint)TK_GT || op == (uint)TK_GE) {
                rt = TID_I32;
            } else if (op == (uint)TK_SHL || op == (uint)TK_SHR) {
                rt = ty_int_promote(E->types, ta);
            } else if (op == (uint)TK_PLUS || op == (uint)TK_MINUS) {
                uint pa = decl_ty_is_ptrlike(E, ta);
                uint pb = decl_ty_is_ptrlike(E, tb);
                if (op == (uint)TK_MINUS && pa != 0u && pb != 0u) rt = TID_I64;
                else if (pa != 0u) rt = decl_ty_decay_ptr(E, ta);
                else if (op == (uint)TK_PLUS && pb != 0u) rt = decl_ty_decay_ptr(E, tb);
                else rt = ty_usual_arith(E->sl, E->types, ta, tb);
            } else {
                rt = ty_usual_arith(E->sl, E->types, ta, tb);
            }
            if (rsp >= 64) return TID_I32;
            rv[rsp] = rt; rn[rsp] = 0u; rsp++;
            (void)na; (void)nb;
            continue;
        }
        if (kind == 2u) {
            if (rsp < 1) return TID_I32;
            uint t = rv[rsp - 1];
            uint rt = t;
            if (op == (uint)TK_TILDE || op == (uint)TK_PLUS || op == (uint)TK_MINUS) {
                rt = ty_int_promote(E->types, t);
            } else if (op == (uint)TK_STAR) {
                if (t < E->sl->num_types) {
                    TypeRec tr = E->types[t];
                    if (tr.kind == (uchar)TY_PTR || tr.kind == (uchar)TY_ARRAY) rt = tr.base;
                    else if (tr.kind != (uchar)TY_FUNC) rt = TID_I32;
                }
                rn[rsp - 1] = 0u;
            } else if (op == (uint)TK_AMP) {
                rt = tu_make_ptr(E->sl, E->types, t);
                rn[rsp - 1] = 0u;
            }
            rv[rsp - 1] = rt;
            continue;
        }
        if (kind == 3u) {
            if (rsp < 2) return TID_I32;
            uint tb = rv[--rsp]; uchar nb = rn[rsp];
            uint ta = rv[--rsp]; uchar na = rn[rsp];
            uint rt = TID_I32;
            if (ta == TID_VOID || tb == TID_VOID) rt = TID_VOID;
            else {
                uint pa = decl_ty_is_ptrlike(E, ta);
                uint pb = decl_ty_is_ptrlike(E, tb);
                if (pa != 0u && pb != 0u) {
                    if (decl_ty_is_nonvoid_ptr(E, ta) != 0u && decl_ty_is_void_ptr(E, tb) != 0u)
                        rt = decl_ty_decay_ptr(E, ta);
                    else if (decl_ty_is_nonvoid_ptr(E, tb) != 0u && decl_ty_is_void_ptr(E, ta) != 0u)
                        rt = decl_ty_decay_ptr(E, tb);
                    else rt = decl_ty_decay_ptr(E, ta);
                } else if (pa != 0u) {
                    rt = decl_ty_decay_ptr(E, ta);
                } else if (pb != 0u) {
                    rt = decl_ty_decay_ptr(E, tb);
                } else if (decl_ty_is_arith(E, ta) != 0u && decl_ty_is_arith(E, tb) != 0u) {
                    rt = ty_usual_arith(E->sl, E->types, ta, tb);
                } else if (ta == tb) rt = ta;
                else rt = ty_usual_arith(E->sl, E->types, ta, tb);
            }
            if (rsp >= 64) return TID_I32;
            rv[rsp] = rt; rn[rsp] = 0u; rsp++;
            (void)na; (void)nb;
            continue;
        }
        if (kind == 4u) {
            // Postfix application to an already-resolved base type: the
            // trailing DOT/ARROW/LBRACK/LPAREN(call) chain after a
            // parenthesized primary (see the TK_LPAREN fallback above).
            if (rsp < 1) return TID_I32;
            uint tid = rv[--rsp];
            uint p = t_s[sp], pe = t_e[sp];
            uint pg = 0u;
            while (p < pe && pg < 32u) {
                pg++;
                uchar pk = dtk(E, p);
                if (pk == (uchar)TK_DOT || pk == (uchar)TK_ARROW) {
                    if (pk == (uchar)TK_ARROW && tid < E->sl->num_types) {
                        TypeRec tr = E->types[tid];
                        if (tr.kind == (uchar)TY_PTR || tr.kind == (uchar)TY_ARRAY) tid = tr.base;
                    }
                    p++;
                    if (p >= pe || dtk(E, p) != (uchar)TK_IDENT) { tid = TID_I32; break; }
                    uint no = E->tok_off[p], nl = E->tok_len[p];
                    ulong nh = decl_hash_src(E->src, no, nl);
                    uint foff = 0u, fidx = 0u, top_idx = 0u;
                    if (tu_find_field(E->types, E->fields, tid, nh, E->src, no, nl,
                                      &foff, &fidx, &top_idx) == 0u) { tid = TID_I32; break; }
                    tid = E->fields[fidx].type_id;
                    p++; continue;
                }
                if (pk == (uchar)TK_LBRACK) {
                    uint m = decl_find_match(E, p);
                    if (m <= p || m >= pe) { tid = TID_I32; break; }
                    if (tid < E->sl->num_types) {
                        TypeRec tr = E->types[tid];
                        if (tr.kind == (uchar)TY_ARRAY || tr.kind == (uchar)TY_PTR) tid = tr.base;
                    }
                    p = m + 1u; continue;
                }
                if (pk == (uchar)TK_LPAREN) {
                    uint m = decl_find_match(E, p);
                    if (m <= p || m >= pe) { tid = TID_I32; break; }
                    if (tid < E->sl->num_types) {
                        TypeRec tr = E->types[tid];
                        if (tr.kind == (uchar)TY_PTR && tr.base < E->sl->num_types) {
                            TypeRec fr2 = E->types[tr.base];
                            if (fr2.kind == (uchar)TY_FUNC) tid = fr2.base;
                        } else if (tr.kind == (uchar)TY_FUNC) tid = tr.base;
                    }
                    p = m + 1u; continue;
                }
                tid = TID_I32; break;
            }
            if (rsp >= 64) return TID_I32;
            rv[rsp] = tid; rn[rsp] = 0u; rsp++;
            continue;
        }
        return TID_I32;
    }
    if (rsp < 1) return TID_I32;
    return rv[rsp - 1];
}

inline uint decl_infer_simple_type(device DeclEnv* E, uint pos, uint end_pos) {
    return decl_typeof_infer(E, pos, end_pos);
}

// ============================================================
// Per-TU Decl Pass body, shared between the GPU kernel and the
// native CPU multi-threaded UMA runner (single source of truth).
// ============================================================
inline void decl_pass_run_tu(
    device const uchar* tok_kind,
    device const uint* tok_off,
    device const uint* tok_len,
    device const ulong* tok_val,
    device const ushort* tok_flags,
    device const uint* tok_match,
    device const uchar* src,
    device const TuDesc* tus,
    device DeclTuSlice* slices,
    device TypeRec* types_all,
    device FieldRec* fields_all,
    device FuncParamRec* params_all,
    device SymRec* syms_all,
    device uchar* synth_all,
    device uchar* rodata_all,
    device uchar* data_all,
    device DeclDataReloc* drel_all,
    device FuncJob* jobs_all,
    device int32_t* sym_hash_all,
    device int32_t* tag_hash_all,
    device Arm64AggClass* agg_all,
    uint tu_id,
    device DeclScratch* S,
    bool classify_inline)
{
    device DeclTuSlice* sl = &slices[tu_id];
    TuDesc tu = tus[tu_id];
    // zero scratch header fields (task queue/chunks/levels/results)
    // We only need to zero the counts/small state; avoid clearing large arrays.
    S->task_head = 0u; S->task_tail = 0u;
    S->nchunks = 0u;
    S->pending_field_top = 0u;
    S->pack_align = 0u;
    S->pack_sp = 0u;
    device DeclEnv* E = &S->env;
    E->src = src;
    E->tok_kind = tok_kind;
    E->tok_off = tok_off;
    E->tok_len = tok_len;
    E->tok_val = tok_val;
    E->tok_flags = tok_flags;
    E->tok_match = tok_match;
    E->types = types_all + sl->type_base;
    E->fields = fields_all + sl->field_base;
    E->params = params_all + sl->param_base;
    E->syms = syms_all + sl->sym_base;
    E->synth = synth_all + sl->synth_base;
    E->rodata = rodata_all + sl->rodata_base;
    E->data = data_all + sl->data_base;
    E->drel = drel_all + sl->drel_base;
    E->jobs = jobs_all + sl->job_base;
    E->sym_hash = sym_hash_all + sl->hash_base;
    E->tag_hash = tag_hash_all + sl->hash_base;
    E->sl = sl;
    E->sc = S;
    E->tu_id = tu_id;
    E->tok_start = tu.tok_start;
    E->tok_end = (tu.tok_count > 0u) ? (tu.tok_start + tu.tok_count) : tu.tok_start;
    E->num_synth_syms = 0u;

    tu_init_builtin_types(E->types);
    if ((sl->opts_flags & 2u) != 0u) {
        // SysV AArch64 AAPCS64: __builtin_va_list is a 32-byte struct (align 8).
        E->types[TID_VA_LIST].size = 32u;
        E->types[TID_VA_LIST].align = 8u;
    }
    sl->num_types = TID_FIRST_CUSTOM;
    sl->num_fields = 0u;
    sl->num_params = 0u;
    sl->num_syms = 0u;
    sl->synth_size = 0u;
    sl->rodata_size = 0u;
    sl->data_size = 0u;
    sl->bss_size = 0u;
    sl->num_data_relocs = 0u;
    sl->num_func_jobs = 0u;
    sl->error_code = 0;
    sl->error_tok = 0u;
    sl->overflow_flags = 0u;
    sl->rodata_max_align = 8u;
    sl->data_max_align = 8u;
    sl->bss_max_align = 8u;

    S->pending_field_top = 0u;
    S->pack_align = 0u;
    S->pack_sp = 0u;
    // Parser context stack
    int ctx_sp = 1;
    {
        ParserCtx top;
        top.kind = 0u; top.is_union = 0u; top.type_id = 0u;
        top.fields_start = 0u; top.fields_count = 0u;
        top.pos = E->tok_start; top.end_tok = E->tok_end; top.phase = 0u;
        top.storage = 0u; top.quals = 0u; top.attr_packed = 0u; top.attr_weak = 0u;
        top.attr_aligned = 0u; top.attr_sec_off = 0u; top.attr_sec_len = 0u;
        top.spec_flags = 0u; top.base_tid = 0xFFFFFFFFu;
        top.pending_packed = 0u; top.pending_aligned = 0u; top.slot = 0u;
        S->ctxs[0] = top;
    }

    uint guard = 0u;
    bool enter_loop = true;
    while (enter_loop && guard < 4000000u) {
        guard++;
        if (ctx_sp <= 0) break;
        device ParserCtx* C = &S->ctxs[ctx_sp - 1];

        // ---- struct body close check ----
        if (C->kind == 1u && (C->pos >= C->end_tok || dtk(E, C->pos) == (uchar)TK_RBRACE)) {
            uint pos = C->end_tok + 1u;
            DeclAttrs at;
            at.transparent = 0u;
            at.packed = C->pending_packed;
            at.weak = 0u;
            at.aligned = C->pending_aligned;
            decl_parse_attributes(E, &pos, &at);
            uint tid = C->type_id;
            uint pf_start = C->slot;
            uint fcnt = C->fields_count;
            decl_finalize_struct(E, pf_start, fcnt, tid,
                                 C->is_union, at.packed, at.aligned);
            if (C->is_union != 0u && at.transparent != 0u && tid < E->sl->num_types)
                E->types[tid].is_transparent = 1u;
            S->pending_field_top = pf_start;
            ctx_sp--;
            if (ctx_sp > 0 && ctx_sp <= 16) {
                device ParserCtx* P = &S->ctxs[ctx_sp - 1];
                P->pos = pos;
                P->base_tid = tid;
                P->phase = 1u;
            }
            continue;
        }

        if (C->phase == 0u) {
            uint pos = C->pos;
            // skip empty declarations / stray semicolons
            bool again = true;
            while (again && pos < E->tok_end) {
                again = false;
                uchar k = dtk(E, pos);
                if (k == (uchar)TK_SEMI) { pos++; again = true; continue; }
                if (decl_is_pragma_ident(E, pos) != 0u) { pos = decl_skip_pragma_stmt(E, pos); again = true; continue; }
                if (k == (uchar)TK_EXTENSION) { pos++; again = true; continue; }
                if (k == (uchar)TK_EOF) { pos = E->tok_end; break; }
                if (k == (uchar)TK_HASH) {
                    // Handle #pragma pack(...) and skip other #pragma directives until newline.
                    uint q = pos + 1u;
                    while (q < E->tok_end) {
                        uint prev_end = E->tok_off[q - 1u] + E->tok_len[q - 1u];
                        uint cur_off = E->tok_off[q];
                        bool nl = false;
                        for (uint b = prev_end; b < cur_off; b++) {
                            if (E->src[b] == (uchar)'\n') { nl = true; break; }
                        }
                        if (nl) break;
                        q++;
                    }
                    // Parse #pragma pack(...)
                    if (pos + 3u < q && dtk(E, pos + 1u) == (uchar)TK_IDENT &&
                        E->tok_len[pos + 1u] == 6u && E->src[E->tok_off[pos + 1u]] == (uchar)'p' &&
                        dtk(E, pos + 2u) == (uchar)TK_IDENT && E->tok_len[pos + 2u] == 4u &&
                        E->src[E->tok_off[pos + 2u]] == (uchar)'p' &&
                        E->src[E->tok_off[pos + 2u] + 1u] == (uchar)'a' &&
                        E->src[E->tok_off[pos + 2u] + 2u] == (uchar)'c' &&
                        E->src[E->tok_off[pos + 2u] + 3u] == (uchar)'k' &&
                        dtk(E, pos + 3u) == (uchar)TK_LPAREN) {
                        uint pp = pos + 4u;
                        if (pp < q && dtk(E, pp) == (uchar)TK_RPAREN) {
                            S->pack_align = 0u;
                        } else if (pp < q && dtk(E, pp) == (uchar)TK_INT) {
                            S->pack_align = (ushort)E->tok_val[pp];
                        } else if (pp < q && dtk(E, pp) == (uchar)TK_IDENT) {
                            uint lo = E->tok_off[pp], ll = E->tok_len[pp];
                            if (ll == 4u && E->src[lo] == 'p' && E->src[lo+1] == 'u' && E->src[lo+2] == 's' && E->src[lo+3] == 'h') {
                                if (S->pack_sp < 8u) S->pack_stack[S->pack_sp++] = S->pack_align;
                                uint r = pp + 1u;
                                while (r < q && dtk(E, r) != (uchar)TK_RPAREN) {
                                    if (dtk(E, r) == (uchar)TK_INT) { S->pack_align = (ushort)E->tok_val[r]; break; }
                                    r++;
                                }
                            } else if (ll == 3u && E->src[lo] == 'p' && E->src[lo+1] == 'o' && E->src[lo+2] == 'p') {
                                S->pack_align = (S->pack_sp > 0u) ? S->pack_stack[--S->pack_sp] : 0u;
                            }
                        }
                    }
                    pos = q;
                    again = true;
                    continue;
                }
                if (k == (uchar)TK_STATIC_ASSERT) {
                    pos++;
                    if (dtk(E, pos) == (uchar)TK_LPAREN) {
                        uint m = decl_find_match(E, pos);
                        uint ep = pos + 1u;
                        ExprVal v = eval_const_expr_until(E, pos + 1u, m, &ep);
                        if (v.u == 0UL) decl_err(E, DECL_ERR_SYNTAX, pos);
                        pos = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
                    }
                    if (dtk(E, pos) == (uchar)TK_SEMI) pos++;
                    again = true;
                    continue;
                }
                if (k == (uchar)TK_ASM) {
                    pos++;
                    if (dtk(E, pos) == (uchar)TK_LPAREN) {
                        uint m = decl_find_match(E, pos);
                        pos = m + 1u;
                    }
                    if (dtk(E, pos) == (uchar)TK_SEMI) pos++;
                    again = true;
                    continue;
                }
            }
            C->pos = pos;
            if (pos >= E->tok_end || dtk(E, pos) == (uchar)TK_EOF) break;
            C->storage = 0u; C->quals = 0u;
            C->attr_packed = 0u; C->attr_weak = 0u; C->attr_aligned = 0u;
            C->attr_sec_off = 0u; C->attr_sec_len = 0u;
            C->spec_flags = 0u; C->base_tid = 0xFFFFFFFFu;
            C->phase = 1u;
            continue;
        }

        if (C->phase == 1u) {
            uint pos = C->pos;
            bool pushed_ctx = false;
            while (pos < E->tok_end) {
                if (decl_is_pragma_ident(E, pos) != 0u) { pos = decl_skip_pragma_stmt(E, pos); continue; }
                uchar k = dtk(E, pos);
                if (k == (uchar)TK_EOF) break;
                if (k == (uchar)TK_TYPEDEF) { C->storage |= 1u; pos++; continue; }
                if (k == (uchar)TK_EXTERN) { C->storage |= 2u; pos++; continue; }
                if (k == (uchar)TK_STATIC) { C->storage |= 4u; pos++; continue; }
                if (k == (uchar)TK_INLINE) { C->storage |= 8u; pos++; continue; }
                if (k == (uchar)TK_REGISTER) { C->storage |= 16u; pos++; continue; }
                if (k == (uchar)TK_AUTO) { C->storage |= 32u; pos++; continue; }
                if (k == (uchar)TK_NORETURN) { C->storage |= 64u; pos++; continue; }
                if (k == (uchar)TK_THREAD) { pos++; continue; }
                if (k == (uchar)TK_EXTENSION) { pos++; continue; }
                if (k == (uchar)TK_CONST) { C->quals |= 1u; pos++; continue; }
                if (k == (uchar)TK_VOLATILE || k == (uchar)TK_RESTRICT) { pos++; continue; }
                if (k == (uchar)TK_ATTRIBUTE || k == (uchar)TK_ALIGNAS) {
                    DeclAttrs at;
                    at.transparent = 0u;
                    at.packed = C->attr_packed; at.weak = C->attr_weak; at.aligned = C->attr_aligned;
                    at.alias_off = 0u; at.alias_len = 0u;
                    at.sec_off = C->attr_sec_off; at.sec_len = C->attr_sec_len;
                    decl_parse_attributes(E, &pos, &at);
                    C->attr_packed = at.packed; C->attr_weak = at.weak; C->attr_aligned = at.aligned;
                    C->attr_sec_off = at.sec_off; C->attr_sec_len = at.sec_len;
                    continue;
                }
                if (k == (uchar)TK_VOID) { C->spec_flags |= 1u << 0; pos++; continue; }
                if (k == (uchar)TK_BOOL) { C->spec_flags |= 1u << 1; pos++; continue; }
                if (k == (uchar)TK_CHAR_KW) { C->spec_flags |= 1u << 2; pos++; continue; }
                if (k == (uchar)TK_SHORT) { C->spec_flags |= 1u << 3; pos++; continue; }
                if (k == (uchar)TK_INT_KW) { C->spec_flags |= 1u << 4; pos++; continue; }
                if (k == (uchar)TK_LONG) {
                    if ((C->spec_flags & (1u << 5)) != 0u) C->spec_flags |= 1u << 6;
                    else C->spec_flags |= 1u << 5;
                    pos++; continue;
                }
                if (k == (uchar)TK_FLOAT_KW) { C->spec_flags |= 1u << 7; pos++; continue; }
                if (k == (uchar)TK_DOUBLE) { C->spec_flags |= 1u << 8; pos++; continue; }
                if (k == (uchar)TK_SIGNED) { C->spec_flags |= 1u << 9; pos++; continue; }
                if (k == (uchar)TK_UNSIGNED) { C->spec_flags |= 1u << 10; pos++; continue; }
                if (k == (uchar)TK_INT128) {
                    C->spec_flags |= 1u << 11;
                    if (decl_tok_int128_unsigned(E, pos) != 0u) C->spec_flags |= 1u << 10;
                    pos++; continue;
                }
                if (k == (uchar)TK_BUILTIN_VA_LIST) { C->spec_flags |= 1u << 12; pos++; continue; }
                if (k == (uchar)TK_FLOAT32) { C->spec_flags |= 1u << 7; pos++; continue; }
                if (k == (uchar)TK_FLOAT64) { C->spec_flags |= 1u << 8; pos++; continue; }
                if (k == (uchar)TK_FLOAT32X) { C->spec_flags |= 1u << 7; pos++; continue; }
                if (k == (uchar)TK_FLOAT64X) { C->spec_flags |= 1u << 8; pos++; continue; }
                if (k == (uchar)TK_TYPEOF) {
                    pos++;
                    if (dtk(E, pos) == (uchar)TK_LPAREN) {
                        uint m = decl_find_match(E, pos);
                        if (lst_looks_like_type_start(E, pos + 1u) != 0u) {
                            uint ep = pos + 1u;
                            uint ty = parse_type_name_light(E, pos + 1u, &ep);
                            if (ty != 0xFFFFFFFFu) C->base_tid = ty;
                        } else {
                            C->base_tid = decl_infer_simple_type(E, pos + 1u, m);
                        }
                        pos = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
                    }
                    continue;
                }
                if (k == (uchar)TK_ENUM) {
                    pos++;
                    DeclAttrs eat;
                    eat.transparent = 0u;
                    eat.packed = 0u; eat.weak = 0u; eat.aligned = 0u;
                    decl_parse_attributes(E, &pos, &eat);
                    uint tag_off = 0u, tag_len = 0u;
                    ulong tag_h = 0UL;
                    bool tagged = false;
                    if (dtk(E, pos) == (uchar)TK_IDENT) {
                        tagged = true;
                        tag_off = E->tok_off[pos]; tag_len = E->tok_len[pos];
                        tag_h = decl_hash_src(E->src, tag_off, tag_len);
                        pos++;
                    }
                    uint etid = 0xFFFFFFFFu;
                    if (dtk(E, pos) == (uchar)TK_LBRACE) {
                        uint lbrace = pos;
                        uint close = decl_find_match(E, lbrace);
                        if (tagged) {
                            uint ex = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, tag_h, E->src, tag_off, tag_len);
                            if (ex != 0xFFFFFFFFu) etid = ex;
                            else {
                                etid = tu_alloc_type(E->sl, E->types, (uchar)TY_ENUM);
                                tu_insert_tag(E->sl, E->syms, E->tag_hash, E->sl->hash_cap, tag_h, etid, E->src, tag_off, tag_len);
                            }
                        } else {
                            etid = tu_alloc_type(E->sl, E->types, (uchar)TY_ENUM);
                        }
                        TypeRec et = E->types[etid];
                        et.kind = (uchar)TY_ENUM;
                        et.size = 4u; et.align = 4u;
                        et.is_unsigned = 0u; et.is_complete = 1u;
                        et.ptr_tid = 0xFFFFFFFFu;
                        E->types[etid] = et;
                        // parse enumerators
                        uint q = lbrace + 1u;
                        long next_val = 0L;
                        long min_val = 0L, max_val = 0L;
                        bool any_val = false;
                        while (q < close) {
                            if (dtk(E, q) == (uchar)TK_COMMA) { q++; continue; }
                            if (dtk(E, q) != (uchar)TK_IDENT) { q++; continue; }
                            uint eoff = E->tok_off[q], elen = E->tok_len[q];
                            ulong eh = decl_hash_src(E->src, eoff, elen);
                            q++;
                            long val = next_val;
                            if (dtk(E, q) == (uchar)TK_ASSIGN) {
                                q++;
                                uint ep = q;
                                ExprVal v = eval_const_expr_until(E, q, close, &ep);
                                val = (long)v.u;
                                q = ep;
                            }
                            if (!any_val) { min_val = val; max_val = val; any_val = true; }
                            else {
                                if (val < min_val) min_val = val;
                                if (val > max_val) max_val = val;
                            }
                            next_val = val + 1L;
                            int si = tu_find_sym(E->syms, E->sym_hash, E->sl->hash_cap, eh, E->src, eoff, elen);
                            if (si >= 0) {
                                SymRec* sr = &E->syms[si];
                                sr->kind = (uchar)SYM_ENUMVAL;
                                sr->val = val;
                                sr->type_id = etid;
                                sr->is_defined = 1u;
                            } else {
                                SymRec rec;
                                rec.name_hash = eh; rec.val = val;
                                rec.name_off = eoff; rec.name_len = elen;
                                rec.type_id = etid; rec.next_hash = -1;
                                rec.func_job_idx = 0xFFFFFFFFu;
                                rec.asm_name_off = 0u; rec.asm_name_len = 0u;
                                rec.kind = (uchar)SYM_ENUMVAL;
                                rec.linkage = (uchar)LINK_LOCAL;
                                rec.section = (uchar)SEC_UNDEF;
                                rec.is_defined = 1u; rec.is_referenced = 0u;
                                rec.is_weak = 0u; rec.is_synth_name = 0u;
                                rec.is_tentative = 0u; rec.align = 0u;
                                rec.is_alias = 0u; rec._pad = 0u;
                                rec.sec_name_off = 0u; rec.sec_name_len = 0u;
                                tu_insert_sym(E->sl, E->syms, E->sym_hash, E->sl->hash_cap, eh, rec);
                            }
                        }
                        // Parse trailing __attribute__((__packed__)) after enum '}'
                        uint after_close = (close + 1u < E->tok_end) ? close + 1u : E->tok_end;
                        if (dtk(E, after_close) == (uchar)TK_ATTRIBUTE || dtk(E, after_close) == (uchar)TK_ALIGNAS) {
                            decl_parse_attributes(E, &after_close, &eat);
                        }
                        uint is_epacked = (eat.packed != 0u || C->attr_packed != 0u) ? 1u : 0u;
                        // choose enum size/signedness (AAPCS64: no negative => unsigned)
                        bool has_neg = (min_val < 0L);
                        long max_u_s = (max_val > 0L) ? max_val : 0L;
                        ulong max_u = (ulong)max_u_s;
                        et = E->types[etid];
                        if (is_epacked != 0u) {
                            if (!has_neg && max_u <= 255UL) { et.size = 1u; et.align = 1u; et.is_unsigned = 1u; }
                            else if (!has_neg && max_u <= 65535UL) { et.size = 2u; et.align = 2u; et.is_unsigned = 1u; }
                            else if (min_val >= -128L && max_val <= 127L) { et.size = 1u; et.align = 1u; et.is_unsigned = 0u; }
                            else if (min_val >= -32768L && max_val <= 32767L) { et.size = 2u; et.align = 2u; et.is_unsigned = 0u; }
                            else if (!has_neg) { et.size = (max_u > 0xFFFFFFFFUL) ? 8u : 4u; et.align = et.size; et.is_unsigned = 1u; }
                            else { et.size = (min_val < -2147483648L || max_val > 2147483647L) ? 8u : 4u; et.align = et.size; et.is_unsigned = 0u; }
                            et.is_packed = 1u;
                        } else if (!has_neg) {
                            et.is_unsigned = 1u;
                            et.size = (max_u > 0xFFFFFFFFUL) ? 8u : 4u;
                            et.align = (ushort)et.size;
                        } else {
                            et.is_unsigned = 0u;
                            et.size = (min_val < -2147483648L || max_val > 2147483647L) ? 8u : 4u;
                            et.align = (ushort)et.size;
                        }
                        E->types[etid] = et;
                        C->base_tid = etid;
                        pos = after_close;
                        continue;
                    } else if (tagged) {
                        uint ex = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, tag_h, E->src, tag_off, tag_len);
                        if (ex == 0xFFFFFFFFu) {
                            etid = tu_alloc_type(E->sl, E->types, (uchar)TY_ENUM);
                            TypeRec et = E->types[etid];
                            et.kind = (uchar)TY_ENUM;
                            et.size = 4u; et.align = 4u; et.is_unsigned = 0u; et.is_complete = 0u;
                            et.ptr_tid = 0xFFFFFFFFu;
                            E->types[etid] = et;
                            tu_insert_tag(E->sl, E->syms, E->tag_hash, E->sl->hash_cap, tag_h, etid, E->src, tag_off, tag_len);
                        } else etid = ex;
                        C->base_tid = etid;
                        continue;
                    } else { decl_err(E, DECL_ERR_SYNTAX, pos); break; }
                }
                if (k == (uchar)TK_STRUCT || k == (uchar)TK_UNION) {
                    bool is_union = (k == (uchar)TK_UNION);
                    pos++;
                    DeclAttrs sat;
                    sat.transparent = 0u;
                    sat.packed = C->attr_packed; sat.weak = C->attr_weak; sat.aligned = C->attr_aligned;
                    sat.alias_off = 0u; sat.alias_len = 0u;
                    sat.sec_off = C->attr_sec_off; sat.sec_len = C->attr_sec_len;
                    decl_parse_attributes(E, &pos, &sat);
                    uint tag_off = 0u, tag_len = 0u;
                    ulong tag_h = 0UL;
                    bool tagged = false;
                    if (dtk(E, pos) == (uchar)TK_IDENT) {
                        tagged = true;
                        tag_off = E->tok_off[pos]; tag_len = E->tok_len[pos];
                        tag_h = decl_hash_src(E->src, tag_off, tag_len);
                        pos++;
                    }
                    decl_parse_attributes(E, &pos, &sat);
                    if (dtk(E, pos) == (uchar)TK_LBRACE) {
                        uint lbrace = pos;
                        uint close = decl_find_match(E, lbrace);
                        uint tid = 0u;
                        if (tagged) {
                            uint ex = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, tag_h, E->src, tag_off, tag_len);
                            if (ex != 0xFFFFFFFFu) {
                                tid = ex;
                                TypeRec t = E->types[tid];
                                t.kind = (uchar)(is_union ? TY_UNION : TY_STRUCT);
                                E->types[tid] = t;
                            } else {
                                tid = tu_alloc_type(E->sl, E->types, (uchar)(is_union ? TY_UNION : TY_STRUCT));
                                TypeRec t = E->types[tid];
                                t.kind = (uchar)(is_union ? TY_UNION : TY_STRUCT);
                                t.is_complete = 0u;
                                E->types[tid] = t;
                                tu_insert_tag(E->sl, E->syms, E->tag_hash, E->sl->hash_cap, tag_h, tid, E->src, tag_off, tag_len);
                            }
                        } else {
                            tid = tu_alloc_type(E->sl, E->types, (uchar)(is_union ? TY_UNION : TY_STRUCT));
                            TypeRec t = E->types[tid];
                            t.kind = (uchar)(is_union ? TY_UNION : TY_STRUCT);
                            t.is_complete = 0u;
                            E->types[tid] = t;
                        }
                        if (ctx_sp >= 16) { E->sl->overflow_flags |= DECL_OVF_SCRATCH; decl_err(E, DECL_ERR_TOO_DEEP, lbrace); break; }
                        C->pos = pos;
                        // clear outer struct attrs (applied to the struct itself)
                        C->attr_packed = 0u;
                        C->attr_aligned = 0u;
                        ParserCtx N;
                        N.kind = 1u;
                        N.is_union = is_union ? 1u : 0u;
                        N.type_id = tid;
                        N.fields_start = E->sl->num_fields;
                        N.fields_count = 0u;
                        N.pos = lbrace + 1u;
                        N.end_tok = close;
                        N.phase = 0u;
                        N.storage = 0u; N.quals = 0u;
                        N.attr_packed = 0u; N.attr_weak = 0u; N.attr_aligned = 0u;
                        N.spec_flags = 0u; N.base_tid = 0xFFFFFFFFu;
                        N.pending_packed = sat.packed;
                        N.pending_aligned = sat.aligned;
                        N.slot = S->pending_field_top;
                        S->ctxs[ctx_sp] = N;
                        ctx_sp++;
                        pushed_ctx = true;
                        break;
                    } else if (tagged) {
                        uint ex = tu_find_tag_tid(E->syms, E->tag_hash, E->sl->hash_cap, tag_h, E->src, tag_off, tag_len);
                        uint tid;
                        if (ex == 0xFFFFFFFFu) {
                            tid = tu_alloc_type(E->sl, E->types, (uchar)(is_union ? TY_UNION : TY_STRUCT));
                            TypeRec t = E->types[tid];
                            t.kind = (uchar)(is_union ? TY_UNION : TY_STRUCT);
                            t.is_complete = 0u;
                            E->types[tid] = t;
                            tu_insert_tag(E->sl, E->syms, E->tag_hash, E->sl->hash_cap, tag_h, tid, E->src, tag_off, tag_len);
                        } else {
                            tid = ex;
                        }
                        C->attr_packed = sat.packed;
                        C->attr_weak = sat.weak;
                        C->attr_aligned = sat.aligned;
                        C->attr_sec_off = sat.sec_off;
                        C->attr_sec_len = sat.sec_len;
                        C->base_tid = tid;
                        continue;
                    } else {
                        decl_err(E, DECL_ERR_SYNTAX, pos);
                        break;
                    }
                }
                if (k == (uchar)TK_IDENT && C->base_tid == 0xFFFFFFFFu && C->spec_flags == 0u) {
                    uint noff = E->tok_off[pos], nlen = E->tok_len[pos];
                    ulong h = decl_hash_src(E->src, noff, nlen);
                    uint td = tu_find_typedef_tid(E->syms, E->sym_hash, E->sl->hash_cap, h, E->src, noff, nlen);
                    if (td != 0xFFFFFFFFu) { C->base_tid = td; pos++; continue; }
                    break;
                }
                break;
            }
            if (pushed_ctx) continue;
            C->pos = pos;
            if (pos >= E->tok_end || dtk(E, pos) == (uchar)TK_EOF) {
                C->phase = 0u;
                continue;
            }
            uint base = C->base_tid;
            if (base == 0xFFFFFFFFu) base = decl_resolve_spec_flags(C->spec_flags, E->sl->opts_flags);
            if (base == 0xFFFFFFFFu) {
                decl_err(E, DECL_ERR_SYNTAX, pos);
                C->phase = 0u;
                if (pos < E->tok_end) C->pos = pos + 1u;
                continue;
            }
            C->base_tid = base;
            if (dtk(E, pos) == (uchar)TK_SEMI) {
                if (C->kind == 1u) {
                    TypeRec bt = E->types[base];
                    if (bt.kind == (uchar)TY_STRUCT || bt.kind == (uchar)TY_UNION) {
                        decl_add_field(E, C, base, 0UL, 0u, 0u, 0u, 1u, 0u, 0u);
                    }
                }
                C->pos = pos + 1u;
                C->phase = 0u;
                continue;
            }
            C->phase = 2u;
            continue;
        }

        // phase 2: declarators
        {
            uint pos = C->pos;
            if (pos >= E->tok_end || dtk(E, pos) == (uchar)TK_EOF) { C->phase = 0u; continue; }
            if (dtk(E, pos) == (uchar)TK_SEMI) {
                C->pos = pos + 1u;
                C->phase = 0u;
                continue;
            }
            uint base = C->base_tid;
            if (base == 0xFFFFFFFFu) base = TID_I32;
            decl_parse_declarator(E, pos, E->tok_end, base);
            uint decl_tid = S->dres.tid;
            pos = S->dres.end_pos;
            uint name_off = S->dres.name_off;
            uint name_len = S->dres.name_len;
            ulong name_hash = S->dres.name_hash;
            uint have_name = S->dres.have_name;
            DeclAttrs at;
            at.transparent = 0u;
            at.packed = C->attr_packed;
            at.weak = C->attr_weak | S->dres.weak;
            at.aligned = (S->dres.aligned > C->attr_aligned) ? S->dres.aligned : C->attr_aligned;
            at.alias_off = 0u;
            at.alias_len = 0u;
            at.sec_off = (S->dres.sec_len != 0u) ? S->dres.sec_off : C->attr_sec_off;
            at.sec_len = (S->dres.sec_len != 0u) ? S->dres.sec_len : C->attr_sec_len;
            uint asm_off = 0u, asm_len = 0u;
            uint ag = 0u;
            while (pos < E->tok_end && ag < 32u) {
                ag++;
                if (decl_is_pragma_ident(E, pos) != 0u) { pos = decl_skip_pragma_stmt(E, pos); continue; }
                if (dtk(E, pos) == (uchar)TK_ATTRIBUTE) {
                    decl_parse_attributes(E, &pos, &at);
                    continue;
                }
                if (dtk(E, pos) == (uchar)TK_ASM) {
                    pos++;
                    if (dtk(E, pos) == (uchar)TK_LPAREN) {
                        uint m = decl_find_match(E, pos);
                        uint q = pos + 1u;
                        while (q < m) {
                            if (dtk(E, q) == (uchar)TK_STR) {
                                uint so = E->tok_off[q], slen = E->tok_len[q];
                                uint qoff = so;
                                while (slen > 0u && src[qoff] != (uchar)'"') { qoff++; slen--; }
                                if (slen >= 2u) { asm_off = qoff + 1u; asm_len = slen - 2u; }
                                break;
                            }
                            q++;
                        }
                        pos = (m + 1u < E->tok_end) ? m + 1u : E->tok_end;
                    }
                    continue;
                }
                break;
            }
            C->pos = pos;

            if (C->kind == 1u) {
                // struct / union member
                if (dtk(E, pos) == (uchar)TK_COLON) {
                    pos++;
                    uint ep = pos;
                    ExprVal wv = eval_const_expr(E, pos, &ep);
                    pos = ep;
                    uint atag = 0u;
                    while (pos < E->tok_end && atag < 32u &&
                           (dtk(E, pos) == (uchar)TK_ATTRIBUTE || dtk(E, pos) == (uchar)TK_ALIGNAS)) {
                        atag++;
                        decl_parse_attributes(E, &pos, &at);
                    }
                    decl_add_field(E, C, decl_tid, name_hash, name_off, name_len,
                                   (uint)wv.u, 0u, at.aligned, at.packed);
                } else {
                    uint is_anon = 0u;
                    if (have_name == 0u && decl_tid < E->sl->num_types) {
                        uchar dk = E->types[decl_tid].kind;
                        if (dk == (uchar)TY_STRUCT || dk == (uchar)TY_UNION) is_anon = 1u;
                    }
                    if (have_name != 0u || is_anon != 0u) {
                        decl_add_field(E, C, decl_tid, name_hash, name_off, name_len, 0u, is_anon,
                                       at.aligned, at.packed);
                    }
                }
                decl_drain_tasks(E);
                C->pos = pos;
                if (pos < E->tok_end && dtk(E, pos) == (uchar)TK_COMMA) {
                    C->pos = pos + 1u;
                    continue;
                }
                if (pos < E->tok_end && dtk(E, pos) == (uchar)TK_SEMI) {
                    C->pos = pos + 1u;
                    C->phase = 0u;
                    continue;
                }
                decl_err(E, DECL_ERR_SYNTAX, pos);
                C->phase = 0u;
                if (pos < E->tok_end) C->pos = pos + 1u;
                continue;
            }

            // ---- top-level declaration ----
            if ((C->storage & 1u) != 0u) {
                // typedef
                if (have_name != 0u) {
                    uint si = decl_upsert_source_sym(E, name_off, name_len, name_hash);
                    if (at.transparent != 0u && decl_tid < E->sl->num_types &&
                        E->types[decl_tid].kind == (uchar)TY_UNION)
                        E->types[decl_tid].is_transparent = 1u;
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        sr->kind = (uchar)SYM_TYPEDEF;
                        sr->type_id = decl_tid;
                        sr->linkage = (uchar)LINK_LOCAL;
                        sr->section = (uchar)SEC_UNDEF;
                        sr->is_defined = 1u;
                    }
                }
            } else if (decl_tid < E->sl->num_types && E->types[decl_tid].kind == (uchar)TY_FUNC &&
                       dtk(E, pos) == (uchar)TK_LBRACE) {
                // function definition: O(1) body skip
                uint body_start = pos;
                uint body_end = decl_find_match(E, pos);
                if (body_end <= body_start || body_end >= E->tok_end) {
                    decl_err(E, DECL_ERR_SYNTAX, pos);
                }
                uint si = have_name ? decl_upsert_source_sym(E, name_off, name_len, name_hash) : 0xFFFFFFFFu;
                uint linkage = ((C->storage & 4u) != 0u) ? (uint)LINK_STATIC : (uint)LINK_GLOBAL;
                if (si != 0xFFFFFFFFu) {
                    device SymRec* sr = &E->syms[si];
                    if (sr->linkage == (uchar)LINK_STATIC) linkage = (uint)LINK_STATIC;
                    uint was_ref = sr->is_referenced;
                    sr->kind = (uchar)SYM_FUNC;
                    sr->type_id = decl_tid;
                    sr->linkage = (uchar)linkage;
                    sr->section = (uchar)SEC_TEXT;
                    sr->is_defined = 1u;
                    if (at.weak != 0u) sr->is_weak = 1u;
                    if (at.sec_len != 0u) {
                        sr->sec_name_off = at.sec_off;
                        sr->sec_name_len = at.sec_len;
                    }
                    sr->is_referenced = was_ref;
                    if (asm_len != 0u) {
                        sr->asm_name_off = asm_off;
                        sr->asm_name_len = asm_len;
                    }
                    sr->is_tentative = 0u;
                    sr->is_synth_name = 0u;
                    sr->val = 0;
                    sr->func_job_idx = 0xFFFFFFFFu;
                    uint jidx = E->sl->num_func_jobs;
                    if (jidx >= E->sl->job_cap) {
                        E->sl->overflow_flags |= DECL_OVF_JOBS;
                    } else {
                        FuncJob j;
                        j.tu_id = E->tu_id;
                        j.sym_idx = si;
                        j.func_type_id = decl_tid;
                        j.body_start = body_start;
                        j.body_end = body_end;
                        j.params_start = E->types[decl_tid].members_start;
                        j.params_count = E->types[decl_tid].members_count;
                        j.linkage = (uchar)linkage;
                        j.is_inline = (uchar)(((C->storage & 8u) != 0u) ? 1u : 0u);
                        j.is_variadic = E->types[decl_tid].is_variadic;
                        j._pad = 0u;
                        E->jobs[jidx] = j;
                        E->sl->num_func_jobs = jidx + 1u;
                        sr->func_job_idx = E->sl->job_base + jidx;
                    }
                }
                C->pos = (body_end + 1u < E->tok_end) ? body_end + 1u : E->tok_end;
                C->phase = 0u;
                decl_drain_tasks(E);
                continue;
            } else if (decl_tid < E->sl->num_types && E->types[decl_tid].kind == (uchar)TY_FUNC) {
                // function prototype
                if (have_name != 0u) {
                    uint si = decl_upsert_source_sym(E, name_off, name_len, name_hash);
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        if (sr->kind == (uchar)SYM_FUNC && sr->is_defined != 0u) {
                            // Preserve defined function signature / FuncJob params.
                        } else {
                            uint newlink = ((sr->linkage == (uchar)LINK_STATIC) ||
                                            (C->storage & 4u) != 0u) ? (uint)LINK_STATIC : (uint)LINK_EXTERN;
                            sr->kind = (uchar)SYM_FUNC;
                            sr->type_id = decl_tid;
                            sr->section = (uchar)SEC_UNDEF;
                            sr->is_defined = 0u;
                            sr->linkage = (uchar)newlink;
                            sr->func_job_idx = 0xFFFFFFFFu;
                            sr->is_tentative = 0u;
                            if (at.weak != 0u) sr->is_weak = 1u;
                            if (at.alias_len != 0u) {
                                sr->is_alias = 1u;
                                sr->asm_name_off = at.alias_off;
                                sr->asm_name_len = at.alias_len;
                            } else if (asm_len != 0u) {
                                sr->asm_name_off = asm_off;
                                sr->asm_name_len = asm_len;
                            }
                        }
                    }
                }
            } else {
                // global variable
                if (have_name == 0u) {
                    decl_err(E, DECL_ERR_SYNTAX, pos);
                } else if (dtk(E, pos) == (uchar)TK_ASSIGN) {
                    uint si = decl_upsert_source_sym(E, name_off, name_len, name_hash);
                    uint old_link = LINK_EXTERN, old_type = TID_I32, old_align = 0u;
                    if (si != 0xFFFFFFFFu) {
                        old_link = (uint)E->syms[si].linkage;
                        old_type = E->syms[si].type_id;
                        old_align = (uint)E->syms[si].align;
                    }
                    // Never mutate a shared typedef incomplete array type.
                    if (decl_tid < E->sl->num_types && E->types[decl_tid].kind == (uchar)TY_ARRAY &&
                        E->types[decl_tid].array_len == 0u) {
                        decl_tid = decl_clone_incomplete_array(E, decl_tid);
                    }
                    uint merged_tid = decl_merge_var_type(E, old_type, decl_tid);
                    if (merged_tid < E->sl->num_types &&
                        E->types[merged_tid].kind == (uchar)TY_ARRAY &&
                        E->types[merged_tid].array_len == 0u) {
                        // use fresh copy of the merged incomplete type as well
                        decl_tid = decl_clone_incomplete_array(E, merged_tid);
                    } else if (merged_tid < E->sl->num_types &&
                               E->types[merged_tid].kind == (uchar)TY_ARRAY &&
                               E->types[merged_tid].array_len != 0u &&
                               decl_tid < E->sl->num_types &&
                               E->types[decl_tid].kind == (uchar)TY_ARRAY &&
                               E->types[decl_tid].array_len == 0u) {
                        decl_tid = merged_tid;
                    }
                    // Register/update SymRec BEFORE evaluating initializer (self-references).
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        uint was_ref = sr->is_referenced;
                        sr->kind = (uchar)SYM_VAR;
                        sr->type_id = decl_tid;
                        sr->linkage = (uchar)decl_sym_merge_linkage(old_link, C->storage);
                        sr->is_referenced = was_ref;
                        sr->is_synth_name = 0u;
                        sr->func_job_idx = 0xFFFFFFFFu;
                    }
                    pos++;
                    uint data_off = 0u, final_size = 0u, is_bss = 0u;
                    uint align_override = at.aligned;
                    if (old_align > align_override) align_override = old_align;
                    pos = decl_emit_global_init(E, decl_tid, pos, align_override, &data_off, &final_size, &is_bss);
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        sr->kind = (uchar)SYM_VAR;
                        sr->type_id = decl_tid; // update if initializer completed unsized array
                        sr->section = (uchar)(is_bss ? SEC_BSS : SEC_DATA);
                        sr->val = (long)data_off;
                        sr->is_defined = 1u;
                        sr->is_tentative = 0u;
                        sr->is_synth_name = 0u;
                        sr->func_job_idx = 0xFFFFFFFFu;
                        decl_sym_note_align(E, sr, decl_tid, at.aligned);
                        decl_sym_apply_asm_weak(sr, asm_off, asm_len, at.weak);
                        if (at.sec_len != 0u) {
                            sr->sec_name_off = at.sec_off;
                            sr->sec_name_len = at.sec_len;
                        }
                    }
                } else if ((C->storage & 16u) != 0u) {
                    // Global explicit register variable (e.g. register unsigned long sp asm("sp");)
                    // Has no storage allocation and no linker symbol.
                    uint si = decl_upsert_source_sym(E, name_off, name_len, name_hash);
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        uint merged = decl_merge_var_type(E, sr->type_id, decl_tid);
                        sr->kind = (uchar)SYM_VAR;
                        sr->type_id = merged;
                        sr->section = (uchar)SEC_UNDEF;
                        sr->is_defined = 0u;
                        sr->is_tentative = 0u;
                        sr->linkage = (uchar)LINK_LOCAL;
                        sr->is_synth_name = 0u;
                        sr->func_job_idx = 0xFFFFFFFFu;
                        decl_sym_apply_asm_weak(sr, asm_off, asm_len, at.weak);
                    }
                } else if ((C->storage & 2u) != 0u) {
                    // extern declaration without initializer
                    uint si = decl_upsert_source_sym(E, name_off, name_len, name_hash);
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        uint merged = decl_merge_var_type(E, sr->type_id, decl_tid);
                        if (sr->is_defined == 0u && sr->is_tentative == 0u) {
                            sr->kind = (uchar)SYM_VAR;
                            sr->type_id = merged;
                            sr->section = (uchar)SEC_UNDEF;
                            sr->linkage = (uchar)(((sr->linkage == (uchar)LINK_STATIC) ||
                                                   (C->storage & 4u) != 0u) ? LINK_STATIC : LINK_EXTERN);
                        } else {
                            sr->type_id = merged;
                        }
                        decl_sym_note_align(E, sr, merged, at.aligned);
                        if (at.alias_len != 0u) {
                            sr->is_alias = 1u;
                            sr->is_tentative = 0u;
                            sr->asm_name_off = at.alias_off;
                            sr->asm_name_len = at.alias_len;
                            if (at.weak != 0u) sr->is_weak = 1u;
                        } else {
                            decl_sym_apply_asm_weak(sr, asm_off, asm_len, at.weak);
                        }
                    }
                } else {
                    // tentative definition (deferred to end of TU)
                    uint si = decl_upsert_source_sym(E, name_off, name_len, name_hash);
                    if (si != 0xFFFFFFFFu) {
                        device SymRec* sr = &E->syms[si];
                        uint merged = decl_merge_var_type(E, sr->type_id, decl_tid);
                        bool already_defined = (sr->is_defined != 0u) &&
                            (sr->kind == (uchar)SYM_VAR) &&
                            (sr->section == (uchar)SEC_BSS || sr->section == (uchar)SEC_DATA ||
                             sr->section == (uchar)SEC_CONST || sr->section == (uchar)SEC_TEXT);
                        if (already_defined) {
                            sr->type_id = merged;
                        } else {
                            sr->kind = (uchar)SYM_VAR;
                            sr->type_id = merged;
                            sr->section = (uchar)SEC_UNDEF;
                            sr->is_defined = 0u;
                            sr->is_tentative = 1u;
                            sr->linkage = (uchar)decl_sym_merge_linkage((uint)sr->linkage, C->storage);
                            sr->is_synth_name = 0u;
                            sr->func_job_idx = 0xFFFFFFFFu;
                        }
                        decl_sym_note_align(E, sr, merged, at.aligned);
                        if (at.sec_len != 0u) {
                            sr->sec_name_off = at.sec_off;
                            sr->sec_name_len = at.sec_len;
                        }
                        if (at.alias_len != 0u) {
                            sr->is_alias = 1u;
                            sr->is_tentative = 0u;
                            sr->asm_name_off = at.alias_off;
                            sr->asm_name_len = at.alias_len;
                            if (at.weak != 0u) sr->is_weak = 1u;
                        } else {
                            decl_sym_apply_asm_weak(sr, asm_off, asm_len, at.weak);
                        }
                    }
                }
            }

            C->pos = pos;
            if (pos < E->tok_end && dtk(E, pos) == (uchar)TK_COMMA) {
                C->pos = pos + 1u;
                continue;
            }
            if (pos < E->tok_end && dtk(E, pos) == (uchar)TK_SEMI) {
                C->pos = pos + 1u;
                C->phase = 0u;
                decl_drain_tasks(E);
                continue;
            }
            decl_err(E, DECL_ERR_SYNTAX, pos);
            C->phase = 0u;
            if (pos < E->tok_end) C->pos = pos + 1u;
            decl_drain_tasks(E);
            continue;
        }
    }
    if (ctx_sp > 1 && sl->error_code == 0) {
        // unclosed struct
        decl_err(E, DECL_ERR_SYNTAX, S->ctxs[ctx_sp - 1].pos);
    }
    // drain any remaining queued param tasks
    decl_drain_tasks(E);
    // finalize deferred tentative definitions into __bss
    if (sl->error_code == 0) decl_finalize_tentatives(E);
    if (classify_inline) {
        // CPU UMA path: classify aggregates while types/fields are hot in cache.
        uint nty = (sl->num_types < sl->type_cap) ? sl->num_types : sl->type_cap;
        for (uint i = 0u; i < nty; i++) {
            agg_all[sl->type_base + i] = classify_arm64_agg(E->types, E->fields, i);
        }
    } else {
        // GPU path: fill agg_classes placeholders (computed by k_classify_types_metal)
        for (uint i = 0u; i < sl->num_types; i++) {
            Arm64AggClass c; c.kind = (uchar)A64_AGG_NONE; c.count = 0u; c._pad0 = 0u;
            agg_all[sl->type_base + i] = c;
        }
    }
}

#ifdef __METAL_VERSION__
// ============================================================
// Main GPU Decl Pass Kernel (1 thread per TU)
// ============================================================
kernel void k_decl_pass_metal(
    device const uchar* tok_kind [[buffer(0)]],
    device const uint* tok_off [[buffer(1)]],
    device const uint* tok_len [[buffer(2)]],
    device const ulong* tok_val [[buffer(3)]],
    device const ushort* tok_flags [[buffer(4)]],
    device const uint* tok_match [[buffer(5)]],
    device const uchar* src [[buffer(6)]],
    device const TuDesc* tus [[buffer(7)]],
    device DeclTuSlice* slices [[buffer(8)]],
    device TypeRec* types_all [[buffer(9)]],
    device FieldRec* fields_all [[buffer(10)]],
    device FuncParamRec* params_all [[buffer(11)]],
    device SymRec* syms_all [[buffer(12)]],
    device uchar* synth_all [[buffer(13)]],
    device uchar* rodata_all [[buffer(14)]],
    device uchar* data_all [[buffer(15)]],
    device DeclDataReloc* drel_all [[buffer(16)]],
    device FuncJob* jobs_all [[buffer(17)]],
    device int32_t* sym_hash_all [[buffer(18)]],
    device int32_t* tag_hash_all [[buffer(19)]],
    device uchar* scratch_all [[buffer(20)]],
    constant uint& num_tus [[buffer(21)]],
    device Arm64AggClass* agg_all [[buffer(22)]],
    device const uint* tu_order [[buffer(23)]],
    device atomic_uint* next_tu [[buffer(24)]],
    constant uint& num_workers [[buffer(25)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= num_workers) return;
    device uchar* scratch_tu = scratch_all + (ulong)gid * (ulong)DECL_TU_SCRATCH_BYTES;
    device DeclScratch* S = (device DeclScratch*)scratch_tu;
    for (;;) {
        uint ord = atomic_fetch_add_explicit(next_tu, 1u, memory_order_relaxed);
        if (ord >= num_tus) break;
        uint tu_id = tu_order[ord];
        decl_pass_run_tu(tok_kind, tok_off, tok_len, tok_val, tok_flags, tok_match,
                         src, tus, slices, types_all, fields_all, params_all, syms_all,
                         synth_all, rodata_all, data_all, drel_all, jobs_all,
                         sym_hash_all, tag_hash_all, agg_all, tu_id, S, false);
    }
}

// ============================================================
// Parallel aggregate classification over every emitted type
// ============================================================
kernel void k_classify_types_metal(
    device const DeclTuSlice* slices [[buffer(0)]],
    device const TypeRec* types_all [[buffer(1)]],
    device const FieldRec* fields_all [[buffer(2)]],
    device Arm64AggClass* agg_all [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint tu = gid.y;
    DeclTuSlice sl = slices[tu];
    if (gid.x >= sl.num_types || gid.x >= sl.type_cap) return;
    device const TypeRec* types = types_all + sl.type_base;
    device const FieldRec* fields = fields_all + sl.field_base;
    Arm64AggClass c = classify_arm64_agg(types, fields, gid.x);
    agg_all[sl.type_base + gid.x] = c;
}
#endif // __METAL_VERSION__
