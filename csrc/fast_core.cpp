#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "combining_marks.h"

namespace {

// ---------------------------------------------------------------------------
// ASCII lookup tables for ultra-fast path
// ---------------------------------------------------------------------------

static uint8_t kAsciiLower[256];
static uint8_t kAsciiSpace[256];
static uint8_t kAsciiWord[256];
static uint8_t kAsciiAlpha[256];
static uint8_t kAsciiEmailLocal[256];
static uint8_t kAsciiEmailDomain[256];
static uint8_t kAsciiCharSplitter[256];

static void init_tables() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;
    for (int i = 0; i < 256; ++i) {
        kAsciiLower[i] = static_cast<uint8_t>((i >= 'A' && i <= 'Z') ? (i + 32) : i);
        kAsciiSpace[i] = (i == ' ' || i == '\t' || i == '\n' || i == '\r' ||
                          i == '\v' || i == '\f' || i == 0x1c || i == 0x1d ||
                          i == 0x1e || i == 0x1f)
                             ? 1
                             : 0;
        bool is_alpha = (i >= 'a' && i <= 'z') || (i >= 'A' && i <= 'Z');
        bool is_digit = (i >= '0' && i <= '9');
        kAsciiAlpha[i] = is_alpha ? 1 : 0;
        kAsciiWord[i] = (is_alpha || is_digit || i == '_') ? 1 : 0;
        kAsciiEmailLocal[i] = (is_alpha || is_digit || i == '.' || i == '_' ||
                               i == '%' || i == '+' || i == '-')
                                  ? 1
                                  : 0;
        kAsciiEmailDomain[i] = (is_alpha || is_digit || i == '.' || i == '-') ? 1 : 0;
        kAsciiCharSplitter[i] = (is_alpha || is_digit || i == '@' || i == '.' ||
                                 i == '_' || i == '-' || i == '+')
                                    ? 1
                                    : 0;
    }
}

inline bool is_space_cp(uint32_t cp) noexcept {
    if (cp < 128u) return kAsciiSpace[cp] != 0;
    return Py_UNICODE_ISSPACE(static_cast<Py_UCS4>(cp)) != 0;
}

inline bool is_word_cp(uint32_t cp) noexcept {
    if (cp < 128u) return kAsciiWord[cp] != 0;
    return Py_UNICODE_ISALNUM(static_cast<Py_UCS4>(cp)) != 0 ||
           gliner2_fast::is_combining_mark(cp) || cp == 0x200Cu || cp == 0x200Du;
}

// Python's re.IGNORECASE (without re.ASCII) matches 4 non-ASCII code points
// against [a-z]: U+0130 (İ), U+0131 (ı), U+017F (ſ), U+212A (K).
inline bool is_unicode_igncase_az(uint32_t cp) noexcept {
    return cp == 0x0130u || cp == 0x0131u || cp == 0x017Fu || cp == 0x212Au;
}

inline bool is_email_local_cp(uint32_t cp) noexcept {
    return (cp < 128u && kAsciiEmailLocal[cp] != 0) || is_unicode_igncase_az(cp);
}

inline bool is_email_domain_cp(uint32_t cp) noexcept {
    return (cp < 128u && kAsciiEmailDomain[cp] != 0) || is_unicode_igncase_az(cp);
}

inline bool is_ascii_alpha_cp(uint32_t cp) noexcept {
    return (cp < 128u && kAsciiAlpha[cp] != 0) || is_unicode_igncase_az(cp);
}

inline bool is_ascii_word_cp(uint32_t cp) noexcept {
    return (cp < 128u && kAsciiWord[cp] != 0) || is_unicode_igncase_az(cp);
}

inline uint8_t to_ascii_lower_cp(uint32_t cp) noexcept {
    if (cp < 128u) return kAsciiLower[cp];
    if (cp == 0x017Fu) return 's';
    if (cp == 0x212Au) return 'k';
    return 0;
}

// Create lowered ASCII PyUnicode directly from uint8_t buffer
static inline PyObject* make_ascii_token(const uint8_t* data, Py_ssize_t start,
                                         Py_ssize_t len, bool lower) {
    PyObject* s = PyUnicode_New(len, 127);
    if (!s) return nullptr;
    uint8_t* dst = PyUnicode_1BYTE_DATA(s);
    const uint8_t* src = data + start;
    if (lower) {
        for (Py_ssize_t k = 0; k < len; ++k) {
            dst[k] = kAsciiLower[src[k]];
        }
    } else {
        std::memcpy(dst, src, static_cast<size_t>(len));
    }
    return s;
}

static inline PyObject* make_general_token(PyObject* text, Py_ssize_t start,
                                           Py_ssize_t end, bool lower,
                                           bool token_is_ascii) {
    PyObject* sub = PyUnicode_Substring(text, start, end);
    if (!sub) return nullptr;
    if (!lower) return sub;
    if (token_is_ascii && PyUnicode_IS_ASCII(sub)) {
        Py_ssize_t len = PyUnicode_GET_LENGTH(sub);
        const uint8_t* src = PyUnicode_1BYTE_DATA(sub);
        bool has_upper = false;
        for (Py_ssize_t k = 0; k < len; ++k) {
            if (src[k] >= 'A' && src[k] <= 'Z') {
                has_upper = true;
                break;
            }
        }
        if (!has_upper) return sub;
        PyObject* lowered = make_ascii_token(src, 0, len, true);
        Py_DECREF(sub);
        return lowered;
    }
    static PyObject* lower_name = nullptr;
    if (!lower_name) {
        lower_name = PyUnicode_InternFromString("lower");
        if (!lower_name) {
            Py_DECREF(sub);
            return nullptr;
        }
    }
    PyObject* lowered = PyObject_CallMethodNoArgs(sub, lower_name);
    Py_DECREF(sub);
    return lowered;
}

// Check URL prefix at position i: (?:https?://[^\s]+|www\.[^\s]+)
template <typename GetCp>
inline Py_ssize_t try_match_url(GetCp&& at, Py_ssize_t i, Py_ssize_t n) noexcept {
    uint8_t c0 = to_ascii_lower_cp(at(i));
    if (c0 == 'h') {
        if (i + 7 < n &&
            to_ascii_lower_cp(at(i + 1)) == 't' &&
            to_ascii_lower_cp(at(i + 2)) == 't' &&
            to_ascii_lower_cp(at(i + 3)) == 'p') {
            Py_ssize_t j = i + 4;
            if (j < n && to_ascii_lower_cp(at(j)) == 's') ++j;
            if (j + 3 <= n && at(j) == ':' && at(j + 1) == '/' && at(j + 2) == '/') {
                Py_ssize_t k = j + 3;
                if (k < n && !is_space_cp(at(k))) {
                    while (k < n && !is_space_cp(at(k))) ++k;
                    return k;
                }
            }
        }
    } else if (c0 == 'w') {
        if (i + 4 < n &&
            to_ascii_lower_cp(at(i + 1)) == 'w' &&
            to_ascii_lower_cp(at(i + 2)) == 'w' &&
            at(i + 3) == '.' &&
            !is_space_cp(at(i + 4))) {
            Py_ssize_t k = i + 5;
            while (k < n && !is_space_cp(at(k))) ++k;
            return k;
        }
    }
    return -1;
}

// Check email at position i: [a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
// On failure, records the end of the email-local run in fail_until so callers
// skip re-scanning [i, fail_until), keeping email matching O(n) overall.
template <typename GetCp>
inline Py_ssize_t try_match_email(GetCp&& at, Py_ssize_t i, Py_ssize_t n,
                                  Py_ssize_t& fail_until) noexcept {
    if (!is_email_local_cp(at(i))) return -1;
    Py_ssize_t j = i + 1;
    while (j < n && is_email_local_cp(at(j))) ++j;
    if (j >= n || at(j) != '@') {
        fail_until = j;
        return -1;
    }
    Py_ssize_t dom_start = j + 1;
    Py_ssize_t dom_end = dom_start;
    while (dom_end < n && is_email_domain_cp(at(dom_end))) ++dom_end;
    if (dom_end - dom_start < 4) {  // minimum: "a.bc"
        fail_until = j;
        return -1;
    }

    // Find rightmost greedy valid match of ([a-z0-9.-]+)\.([a-z]{2,})
    Py_ssize_t best_end = -1;
    for (Py_ssize_t d = dom_start + 1; d + 2 < dom_end; ++d) {
        if (at(d) == '.') {
            Py_ssize_t t = d + 1;
            while (t < dom_end && is_ascii_alpha_cp(at(t))) ++t;
            if (t - (d + 1) >= 2 && t > best_end) {
                best_end = t;
            }
        }
    }
    if (best_end < 0) {
        fail_until = j;
    }
    return best_end;
}

template <typename GetCp>
static PyObject* split_whitespace_impl(PyObject* text, GetCp&& at, Py_ssize_t n,
                                       bool lower, bool is_ascii) {
    PyObject* tokens = PyList_New(0);
    PyObject* starts = PyList_New(0);
    PyObject* ends = PyList_New(0);
    if (!tokens || !starts || !ends) {
        Py_XDECREF(tokens);
        Py_XDECREF(starts);
        Py_XDECREF(ends);
        return nullptr;
    }

    const uint8_t* ascii_data = is_ascii ? PyUnicode_1BYTE_DATA(text) : nullptr;
    Py_ssize_t i = 0;
    Py_ssize_t email_fail_until = 0;

    while (i < n) {
        uint32_t cp = at(i);
        if (is_space_cp(cp)) {
            ++i;
            continue;
        }

        Py_ssize_t tok_start = i;
        Py_ssize_t tok_end = -1;
        bool tok_ascii = true;

        // Branch 1: URL
        if (cp == 'h' || cp == 'H' || cp == 'w' || cp == 'W') {
            tok_end = try_match_url(at, i, n);
            if (tok_end > 0 && !is_ascii) {
                for (Py_ssize_t k = tok_start; k < tok_end; ++k) {
                    if (at(k) >= 128u) {
                        tok_ascii = false;
                        break;
                    }
                }
            }
        }

        // Branch 2: Email (only possible when starting with email-local char)
        if (tok_end < 0 && i >= email_fail_until && is_email_local_cp(cp)) {
            tok_end = try_match_email(at, i, n, email_fail_until);
            if (tok_end > 0 && !is_ascii) {
                for (Py_ssize_t k = tok_start; k < tok_end; ++k) {
                    if (at(k) >= 128u) {
                        tok_ascii = false;
                        break;
                    }
                }
            }
        }

        // Branch 3: @handle
        if (tok_end < 0 && cp == '@' && i + 1 < n && is_ascii_word_cp(at(i + 1))) {
            Py_ssize_t k = i + 2;
            if (!is_ascii && at(i + 1) >= 128u) tok_ascii = false;
            while (k < n && is_ascii_word_cp(at(k))) {
                if (!is_ascii && at(k) >= 128u) tok_ascii = false;
                ++k;
            }
            tok_end = k;
        }

        // Branch 4: word+(?:[-_]word+)*
        if (tok_end < 0 && is_word_cp(cp)) {
            if (cp >= 128u) tok_ascii = false;
            Py_ssize_t k = i + 1;
            while (k < n) {
                uint32_t c = at(k);
                if (is_word_cp(c)) {
                    if (c >= 128u) tok_ascii = false;
                    ++k;
                } else if (c == '-' && k + 1 < n && is_word_cp(at(k + 1))) {
                    ++k;  // consume '-' and continue loop to consume next word char
                } else {
                    break;
                }
            }
            tok_end = k;
        }

        // Branch 5: fallback \S
        if (tok_end < 0) {
            if (cp >= 128u) tok_ascii = false;
            tok_end = i + 1;
        }

        PyObject* tok_obj = is_ascii
                                ? make_ascii_token(ascii_data, tok_start, tok_end - tok_start, lower)
                                : make_general_token(text, tok_start, tok_end, lower, tok_ascii);
        PyObject* s_obj = PyLong_FromSsize_t(tok_start);
        PyObject* e_obj = PyLong_FromSsize_t(tok_end);
        if (!tok_obj || !s_obj || !e_obj ||
            PyList_Append(tokens, tok_obj) < 0 ||
            PyList_Append(starts, s_obj) < 0 ||
            PyList_Append(ends, e_obj) < 0) {
            Py_XDECREF(tok_obj);
            Py_XDECREF(s_obj);
            Py_XDECREF(e_obj);
            Py_DECREF(tokens);
            Py_DECREF(starts);
            Py_DECREF(ends);
            return nullptr;
        }
        Py_DECREF(tok_obj);
        Py_DECREF(s_obj);
        Py_DECREF(e_obj);

        i = tok_end;
    }

    PyObject* out = PyTuple_New(3);
    if (!out) {
        Py_DECREF(tokens);
        Py_DECREF(starts);
        Py_DECREF(ends);
        return nullptr;
    }
    PyTuple_SET_ITEM(out, 0, tokens);
    PyTuple_SET_ITEM(out, 1, starts);
    PyTuple_SET_ITEM(out, 2, ends);
    return out;
}

static PyObject* py_split_whitespace(PyObject*, PyObject* args) {
    PyObject* text = nullptr;
    int lower = 1;
    if (!PyArg_ParseTuple(args, "U|p", &text, &lower)) return nullptr;

    Py_ssize_t n = PyUnicode_GET_LENGTH(text);
    if (PyUnicode_IS_ASCII(text)) {
        const uint8_t* data = PyUnicode_1BYTE_DATA(text);
        return split_whitespace_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, true);
    }

    int kind = PyUnicode_KIND(text);
    void* raw = PyUnicode_DATA(text);
    if (kind == PyUnicode_1BYTE_KIND) {
        const uint8_t* data = static_cast<const uint8_t*>(raw);
        return split_whitespace_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, false);
    } else if (kind == PyUnicode_2BYTE_KIND) {
        const uint16_t* data = static_cast<const uint16_t*>(raw);
        return split_whitespace_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, false);
    } else {
        const uint32_t* data = static_cast<const uint32_t*>(raw);
        return split_whitespace_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, false);
    }
}

// ---------------------------------------------------------------------------
// CharLevelSplitter: [A-Za-z0-9@._\-+]+|\S
// ---------------------------------------------------------------------------

template <typename GetCp>
static PyObject* split_char_impl(PyObject* text, GetCp&& at, Py_ssize_t n,
                                 bool lower, bool is_ascii) {
    PyObject* tokens = PyList_New(0);
    PyObject* starts = PyList_New(0);
    PyObject* ends = PyList_New(0);
    if (!tokens || !starts || !ends) {
        Py_XDECREF(tokens);
        Py_XDECREF(starts);
        Py_XDECREF(ends);
        return nullptr;
    }

    const uint8_t* ascii_data = is_ascii ? PyUnicode_1BYTE_DATA(text) : nullptr;
    Py_ssize_t i = 0;

    while (i < n) {
        uint32_t cp = at(i);
        if (is_space_cp(cp)) {
            ++i;
            continue;
        }
        Py_ssize_t tok_start = i;
        Py_ssize_t tok_end = i + 1;
        bool tok_ascii = (cp < 128u);
        if (cp < 128u && kAsciiCharSplitter[cp]) {
            while (tok_end < n) {
                uint32_t c = at(tok_end);
                if (c < 128u && kAsciiCharSplitter[c]) {
                    ++tok_end;
                } else {
                    break;
                }
            }
        }

        PyObject* tok_obj = is_ascii
                                ? make_ascii_token(ascii_data, tok_start, tok_end - tok_start, lower)
                                : make_general_token(text, tok_start, tok_end, lower, tok_ascii);
        PyObject* s_obj = PyLong_FromSsize_t(tok_start);
        PyObject* e_obj = PyLong_FromSsize_t(tok_end);
        if (!tok_obj || !s_obj || !e_obj ||
            PyList_Append(tokens, tok_obj) < 0 ||
            PyList_Append(starts, s_obj) < 0 ||
            PyList_Append(ends, e_obj) < 0) {
            Py_XDECREF(tok_obj);
            Py_XDECREF(s_obj);
            Py_XDECREF(e_obj);
            Py_DECREF(tokens);
            Py_DECREF(starts);
            Py_DECREF(ends);
            return nullptr;
        }
        Py_DECREF(tok_obj);
        Py_DECREF(s_obj);
        Py_DECREF(e_obj);
        i = tok_end;
    }

    PyObject* out = PyTuple_New(3);
    if (!out) {
        Py_DECREF(tokens);
        Py_DECREF(starts);
        Py_DECREF(ends);
        return nullptr;
    }
    PyTuple_SET_ITEM(out, 0, tokens);
    PyTuple_SET_ITEM(out, 1, starts);
    PyTuple_SET_ITEM(out, 2, ends);
    return out;
}

static PyObject* py_split_char(PyObject*, PyObject* args) {
    PyObject* text = nullptr;
    int lower = 1;
    if (!PyArg_ParseTuple(args, "U|p", &text, &lower)) return nullptr;

    Py_ssize_t n = PyUnicode_GET_LENGTH(text);
    if (PyUnicode_IS_ASCII(text)) {
        const uint8_t* data = PyUnicode_1BYTE_DATA(text);
        return split_char_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, true);
    }

    int kind = PyUnicode_KIND(text);
    void* raw = PyUnicode_DATA(text);
    if (kind == PyUnicode_1BYTE_KIND) {
        const uint8_t* data = static_cast<const uint8_t*>(raw);
        return split_char_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, false);
    } else if (kind == PyUnicode_2BYTE_KIND) {
        const uint16_t* data = static_cast<const uint16_t*>(raw);
        return split_char_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, false);
    } else {
        const uint32_t* data = static_cast<const uint32_t*>(raw);
        return split_char_impl(
            text, [data](Py_ssize_t idx) noexcept -> uint32_t { return data[idx]; },
            n, lower != 0, false);
    }
}

// ---------------------------------------------------------------------------
// Fast IEEE-754 float16 -> float32 conversion & 2D span threshold scan
// ---------------------------------------------------------------------------

static inline float fp16_to_fp32(uint16_t h) noexcept {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static PyObject* py_find_spans_2d(PyObject*, PyObject* args) {
    PyObject* obj = nullptr;
    double threshold_d = 0.5;
    Py_ssize_t text_len = 0;
    if (!PyArg_ParseTuple(args, "Odn", &obj, &threshold_d, &text_len)) return nullptr;

    Py_buffer buf{};
    if (PyObject_GetBuffer(obj, &buf, PyBUF_ND | PyBUF_STRIDES | PyBUF_FORMAT) < 0) {
        return nullptr;
    }

    if (buf.ndim != 2) {
        PyBuffer_Release(&buf);
        PyErr_SetString(PyExc_ValueError, "scores buffer must be 2D");
        return nullptr;
    }

    Py_ssize_t rows = buf.shape[0];
    Py_ssize_t cols = buf.shape[1];
    Py_ssize_t row_stride = buf.strides[0];
    Py_ssize_t col_stride = buf.strides[1];
    const uint8_t* base = static_cast<const uint8_t*>(buf.buf);
    float threshold = static_cast<float>(threshold_d);

    bool is_f32 = (buf.itemsize == 4);
    bool is_f16 = (buf.itemsize == 2);
    if (!is_f32 && !is_f16) {
        PyBuffer_Release(&buf);
        PyErr_SetString(PyExc_TypeError, "scores buffer must be float32 or float16");
        return nullptr;
    }

    Py_ssize_t eff_rows = std::min(rows, text_len);
    std::vector<int64_t> out_starts;
    std::vector<int64_t> out_ends;
    std::vector<float> out_scores;

    for (Py_ssize_t s = 0; s < eff_rows; ++s) {
        Py_ssize_t max_w = std::min(cols, text_len - s);
        const uint8_t* row_ptr = base + s * row_stride;
        if (is_f32 && col_stride == 4) {
            const float* fptr = reinterpret_cast<const float*>(row_ptr);
            for (Py_ssize_t w = 0; w < max_w; ++w) {
                float val = fptr[w];
                if (val >= threshold) {
                    out_starts.push_back(s);
                    out_ends.push_back(s + w + 1);
                    out_scores.push_back(val);
                }
            }
        } else if (is_f16 && col_stride == 2) {
            const uint16_t* hptr = reinterpret_cast<const uint16_t*>(row_ptr);
            for (Py_ssize_t w = 0; w < max_w; ++w) {
                float val = fp16_to_fp32(hptr[w]);
                if (val >= threshold) {
                    out_starts.push_back(s);
                    out_ends.push_back(s + w + 1);
                    out_scores.push_back(val);
                }
            }
        } else if (is_f32) {
            for (Py_ssize_t w = 0; w < max_w; ++w) {
                float val;
                std::memcpy(&val, row_ptr + w * col_stride, sizeof(float));
                if (val >= threshold) {
                    out_starts.push_back(s);
                    out_ends.push_back(s + w + 1);
                    out_scores.push_back(val);
                }
            }
        } else {
            for (Py_ssize_t w = 0; w < max_w; ++w) {
                uint16_t h;
                std::memcpy(&h, row_ptr + w * col_stride, sizeof(uint16_t));
                float val = fp16_to_fp32(h);
                if (val >= threshold) {
                    out_starts.push_back(s);
                    out_ends.push_back(s + w + 1);
                    out_scores.push_back(val);
                }
            }
        }
    }

    PyBuffer_Release(&buf);

    size_t count = out_starts.size();
    Py_ssize_t py_count = static_cast<Py_ssize_t>(count);
    PyObject* py_starts = PyList_New(py_count);
    PyObject* py_ends = PyList_New(py_count);
    PyObject* py_scores = PyList_New(py_count);
    if (!py_starts || !py_ends || !py_scores) {
        Py_XDECREF(py_starts);
        Py_XDECREF(py_ends);
        Py_XDECREF(py_scores);
        return nullptr;
    }
    for (size_t k = 0; k < count; ++k) {
        Py_ssize_t idx = static_cast<Py_ssize_t>(k);
        PyList_SET_ITEM(py_starts, idx, PyLong_FromLongLong(out_starts[k]));
        PyList_SET_ITEM(py_ends, idx, PyLong_FromLongLong(out_ends[k]));
        PyList_SET_ITEM(py_scores, idx, PyFloat_FromDouble(static_cast<double>(out_scores[k])));
    }

    PyObject* res = PyTuple_New(3);
    if (!res) {
        Py_DECREF(py_starts);
        Py_DECREF(py_ends);
        Py_DECREF(py_scores);
        return nullptr;
    }
    PyTuple_SET_ITEM(res, 0, py_starts);
    PyTuple_SET_ITEM(res, 1, py_ends);
    PyTuple_SET_ITEM(res, 2, py_scores);
    return res;
}

// ---------------------------------------------------------------------------
// Exact O(N log N) overlap resolution (flat / disallow) & greedy NMS
// ---------------------------------------------------------------------------

struct SpanRow {
    double score;
    int64_t start;
    int64_t end;
    int64_t orig_idx;
};

static inline bool rank_less(const SpanRow& a, const SpanRow& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.start != b.start) return a.start < b.start;
    if (a.end != b.end) return a.end < b.end;
    return a.orig_idx < b.orig_idx;
}

static inline bool end_less(const SpanRow& a, const SpanRow& b) noexcept {
    if (a.end != b.end) return a.end < b.end;
    if (a.start != b.start) return a.start < b.start;
    if (a.score != b.score) return a.score > b.score;
    return a.orig_idx < b.orig_idx;
}

static bool extract_span_rows(PyObject* scores_seq, PyObject* starts_seq,
                              PyObject* ends_seq, std::vector<SpanRow>& rows) {
    PyObject* sf = PySequence_Fast(scores_seq, "scores must be a sequence");
    PyObject* stf = PySequence_Fast(starts_seq, "starts must be a sequence");
    PyObject* ef = PySequence_Fast(ends_seq, "ends must be a sequence");
    if (!sf || !stf || !ef) {
        Py_XDECREF(sf);
        Py_XDECREF(stf);
        Py_XDECREF(ef);
        return false;
    }
    Py_ssize_t n = PySequence_Fast_GET_SIZE(sf);
    if (PySequence_Fast_GET_SIZE(stf) != n || PySequence_Fast_GET_SIZE(ef) != n) {
        Py_DECREF(sf);
        Py_DECREF(stf);
        Py_DECREF(ef);
        PyErr_SetString(PyExc_ValueError, "scores, starts, and ends must have equal length");
        return false;
    }
    rows.resize(static_cast<size_t>(n));
    PyObject** s_items = PySequence_Fast_ITEMS(sf);
    PyObject** st_items = PySequence_Fast_ITEMS(stf);
    PyObject** e_items = PySequence_Fast_ITEMS(ef);
    for (Py_ssize_t i = 0; i < n; ++i) {
        double sc = PyFloat_AsDouble(s_items[i]);
        int64_t st = PyLong_AsLongLong(st_items[i]);
        int64_t en = PyLong_AsLongLong(e_items[i]);
        if (PyErr_Occurred()) {
            Py_DECREF(sf);
            Py_DECREF(stf);
            Py_DECREF(ef);
            return false;
        }
        rows[static_cast<size_t>(i)] = {sc, st, en, static_cast<int64_t>(i)};
    }
    Py_DECREF(sf);
    Py_DECREF(stf);
    Py_DECREF(ef);
    return true;
}

static PyObject* py_resolve_overlaps_flat(PyObject*, PyObject* args) {
    PyObject *scores_seq = nullptr, *starts_seq = nullptr, *ends_seq = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &scores_seq, &starts_seq, &ends_seq)) return nullptr;

    std::vector<SpanRow> rows;
    if (!extract_span_rows(scores_seq, starts_seq, ends_seq, rows)) return nullptr;
    if (rows.empty()) return PyList_New(0);

    // 1. Rank and deduplicate exact (start, end) boundaries
    std::sort(rows.begin(), rows.end(), rank_less);
    std::vector<SpanRow> distinct;
    distinct.reserve(rows.size());
    // Sort indices by (start, end) to deduplicate in O(N log N) without hash overhead
    // Better: sort a copy by (start, end, rank) or use sorted vector check:
    std::vector<size_t> rank_idx(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) rank_idx[i] = i;
    std::sort(rank_idx.begin(), rank_idx.end(), [&rows](size_t a, size_t b) {
        if (rows[a].start != rows[b].start) return rows[a].start < rows[b].start;
        if (rows[a].end != rows[b].end) return rows[a].end < rows[b].end;
        return a < b;
    });
    for (size_t k = 0; k < rank_idx.size(); ++k) {
        size_t idx = rank_idx[k];
        if (k > 0) {
            size_t prev = rank_idx[k - 1];
            if (rows[idx].start == rows[prev].start && rows[idx].end == rows[prev].end) {
                continue;
            }
        }
        distinct.push_back(rows[idx]);
    }

    // 2. Sort distinct by end_less for weighted interval scheduling
    std::sort(distinct.begin(), distinct.end(), end_less);
    size_t m = distinct.size();
    std::vector<int64_t> ends(m);
    for (size_t i = 0; i < m; ++i) ends[i] = distinct[i].end;

    // Predecessor-linked DP state (O(N) memory!)
    struct DpNode {
        double score;
        int64_t count;
        int64_t item_idx;  // -1 if empty / skipped
        size_t prev_node;  // index in nodes (0 = empty root)
    };
    std::vector<DpNode> nodes;
    nodes.reserve(m + 2);
    nodes.push_back({0.0, 0, -1, 0});  // node 0 = empty set

    std::vector<size_t> best(m + 1, 0);

    auto collect_sorted = [&](size_t node_id, int64_t extra_item,
                              std::vector<size_t>& out) {
        out.clear();
        if (extra_item >= 0) out.push_back(static_cast<size_t>(extra_item));
        size_t cur = node_id;
        while (cur > 0) {
            if (nodes[cur].item_idx >= 0) {
                out.push_back(static_cast<size_t>(nodes[cur].item_idx));
            }
            cur = nodes[cur].prev_node;
        }
        std::sort(out.begin(), out.end(),
                  [&distinct](size_t a, size_t b) { return rank_less(distinct[a], distinct[b]); });
    };

    std::vector<size_t> tie_a, tie_b;

    for (size_t i = 0; i < m; ++i) {
        auto it = std::upper_bound(ends.begin(), ends.begin() + static_cast<ptrdiff_t>(i),
                                   distinct[i].start);
        size_t pred_pos = static_cast<size_t>(it - ends.begin());
        size_t prev_best_node = best[pred_pos];
        size_t without_node = best[i];

        double with_score = nodes[prev_best_node].score + distinct[i].score;
        int64_t with_count = nodes[prev_best_node].count + 1;
        double without_score = nodes[without_node].score;
        int64_t without_count = nodes[without_node].count;

        bool take_with = false;
        if (with_score > without_score) {
            take_with = true;
        } else if (with_score < without_score) {
            take_with = false;
        } else if (with_count > without_count) {
            take_with = true;
        } else if (with_count < without_count) {
            take_with = false;
        } else {
            // Exact score + count tie: lexicographical rank_key comparison
            collect_sorted(prev_best_node, static_cast<int64_t>(i), tie_a);
            collect_sorted(without_node, -1, tie_b);
            size_t len = std::min(tie_a.size(), tie_b.size());
            bool decided = false;
            for (size_t k = 0; k < len; ++k) {
                if (rank_less(distinct[tie_a[k]], distinct[tie_b[k]])) {
                    take_with = true;
                    decided = true;
                    break;
                }
                if (rank_less(distinct[tie_b[k]], distinct[tie_a[k]])) {
                    take_with = false;
                    decided = true;
                    break;
                }
            }
            if (!decided) take_with = tie_a.size() < tie_b.size();
        }

        if (take_with) {
            size_t new_id = nodes.size();
            nodes.push_back({with_score, with_count, static_cast<int64_t>(i), prev_best_node});
            best[i + 1] = new_id;
        } else {
            best[i + 1] = without_node;
        }
    }

    std::vector<size_t> selected;
    collect_sorted(best[m], -1, selected);

    PyObject* res = PyList_New(static_cast<Py_ssize_t>(selected.size()));
    if (!res) return nullptr;
    for (size_t k = 0; k < selected.size(); ++k) {
        PyList_SET_ITEM(res, static_cast<Py_ssize_t>(k),
                        PyLong_FromLongLong(distinct[selected[k]].orig_idx));
    }
    return res;
}

static PyObject* py_greedy_nms(PyObject*, PyObject* args) {
    PyObject *scores_seq = nullptr, *starts_seq = nullptr, *ends_seq = nullptr;
    if (!PyArg_ParseTuple(args, "OOO", &scores_seq, &starts_seq, &ends_seq)) return nullptr;

    std::vector<SpanRow> rows;
    if (!extract_span_rows(scores_seq, starts_seq, ends_seq, rows)) return nullptr;
    if (rows.empty()) return PyList_New(0);

    // Match Python's `sorted(raw_spans, key=lambda span: span[1], reverse=True)`
    // Python's Timsort is stable!
    std::stable_sort(rows.begin(), rows.end(),
                     [](const SpanRow& a, const SpanRow& b) { return a.score > b.score; });

    std::vector<SpanRow> kept;
    kept.reserve(rows.size());
    for (const auto& cand : rows) {
        bool overlaps = false;
        for (const auto& ex : kept) {
            if (cand.start < ex.end && ex.start < cand.end) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) {
            kept.push_back(cand);
        }
    }

    PyObject* res = PyList_New(static_cast<Py_ssize_t>(kept.size()));
    if (!res) return nullptr;
    for (size_t k = 0; k < kept.size(); ++k) {
        PyList_SET_ITEM(res, static_cast<Py_ssize_t>(k),
                        PyLong_FromLongLong(kept[k].orig_idx));
    }
    return res;
}

// ---------------------------------------------------------------------------
// Fast batch int64 buffer packing: fills (B, max_len) int64 & optional mask
// ---------------------------------------------------------------------------

static PyObject* py_pack_int64_2d(PyObject*, PyObject* args) {
    PyObject* rows_obj = nullptr;
    PyObject* ids_obj = nullptr;
    PyObject* mask_obj = Py_None;
    if (!PyArg_ParseTuple(args, "OO|O", &rows_obj, &ids_obj, &mask_obj)) return nullptr;

    Py_buffer ids_buf{};
    if (PyObject_GetBuffer(ids_obj, &ids_buf, PyBUF_WRITABLE | PyBUF_ND | PyBUF_C_CONTIGUOUS) < 0) {
        return nullptr;
    }
    if (ids_buf.ndim != 2 || ids_buf.itemsize != 8) {
        PyBuffer_Release(&ids_buf);
        PyErr_SetString(PyExc_ValueError, "ids buffer must be contiguous 2D int64");
        return nullptr;
    }

    Py_buffer mask_buf{};
    bool has_mask = (mask_obj != Py_None);
    if (has_mask) {
        if (PyObject_GetBuffer(mask_obj, &mask_buf, PyBUF_WRITABLE | PyBUF_ND | PyBUF_C_CONTIGUOUS) < 0) {
            PyBuffer_Release(&ids_buf);
            return nullptr;
        }
        if (mask_buf.ndim != 2 || mask_buf.shape[0] != ids_buf.shape[0] ||
            mask_buf.shape[1] != ids_buf.shape[1] ||
            (mask_buf.itemsize != 8 && mask_buf.itemsize != 1)) {
            PyBuffer_Release(&mask_buf);
            PyBuffer_Release(&ids_buf);
            PyErr_SetString(PyExc_ValueError, "mask buffer shape/dtype mismatch");
            return nullptr;
        }
    }

    PyObject* seq = PySequence_Fast(rows_obj, "rows must be a sequence");
    if (!seq) {
        if (has_mask) PyBuffer_Release(&mask_buf);
        PyBuffer_Release(&ids_buf);
        return nullptr;
    }

    Py_ssize_t batch = PySequence_Fast_GET_SIZE(seq);
    Py_ssize_t cols = ids_buf.shape[1];
    if (batch != ids_buf.shape[0]) {
        Py_DECREF(seq);
        if (has_mask) PyBuffer_Release(&mask_buf);
        PyBuffer_Release(&ids_buf);
        PyErr_SetString(PyExc_ValueError, "batch size mismatch");
        return nullptr;
    }

    int64_t* ids_ptr = static_cast<int64_t*>(ids_buf.buf);
    int64_t* mask64_ptr = (has_mask && mask_buf.itemsize == 8)
                              ? static_cast<int64_t*>(mask_buf.buf)
                              : nullptr;
    uint8_t* mask8_ptr = (has_mask && mask_buf.itemsize == 1)
                             ? static_cast<uint8_t*>(mask_buf.buf)
                             : nullptr;

    PyObject** row_objs = PySequence_Fast_ITEMS(seq);
    for (Py_ssize_t i = 0; i < batch; ++i) {
        PyObject* row_seq = PySequence_Fast(row_objs[i], "each row must be a sequence");
        if (!row_seq) {
            Py_DECREF(seq);
            if (has_mask) PyBuffer_Release(&mask_buf);
            PyBuffer_Release(&ids_buf);
            return nullptr;
        }
        Py_ssize_t row_len = PySequence_Fast_GET_SIZE(row_seq);
        if (row_len > cols) row_len = cols;
        PyObject** items = PySequence_Fast_ITEMS(row_seq);
        int64_t* dst = ids_ptr + i * cols;
        for (Py_ssize_t j = 0; j < row_len; ++j) {
            dst[j] = PyLong_AsLongLong(items[j]);
        }
        if (PyErr_Occurred()) {
            Py_DECREF(row_seq);
            Py_DECREF(seq);
            if (has_mask) PyBuffer_Release(&mask_buf);
            PyBuffer_Release(&ids_buf);
            return nullptr;
        }
        if (mask64_ptr) {
            int64_t* mdst = mask64_ptr + i * cols;
            for (Py_ssize_t j = 0; j < row_len; ++j) mdst[j] = 1;
        } else if (mask8_ptr) {
            std::memset(mask8_ptr + i * cols, 1, static_cast<size_t>(row_len));
        }
        Py_DECREF(row_seq);
    }

    Py_DECREF(seq);
    if (has_mask) PyBuffer_Release(&mask_buf);
    PyBuffer_Release(&ids_buf);
    Py_RETURN_NONE;
}

static PyMethodDef FastCoreMethods[] = {
    {"split_whitespace", py_split_whitespace, METH_VARARGS,
     "Fast C++ WhitespaceTokenSplitter returning (tokens, starts, ends)."},
    {"split_char", py_split_char, METH_VARARGS,
     "Fast C++ CharLevelSplitter returning (tokens, starts, ends)."},
    {"find_spans_2d", py_find_spans_2d, METH_VARARGS,
     "Fast C++ 2D score threshold scan returning (starts, ends, scores)."},
    {"resolve_overlaps_flat", py_resolve_overlaps_flat, METH_VARARGS,
     "Fast O(N log N) weighted interval scheduling overlap resolver."},
    {"greedy_nms", py_greedy_nms, METH_VARARGS,
     "Fast confidence-first greedy non-overlapping span selection."},
    {"pack_int64_2d", py_pack_int64_2d, METH_VARARGS,
     "Fast batch int64 buffer packing."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef fastcoremodule = {
    PyModuleDef_HEAD_INIT,
    "_fast_core",
    "Optional C++17 acceleration core for GLiNER2 preprocessing and decoding.",
    -1,
    FastCoreMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__fast_core(void) {
    init_tables();
    PyObject* m = PyModule_Create(&fastcoremodule);
    if (!m) return nullptr;
    PyModule_AddStringConstant(m, "UNICODE_VERSION",
                               gliner2_fast::kCombiningMarksUnicodeVersion);
    return m;
}
