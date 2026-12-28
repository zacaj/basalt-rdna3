// src/core/model_file.cpp - the .basalt reader, the byte ranges the loaders share, a small JSON parser and the
// hc8 table.  Host only.  See the header.
#include "basalt/core/model_file.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <sstream>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace basalt::core {

// ================================ byte ranges ================================

bool FileRange::exists() const {
    if (held) return true;
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz)) return false;
    return offset <= sz && (bytes == 0 || bytes <= sz - offset);
}

uint64_t FileRange::size() const {
    if (held) return held->size();
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz) || offset > sz) return 0;
    return bytes != 0 ? bytes : sz - offset;
}

namespace {

// A large read without the file cache: block-aligned unbuffered reads into an aligned bounce buffer, copied out.
// False when the file system, the platform or the allocation refuses, and the caller takes the ordinary read.
bool pread_direct(const std::string& path, void* dst, uint64_t n, uint64_t off) {
    constexpr uint64_t kAlign = 4096, kChunk = 16ull << 20;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (n > kMaxU64 - off || off + n > kMaxU64 - (kAlign - 1)) return false;
    const int fd = platform::open_unbuffered(path);
    if (fd < 0) return false;
    void* bounce = basalt::platform::alloc_aligned((size_t) (std::min<uint64_t>(n, kChunk) + 2 * kAlign), kAlign);
    if (bounce == nullptr) { platform::close_fd(fd); return false; }
    bool ok = true;
    for (uint64_t done = 0; ok && done < n;) {
        const uint64_t pos = off + done, len = std::min<uint64_t>(kChunk, n - done);
        const uint64_t a0 = pos - pos % kAlign, a1 = (pos + len + kAlign - 1) / kAlign * kAlign;
        uint64_t got = 0;
        while (got < pos + len - a0) {
            const int64_t r = platform::pread(fd, (uint8_t*) bounce + got, (size_t) (a1 - a0 - got), a0 + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += (uint64_t) r;
        }
        ok = got >= pos + len - a0;
        if (ok) std::memcpy((uint8_t*) dst + done, (uint8_t*) bounce + (pos - a0), (size_t) len);
        done += len;
    }
    basalt::platform::free_aligned(bounce);
    platform::close_fd(fd);
    return ok;
}

}  // namespace

bool read_range_at(const FileRange& r, uint64_t off, void* dst, uint64_t n, std::string& err) {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (r.held) {
        if (off > r.held->size() || n > r.held->size() - off) { err = "read past the end of " + r.path; return false; }
        if (n > 0) std::memcpy(dst, r.held->data() + off, (size_t) n);
        return true;
    }
    if (r.bytes != 0 && (off > r.bytes || n > r.bytes - off)) { err = "read past the end of a section of " + r.path; return false; }
    if (off > kMaxU64 - r.offset || n > kMaxU64 - (r.offset + off)) { err = "read offset overflows in " + r.path; return false; }
    constexpr uint64_t kDirectMin = 256ull << 10;
    if (n >= kDirectMin && pread_direct(r.path, dst, n, r.offset + off)) return true;
    const int fd = platform::open_fd_utf8(r.path);
    if (fd < 0) { err = "cannot open " + r.path; return false; }
    const bool ok = platform::pread_all(fd, dst, n, r.offset + off);
    platform::close_fd(fd);
    if (!ok) err = "short read from " + r.path;
    return ok;
}

bool read_range(const FileRange& r, std::vector<uint8_t>& out, std::string& err) {
    if (r.held) {
        out = *r.held;
        return true;
    }
    uint64_t sz = 0;
    if (r.path.empty() || !platform::file_size(r.path, sz)) { err = "cannot open " + r.path; return false; }
    if (r.offset > sz || (r.bytes != 0 && r.bytes > sz - r.offset)) {
        err = r.path + ": the section runs past the end of the file";
        return false;
    }
    const uint64_t n = r.bytes != 0 ? r.bytes : sz - r.offset;
    out.resize((size_t) n);
    return n == 0 || read_range_at(r, 0, out.data(), n, err);
}

// ================================ JSON ================================

const Json* Json::get(const std::string& key) const {
    const auto it = members.find(key);
    return it == members.end() ? nullptr : &it->second;
}

double Json::num() const {
    if (type == Type::Float) return f;
    if (type == Type::Int) return neg ? -(double) u : (double) u;
    return 0.0;
}

int64_t Json::i64() const {
    if (type == Type::Float) return (int64_t) f;
    return neg ? (int64_t) (uint64_t(0) - u) : (int64_t) u;
}

namespace {

struct JsonParser {
    const char* p;
    const char* end;
    const char* begin;
    std::string err;
    const std::function<bool(const std::string&)>& keep;

    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string((size_t) (p - begin));
        return false;
    }
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }

    static void utf8(std::string& s, uint32_t c) {
        if (c < 0x80) s += (char) c;
        else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
        else if (c < 0x10000) {
            s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F));
        } else {
            s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F));
            s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F));
        }
    }
    bool hex4(uint32_t& v) {
        if (end - p < 4) return fail("bad \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool str(std::string& out) {
        ++p;   // the opening quote
        out.clear();
        while (p < end) {
            const char c = *p++;
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (p >= end) break;
            const char e = *p++;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t c1 = 0;
                    if (!hex4(c1)) return false;
                    if (c1 >= 0xD800 && c1 < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t c2 = 0;
                        if (!hex4(c2)) return false;
                        if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        else { utf8(out, c1); c1 = c2; }
                    }
                    utf8(out, c1);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(Json& v) {
        const char* a = p;
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p == digits) return fail("bad number");
        bool is_float = false;
        if (p < end && *p == '.') { is_float = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        const std::string tok(a, (size_t) (p - a));
        if (!is_float) {
            constexpr uint64_t kMaxNeg = uint64_t(1) << 63;
            constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            const uint64_t limit = neg ? kMaxNeg : kMaxU64;
            uint64_t val = 0;
            bool fits = true;
            for (const char* q = digits; q < p; ++q) {
                const uint64_t d = (uint64_t) (*q - '0');
                if (val > (limit - d) / 10) {
                    fits = false;
                    break;
                }
                val = val * 10 + d;
            }
            if (fits) {
                v.type = Json::Type::Int;
                v.neg = neg && val != 0;
                v.u = val;
                return true;
            }
        }
        v.type = Json::Type::Float;
        v.f = std::strtod(tok.c_str(), nullptr);
        return true;
    }
    bool value(Json& v, int depth, size_t array_keep = Json::kJsonArrayKeep) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (p >= end) return fail("unexpected end");
        const char c = *p;
        if (c == '{') {
            ++p;
            v.type = Json::Type::Object;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                ws();
                if (p >= end || *p != '"') return fail("expected a key");
                std::string key;
                if (!str(key)) return false;
                ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                Json child;
                // the trellis experts' rotation signs (prism.hadamard.*, thousands of items) are read whole
                if (!value(child, depth + 1, key.rfind("prism.", 0) == 0 ? Json::kJsonArrayKeepWhole : Json::kJsonArrayKeep))
                    return false;
                if (depth || !keep || keep(key)) v.members[std::move(key)] = std::move(child);
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p;
            v.type = Json::Type::Array;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                Json child;
                if (!value(child, depth + 1)) return false;
                if (v.items.size() < array_keep) v.items.push_back(std::move(child));
                ++v.count;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Json::Type::String; return str(v.s); }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; v.type = Json::Type::Bool; v.b = true; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.type = Json::Type::Bool; v.b = false; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; v.type = Json::Type::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return number(v);
        return fail("unexpected character");
    }
};

}  // namespace

bool parse_json(const char* text, size_t n, Json& out, std::string& err,
                const std::function<bool(const std::string&)>& keep) {
    JsonParser ps{text, text + n, text, {}, keep};
    out = Json{};
    if (!ps.value(out, 0)) { err = "json: " + ps.err; return false; }
    ps.ws();
    if (ps.p != ps.end) { err = "json: trailing data at byte " + std::to_string((size_t) (ps.p - ps.begin)); return false; }
    return true;
}

// ================================ the model file ================================

namespace {

std::string base_name(const std::string& path) {
    const size_t at = path.find_last_of("/\\");
    return at == std::string::npos ? path : path.substr(at + 1);
}

constexpr const char kFirstSuffix[] = "-01.basalt";

/// The path of part `index` (from 0) of the pack whose first part is `first`: its trailing -01 becomes -02, -03, ...
std::string part_path_of(const std::string& first, uint32_t index) {
    char num[8];
    std::snprintf(num, sizeof num, "-%02u", (unsigned) (index + 1));
    return first.substr(0, first.size() - (sizeof kFirstSuffix - 1)) + num + ".basalt";
}

bool read_head(const std::string& path, uint64_t& actual, std::vector<uint8_t>& head) {
    head.assign((size_t) kHeaderBytes, 0);
    if (!platform::file_size(path, actual) || actual < kHeaderBytes) return false;
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return false;
    const bool ok = platform::pread_all(fd, head.data(), kHeaderBytes, 0);
    platform::close_fd(fd);
    return ok;
}

}  // namespace

bool ModelFile::open(const std::string& path, std::string& err, bool allow_parts) {
    path_ = path;
    sections_.clear();
    part_paths_.clear();
    meta_ = Json{};
    meta_loaded_ = false;
    const std::string name = base_name(path);
    uint64_t actual = 0;
    if (!platform::file_size(path, actual)) { err = "cannot open " + path; return false; }
    if (actual < kHeaderBytes) { err = path + ": not a .basalt model file (too short)"; return false; }
    std::vector<uint8_t> head;
    if (!read_head(path, actual, head)) { err = "cannot read the header of " + path; return false; }
    FileHeader h;
    std::memcpy(&h, head.data(), sizeof h);
    if (std::memcmp(h.magic, kModelMagic, sizeof kModelMagic) != 0) {
        err = path + ": not a .basalt model file (bad magic)";
        return false;
    }
    if (h.version != kModelVersion && h.version != kModelVersionV2) {
        err = path + ": .basalt version " + std::to_string(h.version) + ", this build reads versions " +
              std::to_string(kModelVersionV2) + " and " + std::to_string(kModelVersion) +
              (h.version < kModelVersionV2 ? "; upgrade it with tools/migrations/basalt_v1_to_v2.py" : "");
        return false;
    }
    if (h.part != 0) { err = name + ": not part 1"; return false; }
    if (h.version == kModelVersionV2 && h.extra_parts != 0) {
        err = path + ": version 2 has no parts";
        return false;
    }
    const uint32_t n_parts = (uint32_t) h.extra_parts + 1;
    if (n_parts > kMaxParts) { err = name + ": too many parts"; return false; }
    if (n_parts > 1 && !allow_parts) { err = name + ": this model reads one file, not parts"; return false; }
    if (h.n_sections > kMaxSections ||
        sizeof(FileHeader) + (size_t) h.n_sections * sizeof(SectionEntry) + (size_t) h.extra_parts * sizeof(PartEntry) >
            kHeaderBytes) {
        err = path + ": the section table is too long";
        return false;
    }
    if (actual < h.file_bytes) {
        err = path + ": truncated (" + std::to_string(actual) + " of " + std::to_string(h.file_bytes) + " bytes)";
        return false;
    }
    file_bytes_ = h.file_bytes;
    pack_bytes_ = h.file_bytes;
    part_paths_.push_back(path);
    std::vector<uint64_t> part_bytes{h.file_bytes};
    if (n_parts > 1) {
        const size_t suffix = sizeof kFirstSuffix - 1;
        if (name.size() < suffix || name.compare(name.size() - suffix, suffix, kFirstSuffix) != 0) {
            err = name + ": not named -01";
            return false;
        }
        for (uint32_t i = 1; i < n_parts; ++i) {
            PartEntry pe;
            std::memcpy(&pe, head.data() + sizeof(FileHeader) + (size_t) h.n_sections * sizeof(SectionEntry) +
                                 (size_t) (i - 1) * sizeof pe, sizeof pe);
            const std::string pp = part_path_of(path, i);
            const std::string pn = base_name(pp);
            uint64_t have = 0;
            std::vector<uint8_t> ph;
            if (!platform::file_size(pp, have)) { err = pn + ": missing"; return false; }
            if (have < kHeaderBytes || !read_head(pp, have, ph)) { err = pn + ": not this pack"; return false; }
            FileHeader x;
            std::memcpy(&x, ph.data(), sizeof x);
            if (std::memcmp(x.magic, kModelMagic, sizeof kModelMagic) != 0 || x.version != kModelVersion ||
                x.part != i || x.extra_parts != h.extra_parts || std::memcmp(x.pack_id, h.pack_id, 32) != 0 ||
                std::memcmp(pe.pack_id, h.pack_id, 32) != 0 || x.file_bytes != pe.bytes) {
                err = pn + ": not this pack";
                return false;
            }
            if (have < pe.bytes) { err = pn + ": truncated"; return false; }
            part_paths_.push_back(pp);
            part_bytes.push_back(pe.bytes);
            pack_bytes_ += pe.bytes;
        }
    }
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        SectionEntry e;
        std::memcpy(&e, head.data() + sizeof(FileHeader) + (size_t) i * sizeof(SectionEntry), sizeof e);
        Section s;
        s.name.assign(e.name, strnlen(e.name, sizeof e.name));
        s.offset = e.offset;
        s.bytes = e.bytes;
        if (e.part >= n_parts) { err = path + ": section '" + s.name + "' names a part the pack does not have"; return false; }
        s.path = part_paths_[e.part];
        const uint64_t fb = part_bytes[e.part];
        if (s.offset % kSectionAlign != 0 || s.offset < kHeaderBytes || s.offset > fb || s.bytes > fb - s.offset) {
            err = path + ": section '" + s.name + "' lies outside the file or is misaligned";
            return false;
        }
        sections_.push_back(std::move(s));
    }
    return true;
}

const ModelFile::Section* ModelFile::find(const std::string& name) const {
    for (const Section& s : sections_)
        if (s.name == name) return &s;
    return nullptr;
}

FileRange ModelFile::range(const std::string& name) const {
    const Section* s = find(name);
    // an empty section reads as absent (a zero size would mean "to the end of the file")
    if (s == nullptr || s->bytes == 0) return {};
    return FileRange(s->path, s->offset, s->bytes);
}

bool ModelFile::read(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const Section* s = find(name);
    if (s == nullptr) { err = path_ + " has no '" + name + "' section"; return false; }
    out.resize((size_t) s->bytes);
    if (s->bytes == 0) return true;
    return read_range_at(FileRange(s->path, s->offset, s->bytes), 0, out.data(), s->bytes, err);
}

bool ModelFile::load_meta(std::string& err) {
    if (meta_loaded_) return true;
    std::vector<uint8_t> raw;
    if (!read("meta", raw, err)) return false;
    if (!parse_json((const char*) raw.data(), raw.size(), meta_, err)) { err = path_ + ": meta: " + err; return false; }
    if (!meta_.is_object()) { err = path_ + ": meta is not a JSON object"; return false; }
    meta_loaded_ = true;
    return true;
}

namespace {

MetaValue meta_value(const Json& j) {
    MetaValue v;
    switch (j.type) {
        case Json::Type::Bool: v.type = MetaType::BOOL; v.u = j.b ? 1 : 0; break;
        case Json::Type::Int:
            v.type = j.neg ? MetaType::I64 : MetaType::U64;
            v.u = j.neg ? (uint64_t(0) - j.u) : j.u;
            if (j.neg) v.f = -(double) j.u;
            break;
        case Json::Type::Float: v.type = MetaType::F64; v.f = j.f; break;
        case Json::Type::String: v.type = MetaType::STRING; v.s = j.s; break;
        case Json::Type::Array:
            v.type = MetaType::ARRAY;
            v.count = j.count;
            for (const Json& x : j.items) v.items.push_back(meta_value(x));
            v.elem = v.items.empty() ? MetaType::U32 : v.items[0].type;
            break;
        default: v.type = MetaType::U32; break;
    }
    return v;
}

}  // namespace

namespace {

/// FNV-1a 64 over `n` bytes: core::fnv1a64's function (core/pinned.hpp), repeated here so this file needs no GPU runtime.
uint64_t fnv1a_64(const uint8_t* p, uint64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

bool is_absolute_path(const std::string& p) {
    return !p.empty() && (p[0] == '/' || p[0] == '\\' || (p.size() > 1 && p[1] == ':'));
}

/// A thin pack's external shard path: absolute as given, else beside the pack.  Never searched for, never canonicalised
/// (a shard may be a symlink on purpose).
std::string external_path(const std::string& pack, const std::string& given) {
    if (is_absolute_path(given)) return given;
    const size_t at = pack.find_last_of("/\\");
    return at == std::string::npos ? given : pack.substr(0, at + 1) + given;
}

/// The shards of a thin pack's `meta.external` (format 1 or 2), resolved and checked: present, the size the pack was made from, the
/// header's fingerprint. `paths` and `shard_bytes` get them in order.
bool check_external_shards(const std::string& pack, const Json& ext, std::vector<std::string>& paths,
                           std::vector<uint64_t>& shard_bytes, std::string& err) {
    const auto bad = [&](const std::string& why) { err = pack + ": meta.external " + why; return false; };
    const auto is_uint = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    const Json* shards = ext.get("shards");
    if (shards == nullptr || !shards->is_array() || shards->items.empty() || shards->count != shards->items.size())
        return bad("has no shards");
    shard_bytes.clear();
    paths.clear();
    for (size_t i = 0; i < shards->items.size(); ++i) {
        const Json& s = shards->items[i];
        const Json* given = s.get("path");
        const Json* bytes = s.get("bytes");
        const Json* head_bytes = s.get("header_bytes");
        const Json* head_fnv = s.get("header_fnv1a64");
        if (given == nullptr || !given->is_string() || !is_uint(bytes) || !is_uint(head_bytes) || !is_uint(head_fnv) ||
            head_bytes->u64() == 0 || head_bytes->u64() > bytes->u64())
            return bad("shard " + std::to_string(i) + " is malformed (path, bytes, header_bytes, header_fnv1a64)");
        const std::string path = external_path(pack, given->s);
        uint64_t have = 0;
        if (!platform::file_size(path, have))
            return bad("shard " + std::to_string(i) + ": the source GGUF " + path + " cannot be opened (given as '" + given->s +
                       "'; a relative path is read beside the pack)");
        if (have != bytes->u64())
            return bad("shard " + std::to_string(i) + ": " + path + " is " + std::to_string((unsigned long long) have) +
                       " B, the pack was made from a file of " + std::to_string((unsigned long long) bytes->u64()) +
                       " B (not the same GGUF)");
        std::vector<uint8_t> head((size_t) head_bytes->u64());
        std::string rerr;
        if (!read_range_at(FileRange(path), 0, head.data(), head.size(), rerr))
            return bad("shard " + std::to_string(i) + ": " + rerr);
        if (fnv1a_64(head.data(), head.size()) != head_fnv->u64())
            return bad("shard " + std::to_string(i) + ": the header of " + path +
                       " differs from the one the pack was made from (a different quant or an edited file)");
        paths.push_back(path);
        shard_bytes.push_back(bytes->u64());
    }
    return true;
}

/// A thin pack's expert places (`meta.external.experts`): each layer's gate, up and down tensors (an all-zero role is a tensor the
/// layer does not have: a gateless expert's gate).
bool parse_external_gather(const std::string& pack, const Json& ext, const std::vector<std::string>& paths,
                           const std::vector<uint64_t>& shard_bytes, ExpertGather& gather, std::string& err) {
    const auto bad = [&](const std::string& why) { err = pack + ": meta.external " + why; return false; };
    const auto is_uint = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    gather = ExpertGather{};
    if (const Json* ex = ext.get("experts")) {
        const Json* n_expert = ex->get("n_expert");
        const Json* layers = ex->get("layers");
        if (!ex->is_object() || !is_uint(n_expert) || layers == nullptr || !layers->is_object())
            return bad("experts is malformed (n_expert, layers)");
        gather.n_expert = (int64_t) n_expert->u64();
        gather.layers.resize(layers->members.size());
        std::vector<bool> seen(layers->members.size(), false);
        for (const auto& [key, roles] : layers->members) {
            char* end = nullptr;
            const unsigned long long row = std::strtoull(key.c_str(), &end, 10);
            if (key.empty() || *end != 0 || row >= gather.layers.size() || seen[row] || !roles.is_array() ||
                roles.items.size() != 3 || roles.count != 3)
                return bad("experts.layers['" + key + "'] is malformed (the rows 0..n-1, each [gate, up, down])");
            seen[row] = true;
            for (size_t r = 0; r < 3; ++r) {
                const Json& e = roles.items[r];
                if (!e.is_array() || e.items.size() != 4 || e.count != 4 || !is_uint(&e.items[0]) || e.items[0].u64() >= paths.size() ||
                    !is_uint(&e.items[1]) || !is_uint(&e.items[2]) || !is_uint(&e.items[3]) ||
                    e.items[3].u64() > std::numeric_limits<uint32_t>::max())
                    return bad("experts.layers['" + key + "'] role " + std::to_string(r) + " is not [shard, offset, bytes, type]");
                const uint64_t sh = e.items[0].u64(), eo = e.items[1].u64(), eb = e.items[2].u64();
                if (eo > shard_bytes[sh] || eb > shard_bytes[sh] - eo)
                    return bad("experts.layers['" + key + "'] runs past the end of shard " + std::to_string(sh));
                gather.layers[row][r] = ExpertGatherRole{paths[sh], eo, eb, (uint32_t) e.items[3].u64()};
            }
        }
    }
    return true;
}

/// A thin pack's `meta.external`: resolves and checks the source GGUF shards, registers one view per shard under the shard's
/// own path (the tensors of `meta.tensors` that name it, offsets absolute in that file; shard 0 also holds the metadata),
/// and reads the experts' places.  `paths` gets the resolved shard paths in order.
bool register_external_view(const std::string& pack, const Json& meta, const Json& ext, std::vector<std::string>& paths,
                            ExpertGather& gather, std::string& err) {
    const auto bad = [&](const std::string& why) { err = pack + ": meta.external " + why; return false; };
    const auto is_uint = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    const Json* kind = ext.get("kind");
    const Json* format = ext.get("format");
    const Json* shards = ext.get("shards");
    if (!ext.is_object() || kind == nullptr || !kind->is_string() || kind->s != "gguf")
        return bad("is not {\"kind\": \"gguf\", ...}");
    if (!is_uint(format) || format->u64() != 1)
        return bad("has format " + (is_uint(format) ? std::to_string(format->u64()) : std::string("?")) +
                   ", this build reads format 1");
    if (shards == nullptr || !shards->is_array() || shards->items.empty() || shards->count != shards->items.size())
        return bad("has no shards");
    const Json* kv = meta.get("gguf_kv");
    const Json* tensors = meta.get("tensors");
    if (kv == nullptr || !kv->is_object() || tensors == nullptr || !tensors->is_object())
        return bad("needs meta.gguf_kv and meta.tensors (the view of the source GGUF)");

    std::vector<uint64_t> shard_bytes;
    if (!check_external_shards(pack, ext, paths, shard_bytes, err)) return false;

    std::vector<std::shared_ptr<VirtualGguf>> views;
    for (size_t i = 0; i < paths.size(); ++i) views.push_back(std::make_shared<VirtualGguf>());
    for (const auto& [k, v] : kv->members) views[0]->meta.emplace(k, meta_value(v));
    for (const auto& [name, t] : tensors->members) {
        const Json* type_id = t.get("type_id");
        const Json* shape = t.get("shape");
        const Json* off = t.get("offset");
        const Json* nb = t.get("bytes");
        const Json* sh = t.get("shard");
        if (!is_uint(type_id) || type_id->u64() > std::numeric_limits<uint32_t>::max() || shape == nullptr || !shape->is_array() ||
            shape->items.empty() || shape->items.size() > 4 || shape->count != shape->items.size() || !is_uint(off) ||
            !is_uint(nb) || !is_uint(sh) || sh->u64() >= paths.size())
            return bad("tensor " + name + " is malformed (type_id, shape, offset, bytes, shard are all needed)");
        if (off->u64() > shard_bytes[sh->u64()] || nb->u64() > shard_bytes[sh->u64()] - off->u64())
            return bad("tensor " + name + " runs past the end of shard " + std::to_string(sh->u64()));
        TensorInfo ti;
        ti.name = name;
        for (const Json& d : shape->items) {
            if (!is_uint(&d)) return bad("tensor " + name + " has a non-integer or negative dimension");
            ti.shape.push_back(d.u64());
        }
        ti.type = (uint32_t) type_id->u64();
        ti.offset = off->u64();
        views[sh->u64()]->tensors.push_back(std::move(ti));
    }

    if (!parse_external_gather(pack, ext, paths, shard_bytes, gather, err)) return false;

    // the split metadata of the views, as a split GGUF declares it (the native loaders check it shard by shard): each
    // view says which shard it is, and the tensor count is the views' own (not the files' whole directories)
    for (const char* key : {"split.count", "split.no", "split.tensors.count"}) views[0]->meta.erase(key);
    if (views.size() > 1) {
        uint64_t total = 0;
        for (const auto& v : views) total += v->tensors.size();
        const auto u64 = [](uint64_t n) {
            MetaValue v;
            v.type = MetaType::U64;
            v.u = n;
            return v;
        };
        for (size_t i = 0; i < views.size(); ++i) {
            views[i]->meta.emplace("split.count", u64(views.size()));
            views[i]->meta.emplace("split.no", u64(i));
            views[i]->meta.emplace("split.tensors.count", u64(total));
        }
    }

    for (size_t i = 0; i < paths.size(); ++i) gguf_register_virtual(paths[i], std::move(views[i]));
    return true;
}

}  // namespace

bool ModelFile::is_thin() const { return meta_.get("external") != nullptr; }

bool ModelFile::external_experts(std::vector<std::string>& paths, std::vector<uint64_t>& shard_bytes, ExpertGather& gather,
                                 std::string& err) const {
    const Json* ext = meta_.get("external");
    if (ext == nullptr || !ext->is_object()) {
        err = path_ + ": has no meta.external";
        return false;
    }
    return check_external_shards(path_, *ext, paths, shard_bytes, err) &&
           parse_external_gather(path_, *ext, paths, shard_bytes, gather, err);
}

bool ModelFile::register_gguf_view(std::string& err) const {
    auto view = std::make_shared<VirtualGguf>();
    std::vector<uint64_t> shard_bytes;   // a format-3 thin pack's source files
    if (const Json* ext = meta_.get("external")) {
        gguf_paths_.clear();
        const Json* fmt = ext->get("format");
        // format 2 (the thin pack): the pack holds some tensors itself (its gguf section) and names the rest in the source GGUF by parts,
        // which the model reads; its view is the pack's own tensors
        const bool own = fmt != nullptr && fmt->type == Json::Type::Int && !fmt->neg && fmt->u64() == 2;
        // format 3 (a dense model's thin pack): one view under the pack's path; a tensor with a `shard` lies in that source
        // GGUF, the rest in the pack's gguf section
        const bool mixed = fmt != nullptr && fmt->type == Json::Type::Int && !fmt->neg && fmt->u64() == 3;
        if (mixed) {
            if (find("experts") != nullptr || ext->get("experts") != nullptr) {
                err = path_ + ": meta.external format 3 is a dense model's thin pack, and this one has experts";
                return false;
            }
            if (!check_external_shards(path_, *ext, view->sources, shard_bytes, err)) return false;
        } else if (!own) {
            // its experts are either places in the source GGUF or (spliced from another pack) its own experts section
            if (find("gguf") != nullptr || (find("experts") != nullptr && ext->get("experts") != nullptr)) {
                err = path_ + ": has meta.external and also a gguf section, or experts both in the source GGUF and in an experts section";
                return false;
            }
            return register_external_view(path_, meta_, *ext, gguf_paths_, gather_, err);
        }
    }
    const Json* kv = meta_.get("gguf_kv");
    const Json* tensors = meta_.get("tensors");
    const Section* gg = find("gguf");
    if (kv == nullptr || !kv->is_object() || tensors == nullptr || !tensors->is_object()) {
        err = path_ + ": meta has no gguf_kv / tensors";
        return false;
    }
    for (const auto& [k, v] : kv->members) view->meta.emplace(k, meta_value(v));
    auto is_nonneg_int = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    for (const auto& [name, t] : tensors->members) {
        if (t.get("external") != nullptr) continue;   // a format-2 pack's tensor left in the source GGUF
        const Json* type_id = t.get("type_id");
        const Json* shape = t.get("shape");
        const Json* off = t.get("offset");
        const Json* shard = view->sources.empty() ? nullptr : t.get("shard");
        if ((shard == nullptr && gg == nullptr) || !is_nonneg_int(type_id) || type_id->u64() > std::numeric_limits<uint32_t>::max() ||
            shape == nullptr || !shape->is_array() || !is_nonneg_int(off) ||
            shape->items.empty() || shape->items.size() > 4 || shape->count != shape->items.size()) {
            err = path_ + ": meta.tensors['" + name + "'] is malformed (or there is no gguf section)";
            return false;
        }
        TensorInfo ti;
        ti.name = name;
        for (const Json& d : shape->items) {
            if (!is_nonneg_int(&d)) {
                err = path_ + ": meta.tensors['" + name + "'] has a non-integer or negative dimension";
                return false;
            }
            ti.shape.push_back(d.u64());
        }
        ti.type = (uint32_t) type_id->u64();
        if (shard != nullptr) {   // in the source GGUF, at an absolute offset
            const Json* nb = t.get("bytes");
            if (!is_nonneg_int(shard) || shard->u64() >= view->sources.size() || !is_nonneg_int(nb) ||
                off->u64() > shard_bytes[shard->u64()] || nb->u64() > shard_bytes[shard->u64()] - off->u64() ||
                nb->u64() != tensor_payload_bytes(ti)) {
                err = path_ + ": meta.tensors['" + name + "'] is not a whole tensor inside its source GGUF";
                return false;
            }
            ti.source = (int32_t) shard->u64();
            ti.offset = off->u64();
            view->tensors.push_back(std::move(ti));
            continue;
        }
        // a tensor may name another section (the Engram table); its offset is relative to that section
        const Section* sec = gg;
        if (const Json* sn = t.get("section"); sn != nullptr && sn->is_string()) {
            sec = find(sn->s);
            if (sec == nullptr) {
                err = path_ + ": tensor " + name + " names a missing section " + sn->s;
                return false;
            }
        }
        if (sec->path != gg->path) {
            err = path_ + ": tensor " + name + " is in another part than the gguf section";
            return false;
        }
        if (off->u64() > sec->bytes) {
            err = path_ + ": tensor " + name + " runs past the end of its section";
            return false;
        }
        if (const Json* nb = t.get("bytes")) {
            if (!is_nonneg_int(nb) || nb->u64() > sec->bytes - off->u64()) {
                err = path_ + ": tensor " + name + " runs past the end of its section";
                return false;
            }
        }
        ti.offset = sec->offset + off->u64();
        view->tensors.push_back(std::move(ti));
    }
    if (gg != nullptr && gg->path != path_) view->data_path = gg->path;
    gguf_register_virtual(path_, std::move(view));
    return true;
}

// ================================ the sources ================================

void model_sources(const ModelFile& m, ModelSources& s) {
    s.dense = m.range("dense");
    s.dense_index = m.range("dense.index");
    s.experts = m.range("experts");
    s.experts_gather = m.expert_gather();
    s.experts_layout = m.range("experts.layout");
    s.hc8 = m.range("hc8");
    s.mtp_dense = m.range("mtp/dense");
    s.mtp_dense_index = m.range("mtp/dense.index");
    s.mtp_experts = m.range("mtp/experts");
    s.mtp_draft_vocab = m.range("mtp/draft_vocab");
    s.dflash2 = m.range("dflash2");
    s.dmtp = m.range("dmtp");
    s.vision = m.range("vision/mmproj");
    s.model_path = m.path();
}

namespace {
// a metadata number under gguf_kv, 0 when absent
uint64_t kv_number(const Json* kv, const std::string& key) {
    const Json* v = kv ? kv->get(key) : nullptr;
    return v && v->type == Json::Type::Int && !v->neg ? v->u : 0;
}
// the vocabulary: the token list's length (the reader keeps a long array's count, not its items), else <arch>.vocab_size
uint64_t kv_vocab(const Json* kv, const std::string& arch) {
    const Json* v = kv ? kv->get("tokenizer.ggml.tokens") : nullptr;
    return v && v->is_array() ? v->count : kv_number(kv, arch + ".vocab_size");
}
}  // namespace

bool drafter_file_sources(const ModelFile& pack, const std::string& path, ModelFile& drafter, ModelSources& s,
                          std::string& err) {
    if (!drafter.open(path, err) || !drafter.load_meta(err)) return false;
    const Json* a = pack.meta().get("gguf_kv");
    const Json* b = drafter.meta().get("gguf_kv");
    const Json* arch = a ? a->get("general.architecture") : nullptr;
    const Json* other = b ? b->get("general.architecture") : nullptr;
    if (!arch || !other || !arch->is_string() || !other->is_string() || arch->s != other->s) {
        err = "its model architecture is not the pack's";
        return false;
    }
    // a drafter reads the model's hidden states and tokens: another width, depth or vocabulary cannot run
    for (const char* key : {".embedding_length", ".block_count"})
        if (const uint64_t x = kv_number(a, arch->s + key), y = kv_number(b, arch->s + key); x != y) {
            err = "it was made for a model with " + arch->s + key + " " + std::to_string(y) + ", the pack's is " + std::to_string(x);
            return false;
        }
    if (const uint64_t x = kv_vocab(a, arch->s), y = kv_vocab(b, arch->s); x && y && x != y) {
        err = "its vocabulary is " + std::to_string(y) + " tokens, the pack's " + std::to_string(x);
        return false;
    }
    ModelSources d;
    model_sources(drafter, d);
    const int mtp_parts = !d.mtp_dense.empty() + !d.mtp_dense_index.empty() + !d.mtp_experts.empty();
    if (mtp_parts != 0 && mtp_parts != 3) {
        err = "its MTP layer lacks one of mtp/dense, mtp/dense.index and mtp/experts";
        return false;
    }
    if (mtp_parts == 0 && d.dflash2.empty() && d.dmtp.empty()) {
        err = "it holds no drafter (no mtp/*, dflash2 or dmtp section)";
        return false;
    }
    // the pack's drafters go as a whole, so nothing of them runs in the named file's place
    s.mtp_dense = d.mtp_dense;
    s.mtp_dense_index = d.mtp_dense_index;
    s.mtp_experts = d.mtp_experts;
    s.mtp_draft_vocab = d.mtp_draft_vocab;
    s.dflash2 = d.dflash2;
    s.dmtp = d.dmtp;
    return true;
}

// ================================ the hc8 table ================================

namespace {
std::map<std::string, Hc8Copy>& hc8_table() {
    static std::map<std::string, Hc8Copy> t;
    return t;
}
}  // namespace

void hc8_set_table(std::map<std::string, Hc8Copy> table) { hc8_table() = std::move(table); }

const Hc8Copy* hc8_find(const std::string& name, int rows, int cols) {
    const auto it = hc8_table().find(name);
    if (it == hc8_table().end() || (int) it->second.rows != rows || (int) it->second.cols != cols) return nullptr;
    return &it->second;
}

bool hc8_read(const FileRange& r, std::map<std::string, Hc8Copy>& out, std::string& err) {
    out.clear();
    Hc8Header h{};
    if (!read_range_at(r, 0, &h, sizeof h, err)) return false;
    if (std::memcmp(h.magic, "BASALTH8", 8) != 0 || h.version != 1) { err = "hc8: bad magic or version in " + r.path; return false; }
    const uint64_t total = r.size();
    if (h.n_entries > 4096) { err = "hc8: implausible entry count"; return false; }
    std::vector<Hc8Entry> entries(h.n_entries);
    if (h.n_entries && !read_range_at(r, sizeof h, entries.data(), entries.size() * sizeof(Hc8Entry), err)) return false;
    for (const Hc8Entry& e : entries) {
        Hc8Copy c;
        c.name.assign(e.name, strnlen(e.name, sizeof e.name));
        c.rows = e.rows;
        c.cols = e.cols;
        c.srow = e.srow;
        const auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t& prod) {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
            prod = a * b;
            return true;
        };
        uint64_t q_bytes = 0, s_elems = 0, s_bytes = 0;
        const bool ok_size = mul_u64(e.rows, e.cols, q_bytes) && mul_u64(e.rows, e.srow, s_elems) &&
                             mul_u64(s_elems, 2, s_bytes) &&
                             q_bytes <= std::numeric_limits<uint64_t>::max() - s_bytes;
        const uint64_t want = ok_size ? q_bytes + s_bytes : 0;
        if (!ok_size || e.bytes != want || e.offset > total || want > total - e.offset || e.cols % 32 != 0 ||
            e.srow < e.cols / 32) {
            err = "hc8: entry " + c.name + " is malformed";
            return false;
        }
        c.data.resize((size_t) want);
        if (!read_range_at(r, e.offset, c.data.data(), want, err)) return false;
        out[c.name] = std::move(c);
    }
    return true;
}

// ================================ the hc_fp8 table ================================

namespace {
std::map<std::string, HcFp8Copy>& hc_fp8_table() {
    static std::map<std::string, HcFp8Copy> t;
    return t;
}
}  // namespace

namespace {
bool hc_fp8_parse(const ModelFile& mf, std::map<std::string, HcFp8Copy>& t, std::string& err) {
    t.clear();
    const Json* rec = mf.meta().get("hc_fp8");
    if (rec == nullptr) return true;
    const FileRange r = mf.range("hc_fp8");
    const Json* tensors = rec->get("tensors");
    if (r.empty() || tensors == nullptr || !tensors->is_object()) {
        err = "meta.hc_fp8 does not describe the hc_fp8 section";
        return false;
    }
    const auto is_u64 = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    const auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t& prod) {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
        prod = a * b;
        return true;
    };
    for (const auto& [name, e] : tensors->members) {
        const Json *rows = e.get("rows"), *cols = e.get("cols"), *codes = e.get("codes"), *scales = e.get("scales");
        uint64_t q_bytes = 0, s_bytes = 0;
        const bool ok = is_u64(rows) && is_u64(cols) && is_u64(codes) && is_u64(scales) &&
                        rows->u64() <= std::numeric_limits<uint32_t>::max() &&
                        cols->u64() <= std::numeric_limits<uint32_t>::max() &&
                        mul_u64(rows->u64(), cols->u64(), q_bytes) && mul_u64(rows->u64(), 2, s_bytes) &&
                        codes->u64() <= r.bytes && q_bytes <= r.bytes - codes->u64() &&
                        scales->u64() <= r.bytes && s_bytes <= r.bytes - scales->u64();
        if (!ok) {
            err = "meta.hc_fp8: " + name + " lies outside the section";
            t.clear();
            return false;
        }
        t[name] = HcFp8Copy{r.path, (uint32_t) rows->u64(), (uint32_t) cols->u64(), r.offset + codes->u64(),
                            r.offset + scales->u64()};
    }
    return true;
}
}  // namespace

bool hc_fp8_read(const ModelFile& mf, std::string& err) { return hc_fp8_parse(mf, hc_fp8_table(), err); }

const HcFp8Copy* hc_fp8_find(const std::string& name, int rows, int cols) {
    const auto it = hc_fp8_table().find(name);
    if (it == hc_fp8_table().end() || (int) it->second.rows != rows || (int) it->second.cols != cols) return nullptr;
    return &it->second;
}

bool hc_fp8_loaded() { return !hc_fp8_table().empty(); }
const std::map<std::string, HcFp8Copy>& hc_fp8_all() { return hc_fp8_table(); }

// ================================ hc_fp8 -> hc8 ================================

namespace {
std::map<std::string, HcFp8Copy>& converted_table() {
    static std::map<std::string, HcFp8Copy> t;
    return t;
}

float bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

float e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return (c & 0x80) ? -v : v;
}

// one copy from a matrix's values, as tools/convert/hc8.py `quantize`
template <class Value>
bool quantize_hc8(const std::string& name, uint32_t rows, uint32_t cols, Value value, Hc8Copy& c, std::string& err) {
    if (cols % 32 != 0) { err = "hc8: " + name + ": the columns are not whole groups of 32"; return false; }
    c.name = name;
    c.rows = rows;
    c.cols = cols;
    c.srow = (cols / 32 + 7) & ~7u;
    c.data.assign((size_t) rows * cols + (size_t) rows * c.srow * 2, 0);
    int8_t* q = (int8_t*) c.data.data();
    uint16_t* sc = (uint16_t*) (c.data.data() + (size_t) rows * cols);
    float x[32];
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t g = 0; g < cols / 32; ++g) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) {
                x[i] = value((size_t) r * cols + g * 32 + i);
                amax = std::max(amax, std::fabs(x[i]));
            }
            sc[(size_t) r * c.srow + g] = platform::f16_bits(amax / 127.0f);
            const float s = platform::f16_round(amax / 127.0f);
            for (int i = 0; i < 32; ++i)
                q[(size_t) r * cols + g * 32 + i] =
                    s > 0 ? (int8_t) std::clamp(std::nearbyint(x[i] / s), -127.0f, 127.0f) : (int8_t) 0;
        }
    return true;
}

// the copy of a BF16 matrix at `off` of a dense section (kind 4: as stored; kind 1: promoted to f32)
bool copy_bf16(const FileRange& sec, const std::string& name, uint64_t off, uint64_t bytes, int kind, uint32_t rows,
               uint32_t cols, std::map<std::string, Hc8Copy>& out, std::string& err) {
    const uint64_t n = (uint64_t) rows * cols, width = kind == 1 ? 4 : 2;
    if ((kind != 4 && kind != 1) || bytes != n * width) { err = "hc8: " + name + " is not bf16"; return false; }
    std::vector<uint8_t> raw((size_t) bytes);
    if (!read_range_at(sec, off, raw.data(), bytes, err)) return false;
    const uint16_t* w = (const uint16_t*) raw.data();
    Hc8Copy c;
    if (!quantize_hc8(name, rows, cols, [&](size_t i) { return bf16_value(w[kind == 1 ? 2 * i + 1 : i]); }, c, err))
        return false;
    out[name] = std::move(c);
    return true;
}

// the lines of an index section, each split at whitespace
bool index_lines(const FileRange& index, std::vector<std::vector<std::string>>& lines, std::string& err) {
    std::string text((size_t) index.size(), '\0');
    if (!read_range_at(index, 0, text.data(), text.size(), err)) return false;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        lines.emplace_back();
        for (std::string f; is >> f;) lines.back().push_back(f);
    }
    return true;
}
// an hc8 copy of one FP8 matrix
bool hc8_of_fp8(const std::string& name, const HcFp8Copy& f, Hc8Copy& c, std::string& err) {
    const size_t n = (size_t) f.rows * f.cols;
    std::vector<uint8_t> codes(n);
    std::vector<uint16_t> scales(f.rows);
    if (!read_range_at(FileRange(f.path, f.codes, n), 0, codes.data(), n, err) ||
        !read_range_at(FileRange(f.path, f.scales, (uint64_t) f.rows * 2), 0, scales.data(), (uint64_t) f.rows * 2, err))
        return false;
    return quantize_hc8(name, f.rows, f.cols,
                        [&](size_t i) { return e4m3_value(codes[i]) * bf16_value(scales[i / f.cols]); }, c, err);
}

// the draft layer's BF16 hyper-connection matrices (mtp/dense.index) as hc8 copies, `mtp.` before their names
bool hc8_of_mtp_dense(const ModelSources& s, std::map<std::string, Hc8Copy>& out, std::string& err) {
    if (s.mtp_dense_index.empty()) return true;
    std::vector<std::vector<std::string>> lines;
    if (!index_lines(s.mtp_dense_index, lines, err)) return false;
    for (const auto& f : lines) {
        // name, kind, rows, cols, offset, bytes
        if (f.size() != 6 || f[1] != "bf16" || f[0].find("hyper_connection") == std::string::npos) continue;
        const uint32_t rows = (uint32_t) std::stoul(f[2]), cols = (uint32_t) std::stoul(f[3]);
        if ((uint64_t) rows * cols * 2 != std::stoull(f[5])) continue;
        if (!copy_bf16(s.mtp_dense, "mtp." + f[0], std::stoull(f[4]), std::stoull(f[5]), 4, rows, cols, out, err))
            return false;
    }
    return true;
}
}  // namespace

const std::map<std::string, HcFp8Copy>& hc8_converted() { return converted_table(); }

bool hc8_from_fp8(const ModelSources& s, std::map<std::string, Hc8Copy>& out, std::string& err) {
    for (const auto& [name, f] : hc_fp8_table()) {
        Hc8Copy c;
        if (!hc8_of_fp8(name, f, c, err)) return false;
        out[name] = std::move(c);
    }
    std::vector<std::vector<std::string>> lines;
    if (!index_lines(s.dense_index, lines, err)) return false;
    for (const auto& f : lines) {
        // name, section, kind, offset, bytes, ..., cols (7), rows (8)
        const bool hc = (f[0].rfind("blk.", 0) == 0 && f[0].find(".hc_") != std::string::npos) ||
                        f[0].rfind("output_hc_", 0) == 0;
        if (!hc || out.count(f[0]) || f.size() < 9 || f[1] != "0") continue;
        if (!f[0].ends_with("_down.weight") && !f[0].ends_with("_up.weight") && !f[0].ends_with("_inject.weight")) continue;
        if (!copy_bf16(s.dense, f[0], std::stoull(f[3]), std::stoull(f[4]), std::stoi(f[2]), (uint32_t) std::stoul(f[8]),
                       (uint32_t) std::stoul(f[7]), out, err))
            return false;
    }
    if (!hc8_of_mtp_dense(s, out, err)) return false;
    converted_table() = std::move(hc_fp8_table());
    hc_fp8_table().clear();
    return true;
}

bool drafter_file_hc(const ModelFile& drafter, const ModelSources& s, std::string& err) {
    const auto drop = [](auto& t) { std::erase_if(t, [](const auto& e) { return e.first.rfind("mtp.", 0) == 0; }); };
    drop(hc8_table());
    drop(converted_table());
    drop(hc_fp8_table());
    if (s.mtp_dense.empty()) return true;
    std::map<std::string, Hc8Copy> own;
    if (const FileRange r = drafter.range("hc8"); !r.empty()) {
        if (!hc8_read(r, own, err)) return false;
    } else if (!hc8_of_mtp_dense(s, own, err)) return false;
    for (auto& [name, c] : own)
        if (name.rfind("mtp.", 0) == 0) hc8_table()[name] = std::move(c);
    // matrices the file holds as FP8 rows only: kept as FP8 where the pack's run that way, else 8-bit copies
    std::map<std::string, HcFp8Copy> fp8;
    if (!hc_fp8_parse(drafter, fp8, err)) return false;
    for (const auto& [name, f] : fp8) {
        if (name.rfind("mtp.", 0) != 0) continue;
        if (!hc_fp8_table().empty()) { hc_fp8_table()[name] = f; continue; }
        Hc8Copy c;
        if (!hc8_of_fp8(name, f, c, err)) return false;
        hc8_table()[name] = std::move(c);
        converted_table()[name] = f;
    }
    return true;
}

}  // namespace basalt::core
