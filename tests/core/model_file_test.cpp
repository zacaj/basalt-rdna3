// tests/core/model_file_test.cpp - the .basalt reader (basalt/core/model_file.hpp) on a synthetic file: the table and
// its refusals, the JSON of `meta`, the GGUF view of the `gguf` section, the expert layout read from its section's
// text, and the hc8 table round trip.  No model, no GPU.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/file.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-model-file-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() { std::error_code ignored; fs::remove_all(path, ignored); }
};

struct Sec { std::string name; std::string data; };

/// Writes a model file with the given sections, each at a multiple of kSectionAlign.
std::string write_model(const fs::path& path, const std::vector<Sec>& secs, bool truncate = false,
                        uint32_t version = kModelVersion) {
    std::vector<char> file((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, 8);
    h.version = version;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    if (truncate) file.resize(file.size() - 10);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

/// An hc8 section holding one copy (the layout model_file.hpp describes).
std::string hc8_section(const Hc8Copy& c) {
    Hc8Header h{};
    std::memcpy(h.magic, "BASALTH8", 8);
    h.version = 1;
    h.n_entries = 1;
    Hc8Entry e{};
    std::memcpy(e.name, c.name.data(), c.name.size());
    e.rows = c.rows;
    e.cols = c.cols;
    e.srow = c.srow;
    e.offset = 256;
    e.bytes = c.data.size();
    std::string out(256, '\0');
    std::memcpy(out.data(), &h, sizeof h);
    std::memcpy(out.data() + sizeof h, &e, sizeof e);
    out.append(c.data.begin(), c.data.end());
    return out;
}
struct PartSec { std::string name; std::string data; uint8_t part; };

/// Writes the files of a pack of `n_parts` parts, NAME-01.basalt ... (`first` names the first): each section goes to its
/// `part`; part 1 holds the whole table and the part table, a later part its own sections.  `id` is the pack id every
/// header carries.
void write_parts(const fs::path& first, const std::vector<PartSec>& secs, unsigned n_parts, uint8_t id) {
    const std::string stem = first.string().substr(0, first.string().size() - 10);
    std::vector<std::vector<char>> files(n_parts, std::vector<char>((size_t) kHeaderBytes, 0));
    std::vector<SectionEntry> entries;
    for (const PartSec& ps : secs) {
        std::vector<char>& f = files[ps.part];
        const uint64_t off = (f.size() + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
        f.resize((size_t) off, 0);
        f.insert(f.end(), ps.data.begin(), ps.data.end());
        SectionEntry e{};
        std::memcpy(e.name, ps.name.data(), ps.name.size());
        e.offset = off;
        e.bytes = ps.data.size();
        e.part = ps.part;
        entries.push_back(e);
    }
    for (unsigned k = 0; k < n_parts; ++k) {
        FileHeader h{};
        std::memcpy(h.magic, kModelMagic, 8);
        h.version = kModelVersion;
        h.part = (uint8_t) k;
        h.extra_parts = (uint8_t) (n_parts - 1);
        std::memset(h.pack_id, id, sizeof h.pack_id);
        h.file_bytes = files[k].size();
        std::vector<SectionEntry> own;
        for (const SectionEntry& e : entries)
            if (k == 0 || e.part == k) own.push_back(e);
        h.n_sections = (uint32_t) own.size();
        std::memcpy(files[k].data(), &h, sizeof h);
        for (size_t i = 0; i < own.size(); ++i) std::memcpy(files[k].data() + sizeof h + i * sizeof(SectionEntry), &own[i], sizeof(SectionEntry));
        if (k == 0)
            for (unsigned j = 1; j < n_parts; ++j) {
                PartEntry pe{};
                pe.bytes = files[j].size();
                std::memset(pe.pack_id, id, sizeof pe.pack_id);
                std::memcpy(files[0].data() + sizeof h + own.size() * sizeof(SectionEntry) + (j - 1) * sizeof pe, &pe, sizeof pe);
            }
        const std::string path = k == 0 ? first.string() : stem + (k < 9 ? "-0" : "-") + std::to_string(k + 1) + ".basalt";
        std::ofstream(path, std::ios::binary).write(files[k].data(), (std::streamsize) files[k].size());
    }
}
}  // namespace

int main() {
    TempDir d;
    // the gguf section: two tensors at kTensorAlign
    std::string gg(2 * kTensorAlign, '\0');
    for (size_t i = 0; i < 100; ++i) gg[i] = (char) i;
    for (size_t i = 0; i < 40; ++i) gg[kTensorAlign + i] = (char) (200 + i);
    const std::string meta =
        R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.expert_count":512,)"
        R"("qwen4exp.rope.freq_base":10000000.0,"tok":["a","b","c"],"neg":-3,"name":"hé"},)"
        R"("tensors":{"a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":0},)"
        R"("b.weight":{"type":"F32","type_id":0,"shape":[5,2],"bytes":40,"offset":4096}}})";
    basalt::core::Hc8Copy c;
    c.name = "blk.0.hc_attn_down.weight";
    c.rows = 3; c.cols = 64; c.srow = 8;
    c.data.resize(3 * 64 + 3 * 8 * 2);
    for (size_t i = 0; i < c.data.size(); ++i) c.data[i] = (uint8_t) (i * 7);
    std::string err;
    const std::string hc8_bytes = hc8_section(c);
    const std::string layout =
        "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 2, total 0)\n";

    const std::string path = write_model(d.path / "m.basalt", {{"meta", meta}, {"gguf", gg}, {"hc8", hc8_bytes},
                                                                {"experts.layout", layout}});
    std::printf("1. the table\n");
    ModelFile m;
    check(m.open(path, err), "open: " + err);
    check(m.find("gguf") != nullptr && m.find("nothing") == nullptr, "find");
    check(m.range("gguf").offset % kSectionAlign == 0 && m.range("gguf").bytes == gg.size(), "a section is aligned and sized");
    check(m.range("nothing").empty(), "an absent section is an empty range");
    std::vector<uint8_t> raw;
    check(m.read("gguf", raw, err) && raw.size() == gg.size() && raw[5] == 5, "read a section");
    {
        ModelFile bad;
        std::string e2;
        const std::string trunc = write_model(d.path / "t.basalt", {{"meta", meta}}, true);
        check(!bad.open(trunc, e2) && e2.find("truncated") != std::string::npos, "a truncated file is refused: " + e2);
        std::ofstream(d.path / "n.basalt") << std::string(70000, 'x');
        check(!bad.open((d.path / "n.basalt").string(), e2), "a file without the magic is refused");
        const std::string v1 = write_model(d.path / "v1.basalt", {{"meta", meta}}, false, 1);
        check(!bad.open(v1, e2) && e2.find("version 1") != std::string::npos &&
                  e2.find("tools/migrations/basalt_v1_to_v2.py") != std::string::npos,
              "a version 1 file is refused with the migration's name: " + e2);
    }

    std::printf("2. meta and the GGUF view\n");
    check(m.load_meta(err), "load_meta: " + err);
    check(m.register_gguf_view(err), "register_gguf_view: " + err);
    {
        const basalt::GgufModel g(std::vector<std::string>{path});
        const basalt::MetaValue* ec = g.meta().get("qwen4exp.expert_count");
        const basalt::MetaValue* fb = g.meta().get("qwen4exp.rope.freq_base");
        const basalt::MetaValue* nm = g.meta().get("name");
        const basalt::MetaValue* tk = g.meta().get("tok");
        check(ec && ec->u == 512 && fb && fb->num() == 1e7 && nm && nm->s == "h\xc3\xa9" && tk && tk->count == 3,
              "kv: integer, float, escaped string, array");
        size_t shard = 9;
        const basalt::TensorInfo* t = g.find("b.weight", &shard);
        check(t && shard == 0 && t->shape.size() == 2 && t->shape[1] == 2 && t->type == 0 &&
                  g.shard(0).data_start() + t->offset == m.range("gguf").offset + 4096 &&
                  g.shard(0).tensor_data(*t)[0] == (uint8_t) 200,
              "a tensor is at the section offset + its own, and its bytes are in the mapping");
        check(g.in_bounds(*t, 0), "in_bounds");
    }

    std::printf("3. the expert layout text and the hc8 table\n");
    {
        std::vector<uint8_t> text;
        check(m.read("experts.layout", text, err), "read the layout section");
        // a header of the .basalt spelling with no rows is refused as incomplete, not for its header
        const bool ok = basalt::kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 2, 2, err, 2560, 640);
        check(!ok && err.find("missing or not contiguous") != std::string::npos,
              "\"# experts v5\" is read as a layout header: " + err);
        check(!basalt::kernels::cpu::expert_layout_load_text(std::string(), 2, 2, err, 2560, 640), "empty text is refused");
    }
    {
        std::map<std::string, Hc8Copy> back;
        check(hc8_read(m.range("hc8"), back, err) && back.count(c.name) && back[c.name].data == c.data &&
                  back[c.name].rows == 3 && back[c.name].srow == 8,
              "the hc8 section reads back byte for byte: " + err);
        hc8_set_table(back);
        check(hc8_find(c.name, 3, 64) != nullptr && hc8_find(c.name, 3, 32) == nullptr && hc8_find("x", 3, 64) == nullptr,
              "hc8_find matches name and shape");
    }

    std::printf("4. integer bounds, malformed GGUF view, range and hc8 overflow guards\n");
    {
        Json j;
        std::string jerr;
        const std::string jtxt =
            R"({"u64_max":18446744073709551615,"u64_over":18446744073709551616,)"
            R"("i64_min":-9223372036854775808,"i64_under":-9223372036854775809,"neg_zero":-0})";
        check(parse_json(jtxt.data(), jtxt.size(), j, jerr), "parse boundary integers: " + jerr);
        const Json* umax = j.get("u64_max");
        const Json* uover = j.get("u64_over");
        const Json* imin = j.get("i64_min");
        const Json* iunder = j.get("i64_under");
        const Json* nzero = j.get("neg_zero");
        check(umax && umax->type == Json::Type::Int && !umax->neg &&
                  umax->u64() == std::numeric_limits<uint64_t>::max(),
              "20-digit UINT64_MAX parses as exact Int");
        check(uover && uover->type == Json::Type::Float, "UINT64_MAX + 1 falls back to Float");
        check(imin && imin->type == Json::Type::Int && imin->neg &&
                  imin->i64() == std::numeric_limits<int64_t>::min(),
              "INT64_MIN parses as exact signed Int without UB");
        check(iunder && iunder->type == Json::Type::Float, "INT64_MIN - 1 falls back to Float");
        check(nzero && nzero->type == Json::Type::Int && !nzero->neg && nzero->u64() == 0,
              "-0 normalizes to non-negative zero");
    }
    {
        uint8_t buf[4] = {};
        std::string rerr;
        FileRange overflow_range(path, std::numeric_limits<uint64_t>::max() - 10, 0);
        check(!read_range_at(overflow_range, 20, buf, sizeof buf, rerr) &&
                  rerr.find("overflow") != std::string::npos,
              "read_range_at rejects uint64 offset overflow: " + rerr);
    }
    {
        const std::vector<std::string> bad_metas = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":-1,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":4294967296,"shape":[4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[-4],"offset":0}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":-1}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":999999}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{"w":{"type_id":0,"shape":[4],"offset":0,"bytes":-8}}})",
        };
        for (size_t idx = 0; idx < bad_metas.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_meta_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_metas[idx]}, {"gguf", gg}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !bm.register_gguf_view(berr),
                  "malformed tensor metadata #" + std::to_string(idx) + " refused: " + berr);
        }
    }
    {
        Hc8Header hh{};
        std::memcpy(hh.magic, "BASALTH8", 8);
        hh.version = 1;
        hh.n_entries = 1;
        Hc8Entry he{};
        std::memcpy(he.name, "blk.0.overflow", 14);
        he.rows = 0x80000000u;
        he.cols = 0x80000000u;   // rows*cols (2^62) + rows*srow*2 (3*2^62) wraps to 0 mod 2^64, while cols % 32 == 0
        he.srow = 0xC0000000u;
        he.offset = 256;
        he.bytes = 0;
        std::string bad_hc8(256, '\0');
        std::memcpy(bad_hc8.data(), &hh, sizeof hh);
        std::memcpy(bad_hc8.data() + sizeof hh, &he, sizeof he);
        const std::string hp = write_model(d.path / "bad_hc8.basalt", {{"hc8", bad_hc8}});
        ModelFile hm;
        std::string herr;
        std::map<std::string, Hc8Copy> out_hc8;
        check(hm.open(hp, herr) && !hc8_read(hm.range("hc8"), out_hc8, herr),
              "hc8_read rejects rows*cols uint64 overflow: " + herr);
    }
    {
        const std::string fp8_sec(64, '\0');
        const std::string ok_meta =
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":8,"codes":0,"scales":32}}}})";
        const std::string ok_path = write_model(d.path / "ok_hcfp8.basalt", {{"meta", ok_meta}, {"hc_fp8", fp8_sec}});
        ModelFile ok_mf;
        std::string ferr;
        check(ok_mf.open(ok_path, ferr) && ok_mf.load_meta(ferr) && hc_fp8_read(ok_mf, ferr),
              "hc_fp8_read accepts valid entry: " + ferr);
        const HcFp8Copy* found = hc_fp8_find("w", 4, 8);
        check(found != nullptr && found->codes == ok_mf.range("hc_fp8").offset &&
                  found->scales == ok_mf.range("hc_fp8").offset + 32,
              "hc_fp8_find resolves section-relative offsets");

        const std::vector<std::string> bad_fp8 = {
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":9223372036854775808,"cols":2,"codes":0,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":4611686018427387905,"codes":0,"scales":8}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":2,"cols":2,"codes":18446744073709551615,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":2,"cols":2,"codes":0,"scales":18446744073709551615}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":-1,"cols":4,"codes":0,"scales":0}}}})",
            R"({"format":"basalt","gguf_kv":{},"tensors":{},"hc_fp8":{"tensors":{"w":{"rows":4,"cols":"8","codes":0,"scales":0}}}})",
        };
        for (size_t idx = 0; idx < bad_fp8.size(); ++idx) {
            const std::string bp = write_model(d.path / ("bad_fp8_" + std::to_string(idx) + ".basalt"),
                                               {{"meta", bad_fp8[idx]}, {"hc_fp8", fp8_sec}});
            ModelFile bm;
            std::string berr;
            check(bm.open(bp, berr) && bm.load_meta(berr) && !hc_fp8_read(bm, berr),
                  "hc_fp8_read rejects invalid/overflow entry #" + std::to_string(idx) + ": " + berr);
        }
        check(hc_fp8_find("w", 4, 8) == nullptr, "failed hc_fp8_read clears previous table entries");
    }

    std::printf("9. a pack in parts\n");
    {
        const fs::path pd = d.path / "parts";
        fs::create_directories(pd);
        const std::string exp(3 * 4096 + 7, 'q');
        const std::vector<PartSec> secs = {{"meta", meta, 0}, {"gguf", gg, 0}, {"experts", exp, 1}};
        const std::string first = (pd / "T-01.basalt").string(), second = (pd / "T-02.basalt").string();
        write_parts(first, secs, 2, 7);
        ModelFile pm;
        std::string e2;
        const bool opened = pm.open(first, e2, true);
        check(opened, "two parts open: " + e2);
        check(pm.part_paths().size() == 2 && pm.part_paths()[1] == second, "the second part is NAME-02.basalt beside the first");
        check(pm.range("experts").path == second && pm.range("gguf").path == first, "each section's range names its own file");
        check(pm.sections().size() == 3 && pm.range("experts").bytes == exp.size(), "the table lists every section once");
        uint64_t sz0 = 0, sz1 = 0;
        (void) basalt::platform::file_size(first, sz0);
        (void) basalt::platform::file_size(second, sz1);
        check(pm.pack_bytes() == sz0 + sz1 && pm.file_bytes() == sz0, "the pack's size is every part's together");
        std::vector<uint8_t> got;
        check(pm.read("experts", got, e2) && got.size() == exp.size() && got[0] == 'q', "a section is read from its own part");
        const bool viewed = pm.load_meta(e2) && pm.register_gguf_view(e2);
        check(viewed, "the GGUF view of a pack in parts: " + e2);
        ModelSources src;
        model_sources(pm, src);
        check(src.model_path == first && src.experts.path == second, "the sources name each section's file");
        // opens `path` as a loader does and gives the error
        auto refusal = [](const std::string& path, bool allow) {
            ModelFile f;
            std::string e;
            return f.open(path, e, allow) ? std::string() : e;
        };
        check(refusal(first, false) == "T-01.basalt: this model reads one file, not parts", "a loader that reads one file refuses parts");
        check(refusal(second, true) == "T-02.basalt: not part 1", "a later part is not part 1");
        check(refusal(second, false) == "T-02.basalt: not part 1", "a later part is not part 1, whatever the loader");
        const fs::path moved = pd / "moved.basalt";
        fs::rename(second, moved);
        check(refusal(first, true) == "T-02.basalt: missing", "a missing part is named");
        fs::rename(moved, second);
        write_parts(first, secs, 2, 8);
        fs::rename(second, pd / "other-02.basalt");
        write_parts(first, secs, 2, 7);
        fs::rename(pd / "other-02.basalt", second);
        check(refusal(first, true) == "T-02.basalt: not this pack", "a part of another pack is refused");
        write_parts(first, secs, 2, 7);
        fs::resize_file(second, sz1 - 1);
        check(refusal(first, true) == "T-02.basalt: truncated", "a short part is refused");
        // the gguf section in a later part: the GGUF view of the first part's path reads that part's bytes
        {
            const std::vector<PartSec> far = {{"meta", meta, 0}, {"experts", exp, 0}, {"gguf", gg, 1}};
            write_parts(first, far, 2, 9);
            ModelFile fm;
            const bool far_ok = fm.open(first, e2, true) && fm.load_meta(e2) && fm.register_gguf_view(e2);
            check(far_ok, "the GGUF view with the gguf section in part 2: " + e2);
            if (far_ok) {
                ModelSources fs_;
                model_sources(fm, fs_);
                check(fs_.model_path == first, "the GGUF view is of --model's path");
                const basalt::GgufFile g(first);
                const basalt::TensorInfo* t = g.find("b.weight");
                check(t != nullptr && g.is_virtual() && g.tensor_data(*t)[0] == (uint8_t) 200 && g.tensor_data(*t)[39] == (uint8_t) 239,
                      "its tensors are read from the part that holds the gguf section");
            }
        }
        // versions: every pack written now is version 3 (one file or parts); a version 2 pack of one file still reads
        {
            write_parts(first, secs, 2, 7);
            auto version_of = [](const std::string& path) {
                FileHeader h;
                std::ifstream(path, std::ios::binary).read((char*) &h, sizeof h);
                return h.version;
            };
            check(version_of(first) == 3 && version_of(second) == 3, "a pack in parts carries version 3 in every file");
            check(version_of(write_model(pd / "v3.basalt", {{"meta", meta}})) == 3, "a one-file pack written now is version 3");
            ModelFile v2m;
            std::string v2e;
            const std::string v2 = write_model(pd / "v2.basalt", {{"meta", meta}}, false, kModelVersionV2);
            check(version_of(v2) == 2 && v2m.open(v2, v2e), "a version 2 one-file pack still reads: " + v2e);
            // parts under version 2 are refused
            std::vector<char> raw(kHeaderBytes);
            std::ifstream(first, std::ios::binary).read(raw.data(), (std::streamsize) raw.size());
            FileHeader h;
            std::memcpy(&h, raw.data(), sizeof h);
            h.version = 2;
            std::memcpy(raw.data(), &h, sizeof h);
            std::string full;
            {
                std::ifstream in(first, std::ios::binary);
                full.assign(std::istreambuf_iterator<char>(in), {});
            }
            std::memcpy(full.data(), raw.data(), raw.size());
            const std::string bad = (pd / "bad-01.basalt").string();
            std::ofstream(bad, std::ios::binary).write(full.data(), (std::streamsize) full.size());
            check(!refusal(bad, true).empty(), "parts under version 2 are refused");
        }
        // a one-file pack (all zero in the part fields) is a one-part pack
        const std::string solo = write_model(pd / "solo.basalt", {{"meta", meta}, {"gguf", gg}});
        ModelFile sm;
        const bool solo_ok = sm.open(solo, e2);
        check(solo_ok && sm.part_paths().size() == 1 && sm.range("gguf").path == solo && sm.pack_bytes() == sm.file_bytes(),
              "a one-file pack is a one-part pack: " + e2);
    }

    std::printf("7. a thin pack: the source GGUF read in place\n");
    {
        const fs::path td = d.path / "thin";
        fs::create_directories(td);
        // two stand-in shards (the views are virtual: nothing parses them as GGUF), 64 B of "header" then data
        const auto make_shard = [&](const char* name, size_t bytes, uint8_t seed) {
            std::string s(bytes, '\0');
            for (size_t i = 0; i < s.size(); ++i) s[i] = (char) (seed + i * 13);
            std::ofstream(td / name, std::ios::binary).write(s.data(), (std::streamsize) s.size());
            return s;
        };
        const auto fnv = [](const std::string& s, size_t n) {
            uint64_t h = 1469598103934665603ull;
            for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t) s[i]) * 1099511628211ull;
            return h;
        };
        // the converter's vector (tools/convert/test_convert_qwen4exp_gguf.py): both sides must hash a header alike
        check(fnv("a", 1) == 4953267810257967366ull, "the header hash matches the converter's");
        const std::string s0 = make_shard("s0.gguf", 4096, 1), s1 = make_shard("s1.gguf", 8192, 77);
        const auto meta_for = [&](const std::string& shard0_path_raw, uint64_t s0_bytes, uint64_t s0_fnv) {
            // the path goes into a JSON string: a Windows path carries backslashes, which JSON needs escaped
            std::string shard0_path;
            for (const char c : shard0_path_raw) {
                if (c == '\\' || c == '"') shard0_path += '\\';
                shard0_path += c;
            }
            return std::string(R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen4exp","qwen4exp.block_count":2},)") +
                   R"("tensors":{"a.weight":{"type_id":0,"shape":[25],"bytes":100,"offset":128,"shard":1},)" +
                   R"("b.weight":{"type_id":8,"shape":[32,2],"bytes":68,"offset":256,"shard":0}},)" +
                   R"("external":{"kind":"gguf","format":1,"shards":[{"path":")" + shard0_path + R"(","bytes":)" +
                   std::to_string(s0_bytes) + R"(,"header_bytes":64,"header_fnv1a64":)" + std::to_string(s0_fnv) +
                   R"(},{"path":"s1.gguf","bytes":8192,"header_bytes":64,"header_fnv1a64":)" + std::to_string(fnv(s1, 64)) + R"(}],)" +
                   // one layer, gate/up/down of 2 experts, 3 equal slices of 68 B each
                   R"("experts":{"n_expert":2,"layers":{"0":[[0,1024,136,8],[1,2048,136,8],[1,4096,136,8]]}}}})";
        };
        const std::string good_meta = meta_for("s0.gguf", 4096, fnv(s0, 64));
        const auto try_open = [&](const std::string& meta_text, const char* file, ModelFile& out, bool with_gguf = false) {
            std::string e;
            std::vector<Sec> secs{{"meta", meta_text}};
            if (with_gguf) secs.push_back({"gguf", std::string(16, 'x')});
            const std::string p = write_model(td / file, secs);
            if (!out.open(p, e) || !out.load_meta(e)) return "open: " + e;
            return out.register_gguf_view(e) ? std::string() : e;
        };
        ModelFile tm;
        const std::string why = try_open(good_meta, "thin.basalt", tm);
        check(why.empty(), "a thin pack registers: " + why);
        check(tm.is_thin() && !m.is_thin(), "is_thin tells a thin pack from one with a gguf section");
        const std::vector<std::string> paths = tm.gguf_paths();
        check(paths.size() == 2 && paths[0] == (td / "s0.gguf").string() && paths[1] == (td / "s1.gguf").string(),
              "the shards resolve beside the pack, in order");
        check(m.gguf_paths() == std::vector<std::string>{path}, "a pack with its own gguf section reads itself");
        {
            const basalt::GgufModel g(paths);
            size_t shard = 9;
            const basalt::TensorInfo* a = g.find("a.weight", &shard);
            check(a && shard == 1 && g.shard(1).data_start() + a->offset == 128 && g.shard(1).tensor_data(*a)[0] == (uint8_t) s1[128],
                  "a tensor is at its absolute offset of its own shard, and its bytes are that file's");
            const basalt::TensorInfo* b = g.find("b.weight", &shard);
            check(b && shard == 0 && b->type == 8 && g.shard(0).tensor_data(*b)[0] == (uint8_t) s0[256], "a tensor of shard 0");
            const basalt::MetaValue* bc = g.meta().get("qwen4exp.block_count");
            check(bc && bc->u == 2, "the metadata is the pack's (shard 0's view)");
            const basalt::MetaValue *no = g.shard(1).get("split.no"), *count = g.shard(1).get("split.count"),
                                    *total = g.shard(0).get("split.tensors.count");
            check(no && no->u == 1 && count && count->u == 2 && total && total->u == 2 &&
                      g.shard(1).get("general.architecture") == nullptr,
                  "each view declares its place in the split, as the native loaders check it");
            check(g.find("blk.1.nextn.eh_proj.weight") == nullptr, "a tensor the converter left out is not in the view");
        }
        const ExpertGather& eg = tm.expert_gather();
        check(eg.n_expert == 2 && eg.layers.size() == 1 && eg.layers[0][1].path == paths[1] && eg.layers[0][1].off == 2048 &&
                  eg.layers[0][2].bytes == 136 && eg.layers[0][0].type == 8,
              "the experts' places are read");
        ModelSources ts;
        model_sources(tm, ts);
        check(ts.experts.empty() && !ts.experts_gather.empty(), "model_sources: no experts section, a gather");

        // the gather's reads against a layout: [gate | up | down] of an expert at the layout's own offsets
        {
            basalt::kernels::cpu::ExpertLayout lay;
            lay.n_layers = 1;
            lay.n_expert = 2;
            lay.fmt.resize(1);
            lay.fmt[0].gu_type = lay.fmt[0].up_type = lay.fmt[0].d_type = 8;
            lay.offset = {0};
            lay.bytes = {204};
            lay.max_blob = 204;
            lay.total = 408;
            std::vector<ExpertGatherCopy> c;
            std::string ge;
            check(plan_expert_gather(eg, lay, c, ge) && c.size() == 6, "plan_expert_gather: 2 experts x 3 roles: " + ge);
            check(c.size() == 6 && *c[0].path == paths[0] && c[0].src == 1024 && c[0].dst == 0 && c[0].bytes == 68 &&
                      *c[1].path == paths[1] && c[1].src == 2048 && c[1].dst == 68 &&
                      c[2].src == 4096 && c[2].dst == 136 && c[3].src == 1024 + 68 && c[3].dst == 204 &&
                      c[5].src == 4096 + 68 && c[5].dst == 204 + 136 && c[5].path == &eg.layers[0][2].path,
                  "each expert's slices land in gate, up, down order at blob_offset, from expert e's slice of each tensor");
            ExpertGather wrong = eg;
            wrong.layers[0][1].type = 12;
            check(!plan_expert_gather(wrong, lay, c, ge) && ge.find("layer 0") != std::string::npos && ge.find("type") != std::string::npos,
                  "a tensor of another type than the layout's is refused: " + ge);
            wrong = eg;
            wrong.layers[0][2].bytes = 137;
            check(!plan_expert_gather(wrong, lay, c, ge) && ge.find("equal slices") != std::string::npos,
                  "a tensor that is not n_expert equal slices is refused: " + ge);
            wrong = eg;
            wrong.layers[0][0].bytes = 142;
            check(!plan_expert_gather(wrong, lay, c, ge) && ge.find("blob") != std::string::npos,
                  "slices that do not add up to the layout's blob are refused: " + ge);
            lay.n_expert = 4;
            check(!plan_expert_gather(eg, lay, c, ge), "a gather for another expert count is refused: " + ge);
            lay.n_expert = 2;
            lay.expert_bytes = {{102, 102}};
            check(!plan_expert_gather(eg, lay, c, ge) && ge.find("per-expert") != std::string::npos,
                  "a layout with per-expert sizes (v8) is refused: " + ge);
        }

        // refusals name the file and the numbers
        {
            ModelFile r1;
            const std::string e1 = try_open(meta_for("s0.gguf", 4095, fnv(s0, 64)), "r1.basalt", r1);
            check(e1.find("is 4096 B") != std::string::npos && e1.find("4095") != std::string::npos && e1.find("s0.gguf") != std::string::npos,
                  "a shard of another size is refused with both sizes: " + e1);
            ModelFile r2;
            const std::string e2 = try_open(meta_for("s0.gguf", 4096, fnv(s0, 64) + 1), "r2.basalt", r2);
            check(e2.find("header") != std::string::npos && e2.find("s0.gguf") != std::string::npos,
                  "a shard whose header differs is refused: " + e2);
            ModelFile r3;
            const std::string e3 = try_open(meta_for("gone.gguf", 4096, fnv(s0, 64)), "r3.basalt", r3);
            check(e3.find("gone.gguf") != std::string::npos && e3.find("cannot be opened") != std::string::npos,
                  "a missing shard is refused, not searched for: " + e3);
            ModelFile r4;
            const std::string e4 = try_open(good_meta, "r4.basalt", r4, true);
            check(e4.find("also a gguf section") != std::string::npos, "meta.external with a gguf section is refused: " + e4);
            // an absolute path is taken as given
            ModelFile r5;
            const std::string e5 = try_open(meta_for((td / "s0.gguf").string(), 4096, fnv(s0, 64)), "r5.basalt", r5);
            check(e5.empty() && r5.gguf_paths()[0] == (td / "s0.gguf").string(), "an absolute shard path is used as given: " + e5);
        }

        // a dense model's thin pack (format 3): one view under the pack's path, a tensor with a shard read from the source
        {
            const std::string mixed =
                R"({"format":"basalt","gguf_kv":{"general.architecture":"qwen35"},"tensors":{)"
                R"("a.weight":{"type":"F32","type_id":0,"shape":[25],"bytes":100,"offset":128,"shard":1},)"
                R"("b.weight":{"type":"F32","type_id":0,"shape":[5,2],"bytes":40,"offset":0}},)"
                R"("external":{"kind":"gguf","format":3,"shards":[{"path":"s0.gguf","bytes":4096,"header_bytes":64,"header_fnv1a64":)" +
                std::to_string(fnv(s0, 64)) + R"(},{"path":"s1.gguf","bytes":8192,"header_bytes":64,"header_fnv1a64":)" +
                std::to_string(fnv(s1, 64)) + "}]}}";
            const std::string own(40, 'o');
            const std::string p = write_model(td / "mixed.basalt", {{"meta", mixed}, {"gguf", own}});
            ModelFile mm;
            std::string e;
            const bool ok = mm.open(p, e) && mm.load_meta(e) && mm.register_gguf_view(e);
            check(ok, "a dense thin pack registers: " + e);
            if (ok) {
                check(mm.is_thin() && mm.gguf_paths() == std::vector<std::string>{p}, "its one view is under the pack's path");
                const basalt::GgufFile g(p);
                const basalt::TensorInfo *a = g.find("a.weight"), *b = g.find("b.weight");
                check(a && g.file_of(*a) == (td / "s1.gguf").string() && g.data_start() + a->offset == 128 &&
                          g.tensor_data(*a)[0] == (uint8_t) s1[128],
                      "a tensor with a shard is read from the source GGUF");
                check(b && g.file_of(*b) == p && g.tensor_data(*b)[0] == (uint8_t) 'o', "one without is read from the pack");
            }
            std::string past = mixed;
            past.replace(past.find("\"offset\":128,"), 13, "\"offset\":8100,");
            const std::string pp = write_model(td / "mixed_past.basalt", {{"meta", past}, {"gguf", own}});
            ModelFile pm3;
            std::string pe;
            check(pm3.open(pp, pe) && pm3.load_meta(pe) && !pm3.register_gguf_view(pe) && pe.find("a.weight") != std::string::npos,
                  "a tensor past the end of its source is refused: " + pe);
        }
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
