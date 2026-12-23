// include/basalt/kernels/fastpath.hpp - visibility into the paths that decline a fast kernel and run a slower one.
//
// A decline is a legitimate fallback (the slower path is correct, sometimes the only one for the geometry or the KV
// form), so this warns rather than errors.  By default it warns at most once per (what, why) pair per process - a
// server runs these checks inside captures and long sessions, and a log line per call is noise.  The env knob:
//   BASALT_FASTPATH_WARN=0   off
//   BASALT_FASTPATH_WARN=1   once per (what, why) per process (the default)
//   BASALT_FASTPATH_WARN=2   every decline
// Call sites pass a kernel or path name and the reason the fast path declined, e.g.
//   fastpath_declined("qsa_prompt_attn_union", "12 heads per KV head, the kernel is built for 8").
#pragma once

#include "basalt/log.hpp"

#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

namespace basalt {

/// The BASALT_FASTPATH_WARN level: 0 off, 1 once per (what, why) per process (default), 2 every decline.
inline int fastpath_warn_level() {
    static const int lvl = [] {
        const char* e = std::getenv("BASALT_FASTPATH_WARN");
        if (e == nullptr || e[0] == '\0') return 1;
        int v = std::atoi(e);
        return v < 0 ? 0 : (v > 2 ? 2 : v);
    }();
    return lvl;
}

/// Records that the fast path `what` declined (`why`) and the caller fell back to its next path (often slower, but not always: e.g. a
/// declined qsa_prompt_attn_union lands on the native prompt kernel, which is not slower).
inline void fastpath_declined(const char* what, const char* why) {
    const int lvl = fastpath_warn_level();
    if (lvl <= 0) return;
    if (lvl == 1) {
        static std::mutex m;
        static std::vector<std::string> seen;
        const std::string key = std::string(what) + std::string("|") + why;
        std::lock_guard<std::mutex> g(m);
        for (const std::string& s : seen)
            if (s == key) return;
        seen.push_back(key);
    }
    basalt::log::warn("basalt", "%s declined (%s): the next path runs", what, why);
}

}  // namespace basalt