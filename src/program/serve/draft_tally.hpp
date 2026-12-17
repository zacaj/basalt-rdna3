// src/program/serve/draft_tally.hpp - one request's draft figures for its DONE: the drafts each verify round carried
// (min, max, rounds, sum) and, per draft position, how many were tested and how many accepted.  Counted from the
// windows' own offered/accepted counts (decode_loop.hpp); written as the DRAFTS line just before DONE.
//
//   DRAFTS <rounds> <min> <max> <sum> <accepted>/<tested>,...
//       one entry per draft position (1, 2, ...) up to the last one tested; "-" when no round drafted.
//       A round is a window that offered at least one draft.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::program::serve {

struct DraftTally {
    static constexpr int kPositions = 16;
    int64_t rounds = 0;
    int64_t depth_min = 0, depth_max = 0, depth_sum = 0;
    int64_t tested[kPositions] = {}, accepted[kPositions] = {};
    int positions = 0;   ///< draft positions tested so far

    /// One verify window: `offered` drafts, the first `accepted` of them kept.
    void add(int64_t offered, int64_t accepted_n) {
        if (offered <= 0) return;
        if (rounds == 0) depth_min = depth_max = offered;
        depth_min = std::min(depth_min, offered);
        depth_max = std::max(depth_max, offered);
        depth_sum += offered;
        ++rounds;
        for (int64_t j = 0; j < std::min<int64_t>(offered, kPositions); ++j) ++tested[j];
        for (int64_t j = 0; j < std::min<int64_t>(accepted_n, kPositions); ++j) ++accepted[j];
        positions = std::max<int>(positions, (int) std::min<int64_t>(offered, kPositions));
    }

    /// The DRAFTS line (no newline).
    std::string line() const {
        if (rounds == 0) return "DRAFTS 0 0 0 0 -";
        std::string s = "DRAFTS " + std::to_string(rounds) + " " + std::to_string(depth_min) + " " +
                        std::to_string(depth_max) + " " + std::to_string(depth_sum) + " ";
        for (int j = 0; j < positions; ++j) {
            if (j) s += ',';
            s += std::to_string(accepted[j]) + "/" + std::to_string(tested[j]);
        }
        return s;
    }
};

}  // namespace basalt::program::serve
