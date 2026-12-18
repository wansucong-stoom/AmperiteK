#pragma once

#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::spec {

inline constexpr int kCopyWindow = 8;
inline constexpr int kCopyLookahead = 2 * kCopyWindow;

// The next policy observation happens after drafting. Only shorten the chain if every
// possible neural window would yield to the same full lookup after that observation.
inline int32_t copy_hint(const DraftPolicy& policy, int previous_match, const int32_t* span, int count,
                         int match, const std::vector<int64_t>& eos) {
    if (count != kCopyLookahead || match < 3 * kCopyWindow) return -1;
    for (int i = 0; i < count; ++i)
        if (span[i] < 0 || std::find(eos.begin(), eos.end(), span[i]) != eos.end()) return -1;
    auto next = policy;
    next.observe(true, kCopyWindow, kCopyWindow - 1, previous_match, 0.0);
    for (int t = 1; t <= kCopyWindow; ++t) {
        const auto pick = next.choose(t, kCopyWindow - 1, match);
        if (!pick.lookup || pick.t != kCopyWindow) return -1;
    }
    return span[0];
}

// Only the synchronous draft call on this thread may consume the hint.
class CopyHintScope {
public:
    explicit CopyHintScope(int32_t token) : previous_(current_) { current_ = token; }
    ~CopyHintScope() { current_ = previous_; }
    CopyHintScope(const CopyHintScope&) = delete;
    CopyHintScope& operator=(const CopyHintScope&) = delete;
    static int32_t token() { return current_; }

private:
    inline static thread_local int32_t current_ = -1;
    int32_t previous_;
};

}  // namespace basalt::spec
