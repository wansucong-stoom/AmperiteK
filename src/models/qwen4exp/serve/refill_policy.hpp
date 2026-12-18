#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

struct RefillPolicy {
    static constexpr size_t sample = 32;
    static constexpr uint64_t minimum = 256ull << 20;
    static constexpr uint64_t rate = 10000;   // bytes per microsecond

    // Allow for the outgoing and incoming KV working sets above the RAM floor.
    static bool room(uint64_t available, uint64_t floor, int64_t kv) {
        return kv > 0 && available > floor && uint64_t(kv) <= (available - floor) / 2;
    }
    static bool eligible(uint64_t mapped, uint64_t total) {
        return mapped >= minimum && mapped <= total && mapped >= total - mapped;
    }
    static bool slow(uint64_t mapped, uint64_t sent, int64_t us) {
        return sent && sent < mapped && mapped - sent >= minimum / 2 && us > 0 && uint64_t(us) > sent / rate;
    }
    static int readers(uint64_t mapped, size_t capacity, size_t threads) {
        if (capacity < 6 || threads < 6) return 0;
        return mapped >= (1ull << 30) && capacity >= 32 && threads >= 8 ? 8 : 6;
    }
};

}  // namespace basalt::models::qwen4exp::serve
