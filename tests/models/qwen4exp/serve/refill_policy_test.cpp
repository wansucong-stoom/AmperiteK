#include "models/qwen4exp/serve/refill_policy.hpp"

#include <cstdio>

int main() {
    using P = basalt::models::qwen4exp::serve::RefillPolicy;
    constexpr uint64_t mib = 1ull << 20;
    int checks = 0, failed = 0;
    auto check = [&](bool ok) {
        ++checks;
        if (!ok) ++failed;
    };
    check(!P::room(0, 0, 1));
    check(!P::room(1023, 1024, 1));
    check(!P::room(1024, 1024, 1));
    check(!P::room(2048, 1024, 0));
    check(!P::room(2048, 1024, -1));
    check(P::room(2048, 1024, 512));
    check(!P::room(2047, 1024, 512));
    check(P::room(UINT64_MAX, 1, INT64_MAX));
    check(!P::room(UINT64_MAX, 2, INT64_MAX));
    check(!P::eligible(0, 0));
    check(!P::eligible(256 * mib - 1, 256 * mib));
    check(!P::eligible(1024 * mib, 1024 * mib - 1));
    check(P::eligible(256 * mib, 512 * mib));
    check(!P::eligible(256 * mib, 512 * mib + 1));
    check(!P::slow(1024 * mib, 0, 100));
    check(!P::slow(512 * mib, 512 * mib, 100000));
    check(!P::slow(256 * mib, 128 * mib + 1, 100000));
    check(P::slow(256 * mib, 128 * mib, 100000));
    check(P::readers(1024 * mib, 5, 8) == 0);
    check(P::readers(1024 * mib, 32, 5) == 0);
    check(P::readers(1024 * mib, 9, 8) == 6);
    check(P::readers(1024 * mib, 32, 7) == 6);
    check(P::readers(1024 * mib - 1, 32, 8) == 6);
    check(P::readers(1024 * mib, 32, 8) == 8);
    for (uint64_t sent = 1; sent <= 256 * mib; sent += 16381) {
        const auto us = int64_t(sent / 10000);
        check(!P::slow(1024 * mib, sent, us));
        check(P::slow(1024 * mib, sent, us + 1));
    }
    std::printf("refill policy: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}
