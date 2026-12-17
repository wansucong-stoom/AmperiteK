#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;

    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(res_, input.res) && same(profile_, input.profile) && same(peer_, input.peer) &&
               same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));
        const size_t n = input.usage.size();
        if (!n || (base == 0 && cap == 0 && saturation == 0)) return saturation == 0;
        // Compact both queues into opposite ends. Only the selected pairs need layer coordinates.
        entries_.resize(n);
        once_.resize(n);
        size_t nc = 0, nv = 0, no = 0;
        for (size_t i = 0; i < n; ++i) {
            if (input.reserved(i)) continue;
            const bool resident = input.res[i] >= 0;
            const bool peer = !resident && input.on_peer(i);
            const float u = input.usage[i];
            const float score = peer ? u - kPromoteMargin : u;
            const Entry e = entry(score, input.profile[i], (uint32_t) i);
            entries_[resident ? n - 1 - nv : nc] = e;
            nc += !resident & (u >= 1.5f);
            nv += resident;
            if (!resident & !peer & (u >= once_bar) & (u < 1.5f)) once_[no++] = e;
        }

        auto cand = std::span(entries_).first(nc);
        auto vict = std::span(entries_).last(nv);
        const size_t pairs = std::min({nc, nv, std::max(cap, saturation)});
        const size_t vict_needed = no == 0 ? pairs : std::min(nv, std::max(pairs, base));
        sort_prefix<false>(cand, pairs);
        sort_prefix<true>(vict, vict_needed);
        const auto emit = [&](const Entry& c, const Entry& v) {
            const auto width = (uint32_t) input.experts;
            swaps.push_back({c.usage - v.usage, (int32_t) (c.id / width), (int32_t) (c.id % width),
                             (int32_t) (v.id % width), (int32_t) (v.id / width)});
        };
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand[ranked];
            const Entry& v = vict[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) emit(c, v);
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, no, vict_needed - first});
            sort_prefix<false>(std::span(once_).first(no), room);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                emit(c, v);
            }
        }
        return ranked >= saturation;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps) {
        swaps.clear();
        swaps.reserve(input.usage.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * input.experts;
            float margin = kPromoteMargin;
            if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    all += input.usage[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += input.usage[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (u >= 2.0f) layer_cand_.emplace_back(input.on_peer(i) ? u - margin : u, e);
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + 1.5f) break;
                swaps.push_back({c.first - v.first, l, c.second, v.second, l});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

private:
    struct Entry { uint64_t key; uint32_t id; float usage; };
    std::vector<Entry> entries_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;

    // Descending finite usage (including negative peer scores), then ascending signed profile rank and flat ID.
    static Entry entry(float usage, int32_t rank, uint32_t id) {
        const uint32_t bits = std::bit_cast<uint32_t>(usage == 0.0f ? 0.0f : usage);
        const uint32_t desc = bits ^ (bits >> 31 ? 0u : 0x7fffffffu);
        return {((uint64_t) desc << 32) | ((uint32_t) rank ^ 0x80000000u), id, usage};
    }
    static bool better(const Entry& a, const Entry& b) {
        return a.key != b.key ? a.key < b.key : a.id < b.id;
    }
    template <bool reverse>
    static void sort_prefix(std::span<Entry> entries, size_t n) {
        if (n == 0) return;
        const auto compare = [](const Entry& a, const Entry& b) { return reverse ? better(b, a) : better(a, b); };
        // Discard whole score buckets before partitioning. Keep all ties in the boundary bucket.
        if (entries.size() > 4 * n && entries.size() >= 512) {
            const auto bucket = [](const Entry& e) {
                const uint64_t key = reverse ? ~e.key : e.key;
                return key >> 55;
            };
            size_t counts[512]{};
            for (const Entry& e : entries) ++counts[bucket(e)];
            size_t cutoff = 0, kept = counts[0];
            while (kept < n) kept += counts[++cutoff];
            if (kept < entries.size()) {
                size_t out = 0;
                for (const Entry e : entries) {
                    entries[out] = e;
                    out += bucket(e) <= cutoff;
                }
                entries = entries.first(out);
            }
        }
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }
};

}  // namespace basalt::models::qwen4exp::serve
