#pragma once

#include "basalt/core/model_file.hpp"

namespace basalt::models::qwen4exp {

// Match the full section table, including the source digests. Same dimensions alone are insufficient.
inline bool lora_head_range(const core::ModelFile& base, const std::string& path, int64_t cols, int64_t rows,
                            core::FileRange& range, std::string& err) {
    core::ModelFile adapter;
    if (!adapter.open(path, err)) return false;
    const auto source = adapter.range("amperitek/base.v1");
    const auto head = adapter.range("output.weight");
    const auto meta = adapter.range("meta");
    if (adapter.sections().size() != 3 || source.bytes != core::kHeaderBytes || head.empty() || meta.empty() ||
        meta.bytes > core::kHeaderBytes || source.offset + source.bytes > head.offset ||
        head.offset + head.bytes > meta.offset) {
        err = "invalid AmperiteK adapter: " + path;
        return false;
    }
    if (!adapter.load_meta(err)) return false;
    const auto* format = adapter.meta().get("format");
    const auto* type = adapter.meta().get("type");
    const auto* shape = adapter.meta().get("shape");
    if (!format || format->s != "amperitek.lora-head.v1" || !type || type->s != "Q8_0" ||
        !shape || !shape->is_array() || shape->count != 2 ||
        shape->items[0].type != core::Json::Type::Int || shape->items[0].i64() != cols ||
        shape->items[1].type != core::Json::Type::Int || shape->items[1].i64() != rows) {
        err = "incompatible LoRA head format or dimensions";
        return false;
    }
    std::vector<uint8_t> expected, actual;
    if (!core::read_range(source, expected, err) ||
        !core::read_range(core::FileRange(base.path(), 0, core::kHeaderBytes), actual, err)) return false;
    if (expected != actual) {
        err = "LoRA head was compiled for a different base pack";
        return false;
    }
    range = head;
    return true;
}

}  // namespace basalt::models::qwen4exp
