"""Patch pinned llama.cpp (165d8a2fefaffe02335ca2c98a225c6b1158b04a) for Track 2 CUDA device-buffered route tracing
and optional diagnostic full-256 router score capture (zero graph overhead when disabled)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

PUBLIC_HEADER = r"""#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

struct substrate_i4_route_record {
    int32_t  seq_id;
    int32_t  pos;
    int32_t  batch_len;
    int32_t  tok_off;
    uint64_t mono_ns;
    uint8_t  experts[43][6];
};

struct substrate_i4_trace_stats {
    bool     enabled;
    bool     scores_enabled;
    int32_t  n_layers;
    int32_t  top_k;
    int64_t  max_slots;
    int64_t  pending_positions;
    uint64_t total_flushed_positions;
    uint64_t dropped_positions;
    uint64_t invalid_layer_rows;
    uint64_t d2h_batches;
    uint64_t d2h_bytes;
    uint64_t device_buffer_bytes;
    const char * device_buffer_name;
};

void   substrate_i4_trace_set_enabled(bool enabled);
bool   substrate_i4_trace_get_enabled(void);
void   substrate_i4_scores_set_enabled(bool enabled);
bool   substrate_i4_scores_get_enabled(void);
void   substrate_i4_trace_clear_pending(void);
void   substrate_i4_trace_reset_counters(void);
void   substrate_i4_trace_get_stats(struct substrate_i4_trace_stats * out);
size_t substrate_i4_trace_pending_count(void);
bool substrate_i4_trace_key(size_t index, int32_t *seq, int32_t *pos);
bool substrate_i4_trace_peek(size_t first, size_t count, uint8_t *ids);
size_t substrate_i4_trace_drain(struct substrate_i4_route_record * out_records, size_t max_records);
// Copies [n_positions, 40, 256] float32 learned-layer (L3..L42) selection scores for slots [0..n_positions-1].
bool   substrate_i4_scores_copy(float * out_f32, size_t n_positions);

#ifdef __cplusplus
}
#endif
"""

INTERNAL_HEADER = r"""#pragma once
#include "substrate-i4-gpu.h"
#include "llama-graph.h"
#include "ggml-backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace substrate_i4_gpu {

struct RouteSlotMeta {
    int64_t  slot;
    int32_t  seq_id;
    int32_t  pos;
    int32_t  batch_len;
    int32_t  tok_off;
    uint64_t mono_ns;
};

class GpuRouteTracer {
public:
    static constexpr int64_t kMaxSlots = 65536;
    static constexpr int64_t kMaxScoreSlots = 1024;
    static constexpr int32_t kExpectedLayers = 43;
    static constexpr int32_t kLearnedLayers = 40;
    static constexpr int32_t kNumExperts = 256;
    static constexpr int32_t kExpectedTopK = 6;

    std::mutex mu;
    bool enabled = false;
    bool scores_enabled = false;
    uint64_t epoch = 1;
    int32_t n_layers = kExpectedLayers;
    int32_t top_k = kExpectedTopK;

    ggml_context * ctx_dev = nullptr;
    ggml_backend_buffer_t buf_dev = nullptr;
    ggml_tensor * route_dev = nullptr;
    std::string buf_name = "unallocated";

    ggml_context * ctx_scores_dev = nullptr;
    ggml_backend_buffer_t buf_scores_dev = nullptr;
    ggml_tensor * scores_dev = nullptr;

    int64_t write_cursor = 0;
    uint64_t total_flushed_positions = 0;
    uint64_t dropped_positions = 0;
    uint64_t invalid_layer_rows = 0;
    uint64_t d2h_batches = 0;
    uint64_t d2h_bytes = 0;

    std::vector<RouteSlotMeta> pending_meta;
    std::vector<float> host_staging;

    ~GpuRouteTracer() {
        if (buf_scores_dev) {
            ggml_backend_buffer_free(buf_scores_dev);
            buf_scores_dev = nullptr;
        }
        if (ctx_scores_dev) {
            ggml_free(ctx_scores_dev);
            ctx_scores_dev = nullptr;
        }
        if (buf_dev) {
            ggml_backend_buffer_free(buf_dev);
            buf_dev = nullptr;
        }
        if (ctx_dev) {
            ggml_free(ctx_dev);
            ctx_dev = nullptr;
        }
    }

    void ensure_allocated_locked(ggml_backend_dev_t dev, int32_t nl, int32_t k) {
        if (route_dev == nullptr) {
            n_layers = nl;
            top_k = k;
            ggml_init_params p = {
                /*.mem_size   =*/ ggml_tensor_overhead() * 4,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx_dev = ggml_init(p);
            route_dev = ggml_new_tensor_2d(ctx_dev, GGML_TYPE_F32, (int64_t)(nl * k), kMaxSlots + 1);
            ggml_set_name(route_dev, "substrate_route_dev");
            ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
            buf_dev = ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft);
            GGML_ASSERT(buf_dev != nullptr && "failed to allocate GPU route trace buffer");
            buf_name = ggml_backend_buffer_name(buf_dev);
            pending_meta.reserve((size_t)kMaxSlots);
        }
        if (scores_enabled && scores_dev == nullptr) {
            ggml_init_params ps = {
                /*.mem_size   =*/ ggml_tensor_overhead() * 4,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx_scores_dev = ggml_init(ps);
            scores_dev = ggml_new_tensor_2d(
                ctx_scores_dev,
                GGML_TYPE_F32,
                (int64_t)(kLearnedLayers * kNumExperts),
                kMaxScoreSlots + 1);
            ggml_set_name(scores_dev, "substrate_scores_dev");
            ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
            buf_scores_dev = ggml_backend_alloc_ctx_tensors_from_buft(ctx_scores_dev, buft);
            GGML_ASSERT(buf_scores_dev != nullptr && "failed to allocate GPU router scores buffer");
        }
    }

    void set_enabled(bool en) {
        std::lock_guard<std::mutex> g(mu);
        if (enabled != en) {
            enabled = en;
            ++epoch;
        }
    }

    bool get_enabled() {
        std::lock_guard<std::mutex> g(mu);
        return enabled;
    }

    void set_scores_enabled(bool en) {
        std::lock_guard<std::mutex> g(mu);
        if (scores_enabled != en) {
            scores_enabled = en;
            ++epoch;
        }
    }

    bool get_scores_enabled() {
        std::lock_guard<std::mutex> g(mu);
        return scores_enabled;
    }

    void clear_pending() {
        std::lock_guard<std::mutex> g(mu);
        pending_meta.clear();
        write_cursor = 0;
    }

    void reset_counters() {
        std::lock_guard<std::mutex> g(mu);
        pending_meta.clear();
        write_cursor = 0;
        total_flushed_positions = 0;
        dropped_positions = 0;
        invalid_layer_rows = 0;
        d2h_batches = 0;
        d2h_bytes = 0;
    }

    size_t pending_count() {
        std::lock_guard<std::mutex> g(mu);
        return pending_meta.size();
    }

    void get_stats(substrate_i4_trace_stats * out) {
        std::lock_guard<std::mutex> g(mu);
        out->enabled = enabled;
        out->scores_enabled = scores_enabled;
        out->n_layers = n_layers;
        out->top_k = top_k;
        out->max_slots = kMaxSlots;
        out->pending_positions = (int64_t)pending_meta.size();
        out->total_flushed_positions = total_flushed_positions;
        out->dropped_positions = dropped_positions;
        out->invalid_layer_rows = invalid_layer_rows;
        out->d2h_batches = d2h_batches;
        out->d2h_bytes = d2h_bytes;
        out->device_buffer_bytes = buf_dev ? (uint64_t)ggml_backend_buffer_get_size(buf_dev) : 0ULL;
        out->device_buffer_name = buf_name.c_str();
    }

    bool copy_scores(float * out_f32, size_t n_positions) {
        std::lock_guard<std::mutex> g(mu);
        if (scores_dev == nullptr || n_positions == 0 || n_positions > (size_t)kMaxScoreSlots) {
            return false;
        }
        const size_t row_bytes = (size_t)(kLearnedLayers * kNumExperts) * sizeof(float);
        ggml_backend_tensor_get(scores_dev, out_f32, 0, n_positions * row_bytes);
        return true;
    }

    size_t drain(substrate_i4_route_record * out_records, size_t max_records) {
        std::lock_guard<std::mutex> g(mu);
        const size_t n = std::min(pending_meta.size(), max_records);
        if (n == 0 || route_dev == nullptr) {
            return 0;
        }

        const size_t row_floats = (size_t)(n_layers * top_k);
        const size_t row_bytes = row_floats * sizeof(float);
        host_staging.resize(n * row_floats);

        const int64_t s0 = pending_meta[0].slot;
        const int64_t first_span = std::min<int64_t>((int64_t)n, kMaxSlots - s0);
        const int64_t second_span = (int64_t)n - first_span;

        ggml_backend_tensor_get(
            route_dev,
            host_staging.data(),
            (size_t)s0 * row_bytes,
            (size_t)first_span * row_bytes);
        ++d2h_batches;
        d2h_bytes += (uint64_t)((size_t)first_span * row_bytes);

        if (second_span > 0) {
            ggml_backend_tensor_get(
                route_dev,
                host_staging.data() + (size_t)first_span * row_floats,
                0,
                (size_t)second_span * row_bytes);
            ++d2h_batches;
            d2h_bytes += (uint64_t)((size_t)second_span * row_bytes);
        }

        for (size_t p = 0; p < n; ++p) {
            const RouteSlotMeta & m = pending_meta[p];
            GGML_ASSERT(m.slot == (s0 + (int64_t)p) % kMaxSlots);
            substrate_i4_route_record & rec = out_records[p];
            rec.seq_id = m.seq_id;
            rec.pos = m.pos;
            rec.batch_len = m.batch_len;
            rec.tok_off = m.tok_off;
            rec.mono_ns = m.mono_ns;

            const float * row = host_staging.data() + p * row_floats;
            for (int32_t il = 0; il < n_layers && il < kExpectedLayers; ++il) {
                uint64_t seen[4] = {0, 0, 0, 0};
                bool row_ok = true;
                for (int32_t j = 0; j < top_k && j < kExpectedTopK; ++j) {
                    const float vf = row[il * top_k + j];
                    const int32_t eid = (int32_t)vf;
                    if ((float)eid != vf || eid < 0 || eid >= 256) {
                        row_ok = false;
                        rec.experts[il][j] = 255;
                    } else {
                        const uint64_t bit = 1ULL << (eid & 63);
                        if (seen[eid >> 6] & bit) {
                            row_ok = false;
                        }
                        seen[eid >> 6] |= bit;
                        rec.experts[il][j] = (uint8_t)eid;
                    }
                }
                if (!row_ok) {
                    ++invalid_layer_rows;
                }
            }
        }

        total_flushed_positions += n;
        pending_meta.erase(pending_meta.begin(), pending_meta.begin() + (std::ptrdiff_t)n);
        if (pending_meta.empty()) {
            write_cursor = 0;
        }
        return n;
    }
};

GpuRouteTracer & tracer();

class RouteSlotsInput : public llm_graph_input_i {
public:
    RouteSlotsInput(bool en, bool sc_en, uint64_t ep)
        : built_enabled(en), built_scores_enabled(sc_en), built_epoch(ep) {}
    ~RouteSlotsInput() override = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (!built_enabled || idxs == nullptr || ubatch == nullptr) {
            return;
        }
        const int64_t nt = ubatch->n_tokens;
        GGML_ASSERT(nt == idxs->ne[0]);

        const uint64_t now_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();

        host_slots.resize((size_t)nt);
        if (built_scores_enabled && score_idxs != nullptr) {
            host_score_slots.resize((size_t)nt);
        }
        {
            auto & tr = tracer();
            std::lock_guard<std::mutex> g(tr.mu);
            for (int64_t i = 0; i < nt; ++i) {
                if (tr.pending_meta.size() < (size_t)GpuRouteTracer::kMaxSlots) {
                    const int64_t raw_idx = tr.write_cursor++;
                    const int64_t slot = raw_idx % GpuRouteTracer::kMaxSlots;
                    host_slots[(size_t)i] = slot;
                    if (built_scores_enabled && score_idxs != nullptr) {
                        host_score_slots[(size_t)i] = (raw_idx < GpuRouteTracer::kMaxScoreSlots)
                            ? raw_idx
                            : GpuRouteTracer::kMaxScoreSlots;
                    }
                    int32_t sid = 0;
                    if (ubatch->seq_id && ubatch->seq_id[i]) {
                        if (!ubatch->n_seq_id || ubatch->n_seq_id[i] > 0) {
                            sid = ubatch->seq_id[i][0];
                        }
                    }
                    const int32_t pos = ubatch->pos ? (int32_t)ubatch->pos[i] : (int32_t)i;
                    tr.pending_meta.push_back({slot, sid, pos, (int32_t)nt, (int32_t)i, now_ns});
                } else {
                    host_slots[(size_t)i] = GpuRouteTracer::kMaxSlots;
                    if (built_scores_enabled && score_idxs != nullptr) {
                        host_score_slots[(size_t)i] = GpuRouteTracer::kMaxScoreSlots;
                    }
                    ++tr.dropped_positions;
                }
            }
        }
        ggml_backend_tensor_set(idxs, host_slots.data(), 0, (size_t)nt * sizeof(int64_t));
        if (built_scores_enabled && score_idxs != nullptr) {
            ggml_backend_tensor_set(score_idxs, host_score_slots.data(), 0, (size_t)nt * sizeof(int64_t));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        auto & tr = tracer();
        std::lock_guard<std::mutex> g(tr.mu);
        if (tr.enabled != built_enabled || tr.scores_enabled != built_scores_enabled || tr.epoch != built_epoch) {
            return false;
        }
        if (!built_enabled) {
            return true;
        }
        return idxs != nullptr && idxs->ne[0] == params.ubatch.n_tokens;
    }

    ggml_tensor * idxs = nullptr;
    ggml_tensor * score_idxs = nullptr;
    bool built_enabled = false;
    bool built_scores_enabled = false;
    uint64_t built_epoch = 0;
    std::vector<int64_t> host_slots;
    std::vector<int64_t> host_score_slots;
};

} // namespace substrate_i4_gpu
"""

CPP_IMPL = r"""
namespace substrate_i4_gpu {
GpuRouteTracer & tracer() {
    static GpuRouteTracer inst;
    return inst;
}
} // namespace substrate_i4_gpu

void llm_graph_context::build_route_trace_dev() const {
    if (model.arch != LLM_ARCH_DEEPSEEK4) {
        return;
    }
    auto & tr = substrate_i4_gpu::tracer();
    bool en = false;
    bool sc_en = false;
    uint64_t ep = 0;
    ggml_tensor * rdev = nullptr;
    ggml_tensor * sdev = nullptr;
    int32_t k = 0;
    {
        std::lock_guard<std::mutex> g(tr.mu);
        en = tr.enabled;
        sc_en = tr.scores_enabled;
        ep = tr.epoch;
        if (en && n_layer > 0 && res->t_moe_topk[0] != nullptr) {
            k = (int32_t)res->t_moe_topk[0]->ne[0];
            tr.ensure_allocated_locked(model.dev_output(), (int32_t)n_layer, k);
            rdev = tr.route_dev;
            sdev = sc_en ? tr.scores_dev : nullptr;
        }
    }

    auto inp = std::make_unique<substrate_i4_gpu::RouteSlotsInput>(
        en && rdev != nullptr,
        en && sc_en && sdev != nullptr,
        ep);
    if (en && rdev != nullptr) {
        inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
        ggml_set_input(inp->idxs);
        for (int32_t il = 0; il < (int32_t)n_layer; ++il) {
            ggml_tensor * sel = res->t_moe_topk[(size_t)il];
            GGML_ASSERT(sel != nullptr && sel->ne[0] == k && sel->ne[1] == n_tokens && sel->ne[2] == 1 && sel->ne[3] == 1);
            ggml_tensor * src_f32 = ggml_cast(ctx0, sel, GGML_TYPE_F32);
            ggml_tensor * dst_view = ggml_view_2d(
                ctx0,
                rdev,
                k,
                rdev->ne[1],
                rdev->nb[1],
                (size_t)(il * k) * sizeof(float));
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst_view, src_f32, inp->idxs));
        }
        if (sc_en && sdev != nullptr && (int32_t)n_layer == 43) {
            inp->score_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
            ggml_set_input(inp->score_idxs);
            for (int32_t il = 3; il < 43; ++il) {
                ggml_tensor * sp = res->t_moe_scores[(size_t)il];
                GGML_ASSERT(sp != nullptr && sp->type == GGML_TYPE_F32 && sp->ne[0] == 256 && sp->ne[1] == n_tokens);
                ggml_tensor * s_view = ggml_view_2d(
                    ctx0,
                    sdev,
                    256,
                    sdev->ne[1],
                    sdev->nb[1],
                    (size_t)((il - 3) * 256) * sizeof(float));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, s_view, sp, inp->score_idxs));
            }
        }
    }
    res->add_input(std::move(inp));
}

extern "C" {

void substrate_i4_trace_set_enabled(bool enabled) {
    substrate_i4_gpu::tracer().set_enabled(enabled);
}

bool substrate_i4_trace_get_enabled(void) {
    return substrate_i4_gpu::tracer().get_enabled();
}

void substrate_i4_scores_set_enabled(bool enabled) {
    substrate_i4_gpu::tracer().set_scores_enabled(enabled);
}

bool substrate_i4_scores_get_enabled(void) {
    return substrate_i4_gpu::tracer().get_scores_enabled();
}

void substrate_i4_trace_clear_pending(void) {
    substrate_i4_gpu::tracer().clear_pending();
}

void substrate_i4_trace_reset_counters(void) {
    substrate_i4_gpu::tracer().reset_counters();
}

void substrate_i4_trace_get_stats(struct substrate_i4_trace_stats * out) {
    substrate_i4_gpu::tracer().get_stats(out);
}

size_t substrate_i4_trace_pending_count(void) {
    return substrate_i4_gpu::tracer().pending_count();
}

// Read a synchronized forward without consuming the authoritative route packets.
bool substrate_i4_trace_peek(size_t first, size_t count, uint8_t *ids) {
    auto &tr = substrate_i4_gpu::tracer();
    std::lock_guard<std::mutex> guard(tr.mu);
    if (!tr.route_dev || !count || first >= tr.pending_meta.size() ||
        count > tr.pending_meta.size()-first || tr.n_layers != 43 || tr.top_k != 6) return false;
    // Counters reset on every RPC and the daemon bounds the RPC to one ring.
    if (tr.pending_meta[first].slot != int64_t(first) ||
        tr.pending_meta[first+count-1].slot != int64_t(first+count-1)) return false;
    std::vector<float> host(count*43*6);
    ggml_backend_tensor_get(tr.route_dev,host.data(),first*43*6*sizeof(float),host.size()*sizeof(float));
    ++tr.d2h_batches;
    tr.d2h_bytes+=host.size()*sizeof(float);
    for (size_t i=0;i<host.size();++i) {
        if (!(host[i]>=0 && host[i]<256) || float(uint8_t(host[i]))!=host[i]) return false;
        ids[i]=uint8_t(host[i]);
    }
    return true;
}

bool substrate_i4_trace_key(size_t index, int32_t *seq, int32_t *pos) {
    auto &tr = substrate_i4_gpu::tracer();
    std::lock_guard<std::mutex> guard(tr.mu);
    if (index >= tr.pending_meta.size()) return false;
    const auto &r = tr.pending_meta[index];
    *seq = r.seq_id;
    *pos = r.pos;
    return true;
}

size_t substrate_i4_trace_drain(struct substrate_i4_route_record * out_records, size_t max_records) {
    return substrate_i4_gpu::tracer().drain(out_records, max_records);
}

bool substrate_i4_scores_copy(float * out_f32, size_t n_positions) {
    return substrate_i4_gpu::tracer().copy_scores(out_f32, n_positions);
}

} // extern "C"
"""

DAEMON_CMAKE = """set(TARGET i4-gpu-daemon)
add_executable(${TARGET} gpu_trace_daemon.cpp)
install(TARGETS ${TARGET} RUNTIME)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/vendor ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(${TARGET} PRIVATE llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
"""


def replace_once(path: Path, before: str, after: str) -> None:
    text = path.read_text(encoding="utf-8")
    count = text.count(before)
    if count != 1:
        raise ValueError(f"Expected 1 occurrence in {path}, found {count}: {before!r}")
    path.write_text(text.replace(before, after, 1), encoding="utf-8")


def patch_tree(root: Path, daemon_cpp: Path) -> None:
    inc = root / "include"
    src = root / "src"
    if not src.is_dir() or not inc.is_dir():
        raise FileNotFoundError(f"Not a llama.cpp source tree: {root}")

    pub_hdr = inc / "substrate-i4-gpu.h"
    int_hdr = src / "substrate-i4-gpu-routes.hpp"

    if not int_hdr.exists():
        pub_hdr.write_text(PUBLIC_HEADER, encoding="utf-8")
        int_hdr.write_text(INTERNAL_HEADER, encoding="utf-8")

        graph_h = src / "llama-graph.h"
        replace_once(
            graph_h,
            "    std::vector<ggml_tensor *> t_moe_ids;",
            "    std::vector<ggml_tensor *> t_moe_ids;\n"
            "    std::array<ggml_tensor *, 128> t_moe_topk{};\n"
            "    std::array<ggml_tensor *, 128> t_moe_scores{};",
        )
        replace_once(
            graph_h,
            "    void build_h_nextn_dev() const;",
            "    void build_h_nextn_dev() const;\n    void build_route_trace_dev() const;",
        )

        graph_cpp = src / "llama-graph.cpp"
        replace_once(
            graph_cpp,
            '#include "llama-model.h"',
            '#include "llama-model.h"\n#include "substrate-i4-gpu-routes.hpp"',
        )
        replace_once(
            graph_cpp,
            "    t_moe_ids.clear();",
            "    t_moe_ids.clear();\n    t_moe_topk.fill(nullptr);\n    t_moe_scores.fill(nullptr);",
        )
        replace_once(
            graph_cpp,
            "    ggml_tensor * selected_experts = selected_experts_in;\n    if (selected_experts == nullptr) {",
            "    ggml_tensor * selected_experts = selected_experts_in;\n"
            "    if (selected_experts == nullptr && arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 128) {\n"
            "        res->t_moe_scores[(size_t)il] = selection_probs;\n"
            "    }\n"
            "    if (selected_experts == nullptr) {",
        )
        replace_once(
            graph_cpp,
            '    cb(selected_experts, "ffn_moe_topk", il);',
            '    cb(selected_experts, "ffn_moe_topk", il);\n'
            '    if (arch == LLM_ARCH_DEEPSEEK4 && il >= 0 && il < 128) {\n'
            '        res->t_moe_topk[(size_t)il] = selected_experts;\n'
            '    }',
        )
        graph_cpp.write_text(graph_cpp.read_text(encoding="utf-8") + "\n" + CPP_IMPL, encoding="utf-8")

        model_cpp = src / "llama-model.cpp"
        replace_once(
            model_cpp,
            "    llm->build_h_nextn_dev();",
            "    llm->build_h_nextn_dev();\n\n    llm->build_route_trace_dev();",
        )

        ctx_cpp = src / "llama-context.cpp"
        replace_once(
            ctx_cpp,
            "    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());",
            "    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors()) + 20u*model.hparams.n_layer_all;",
        )

        tools_cmake = root / "tools" / "CMakeLists.txt"
        replace_once(
            tools_cmake,
            "    add_subdirectory(quantize)",
            "    add_subdirectory(quantize)\n    add_subdirectory(i4-gpu-daemon)",
        )

    daemon_dir = root / "tools" / "i4-gpu-daemon"
    daemon_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(daemon_cpp.with_name("observe.hpp"), daemon_dir / "observe.hpp")
    shutil.copyfile(daemon_cpp, daemon_dir / "gpu_trace_daemon.cpp")
    (daemon_dir / "CMakeLists.txt").write_text(DAEMON_CMAKE, encoding="utf-8")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: patch_llama_gpu.py <llama.cpp-dir> <gpu_trace_daemon.cpp>", file=sys.stderr)
        return 2
    patch_tree(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
