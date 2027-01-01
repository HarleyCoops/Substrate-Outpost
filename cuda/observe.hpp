// Private INTELLECT-4 diagnostic stream. Only enabled on explicit request.
// GGML's evaluation callback fences selected nodes. This is a reference
// instrument, not a claim of zero overhead or preserved kernel fusion.
#pragma once
#include <array>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>
#include <limits>
#include <cstdlib>
#include <cstdint>
#include <functional>

namespace obs {
using Vec = std::vector<float>;
constexpr int D = 4096, H = 2048, K = 6, L = 43, N = 256;
using Tensor = std::map<std::string, Vec>;

inline double dot(const float *a, const float *b, int n) {
    double sum = 0;
    for (int i = 0; i < n; ++i)
        sum += double(a[i]) * b[i];
    return sum;
}
inline float cosine(const float *a, const float *b, int n) {
    const double scale = std::sqrt(dot(a, a, n) * dot(b, b, n));
    return scale ? float(dot(a, b, n) / scale) : std::numeric_limits<float>::quiet_NaN();
}
// Bins of |x|: zero, (0,1e-3), [1e-3,.01), [.01,.1), [.1,1), [1,10), >=10.
// Concentration is sum(p_i^2), p_i = x_i^2 / total energy.
inline void stats(Vec &out, const float *x, int n, float clamp = 0, bool gate = false) {
    double energy = 0, sq = 0;
    float peak = 0, clipped = 0;
    std::array<float, 7> hist{};
    for (int i = 0; i < n; ++i) {
        const float a = std::abs(x[i]);
        require(std::isfinite(a), "nonfinite activation");
        const double e = double(a) * a;
        energy += e;
        sq += e * e;
        peak = std::max(peak, a);
        if (clamp > 0 && (gate ? x[i] : a) > clamp)
            ++clipped;
        ++hist[a == 0 ? 0 : a < .001f ? 1 : a < .01f ? 2 : a < .1f ? 3 : a < 1 ? 4 : a < 10 ? 5 : 6];
    }
    require(std::isfinite(float(energy)), "activation energy overflow");
    out.insert(out.end(), {float(energy), float(std::sqrt(energy / n)), peak,
                           energy ? float(sq / (energy * energy)) : 0.f, hist[0] / n, clipped / n});
    out.insert(out.end(), hist.begin(), hist.end());
}

inline json prediction(const float *row, int n, int selected, const std::vector<int> &terminators) {
    require(n >= 2 && selected >= 0 && selected < n, "bad vocabulary");
    std::array<int, 6> top{};
    int used = 0;
    double sum = 0, moment = 0, stop = 0;
    for (int i = 0; i < n; ++i) {
        require(std::isfinite(row[i]), "nonfinite vocabulary logits");
        const double d = double(row[i]) - row[selected];
        const double p = std::exp(d);
        sum += p;
        moment += p * d;
        int j = used;
        if (j == 6 && row[i] <= row[top[5]])
            continue;
        if (j == 6)
            --j;
        else
            ++used;
        while (j && row[i] > row[top[j - 1]]) {
            top[j] = top[j - 1];
            --j;
        }
        top[j] = i;
    }
    for (int t : terminators)
        if (t >= 0 && t < n)
            stop += std::exp(double(row[t]) - row[selected]);
    const double log_z = std::log(sum);
    json alternatives = json::array();
    for (int j = 1; j < used; ++j)
        alternatives.push_back({top[j], double(row[top[j]]) - row[selected] - log_z});
    return {{"selected", selected},
            {"logp", -log_z},
            {"alternatives", alternatives},
            {"entropy_nats", log_z - moment / sum},
            {"top_margin", double(row[top[0]]) - row[top[1]]},
            {"stop_mass", stop / sum}};
}

// Positions are published only after llama_synchronize. The ring is private,
// bounded and independent of the optional vector archive.
struct Live {
    static constexpr size_t width = 47 + 7 * 10; // summary plus seven channel distributions
    using Frame = std::array<std::array<float, width>, L>;
    std::vector<Frame> rows;
    size_t first = 0;
    std::string root, batch;
    std::map<int, json> heads;

    void start(const json &cfg) {
        rows.clear();
        heads.clear();
        first = 0;
        root = cfg.value("live", "");
        batch = cfg.value("batch", "");
        require(root.empty() || batch.size() == 32, "bad live batch ID");
    }
    void layer(size_t index, int l, const Vec &row, const std::array<int, 7> &peaks) {
        if (root.empty())
            return;
        require(index >= first && index - first < 65536, "live position");
        if (index - first >= rows.size())
            rows.resize(index - first + 1);
        auto &a = rows[index - first][l];
        std::copy_n(row.data(), K, a.data());
        size_t i = K;
        size_t base = K + (l >= 3 ? 1025 : 0) + 2 + 13;
        for (int expert = 0; expert <= K; ++expert)
            for (int stage = 0; stage < 5; ++stage)
                a[i++] = row.at(base + 66 * expert + 13 * stage);
        a[i++] = row.at(row.size() - 6);        // FFN energy
        a[i++] = row.at(row.size() - 3);        // residual before
        a[i++] = row.at(row.size() - 2);        // residual after
        a[i++] = row.at(row.size() - 8);        // negative cross terms
        a[i++] = l >= 3 ? row.at(K + 1024) : 0; // rank margin
        a[i++] = row.at(base - 13);             // FFN input energy
        for (int j = 0; j <= K; ++j) {
            size_t h = base + 66 * j + 2 * 13;
            float energy = row.at(h), peak = row.at(h + 2);
            a[i++] = float(peaks[j]);
            a[i++] = energy ? peak * peak / energy : 0;
            a[i++] = row.at(h + 3);
            for (int bin = 0; bin < 7; ++bin)
                a[i++] = row.at(h + 6 + bin);
        }
    }
    void head(int slot) {
        const std::string path = root + "/" + std::to_string(slot) + ".json";
        std::ofstream out(path + ".tmp");
        out << heads.at(slot);
        out.close();
        require(bool(out), "live header");
        std::filesystem::rename(path + ".tmp", path);
    }
    void flush(const std::string &phase, const std::array<size_t, L> &counts) {
        if (root.empty())
            return;
        const size_t n = rows.size();
        require(n > 0, "no live positions");
        for (auto count : counts)
            require(count == first + n, "live layer coverage");
        std::vector<uint8_t> ids(n * L * K);
        require(substrate_i4_trace_peek(first, n, ids.data()), "live routes missing");
        std::set<int> changed;
        for (size_t j = 0; j < n; ++j) {
            int slot, pos;
            require(substrate_i4_trace_key(first + j, &slot, &pos), "live trace key");
            auto path = root + "/" + std::to_string(slot) + "-" + std::to_string(pos % 256) + ".frame";
            std::ofstream out(path + ".tmp", std::ios::binary | std::ios::trunc);
            int32_t meta[] = {slot, pos};
            out.write(batch.data(), 32);
            out.write(reinterpret_cast<const char *>(meta), sizeof(meta));
            out.write(reinterpret_cast<const char *>(ids.data() + j * L * K), L * K);
            static_assert(sizeof(Frame) == L * width * sizeof(float));
            out.write(reinterpret_cast<const char *>(&rows[j]), sizeof(Frame));
            out.close();
            require(bool(out), "live frame write");
            std::filesystem::rename(path + ".tmp", path);
            changed.insert(slot);
            heads[slot] = {{"slot", slot}, {"position", pos}, {"batch", batch}, {"phase", phase}};
        }
        for (auto slot : changed)
            head(slot);
        first += n;
        rows.clear();
    }
    void prediction(int slot, int pos, const json &j) {
        if (root.empty() || !heads.count(slot) || heads.at(slot)["position"] != pos)
            return;
        for (const char *k : {"entropy_nats", "stop_mass", "top_margin", "kv_capacity", "logp"})
            heads[slot][k] = j.at(k);
        head(slot);
    }
};

struct Observer {
    Live live;
    void forward(const char *phase) {
        if (!active)
            return;
        try {
            live.flush(phase, counts);
        } catch (const std::exception &e) {
            disable(e.what());
        }
    }
    std::ofstream file;
    bool active = false;
    std::string error;
    uint64_t bytes = 0, budget = 0;
    size_t predictions = 0;
    int64_t reserve = 0;
    std::string directory;
    int window_start = 0, window_end = 0, window_slot = -1, window_layer = -1;
    std::array<size_t, L> counts{};
    std::array<Tensor, L> data;
    std::array<float, L> routed_limit{}, shared_limit{};
    std::map<int, std::vector<int>> stops;

    bool keep(int slot, int pos) const {
        return slot == window_slot && pos >= window_start && pos < window_end;
    }
    void start(const json &cfg) {
        error.clear();
        bytes = 0;
        predictions = 0;
        counts.fill(0);
        stops.clear();
        for (auto &d : data)
            d.clear();
        routed_limit.fill(0);
        shared_limit.fill(0);
        live.start(cfg);
        window_slot = -1;
        if (!cfg.contains("path")) {
            require(!live.root.empty(), "missing observation destination");
            active = true;
            return;
        }
        auto path = cfg.at("path").get<std::string>();
        directory = std::filesystem::path(path).parent_path().string();
        if (directory.empty())
            directory = ".";
        budget = cfg.at("bytes").get<uint64_t>();
        reserve = cfg.at("reserve").get<int64_t>();
        auto win = cfg.value("window", json::object());
        window_start = win.value("start", 0);
        window_end = win.value("stop", 0);
        window_layer = win.value("layer", -1);
        window_slot = win.value("slot", -1);
        file.clear();
        file.open(path, std::ios::binary | std::ios::trunc);
        require(bool(file), "cannot open observation stream");
        file.write("I4OBS001", 8);
        bytes = 8;
        active = true;
    }
    void disable(const std::string &why) {
        error = why;
        active = false;
        if (file.is_open())
            file.close();
        for (auto &d : data)
            d.clear();
    }
    // Little endian 5 x int32: kind, slot, absolute KV position, layer, payload bytes.
    void record(int kind, int slot, int pos, int layer, const void *p, size_t size) {
        if (!file.is_open())
            return;
        int32_t h[] = {kind, slot, pos, layer, int32_t(size)};
        require(bytes + sizeof(h) + size <= budget, "observation quota");
        if (bytes == 8 || (bytes >> 23) != ((bytes + sizeof(h) + size) >> 23))
            require(std::filesystem::space(directory).available > uint64_t(reserve) + (8u << 20),
                    "observation reserve");
        file.write(reinterpret_cast<char *>(h), sizeof(h));
        file.write(static_cast<const char *>(p), size);
        require(bool(file), "observation write");
        bytes += sizeof(h) + size;
    }
    void token(int slot, int pos, const float *row, int n, int id, int context) {
        if (!active)
            return;
        try {
            auto j = prediction(row, n, id, stops.at(slot));
            j["kv_tokens"] = pos + 1;
            j["kv_capacity"] = context;
            live.prediction(slot, pos, j);
            const auto text = j.dump();
            record(2, slot, pos, -1, text.data(), text.size());
            ++predictions;
            if (keep(slot, pos))
                record(4, slot, pos, -1, row, n * sizeof(float));
        } catch (const std::exception &e) {
            disable(e.what());
        }
    }

    static Vec read(ggml_tensor *t) {
        require(t && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float), "tensor layout");
        Vec v(ggml_nelements(t));
        if (ggml_is_contiguous(t)) {
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
            return v;
        }
        // Gate and up can be separate views of a packed projection.
        std::vector<unsigned char> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
        auto *dst = v.data();
        const size_t width = t->ne[0] * sizeof(float);
        for (int64_t j = 0; j < t->ne[3]; ++j)
            for (int64_t k = 0; k < t->ne[2]; ++k)
                for (int64_t r = 0; r < t->ne[1]; ++r) {
                    const size_t offset = j * t->nb[3] + k * t->nb[2] + r * t->nb[1];
                    require(offset + width <= bytes.size(), "invalid stride");
                    std::memcpy(dst, bytes.data() + offset, width);
                    dst += t->ne[0];
                }
        return v;
    }
    static const std::set<std::string> &names() {
        static const std::set<std::string> keys = {"hc_attn_post",
                                                   "hc_ffn_pre",
                                                   "ffn_norm",
                                                   "ffn_moe_logits",
                                                   "ffn_moe_probs",
                                                   "ffn_moe_probs_biased",
                                                   "ffn_moe_weights",
                                                   "ffn_moe_weights_norm",
                                                   "ffn_moe_weights_scaled",
                                                   "ffn_moe_gate",
                                                   "ffn_moe_up",
                                                   "ffn_moe_swiglu_limited",
                                                   "ffn_moe_swiglu",
                                                   "ffn_moe_down",
                                                   "ffn_moe_weighted",
                                                   "ffn_moe_out",
                                                   "ffn_gate",
                                                   "ffn_up",
                                                   "ffn_swiglu",
                                                   "ffn_swiglu_limited",
                                                   "ffn_shexp",
                                                   "ffn_out",
                                                   "l_last"};
        return keys;
    }
    // ggml appends " (view)" to slices of a tensor. Reading a single
    // expert view under the full tensor name overwrites the other five.
    static int layer_id(const std::string &name) {
        const auto dash = name.rfind('-');
        if (dash == std::string::npos || !names().count(name.substr(0, dash)))
            return -1;
        const auto suffix = name.substr(dash + 1);
        if (suffix.empty() || suffix.size() > 2 || suffix.find_first_not_of("0123456789") != std::string::npos)
            return -1;
        int l = std::stoi(suffix);
        return l < L ? l : -1;
    }
    static bool callback(ggml_tensor *t, bool ask, void *user) noexcept {
        auto &self = *static_cast<Observer *>(user);
        if (!self.active)
            return !ask;
        try {
            // The pinned graph renames the unmasked last residual to h_nextn.
            std::string name = t->name;
            if (name == "h_nextn" && t->ne[0] == D && t->ne[1] == 4)
                name = "l_last-42";
            int l = layer_id(name);
            if (l < 0)
                return !ask;
            if (ask)
                return true;
            auto key = name.substr(0, name.rfind('-'));
            if (key == "ffn_moe_probs_biased")
                self.data[l]["bias"] = read(t->src[1]);
            if (key == "ffn_moe_swiglu_limited" || key == "ffn_swiglu_limited") {
                bool routed = key == "ffn_moe_swiglu_limited";
                float &limit = routed ? self.routed_limit[l] : self.shared_limit[l];
                std::memcpy(&limit, t->op_params + 3, sizeof(float));
                require(std::isfinite(limit) && limit > 0, "invalid clamp limit");
                key = routed ? "ffn_moe_swiglu" : "ffn_swiglu";
            }
            self.data[l][key] = read(t);
            if (key == "l_last")
                self.layer(l);
        } catch (const std::exception &e) {
            self.disable(e.what());
        }
        return true; // never cancel the underlying computation on a trace error
    }

    void layer(int l) {
        auto &d = data[l];
        const size_t n = d.at("ffn_norm").size() / D;
        require(n > 0, "empty layer");
        for (size_t i = 0; i < n; ++i) {
            int slot, pos;
            require(substrate_i4_trace_key(counts[l]++, &slot, &pos), "missing trace key");
            auto get = [&](const char *key, int width) {
                require(d.count(key), std::string("missing node: ") + key);
                auto &v = d.at(key);
                require(v.size() == n * width, std::string("wrong shape: ") + key);
                return v.data() + i * width;
            };
            Vec row;
            row.reserve(1700);
            auto add = [&](const float *v, int count) { row.insert(row.end(), v, v + count); };
            auto weights = get(d.count("ffn_moe_weights_scaled") ? "ffn_moe_weights_scaled"
                               : d.count("ffn_moe_weights_norm") ? "ffn_moe_weights_norm"
                                                                 : "ffn_moe_weights",
                               K);
            add(weights, K);
            if (l >= 3) {
                add(get("ffn_moe_logits", N), N);
                add(get("ffn_moe_probs", N), N);
                const auto &bias = d.at("bias");
                require(bias.size() == N, "wrong bias shape");
                add(bias.data(), N);
                auto scores = get("ffn_moe_probs_biased", N);
                add(scores, N);
                Vec ranked(scores, scores + N);
                std::partial_sort(ranked.begin(), ranked.begin() + 7, ranked.end(),
                                  std::greater<float>());
                row.push_back(ranked[5] - ranked[6]);
            }
            row.push_back(routed_limit[l]);
            row.push_back(shared_limit[l]);
            auto input = get("ffn_norm", D), residual = get("hc_ffn_pre", D);
            auto before = get("hc_attn_post", 4 * D), after = get("l_last", 4 * D);
            auto routed = get("ffn_moe_out", D), total = get("ffn_out", D);
            stats(row, input, D);
            const bool full = keep(slot, pos) && (window_layer < 0 || l == window_layer);
            Vec raw;
            auto retain = [&](const float *v, int count) {
                if (full)
                    raw.insert(raw.end(), v, v + count);
            };
            retain(input, D);
            retain(residual, D);
            retain(before, 4 * D);
            retain(after, 4 * D);
            retain(routed, D);
            retain(total, D);
            std::array<const float *, 7> contributions{};
            std::array<int, 7> peaks{};
            for (int j = 0; j <= K; ++j) {
                bool sh = j == K;
                float limit = sh ? shared_limit[l] : routed_limit[l];
                auto gate = sh ? get("ffn_gate", H) : get("ffn_moe_gate", K * H) + j * H;
                auto up = sh ? get("ffn_up", H) : get("ffn_moe_up", K * H) + j * H;
                auto act = sh ? get("ffn_swiglu", H) : get("ffn_moe_swiglu", K * H) + j * H;
                auto down = sh ? get("ffn_shexp", D) : get("ffn_moe_down", K * D) + j * D;
                auto weighted = sh ? down : get("ffn_moe_weighted", K * D) + j * D;
                stats(row, gate, H, limit, true);
                stats(row, up, H, limit);
                stats(row, act, H);
                if (!live.root.empty())
                    peaks[j] = int(
                        std::max_element(act, act + H,
                                         [](float a, float b) { return std::abs(a) < std::abs(b); }) -
                        act);
                stats(row, down, D);
                stats(row, weighted, D);
                retain(gate, H);
                retain(up, H);
                retain(act, H);
                retain(down, D);
                retain(weighted, D);
                contributions[j] = weighted;
                row.push_back(cosine(weighted, residual, D));
            }
            double constructive = 0, destructive = 0;
            for (int j = 0; j <= K; ++j)
                for (int k = j + 1; k <= K; ++k) {
                    auto a = contributions[j], b = contributions[k];
                    double cross = 2 * dot(a, b, D);
                    (cross >= 0 ? constructive : destructive) += cross;
                    row.push_back(cosine(a, b, D));
                }
            row.insert(row.end(),
                       {float(constructive), float(destructive), float(dot(routed, routed, D)),
                        float(dot(total, total, D)), cosine(routed, contributions[K], D),
                        cosine(total, residual, D), float(dot(before, before, 4 * D)),
                        float(dot(after, after, 4 * D)), cosine(before, after, 4 * D)});
            live.layer(counts[l] - 1, l, row, peaks);
            record(1, slot, pos, l, row.data(), row.size() * sizeof(float));
            // Keep exact directions for aligned cross-generation cosine tests.
            record(5, slot, pos, l, total, D * sizeof(float));
            record(6, slot, pos, l, after, 4 * D * sizeof(float));
            if (full)
                record(3, slot, pos, l, raw.data(), raw.size() * sizeof(float));
        }
        d.clear();
    }
    json finish(size_t positions) {
        if (active) {
            for (auto n : counts)
                if (n != positions) {
                    disable("incomplete layer coverage");
                    break;
                }
        }
        if (active && file.is_open()) {
            file.close();
            if (!file)
                disable("observation flush");
        }
        active = false;
        return {{"bytes", bytes}, {"error", error}, {"layers", counts}, {"predictions", predictions}};
    }
};
} // namespace obs
