// SPDX-License-Identifier: MIT
// Outpost's public implementation of the Track 2 JSON-lines interface.
// The historical executable has a separate digest. See README.md.
#include "llama.h"
#include "substrate-i4-gpu.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

static double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void require(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

#include "observe.hpp"

struct Options {
    std::string model;
    int layers = 999, ctx = 32768, batch = 512, ubatch = 512, slots = 4, threads = 8;
    bool mmap = true, observe = false;

    Options(int argc, char **argv) {
        const char *live = std::getenv("OUTPOST_LIVE");
        observe = live && std::string(live) == "1";
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key == "--observe") {
                observe = true;
                continue;
            }
            if (key == "--mmap" || key == "--no-mmap") {
                mmap = key == "--mmap";
                continue;
            }
            require(++i < argc, "missing value for " + key);
            std::string value = argv[i];
            if (key == "-m")
                model = value;
            else if (key == "--kv-type")
                require(value == "f32", "only f32 KV supported");
            else if (key == "-ngl")
                layers = std::stoi(value);
            else if (key == "-c")
                ctx = std::stoi(value);
            else if (key == "-b")
                batch = std::stoi(value);
            else if (key == "-ub")
                ubatch = std::stoi(value);
            else if (key == "--n-seq-max")
                slots = std::stoi(value);
            else if (key == "-t")
                threads = std::stoi(value);
            else
                throw std::runtime_error("unknown option " + key);
        }
        require(!model.empty(), "use -m MODEL.gguf");
        require(slots > 0 && slots <= 8 && threads > 0 && layers >= 0 && slots <= ubatch &&
                    ubatch <= batch && batch <= ctx && ctx % slots == 0 && ctx <= 65536,
                "invalid dimensions");
    }
};

static json trace_stats() {
    substrate_i4_trace_stats s{};
    substrate_i4_trace_get_stats(&s);
    return {{"enabled", s.enabled},
            {"scores_enabled", s.scores_enabled},
            {"pending_positions", s.pending_positions},
            {"dropped_positions", s.dropped_positions},
            {"invalid_layer_rows", s.invalid_layer_rows},
            {"d2h_batches", s.d2h_batches},
            {"d2h_bytes", s.d2h_bytes},
            {"total_flushed_positions", s.total_flushed_positions},
            {"device_buffer_name", s.device_buffer_name ? s.device_buffer_name : ""},
            {"device_buffer_bytes", s.device_buffer_bytes}};
}

// The original consumers read little-endian 288-byte records. Zero padding
// explicitly so that no indeterminate bytes are written to disk.
static void flush(const json &q, size_t count) {
    if (!substrate_i4_trace_get_enabled()) return;
    require(substrate_i4_trace_pending_count() == count, "missing routes");
    const std::string scores = q.value("scores_out", "");
    if (!scores.empty()) {
        std::vector<float> values(count * 40 * 256);
        require(substrate_i4_scores_copy(values.data(), count), "cannot copy scores");
        std::ofstream out(scores, std::ios::binary);
        out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
        out.close();
        require(bool(out), "cannot write scores");
    }
    std::vector<substrate_i4_route_record> rows(count);
    require(substrate_i4_trace_drain(rows.data(), count) == count, "incomplete trace");
    const auto stats = trace_stats();
    require(stats.at("dropped_positions") == 0 && stats.at("invalid_layer_rows") == 0, "invalid routes");
    const std::string path = q.value("trace_out", "");
    if (path.empty()) return;
    std::ofstream out(path, std::ios::binary |
                                (q.value("trace_append", false) ? std::ios::app : std::ios::trunc));
    const bool csv = q.value("trace_format", "bin") == "csv";
    static_assert(offsetof(substrate_i4_route_record, experts) == 24);
    for (const auto &r : rows) {
        if (csv) {
            for (int l = 0; l < 43; ++l) {
                out << l << ',' << r.batch_len << ',' << r.tok_off;
                for (auto id : r.experts[l])
                    out << ',' << int(id);
                out << '\n';
            }
        } else {
            out.write(reinterpret_cast<const char *>(&r), 282);
            const char pad[6]{};
            out.write(pad, sizeof pad);
        }
    }
    out.close();
    require(bool(out), "cannot write routes");
}

struct Session {
    int id, start, pos, limit;
    Tokens prompt, stops, generated;
    bool ignore, clear;
    std::string reason;
    Session(const json &q, bool replay)
        : id(q.value("seq_id", 0)), start(q.value("pos_start", 0)), pos(start),
          limit(replay ? 1 : q.at("max_new_tokens").get<int>()),
          prompt(q.at(replay ? "tokens" : "prompt_tokens").get<Tokens>()),
          stops(q.value("stop_tokens", Tokens{})), ignore(q.value("ignore_eos", false)),
          clear(q.value("clear_seq", start == 0)) {}

    void sample(llama_token tok, const llama_vocab *vocab) {
        generated.push_back(tok);
        if (std::find(stops.begin(), stops.end(), tok) != stops.end())
            reason = "stop_token";
        else if (!ignore && llama_vocab_is_eog(vocab, tok))
            reason = "eos";
        else if (int(generated.size()) == limit)
            reason = "max_tokens";
    }
    json result() const {
        return {{"seq_id", id},
                {"pos_start", start},
                {"pos_end", pos},
                {"generated_tokens", generated},
                {"stop_reason", reason}};
    }
};

class Engine {
    const Options &opt;
    obs::Observer observer;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    const llama_vocab *vocab;
    std::vector<int> next_pos;
    int vocab_size;

    void clear(int id) {
        auto mem = llama_get_memory(ctx.get());
        if (id == -1) {
            llama_memory_clear(mem, true);
            std::fill(next_pos.begin(), next_pos.end(), 0);
        } else {
            require(id >= 0 && id < opt.slots, "bad sequence id");
            require(llama_memory_seq_rm(mem, id, -1, -1), "cannot clear sequence");
            next_pos[id] = 0;
        }
    }

    int add(Session &s, llama_token token, bool output) {
        const int idx = llama_batch_ext_add_token(batch.get(), s.id, token);
        require(idx >= 0, "cannot add token");
        llama_pos pos = s.pos++;
        require(llama_batch_ext_set_pos(batch.get(), idx, &pos), "cannot set position");
        require(llama_batch_ext_set_output_logits(batch.get(), idx, output), "cannot set logits flag");
        return idx;
    }

    void forward(const char *phase) {
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "llama_process failed");
        llama_synchronize(ctx.get());
        observer.forward(phase);
    }

    llama_token argmax(int idx, const Session &s, int pos) {
        const float *row = llama_get_logits_ith(ctx.get(), idx);
        require(row != nullptr, "no logits");
        const auto best = std::max_element(row, row + vocab_size);
        require(std::isfinite(*best), "nonfinite logits");
        observer.token(s.id, pos, row, vocab_size, int(best - row), llama_n_ctx_seq(ctx.get()));
        return llama_token(best - row);
    }

    json run(const json &q, bool replay, bool concurrent) {
        std::vector<Session> sessions;
        if (concurrent) {
            const auto &a = q.at("sessions");
            require(a.is_array() && !a.empty() && a.size() <= size_t(opt.slots), "invalid session count");
            for (const auto &item : a)
                sessions.emplace_back(item, false);
        } else
            sessions.emplace_back(q, replay);

        const auto format = q.value("trace_format", "bin");
        require(format == "bin" || format == "csv", "invalid trace format");
        const int chunk = q.value("chunk_size", opt.batch);
        require(chunk > 0 && chunk <= opt.batch, "bad chunk size");
        const bool all = replay && q.value("all_logits_argmax", false);
        const bool scores = !q.value("scores_out", "").empty();
        const bool tracing = substrate_i4_trace_get_enabled();
        std::set<int> ids;
        size_t max_rows = 0;
        for (const auto &s : sessions) {
            require(s.id >= 0 && s.id < opt.slots && ids.insert(s.id).second,
                    "bad or duplicate sequence id");
            require(s.start >= 0 && s.start == (s.clear ? 0 : next_pos[s.id]), "KV prefix mismatch");
            require(!s.prompt.empty() && s.limit > 0 &&
                        size_t(s.start) + s.prompt.size() + s.limit - 1 <= llama_n_ctx_seq(ctx.get()),
                    "invalid context length");
            for (auto token : s.prompt)
                require(token >= 0 && token < vocab_size, "bad token");
            max_rows += s.prompt.size() + s.limit - 1;
        }
        require(!scores || (tracing && max_rows <= 1024), "scores need tracing and <=1024 positions");
        require(!tracing || max_rows <= 65536, "trace capacity exceeded");
        substrate_i4_scores_set_enabled(scores);
        substrate_i4_trace_reset_counters();
        if (q.contains("observation")) {
            require(opt.observe && tracing && (!scores || !q.at("observation").contains("path")), "observation needs --observe and route tracing");
            try {
                observer.start(q.at("observation"));
                for (const auto &s : sessions) {
                    std::set<int> stops(s.stops.begin(), s.stops.end());
                    if (!s.ignore)
                        for (int t = 0; t < vocab_size; ++t)
                            if (llama_vocab_is_eog(vocab, t)) stops.insert(t);
                    observer.stops[s.id].assign(stops.begin(), stops.end());
                }
            } catch (const std::exception &e) { observer.disable(e.what()); }
        }
        Tokens predictions;
        const auto start = Clock::now();
        for (auto &s : sessions) {
            if (s.clear && next_pos[s.id]) clear(s.id);
            for (size_t i = 0; i < s.prompt.size(); i += chunk) {
                const size_t end = std::min(s.prompt.size(), i + chunk);
                llama_batch_ext_clear(batch.get());
                for (size_t j = i; j < end; ++j)
                    add(s, s.prompt[j], all || j + 1 == s.prompt.size());
                forward("prefill");
                if (all)
                    for (size_t j = i; j < end; ++j)
                        predictions.push_back(argmax(int(j - i), s, s.start+int(j)));
            }
            if (!replay) s.sample(argmax(-1, s, s.pos-1), vocab);
        }
        const double prefill = ms(start);
        std::vector<double> intervals;
        // Forward one token per unfinished session per step. The last sampled
        // token stays outside KV so the next delta can include it exactly once.
        while (!replay) {
            auto step = Clock::now();
            llama_batch_ext_clear(batch.get());
            std::vector<Session *> active;
            for (auto &s : sessions) {
                if (!s.reason.empty()) continue;
                add(s, s.generated.back(), true);
                active.push_back(&s);
            }
            if (active.empty()) break;
            forward("decode");
            for (size_t i = 0; i < active.size(); ++i)
                active[i]->sample(argmax(int(i), *active[i], active[i]->pos-1), vocab);
            intervals.push_back(ms(step));
        }
        const double compute = ms(start);
        size_t rows = 0, samples = 0;
        json outputs = json::array();
        for (const auto &s : sessions) {
            next_pos[s.id] = s.pos;
            rows += s.pos - s.start;
            samples += s.generated.size();
            outputs.push_back(s.result());
        }
        flush(q, rows);
        const double total = ms(start);
        const double span = compute - prefill;
        const size_t subsequent = replay ? 0 : samples - sessions.size();
        std::sort(intervals.begin(), intervals.end());
        auto pct = [&](double p) {
            return intervals.empty() ? 0.0 : intervals[size_t(p * (intervals.size() - 1))];
        };
        json r = {{"ok", true},
                  {"prefill_ms", prefill},
                  {"ttft_ms", prefill},
                  {"compute_ms", compute},
                  {"decode_span_ms", span},
                  {"flush_ms", total - compute},
                  {"total_ms", total},
                  {"decode_plus_flush_ms", total - prefill},
                  {"trace_stats", trace_stats()},
                  {"subsequent_decode_tokens", subsequent},
                  {"p50_itl_ms", pct(.5)},
                  {"p95_itl_ms", pct(.95)},
                  {"decode_tok_per_s_span", span > 0 ? 1000. * subsequent / span : 0.0},
                  {"decode_tok_per_s_incl_flush",
                   total > prefill ? 1000. * subsequent / (total - prefill) : 0.0}};
        if (replay) {
            r["n_positions"] = rows;
            r["flushed_positions"] = tracing ? rows : 0;
            r["argmax_per_pos"] = predictions;
        } else if (concurrent) {
            r["sessions"] = outputs;
            r["concurrency"] = sessions.size();
            r["total_generated_tokens"] = samples;
            r["total_forwarded_positions"] = rows;
            r["aggregate_decode_tok_per_s_incl_flush"] = r.at("decode_tok_per_s_incl_flush");
        } else
            r.update(outputs.at(0));
        if (q.contains("observation")) r["observation"] = observer.finish(rows);
        return r;
    }

  public:
    explicit Engine(const Options &o) : opt(o), next_pos(o.slots, 0) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = o.layers;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.load_mode = o.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
        model.reset(llama_model_load_from_file(o.model.c_str(), mp));
        require(bool(model), "model load failed");
        vocab = llama_model_get_vocab(model.get());
        vocab_size = llama_vocab_n_tokens(vocab);
        require(vocab_size == 129280 && llama_model_n_layer(model.get()) == 43, "expected INTELLECT-4 43L");
        auto cp = llama_context_default_params();
        cp.n_ctx = o.ctx;
        cp.n_batch = o.batch;
        cp.n_ubatch = o.ubatch;
        cp.n_seq_max = o.slots;
        cp.n_threads = cp.n_threads_batch = o.threads;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        if (o.observe) {
            cp.cb_eval = obs::Observer::callback;
            cp.cb_eval_user_data = &observer;
        }
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(bool(ctx), "context creation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        require(bool(batch), "batch creation failed");
    }

    json execute(const json &q) {
        const std::string cmd = q.at("cmd");
        if (cmd == "set_tracing")
            substrate_i4_trace_set_enabled(q.at("enabled").get<bool>());
        else if (cmd == "clear_seq")
            clear(q.value("seq_id", -1));
        else if (cmd == "reset_trace_counters")
            substrate_i4_trace_reset_counters();
        else if (cmd == "generate" || cmd == "generate_concurrent" || cmd == "replay_positions") {
            try {
                return run(q, cmd == "replay_positions", cmd == "generate_concurrent");
            } catch (...) {
                observer.disable("RPC failed");
                clear(-1);
                substrate_i4_trace_reset_counters();
                throw;
            }
        } else if (cmd != "quit")
            throw std::runtime_error("unknown cmd: " + cmd);
        return {{"ok", true}, {"trace_stats", trace_stats()}};
    }
};

static int serve(const Options &opt) {
    const auto start = Clock::now();
    Engine engine(opt);
    std::cout << json({{"status", "ready"}, {"observation", opt.observe ? 1 : 0}, {"live", opt.observe ? 1 : 0}, {"load_ms", ms(start)}}) << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            auto q = json::parse(line);
            std::cout << engine.execute(q) << std::endl;
            if (q.at("cmd") == "quit") break;
        } catch (const std::exception &e) {
            std::cout << json({{"ok", false}, {"error", e.what()}}) << std::endl;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    try {
        Options opt(argc, argv);
        llama_backend_init();
        const int rc = serve(opt);
        llama_backend_free();
        return rc;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
