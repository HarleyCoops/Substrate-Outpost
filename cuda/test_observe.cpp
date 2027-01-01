// Exercise the numerical recorder with synthetic values and no model or GPU.
// Link against the pinned headers only, with unreferenced daemon sections dropped.
#define main unused_daemon_main
#include "gpu_trace_daemon.cpp"
#undef main

extern "C" bool substrate_i4_trace_key(size_t i, int32_t *slot, int32_t *pos) {
    *slot = 0;
    *pos = int(i);
    return i == 0;
}

extern "C" bool substrate_i4_trace_peek(size_t first, size_t count, uint8_t *ids) {
    for (int i = 0; i < 258; ++i)
        ids[i] = i % 6;
    return first == 0 && count == 1;
}

int main(int argc, char **argv) {
    require(argc == 2, "use a temporary output path");
    float x[] = {-4, 0, 3};
    obs::Vec s;
    obs::stats(s, x, 3, 3.5f);
    require(s.size() == 13 && s[0] == 25 && s[2] == 4 && s[4] == s[5] && s[5] > 0, "stats");
    require(std::abs(s[3] - 337. / 625) < 1e-6, "concentration");
    float y[] = {4, 0, -3};
    require(obs::cosine(x, y, 3) == -1, "negative cosine");
    float logits[] = {0, 0};
    auto tok = obs::prediction(logits, 2, 0, {1});
    require(tok["stop_mass"] == 0.5 && tok["top_margin"] == 0, "probability");
    require(std::abs(tok["entropy_nats"].get<double>() - std::log(2.)) < 1e-6, "entropy");
    require(obs::Observer::layer_id("ffn_moe_weighted-0") == 0, "weighted tensor");
    require(obs::Observer::layer_id("ffn_moe_weighted-0 (view)") == -1, "expert slice");
    require(obs::Observer::layer_id("l_last-42") == 42, "last layer");
    require(obs::Observer::layer_id("l_last-43") == -1, "invalid layer");
    obs::Observer o;
    json cfg = {{"path", argv[1]}, {"reserve", 0}, {"bytes", 32}};
    o.start(cfg);
    o.stops[0] = {1};
    o.token(0, 0, logits, 2, 0, 8192);
    require(!o.active && o.error == "observation quota", "quota stop");
    cfg["bytes"] = 10000000;
    cfg["live"] = std::string(argv[1]) + ".live";
    std::filesystem::create_directories(cfg.at("live").get<std::string>());
    cfg["batch"] = std::string(32, 'a');
    cfg["window"] = {{"slot", 0}, {"start", 0}, {"stop", 1}, {"layer", 42}};
    o.start(cfg);
    o.stops[0] = {1};
    for (int l = 0; l < 43; ++l) {
        using namespace obs;
        auto &d = o.data[l];
        for (auto key : {"ffn_norm", "hc_ffn_pre", "ffn_moe_out", "ffn_out", "ffn_shexp"})
            d[key] = Vec(D, 1);
        for (auto key : {"hc_attn_post", "l_last"})
            d[key] = Vec(4 * D, 1);
        for (auto key : {"ffn_moe_down", "ffn_moe_weighted"})
            d[key] = Vec(K * D, 1);
        for (auto key : {"ffn_moe_up", "ffn_moe_gate", "ffn_moe_swiglu"})
            d[key] = Vec(K * H, 1);
        for (auto key : {"ffn_up", "ffn_gate", "ffn_swiglu"})
            d[key] = Vec(H, 1);
        for (auto key : {"ffn_moe_probs", "ffn_moe_logits", "ffn_moe_probs_biased", "bias"})
            d[key] = Vec(N, 1);
        d["ffn_moe_weights_scaled"] = Vec(K, .25);
        d["ffn_moe_probs_biased"][6] = 0;
        o.layer(l);
    }
    o.forward("decode");
    require(o.active && o.live.first == 1, "live capture");
    obs::Vec row(129280, 0);
    o.token(0, 0, row.data(), int(row.size()), 0, 8192);
    require(o.finish(1)["error"] == "", "synthetic capture failed");
}
