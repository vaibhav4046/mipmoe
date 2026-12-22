// Per-layer hidden-state capture for the local Qwen4 MoE GGUF.
//
// Uses the llama.cpp fork's layer-input embeddings API:
//   llama_set_embeddings_layer_inp(ctx, lid, true)
//   llama_get_embeddings_layer_inp(ctx, lid)
//
// The residual stream entering layer N is the output of layer N-1, so the
// captured layer inputs are enough to compute both consecutive-layer cosine
// similarity and per-block influence (1 - cosine(input, output)).
//
// Output format (little endian binary):
//   char[4]  magic "LRS1"
//   int32    n_tapped        layers written (ids below)
//   int32    n_embd
//   int32    n_tokens
//   int32    n_layer_model   llama_model_n_layer()
//   per layer: int32 lid, then n_embd*n_tokens float32 in token-major order
//
// Build (MSVC, from a shell with vcvars64):
//   cl /nologo /O2 /std:c++17 /EHsc /MD layer_capture.cpp ^
//      /I <root>/tools/llama_src/include /I <root>/tools/llama_src/ggml/include ^
//      /link /LIBPATH:<root>/tools/llama_src/build/src llama.lib ^
//      /LIBPATH:<root>/tools/llama_src/build/ggml/src ggml.lib ggml-base.lib

#include "llama.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void usage(const char * prog) {
    std::fprintf(stderr,
        "usage: %s -m MODEL.gguf -p PROMPT -o OUT.bin [-ngl N] [-c N] [-t N] [-b N]\n", prog);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt;
    std::string out_path;
    int ngl     = 0;
    int n_ctx   = 4096;
    int n_thr   = 8;
    int n_batch = 512;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if      (a == "-m" || a == "--model")   model_path = next("--model");
        else if (a == "-p" || a == "--prompt")  prompt     = next("--prompt");
        else if (a == "-o" || a == "--out")     out_path   = next("--out");
        else if (a == "-ngl")                   ngl        = std::atoi(next("-ngl"));
        else if (a == "-c" || a == "--ctx")     n_ctx      = std::atoi(next("--ctx"));
        else if (a == "-t" || a == "--threads") n_thr      = std::atoi(next("--threads"));
        else if (a == "-b" || a == "--batch")   n_batch    = std::atoi(next("--batch"));
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }
    if (model_path.empty() || prompt.empty() || out_path.empty()) {
        usage(argv[0]);
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "failed to load model: %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = (uint32_t) n_ctx;
    cp.n_batch   = (uint32_t) n_batch;
    cp.n_ubatch  = (uint32_t) n_batch;
    cp.n_threads = n_thr;
    cp.n_threads_batch = n_thr;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        return 1;
    }

    const int n_layer = llama_model_n_layer(model);
    const int n_embd  = llama_model_n_embd(model);

    // taps exist only for the layers that actually run; lid == n_layer is the
    // post-stack residual and has no layer-input tensor in the graph
    for (int lid = 0; lid < n_layer; ++lid) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
    }

    // tokenize: first call sizes the buffer
    const bool add_special   = true;
    const bool parse_special = true;
    int n_tok = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
                               nullptr, 0, add_special, parse_special);
    if (n_tok <= 0) {
        std::fprintf(stderr, "tokenization failed (%d)\n", n_tok);
        return 1;
    }
    std::vector<llama_token> tokens((size_t) n_tok);
    const int n_tok2 = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
                                     tokens.data(), (int32_t) tokens.size(), add_special, parse_special);
    if (n_tok2 != n_tok) {
        std::fprintf(stderr, "tokenization size mismatch (%d vs %d)\n", n_tok, n_tok2);
        return 1;
    }
    if (n_tok > n_batch) {
        std::fprintf(stderr, "prompt has %d tokens, batch is %d; raise -b\n", n_tok, n_batch);
        return 1;
    }

    llama_batch batch = llama_batch_get_one(tokens.data(), n_tok);
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "llama_decode failed\n");
        return 1;
    }

    // gather tapped layers that actually produced data
    std::vector<int> tapped;
    for (int lid = 0; lid < n_layer; ++lid) {
        if (llama_get_embeddings_layer_inp(ctx, (uint32_t) lid) != nullptr) {
            tapped.push_back(lid);
        }
    }

    std::FILE * f = std::fopen(out_path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "cannot open output: %s\n", out_path.c_str());
        return 1;
    }
    std::fwrite("LRS1", 1, 4, f);
    int32_t hdr[4] = { (int32_t) tapped.size(), n_embd, n_tok, n_layer };
    std::fwrite(hdr, sizeof(int32_t), 4, f);
    for (int lid : tapped) {
        const float * p = llama_get_embeddings_layer_inp(ctx, (uint32_t) lid);
        int32_t l = lid;
        std::fwrite(&l, sizeof(int32_t), 1, f);
        std::fwrite(p, sizeof(float), (size_t) n_embd * n_tok, f);
    }
    std::fclose(f);

    std::printf("{\"ok\": true, \"n_layer\": %d, \"n_embd\": %d, \"n_tokens\": %d, \"n_tapped\": %d, \"out\": \"%s\"}\n",
                n_layer, n_embd, n_tok, (int) tapped.size(), out_path.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
