//
//  pih3_diffusion.cpp
//
//  pi-H3 1.5 (MiniMax-H3 FL2VA Pruned + 2-Step pi-Flow v2 + SolH3DWDHead)
//  Layer-Streaming OpenCL Video+Audio Diffusion Engine with Q-Tiled FlashAttention
//
#include "diffusion/pih3_diffusion.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <tuple>

#define MNN_OPEN_TIME_TRACE
#include <MNN/AutoTime.hpp>
#include <MNN/expr/ExecutorScope.hpp>
#include <cv/cv.hpp>

using namespace MNN;
using namespace MNN::Express;
using namespace MNN::CV;

namespace MNN {
namespace DIFFUSION {

namespace {

constexpr int kRopeFreqDim = 16;
constexpr int kRopeRotDim = 2 * 3 * kRopeFreqDim; // 96 (out of 128 head_dim; dims 96..127 unrotated!)

bool fileExists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

void ensureDir(const std::string& dir) {
    mkdir(dir.c_str(), 0755);
}

std::string formatSplitFilename(const std::string& dir, int layerIdx, const char* part, const std::string& quantTag) {
    char buf[96];
    snprintf(buf, sizeof(buf), "/dit_block_%02d_%s_%s.mnn", layerIdx, part, quantTag.c_str());
    return dir + buf;
}

std::string formatFrameFilename(const std::string& dir, int frameIdx) {
    char buf[64];
    snprintf(buf, sizeof(buf), "/frame_%04d.png", frameIdx);
    return dir + buf;
}

// pi-Flow v2 flow shift: sigma = (shift * raw_t) / (1 + (shift - 1) * raw_t)
float applyFlowShift(float rawT, float shift) {
    if (rawT <= 0.0f)
        return 0.0f;
    if (rawT >= 1.0f)
        return 1.0f;
    return (shift * rawT) / (1.0f + (shift - 1.0f) * rawT);
}

bool saveRgbFramePng(const float* chwData, int height, int width, const std::string& path) {
    std::vector<uint8_t> bgr(static_cast<size_t>(height) * width * 3);
    const int hw = height * width;
    for (int i = 0; i < hw; ++i) {
        float r = std::max(0.0f, std::min(255.0f, (chwData[0 * hw + i] * 0.5f + 0.5f) * 255.0f));
        float g = std::max(0.0f, std::min(255.0f, (chwData[1 * hw + i] * 0.5f + 0.5f) * 255.0f));
        float b = std::max(0.0f, std::min(255.0f, (chwData[2 * hw + i] * 0.5f + 0.5f) * 255.0f));
        bgr[i * 3 + 0] = static_cast<uint8_t>(std::lround(b));
        bgr[i * 3 + 1] = static_cast<uint8_t>(std::lround(g));
        bgr[i * 3 + 2] = static_cast<uint8_t>(std::lround(r));
    }
    auto var = _Const(bgr.data(), {height, width, 3}, NHWC, halide_type_of<uint8_t>());
    return imwrite(path, var);
}

bool writeStereoWav32k(const std::vector<float>& pcmStereo, int sampleRate, const std::string& wavPath) {
    std::ofstream ofs(wavPath, std::ios::binary);
    if (!ofs.is_open())
        return false;
    const uint16_t numChannels = 2;
    const uint16_t bitsPerSample = 16;
    const uint32_t dataSize = static_cast<uint32_t>(pcmStereo.size() * sizeof(int16_t));
    const uint32_t riffSize = 36 + dataSize;
    const uint32_t byteRate = sampleRate * numChannels * bitsPerSample / 8;
    const uint16_t blockAlign = numChannels * bitsPerSample / 8;
    const uint32_t fmtSize = 16;
    const uint16_t audioFormat = 1;

    ofs.write("RIFF", 4);
    ofs.write(reinterpret_cast<const char*>(&riffSize), 4);
    ofs.write("WAVEfmt ", 8);
    ofs.write(reinterpret_cast<const char*>(&fmtSize), 4);
    ofs.write(reinterpret_cast<const char*>(&audioFormat), 2);
    ofs.write(reinterpret_cast<const char*>(&numChannels), 2);
    ofs.write(reinterpret_cast<const char*>(&sampleRate), 4);
    ofs.write(reinterpret_cast<const char*>(&byteRate), 4);
    ofs.write(reinterpret_cast<const char*>(&blockAlign), 2);
    ofs.write(reinterpret_cast<const char*>(&bitsPerSample), 2);
    ofs.write("data", 4);
    ofs.write(reinterpret_cast<const char*>(&dataSize), 4);

    std::vector<int16_t> s16(pcmStereo.size());
    for (size_t i = 0; i < pcmStereo.size(); ++i) {
        float v = std::max(-1.0f, std::min(1.0f, pcmStereo[i]));
        s16[i] = static_cast<int16_t>(v * 32767.0f);
    }
    ofs.write(reinterpret_cast<const char*>(s16.data()), dataSize);
    return ofs.good();
}

// Apply official 96-dim MiniMaxH3RotaryPosEmbed in-place to [1, H=56, N, D=128]
    static inline uint16_t floatToBf16(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        uint32_t lsb = (u >> 16) & 1u;
        return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
    }

    static inline float bf16ToFloat(uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    static inline void packFp32ToBf16(const float* src, uint16_t* dst, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = floatToBf16(src[i]);
        }
    }

    static inline void unpackBf16ToFp32(const uint16_t* src, float* dst, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = bf16ToFloat(src[i]);
        }
    }

    void applyMiniMaxH3RopeInPlaceBf16(uint16_t* qk, int numHeads, int seqLen, int headDim,
                                       const std::vector<float>& cos96, const std::vector<float>& sin96) {
        const int half = kRopeRotDim / 2; // 48
        for (int h = 0; h < numHeads; ++h) {
            for (int n = 0; n < seqLen; ++n) {
                uint16_t* row = qk + (static_cast<size_t>(h) * seqLen + n) * headDim;
                const float* c = cos96.data() + static_cast<size_t>(n) * kRopeRotDim;
                const float* s = sin96.data() + static_cast<size_t>(n) * kRopeRotDim;
                for (int k = 0; k < half; ++k) {
                    float x1 = bf16ToFloat(row[k]);
                    float x2 = bf16ToFloat(row[k + half]);
                    row[k] = floatToBf16(x1 * c[k] - x2 * s[k]);
                    row[k + half] = floatToBf16(x2 * c[k + half] + x1 * s[k + half]);
                }
                // Dims [96..127] remain unrotated per official MiniMaxH3RotaryPosEmbed
            }
        }
    }

} // namespace

PiH3Diffusion::PiH3Diffusion(std::string modelPath, DiffusionModelType modelType, MNNForwardType backendType,
                             int memoryMode)
    : Diffusion(modelPath, modelType, backendType, memoryMode) {
    mTextEncoderDir = modelPath + "/qwen3_vl_4b";
}

PiH3Diffusion::~PiH3Diffusion() = default;

bool PiH3Diffusion::detectModelLayout() {
    if (fileExists(formatSplitFilename(mModelPath, 0, "qkv", "int4"))) {
        mQuantTag = "int4";
        return true;
    }
    if (fileExists(formatSplitFilename(mModelPath, 0, "qkv", "int8"))) {
        mQuantTag = "int8";
        return true;
    }
    MNN_ERROR("PiH3Diffusion: dit_block_00_qkv_int4.mnn not found in %s\n", mModelPath.c_str());
    return false;
}

// Exact GPT-2 / Qwen byte-level BPE byte -> UTF-8 string mapping (handles ASCII, CJK, emoji, \t, \n)
static const std::array<std::string, 256>& getByteToBpeUtf8() {
    static const std::array<std::string, 256> table = []() {
        std::array<std::string, 256> t;
        std::array<bool, 256> direct{};
        for (int b = 33; b <= 126; ++b)
            direct[b] = true;
        for (int b = 161; b <= 172; ++b)
            direct[b] = true;
        for (int b = 174; b <= 255; ++b)
            direct[b] = true;
        auto cpToUtf8 = [](int cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            return s;
        };
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            int cp = direct[b] ? b : (256 + n++);
            t[b] = cpToUtf8(cp);
        }
        return t;
    }();
    return table;
}

bool PiH3Diffusion::loadTokenizer() {
    std::string txtPath = mTextEncoderDir + "/tokenizer.txt";
    if (!fileExists(txtPath)) {
        txtPath = mModelPath + "/tokenizer.txt";
    }
    std::ifstream ifs(txtPath);
    if (!ifs.is_open()) {
        MNN_PRINT("PiH3Diffusion: tokenizer.txt not found at %s, using fallback\n", txtPath.c_str());
        return false;
    }
    std::string line;
    for (int i = 0; i < 3; ++i) {
        if (!std::getline(ifs, line))
            return false;
    }
    int vocabSize = 0;
    if (!std::getline(ifs, line))
        return false;
    {
        std::istringstream iss(line);
        iss >> vocabSize;
    }
    if (vocabSize <= 0)
        vocabSize = 151669;
    mVocab.clear();
    mVocab.reserve(static_cast<size_t>(vocabSize));
    for (int id = 0; id < vocabSize && std::getline(ifs, line); ++id) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            mVocab[line] = id;
    }

    // Load true Qwen3 BPE merge ranks (P0 #5)
    mBpeRanks.clear();
    std::string mergesPath = mModelPath + "/qwen_bpe_merges.txt";
    if (!fileExists(mergesPath))
        mergesPath = mTextEncoderDir + "/qwen_bpe_merges.txt";
    std::ifstream mfs(mergesPath);
    if (mfs.is_open()) {
        mBpeRanks.reserve(160000);
        int rank = 0;
        while (std::getline(mfs, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (!line.empty())
                mBpeRanks[line] = rank++;
        }
    }

    // Load added/special tokens (including MiniMax-H3 dialogue tags <d>=151669, </d>=151670)
    mSpecialTokens.clear();
    std::string specPath = mModelPath + "/qwen_special_tokens.txt";
    if (!fileExists(specPath))
        specPath = mTextEncoderDir + "/qwen_special_tokens.txt";
    std::ifstream sfs(specPath);
    if (sfs.is_open()) {
        while (std::getline(sfs, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            size_t tab = line.find('\t');
            if (tab != std::string::npos) {
                int tid = std::stoi(line.substr(0, tab));
                std::string tok = line.substr(tab + 1);
                if (!tok.empty())
                    mSpecialTokens.emplace_back(tok, tid);
            }
        }
    } else {
        mSpecialTokens.emplace_back("<d>", 151669);
        mSpecialTokens.emplace_back("</d>", 151670);
    }
    // Sort special tokens longest-first so greedy special-token matching is unambiguous
    std::sort(mSpecialTokens.begin(), mSpecialTokens.end(),
              [](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
                  return a.first.size() > b.first.size();
              });

    mTokenizerLoaded = !mVocab.empty();
    MNN_PRINT("PiH3Diffusion: loaded Qwen3 byte-level BPE (vocab=%zu, merges=%zu, special=%zu)\n", mVocab.size(),
              mBpeRanks.size(), mSpecialTokens.size());
    return mTokenizerLoaded;
}

std::vector<int> PiH3Diffusion::tokenize(const std::string& text) const {
    std::vector<int> ids;
    if (!mTokenizerLoaded) {
        for (unsigned char c : text)
            ids.push_back(static_cast<int>(c));
        if (ids.empty())
            ids.push_back(151643);
        return ids;
    }

    const auto& b2u = getByteToBpeUtf8();

    auto bpeEncodeWord = [&](const std::string& word) {
        if (word.empty())
            return;
        std::vector<std::string> syms;
        syms.reserve(word.size());
        for (unsigned char b : word)
            syms.push_back(b2u[b]);

        if (!mBpeRanks.empty()) {
            while (syms.size() >= 2) {
                int bestRank = INT32_MAX;
                size_t bestIdx = std::string::npos;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    auto it = mBpeRanks.find(syms[i] + " " + syms[i + 1]);
                    if (it != mBpeRanks.end() && it->second < bestRank) {
                        bestRank = it->second;
                        bestIdx = i;
                    }
                }
                if (bestIdx == std::string::npos)
                    break;
                const std::string first = syms[bestIdx];
                const std::string second = syms[bestIdx + 1];
                std::vector<std::string> next;
                next.reserve(syms.size());
                for (size_t i = 0; i < syms.size();) {
                    if (i + 1 < syms.size() && syms[i] == first && syms[i + 1] == second) {
                        next.push_back(first + second);
                        i += 2;
                    } else {
                        next.push_back(syms[i]);
                        i += 1;
                    }
                }
                syms.swap(next);
            }
        }

        for (const auto& s : syms) {
            auto it = mVocab.find(s);
            if (it != mVocab.end()) {
                ids.push_back(it->second);
            } else {
                // Fallback byte-by-byte through b2u (always exists in Qwen vocab)
                for (unsigned char b : s) {
                    auto bit = mVocab.find(b2u[b]);
                    if (bit != mVocab.end())
                        ids.push_back(bit->second);
                }
            }
        }
    };

    // Pre-tokenize regular text into Qwen-style chunks (spaces attach to following word, digits/punct/newlines split)
    auto encodeRegular = [&](const std::string& seg) {
        size_t i = 0;
        const size_t n = seg.size();
        while (i < n) {
            size_t start = i;
            unsigned char c = static_cast<unsigned char>(seg[i]);
            if (c == '\r' || c == '\n') {
                while (i < n && (seg[i] == '\r' || seg[i] == '\n'))
                    ++i;
            } else if (c == ' ' || c == '\t') {
                // Attach single leading space to following word/letter (GPT-2/Qwen convention)
                ++i;
                if (i < n && (std::isalpha(static_cast<unsigned char>(seg[i])) ||
                              static_cast<unsigned char>(seg[i]) >= 0x80)) {
                    while (i < n && (std::isalpha(static_cast<unsigned char>(seg[i])) ||
                                     static_cast<unsigned char>(seg[i]) >= 0x80))
                        ++i;
                } else if (i < n && (seg[i] == ' ' || seg[i] == '\t')) {
                    while (i < n && (seg[i] == ' ' || seg[i] == '\t'))
                        ++i;
                }
            } else if (std::isalpha(c) || c >= 0x80) {
                while (i < n && (std::isalpha(static_cast<unsigned char>(seg[i])) ||
                                 static_cast<unsigned char>(seg[i]) >= 0x80))
                    ++i;
            } else if (std::isdigit(c)) {
                ++i; // Qwen pre-tokenizer splits digits individually (\p{N})
            } else {
                while (i < n && !std::isalnum(static_cast<unsigned char>(seg[i])) &&
                       static_cast<unsigned char>(seg[i]) < 0x80 && seg[i] != ' ' && seg[i] != '\t' &&
                       seg[i] != '\n' && seg[i] != '\r')
                    ++i;
            }
            bpeEncodeWord(seg.substr(start, i - start));
        }
    };

    // Official MiniMax-H3 tokenization: raw text (no chat template, no BOS/EOS, no 256-token truncation),
    // while preserving special/dialogue tokens (<d>, </d>, etc.)
    size_t pos = 0;
    size_t segStart = 0;
    while (pos < text.size()) {
        int matchedSpecId = -1;
        size_t matchedSpecLen = 0;
        for (const auto& sp : mSpecialTokens) {
            if (pos + sp.first.size() <= text.size() && text.compare(pos, sp.first.size(), sp.first) == 0) {
                matchedSpecId = sp.second;
                matchedSpecLen = sp.first.size();
                break;
            }
        }
        if (matchedSpecId >= 0) {
            if (pos > segStart)
                encodeRegular(text.substr(segStart, pos - segStart));
            ids.push_back(matchedSpecId);
            pos += matchedSpecLen;
            segStart = pos;
        } else {
            ++pos;
        }
    }
    if (segStart < text.size())
        encodeRegular(text.substr(segStart));

    if (ids.empty()) {
        ids.push_back(151643); // PAD_TOKEN
    }
    return ids;
}

void PiH3Diffusion::releaseLayerMemory() {
    auto exe = ExecutorScope::Current();
    if (exe)
        exe->gc(Executor::FULL);
}

bool PiH3Diffusion::load() {
    AUTOTIME;
    if (!detectModelLayout())
        return false;
    loadTokenizer();

    ScheduleConfig config;
    BackendConfig backendConfig;
    config.type = mBackendType;
    backendConfig.memory = BackendConfig::Memory_Low;
    backendConfig.power = BackendConfig::Power_High;
    // Stage 1 (Qwen3-VL-4B) uses Precision_Low on OpenCL; Stage 2-4 switch to Precision_High (FP32)
    backendConfig.precision =
        (mBackendType == MNN_FORWARD_OPENCL) ? BackendConfig::Precision_Low : BackendConfig::Precision_Normal;
    if (config.type == MNN_FORWARD_CPU) {
        config.numThread = 6;
    } else if (config.type == MNN_FORWARD_OPENCL) {
        config.mode = MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_FAST;
    } else {
        config.numThread = 4;
    }
    config.backendConfig = &backendConfig;

    auto exe = ExecutorScope::Current();
    exe->lazyEval = false;
    exe->setGlobalExecutorConfig(config.type, backendConfig, config.numThread);

    runtime_manager_.reset(Executor::RuntimeManager::createRuntimeManager(config));
    if (!runtime_manager_)
        return false;
    if (config.type == MNN_FORWARD_OPENCL) {
        runtime_manager_->setCache(mModelPath + "/.tempcache_pih3");
    }

    MNN_PRINT("PiH3Diffusion ready (quant=%s, layers=%d, backend=%d, tiled_flash_attn=ON)\n", mQuantTag.c_str(),
              mNumLayers, static_cast<int>(mBackendType));
    return true;
}

bool PiH3Diffusion::runTextEncode(const std::string& prompt, std::vector<float>& textEmbedsOut, int& seqLenOut) {
    AUTOTIME;
    std::vector<int> ids = tokenize(prompt);
    seqLenOut = static_cast<int>(ids.size());

    Module::Config cfg;
    cfg.shapeMutable = true;
    cfg.dynamic = false;

    // Preferred path: unified truncated 24-layer unnormalized Qwen3-VL-4B + ClipProj v3.1 (with token-0 sink_out)
    std::string unifiedPath = mModelPath + "/qwen3_vl_4b_clipproj_v31_" + mQuantTag + ".mnn";
    if (!fileExists(unifiedPath))
        unifiedPath = mModelPath + "/qwen3_vl_4b_clipproj_v31_int4.mnn";
    if (!fileExists(unifiedPath))
        unifiedPath = mModelPath + "/qwen3_vl_4b_clipproj_v31_int8.mnn";
    if (fileExists(unifiedPath)) {
        MNN_PRINT("PiH3Diffusion: running unified tapped Qwen3-VL-4B + ClipProj v3.1 FP32 (%s, seq=%d)\n",
                  unifiedPath.c_str(), seqLenOut);
        // Unnormalized layer-24 hidden states + sink_out (~16366) overflow OpenCL FP16; run in CPU FP32 (fast for
        // L<=256)
        ScheduleConfig cpuCfg;
        BackendConfig cpuBackendCfg;
        cpuCfg.type = MNN_FORWARD_CPU;
        cpuCfg.numThread = 6;
        cpuBackendCfg.precision = BackendConfig::Precision_High;
        cpuBackendCfg.memory = BackendConfig::Memory_Low;
        cpuCfg.backendConfig = &cpuBackendCfg;
        std::shared_ptr<Executor::RuntimeManager> cpuRt(Executor::RuntimeManager::createRuntimeManager(cpuCfg));
        std::unique_ptr<Module> encMod(Module::load({"input_ids"}, {"text_embeds"}, unifiedPath.c_str(), cpuRt, &cfg));
        if (!encMod) {
            MNN_ERROR("PiH3Diffusion: failed to load unified text encoder %s\n", unifiedPath.c_str());
            return false;
        }
        auto vIds = _Const(ids.data(), {1, seqLenOut}, NCHW, halide_type_of<int>());
        auto outs = encMod->onForward({vIds});
        if (outs.empty() || !outs[0].get()) {
            MNN_ERROR("PiH3Diffusion: unified text encoder forward failed\n");
            return false;
        }
        const float* ptr = outs[0]->readMap<float>();
        if (!ptr)
            return false;
        textEmbedsOut.resize(static_cast<size_t>(seqLenOut) * kTextDim);
        std::memcpy(textEmbedsOut.data(), ptr, textEmbedsOut.size() * sizeof(float));
        outs.clear();
        encMod.reset();
        cpuRt.reset();
        releaseLayerMemory();
        return true;
    }

    const int qwenDim = 2560;

    // 1. Dequantize token embeddings directly from Qwen3-VL-4B llm.mnn.weight (tie_embeddings: INT8, group=64)
    std::vector<float> inputEmbeds(static_cast<size_t>(seqLenOut) * qwenDim, 0.0f);
    {
        std::string weightPath = mTextEncoderDir + "/llm.mnn.weight";
        std::ifstream wfs(weightPath, std::ios::binary);
        if (wfs.is_open()) {
            const uint64_t weightBase = 2272396978ULL;
            const uint64_t scaleBase = 2661353138ULL;
            const int groupSize = 64;
            const int numGroups = qwenDim / groupSize;
            std::vector<int8_t> qRow(qwenDim);
            std::vector<float> qScaleZero(numGroups * 2);
            for (int t = 0; t < seqLenOut; ++t) {
                int tok = std::max(0, std::min(151935, ids[t]));
                wfs.seekg(static_cast<std::streamoff>(weightBase + static_cast<uint64_t>(tok) * qwenDim),
                          std::ios::beg);
                wfs.read(reinterpret_cast<char*>(qRow.data()), qwenDim);
                wfs.seekg(
                    static_cast<std::streamoff>(scaleBase + static_cast<uint64_t>(tok) * numGroups * 2 * sizeof(float)),
                    std::ios::beg);
                wfs.read(reinterpret_cast<char*>(qScaleZero.data()), numGroups * 2 * sizeof(float));
                float* dst = inputEmbeds.data() + static_cast<size_t>(t) * qwenDim;
                for (int g = 0; g < numGroups; ++g) {
                    float zero = qScaleZero[g * 2 + 0];
                    float scale = qScaleZero[g * 2 + 1];
                    for (int k = 0; k < groupSize; ++k) {
                        int idx = g * groupSize + k;
                        dst[idx] = static_cast<float>(qRow[idx]) * scale + zero;
                    }
                }
            }
        }
    }

    std::string qwenPath = mTextEncoderDir + "/llm.mnn";
    if (!fileExists(qwenPath))
        qwenPath = mModelPath + "/qwen3_vl_4b_" + mQuantTag + ".mnn";

    std::unique_ptr<Module> qwenMod(Module::load(
        {"input_ids", "attention_mask", "position_ids", "past_key_values", "logits_index", "deepstack_embeds"},
        {"hidden_states", "presents"}, qwenPath.c_str(), runtime_manager_, &cfg));
    if (!qwenMod) {
        MNN_ERROR("PiH3Diffusion: failed to load Qwen3-VL-4B MNN at %s\n", qwenPath.c_str());
        return false;
    }

    // 2. Step token-by-token with KV-cache so every prompt token gets its exact 2560-dim hidden state!
    std::vector<float> qwenBuf(static_cast<size_t>(seqLenOut) * qwenDim, 0.0f);
    VARP pastKv = _Input({36, 2, 1, 0, 8, 128}, NCHW, halide_type_of<float>());
    std::vector<float> zeroDeep(3 * qwenDim, 0.0f);
    int zeroIdx = 0;

    for (int t = 0; t < seqLenOut; ++t) {
        std::vector<float> mask(t + 1, 0.0f);
        int pos3[3] = {t, t, t};
        auto vIn = _Const(inputEmbeds.data() + static_cast<size_t>(t) * qwenDim, {1, 1, qwenDim}, NCHW,
                          halide_type_of<float>());
        auto vMask = _Const(mask.data(), {1, 1, 1, t + 1}, NCHW, halide_type_of<float>());
        auto vPos = _Const(pos3, {3, 1}, NCHW, halide_type_of<int>());
        auto vIdx = _Const(&zeroIdx, {1}, NCHW, halide_type_of<int>());
        auto vDeep = _Const(zeroDeep.data(), {3, 1, qwenDim}, NCHW, halide_type_of<float>());

        auto outs = qwenMod->onForward({vIn, vMask, vPos, pastKv, vIdx, vDeep});
        if (outs.size() < 2 || !outs[0].get() || !outs[1].get()) {
            MNN_ERROR("PiH3Diffusion: Qwen3-VL-4B step t=%d failed\n", t);
            return false;
        }
        const float* hPtr = outs[0]->readMap<float>();
        if (hPtr) {
            std::memcpy(qwenBuf.data() + static_cast<size_t>(t) * qwenDim, hPtr, qwenDim * sizeof(float));
        }
        pastKv = outs[1];
    }
    pastKv = nullptr;
    qwenMod.reset();
    releaseLayerMemory();

    // 3. Project [1, L, 2560] -> [1, L, 5120] via ClipProj v3.1
    std::string projPath = mModelPath + "/text_proj_" + mQuantTag + ".mnn";
    if (!fileExists(projPath))
        projPath = mModelPath + "/text_proj.mnn";
    std::unique_ptr<Module> projMod(
        Module::load({"qwen_hidden"}, {"text_embeds"}, projPath.c_str(), runtime_manager_, &cfg));
    if (!projMod)
        return false;

    auto vQwen = _Const(qwenBuf.data(), {1, seqLenOut, qwenDim}, NCHW, halide_type_of<float>());
    auto projOuts = projMod->onForward({vQwen});
    if (projOuts.empty() || !projOuts[0].get())
        return false;

    textEmbedsOut.resize(static_cast<size_t>(seqLenOut) * kTextDim);
    std::memcpy(textEmbedsOut.data(), projOuts[0]->readMap<float>(), textEmbedsOut.size() * sizeof(float));
    projOuts.clear();
    projMod.reset();
    releaseLayerMemory();
    return true;
}

bool PiH3Diffusion::runVideoVaeEncode(const std::string& imagePath, int width, int height,
                                      std::vector<float>& latentOut) {
    AUTOTIME;
    auto img = imread(imagePath);
    if (!img.get() || !img->getInfo())
        return false;
    auto info = img->getInfo();
    const int srcH = (info->dim.size() >= 2) ? info->dim[0] : 0;
    const int srcW = (info->dim.size() >= 2) ? info->dim[1] : 0;
    const int srcC = (info->dim.size() >= 3) ? info->dim[2] : 3;
    const uint8_t* srcPtr = img->readMap<uint8_t>();
    if (!srcPtr || srcH <= 0 || srcW <= 0)
        return false;

    // Pure CPU bilinear resize + BGR->RGB conversion (avoids MNN OpenCV OpenCL same-size resize/cvtColor returning zeros)
    const int hw = height * width;
    static constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> chw(static_cast<size_t>(3) * hw);
    double pixSum = 0.0;
    auto sampleBgr = [&](int sy, int sx, int ch) -> float {
        sy = std::max(0, std::min(srcH - 1, sy));
        sx = std::max(0, std::min(srcW - 1, sx));
        const uint8_t* p = srcPtr + (static_cast<size_t>(sy) * srcW + sx) * srcC;
        if (srcC == 1)
            return static_cast<float>(p[0]);
        return static_cast<float>(p[ch]);
    };
    const float scaleY = static_cast<float>(srcH) / static_cast<float>(height);
    const float scaleX = static_cast<float>(srcW) / static_cast<float>(width);
    for (int y = 0; y < height; ++y) {
        const float fy = (y + 0.5f) * scaleY - 0.5f;
        const int y0 = static_cast<int>(std::floor(fy));
        const int y1 = y0 + 1;
        const float wy = fy - y0;
        for (int x = 0; x < width; ++x) {
            const float fx = (x + 0.5f) * scaleX - 0.5f;
            const int x0 = static_cast<int>(std::floor(fx));
            const int x1 = x0 + 1;
            const float wx = fx - x0;
            float rgb[3];
            if (srcW == width && srcH == height) {
                const uint8_t* p = srcPtr + (static_cast<size_t>(y) * srcW + x) * srcC;
                if (srcC == 1) {
                    rgb[0] = rgb[1] = rgb[2] = static_cast<float>(p[0]);
                } else {
                    // MNN::CV::imread returns BGR (or BGRA)
                    rgb[0] = static_cast<float>(p[2]);
                    rgb[1] = static_cast<float>(p[1]);
                    rgb[2] = static_cast<float>(p[0]);
                }
            } else {
                // BGR -> RGB with bilinear interpolation
                const int bgrIdx[3] = {2, 1, 0};
                for (int c = 0; c < 3; ++c) {
                    const int bc = bgrIdx[c];
                    const float v00 = sampleBgr(y0, x0, bc);
                    const float v01 = sampleBgr(y0, x1, bc);
                    const float v10 = sampleBgr(y1, x0, bc);
                    const float v11 = sampleBgr(y1, x1, bc);
                    const float top = v00 + (v01 - v00) * wx;
                    const float bot = v10 + (v11 - v10) * wx;
                    rgb[c] = top + (bot - top) * wy;
                }
            }
            const int i = y * width + x;
            pixSum += (rgb[0] + rgb[1] + rgb[2]) / 3.0;
            chw[0 * hw + i] = (rgb[0] / 255.0f - kImgMean[0]) / kImgStd[0];
            chw[1 * hw + i] = (rgb[1] / 255.0f - kImgMean[1]) / kImgStd[1];
            chw[2 * hw + i] = (rgb[2] / 255.0f - kImgMean[2]) / kImgStd[2];
        }
    }
    MNN_PRINT("PiH3Diffusion: runVideoVaeEncode loaded %s (%dx%dx%d -> %dx%d, mean=%.1f)\n", imagePath.c_str(), srcW,
              srcH, srcC, width, height, pixSum / std::max(1, hw));

    Module::Config cfg;
    cfg.shapeMutable = true;
    cfg.dynamic = false;
    std::string vaePath = mModelPath + "/video_vae_encoder_" + mQuantTag + ".mnn";
    if (!fileExists(vaePath))
        vaePath = mModelPath + "/video_vae_encoder.mnn";
    // Always run single-frame Video VAE Encoder on CPU FP32: MNN OpenCL has reflect-padding issues on Adreno
    // that produce zeroed/corrupted keyframe latents (black frame 0), while CPU FP32 runs in ~3s and is bit-exact.
    ScheduleConfig vaeCpuCfg;
    BackendConfig vaeCpuBc;
    vaeCpuCfg.type = MNN_FORWARD_CPU;
    vaeCpuCfg.numThread = 6;
    vaeCpuBc.precision = BackendConfig::Precision_High;
    vaeCpuBc.memory = BackendConfig::Memory_Low;
    vaeCpuBc.power = BackendConfig::Power_High;
    vaeCpuCfg.backendConfig = &vaeCpuBc;
    std::shared_ptr<Executor::RuntimeManager> vaeCpuRt(Executor::RuntimeManager::createRuntimeManager(vaeCpuCfg));
    std::unique_ptr<Module> vaeMod(Module::load({"image"}, {"latent"}, vaePath.c_str(), vaeCpuRt, &cfg));
    if (!vaeMod)
        return false;

    auto vImg = _Const(chw.data(), {1, 3, 1, height, width}, NCHW, halide_type_of<float>());
    auto outs = vaeMod->onForward({vImg});
    if (outs.empty() || !outs[0].get())
        return false;

    // Official AutoencoderKLMiniMaxH3 per-channel normalization (vae/config.json)
    static constexpr float kLatentMean[24] = {
        0.858090341091156f,    -0.9606591463088989f, 1.0661640167236328f,   -0.5090325474739075f,
        -0.2727581858634949f,  -1.3675414323806763f, -0.2553254961967468f,  -0.26907554268836975f,
        -0.5376840829849243f,  -0.0464097298681736f, 0.6657370328903198f,   0.19690127670764923f,
        -0.5460608005523682f,  -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
        -0.30133944749832153f, 0.211341992020607f,   -1.1206848621368408f,  0.3581933379173279f,
        -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f,  0.7056031823158264f};
    static constexpr float kLatentStd[24] = {
        1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,  1.5636216402053833f,
        2.194143533706665f,  0.9653137922286987f, 1.0569885969161987f, 0.841948926448822f,   0.7729952931404114f,
        1.8955937623977661f, 0.946841835975647f,  0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f,
        0.6936293244361877f, 2.961095094680786f,  2.7694199085235595f, 3.0496184825897215f,  2.1088054180145265f,
        3.276226282119751f,  3.1627357006073f,    2.2816812992095947f, 2.6127843856811525f};

    const float* raw = outs[0]->readMap<float>(); // [1, 24, 1, hLat, wLat]
    const int hLat = height / 16;
    const int wLat = width / 16;
    const int hTok = hLat / kPatchH;
    const int wTok = wLat / kPatchW;
    const int patchDim = kVideoInChannels * kPatchH * kPatchW; // 96
    latentOut.resize(static_cast<size_t>(hTok) * wTok * patchDim);

    // Official patchify_video: [1, C, 1, hTok*2, wTok*2] -> einsum("nctrhpwq->nthwcrpq") -> [hTok*wTok, C*2*2]
    float latMin = 1e9f, latMax = -1e9f;
    double latSum = 0.0, latSq = 0.0;
    int nanCnt = 0;
    for (int ht = 0; ht < hTok; ++ht) {
        for (int wt = 0; wt < wTok; ++wt) {
            float* dst = latentOut.data() + static_cast<size_t>(ht * wTok + wt) * patchDim;
            for (int c = 0; c < kVideoInChannels; ++c) {
                const float invStd = 1.0f / kLatentStd[c];
                const float mean = kLatentMean[c];
                for (int ph = 0; ph < kPatchH; ++ph) {
                    const int y = ht * kPatchH + ph;
                    for (int pw = 0; pw < kPatchW; ++pw) {
                        const int x = wt * kPatchW + pw;
                        const float v = raw[(static_cast<size_t>(c) * hLat + y) * wLat + x];
                        const float nv = (v - mean) * invStd;
                        dst[(c * kPatchH + ph) * kPatchW + pw] = nv;
                        if (std::isnan(nv) || std::isinf(nv)) {
                            ++nanCnt;
                        } else {
                            if (nv < latMin) latMin = nv;
                            if (nv > latMax) latMax = nv;
                            latSum += nv;
                            latSq += static_cast<double>(nv) * nv;
                        }
                    }
                }
            }
        }
    }
    const double nValid = std::max(1.0, static_cast<double>(latentOut.size() - nanCnt));
    const double latMean = latSum / nValid;
    const double latStd = std::sqrt(std::max(0.0, latSq / nValid - latMean * latMean));
    MNN_PRINT("PiH3Diffusion: runVideoVaeEncode(%dx%d -> %d tok) min=%.3f max=%.3f mean=%.4f std=%.4f nan=%d\n",
              width, height, hTok * wTok, latMin, latMax, latMean, latStd, nanCnt);

    outs.clear();
    vaeMod.reset();
    releaseLayerMemory();
    return true;
}

// Official MiniMaxH3RotaryPosEmbed + PackedLayout:
// packed order [TEXT | COND_VIDEO | AUDIO | VIDEO], 96 rotary dims (3 * 16 * 2)
void PiH3Diffusion::computeMMRoPE(int tLat, int hTok, int wTok, int audioTokens, int textTokens,
                                  const std::vector<int>& condFrameIndices, std::vector<float>& cosOut,
                                  std::vector<float>& sinOut) const {
    const int condTokens = static_cast<int>(condFrameIndices.size()) * hTok * wTok;
    const int videoTokens = tLat * hTok * wTok;
    const int totalTokens = textTokens + condTokens + audioTokens + videoTokens;
    const double theta = 10000.0;

    std::vector<double> invFreq(kRopeFreqDim);
    for (int i = 0; i < kRopeFreqDim; ++i) {
        invFreq[i] = 1.0 / std::pow(theta, (2.0 * i) / static_cast<double>(2 * kRopeFreqDim));
    }

    // Official aspect-normalized spatial grid scaled by 32.0:
    // ratio = dim / sqrt(H*W), left = (1 - ratio) / 2, linspace(left, left + ratio, tok, endpoint=False) * 32.0
    const double hLat = static_cast<double>(hTok * kPatchH);
    const double wLat = static_cast<double>(wTok * kPatchW);
    const double sqrtArea = std::sqrt(hLat * wLat);
    const double hRatio = hLat / sqrtArea;
    const double wRatio = wLat / sqrtArea;
    const double hLeft = (1.0 - hRatio) * 0.5;
    const double wLeft = (1.0 - wRatio) * 0.5;

    std::vector<double> hGrid(hTok), wGrid(wTok);
    for (int h = 0; h < hTok; ++h) {
        hGrid[h] = (hLeft + static_cast<double>(h) * (hRatio / static_cast<double>(hTok))) * 32.0;
    }
    for (int w = 0; w < wTok; ++w) {
        wGrid[w] = (wLeft + static_cast<double>(w) * (wRatio / static_cast<double>(wTok))) * 32.0;
    }

    // Official non-uniform video temporal grid starting at origin = textTokens:
    // spans[i] = (5/3) * (1, 4, 4, 4, 4)[i % 5]
    static const double kFramesPerLatent[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
    const double kRopeFrameRescale = 5.0 / 3.0;
    std::vector<double> tGrid(tLat, static_cast<double>(textTokens));
    double accum = static_cast<double>(textTokens);
    for (int t = 0; t < tLat; ++t) {
        tGrid[t] = accum;
        accum += kRopeFrameRescale * kFramesPerLatent[t % 5];
    }

    cosOut.resize(static_cast<size_t>(totalTokens) * kRopeRotDim);
    sinOut.resize(static_cast<size_t>(totalTokens) * kRopeRotDim);

    auto fillRow = [&](int tokIdx, double pt, double ph, double pw) {
        float* cRow = cosOut.data() + static_cast<size_t>(tokIdx) * kRopeRotDim;
        float* sRow = sinOut.data() + static_cast<size_t>(tokIdx) * kRopeRotDim;
        const int half = 3 * kRopeFreqDim; // 48
        for (int k = 0; k < kRopeFreqDim; ++k) {
            double at = pt * invFreq[k];
            double ah = ph * invFreq[k];
            double aw = pw * invFreq[k];
            cRow[k] = cRow[half + k] = static_cast<float>(std::cos(at));
            sRow[k] = sRow[half + k] = static_cast<float>(std::sin(at));
            cRow[kRopeFreqDim + k] = cRow[half + kRopeFreqDim + k] = static_cast<float>(std::cos(ah));
            sRow[kRopeFreqDim + k] = sRow[half + kRopeFreqDim + k] = static_cast<float>(std::sin(ah));
            cRow[2 * kRopeFreqDim + k] = cRow[half + 2 * kRopeFreqDim + k] = static_cast<float>(std::cos(aw));
            sRow[2 * kRopeFreqDim + k] = sRow[half + 2 * kRopeFreqDim + k] = static_cast<float>(std::sin(aw));
        }
    };

    int idx = 0;
    // 1. Text tokens: (tx, 0, 0)
    for (int tx = 0; tx < textTokens; ++tx) {
        fillRow(idx++, static_cast<double>(tx), 0.0, 0.0);
    }
    // 1b. Keyframe condition tokens (fl2va / i2va): right after text, sharing target spatial grid
    for (int fIdx : condFrameIndices) {
        const double condT = static_cast<double>(textTokens) + kRopeFrameRescale * static_cast<double>(fIdx);
        for (int h = 0; h < hTok; ++h) {
            for (int w = 0; w < wTok; ++w) {
                fillRow(idx++, condT, hGrid[h], wGrid[w]);
            }
        }
    }
    // 2. Audio tokens: channel-major, time = textTokens + a, height = 0, width = wGrid[0] / wGrid[-1]
    const int audioPerCh = std::max(1, audioTokens / 2);
    for (int a = 0; a < audioTokens; ++a) {
        int ch = a / audioPerCh;
        int posInCh = a % audioPerCh;
        double pt = static_cast<double>(textTokens + posInCh);
        double pw = (ch == 0) ? wGrid.front() : wGrid.back();
        fillRow(idx++, pt, 0.0, pw);
    }
    // 3. Video tokens: (tGrid[t], hGrid[h], wGrid[w])
    for (int t = 0; t < tLat; ++t) {
        for (int h = 0; h < hTok; ++h) {
            for (int w = 0; w < wTok; ++w) {
                fillRow(idx++, tGrid[t], hGrid[h], wGrid[w]);
            }
        }
    }
}

bool PiH3Diffusion::loadAdaLnTableForLayer(int layerIdx, float tVal, std::vector<float>& modOut) const {
    const size_t perLayerElems = static_cast<size_t>(3) * 6 * kHiddenSize;
    modOut.assign(perLayerElems, 0.0f);

    std::string tablePath = mModelPath + "/adaln_t_table.bin";
    std::ifstream ifs(tablePath, std::ios::binary);
    if (!ifs.is_open())
        return false;

    int32_t header[2] = {0, 0};
    ifs.read(reinterpret_cast<char*>(header), sizeof(header));
    int32_t numBins = std::max(1, header[1]);
    std::vector<float> tValues(numBins);
    ifs.read(reinterpret_cast<char*>(tValues.data()), numBins * sizeof(float));

    int bestBin = 0;
    float bestDist = std::fabs(tValues[0] - tVal);
    for (int b = 1; b < numBins; ++b) {
        float d = std::fabs(tValues[b] - tVal);
        if (d < bestDist) {
            bestDist = d;
            bestBin = b;
        }
    }
    if (bestDist > 1e-4f && layerIdx == 0) {
        MNN_ERROR("PiH3Diffusion: adaln_t_table.bin missing exact bin for t=%.6f (nearest=%.6f, dist=%.6f)\n", tVal,
                  tValues[bestBin], bestDist);
    }

    const size_t headerBytes = sizeof(header) + static_cast<size_t>(numBins) * sizeof(float);
    const size_t offsetBytes =
        headerBytes + (static_cast<size_t>(layerIdx) * numBins + bestBin) * perLayerElems * sizeof(float);
    ifs.seekg(static_cast<std::streamoff>(offsetBytes), std::ios::beg);
    ifs.read(reinterpret_cast<char*>(modOut.data()), perLayerElems * sizeof(float));
    return ifs.good();
}

bool PiH3Diffusion::runDitLayerStreaming(const PiH3Request& req, const std::vector<float>& textEmbeds, int textLen,
                                         const std::vector<float>& firstFrameLatent,
                                         const std::vector<float>& lastFrameLatent,
                                         std::vector<float>& finalVideoFeaturesOut,
                                         std::vector<float>& finalAudioLatentOut, PiH3ProgressCallback progressCb) {
    AUTOTIME;
    const int alignedFrames = alignFrameCount(req.frames);
    const int tLat = videoLatentT(alignedFrames);
    const int hLat = req.height / 16;
    const int wLat = req.width / 16;
    const int hTok = hLat / kPatchH;
    const int wTok = wLat / kPatchW;
    const int videoTokens = tLat * hTok * wTok;
    // Official stereo audio token count: 2 * T_a where T_a = round(F / 24 * 40) (P0 #3)
    const int audioTimeSteps =
        req.enableAudio ? std::max(1, static_cast<int>(std::lround((static_cast<double>(alignedFrames) / kFps) * 40.0)))
                        : 0;
    const int audioTokens = req.enableAudio ? (2 * audioTimeSteps) : 0;

    const int videoPatchDim = kVideoInChannels * kPatchH * kPatchW; // 96
    const size_t singleFramePatchElems = static_cast<size_t>(hTok) * wTok * videoPatchDim;

    // Official FL2VA/I2VA keyframe conditioning: separate cond tokens packed right after text
    std::vector<int> condFrameIndices;
    std::vector<float> condVideoLatent;
    auto appendCondFrame = [&](int frameIdx, const std::vector<float>& lat) {
        if (lat.size() < singleFramePatchElems)
            return;
        condFrameIndices.push_back(frameIdx);
        const size_t base = condVideoLatent.size();
        condVideoLatent.resize(base + singleFramePatchElems);
        // Independent seed for cond noise so it is uncorrelated with main video latent noise (P2 #14)
        const uint32_t baseSeed = (req.seed >= 0 ? static_cast<uint32_t>(req.seed) : 42u);
        std::mt19937 condRng(baseSeed ^ (0x9e3779b9u + static_cast<uint32_t>(frameIdx)));
        std::normal_distribution<float> condNorm(0.0f, 1.0f);
        constexpr float kVisCondAug = 0.999f;
        for (size_t i = 0; i < singleFramePatchElems; ++i) {
            condVideoLatent[base + i] = kVisCondAug * lat[i] + (1.0f - kVisCondAug) * condNorm(condRng);
        }
    };
    if (req.mode == PiH3Mode::I2VA || req.mode == PiH3Mode::FL2VA) {
        appendCondFrame(0, firstFrameLatent);
    }
    if (req.mode == PiH3Mode::FL2VA && alignedFrames > 1) {
        appendCondFrame(alignedFrames - 1, lastFrameLatent);
    }
    const int condTokens = static_cast<int>(condFrameIndices.size()) * hTok * wTok;
    const int totalTokens = textLen + condTokens + audioTokens + videoTokens;

    std::vector<float> videoLatent(static_cast<size_t>(videoTokens) * videoPatchDim);
    std::vector<float> audioLatent(static_cast<size_t>(std::max(1, audioTokens)) * kAudioInChannels);

    std::mt19937 rng(req.seed >= 0 ? static_cast<uint32_t>(req.seed) : 42u);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (float& v : videoLatent)
        v = norm(rng);
    for (float& a : audioLatent)
        a = norm(rng);

    std::vector<float> ropeCos96, ropeSin96;
    computeMMRoPE(tLat, hTok, wTok, audioTokens, textLen, condFrameIndices, ropeCos96, ropeSin96);

    // Official SEG_TAG: [TEXT (tag=1 @ t_v), COND_VIDEO (tag=0 @ max(t_v,0.999)), AUDIO (tag=2 @ t_a), VIDEO (tag=0 @ t_v)]
    std::vector<int> modalityIds(totalTokens, 0);
    for (int i = 0; i < textLen; ++i)
        modalityIds[i] = 1;
    for (int i = 0; i < condTokens; ++i)
        modalityIds[textLen + i] = 0;
    for (int i = 0; i < audioTokens; ++i)
        modalityIds[textLen + condTokens + i] = 2;
    for (int i = 0; i < videoTokens; ++i)
        modalityIds[textLen + condTokens + audioTokens + i] = 0;

    // Official pi-H3 1.5 schedule: max_raw_t=1.0, final_step_size_scale=0.5
    const int steps = (req.steps <= 2) ? 2 : 4;
    const float baseSeg = 1.0f / (static_cast<float>(steps) - 0.5f);

    Module::Config cfg;
    cfg.shapeMutable = true;
    cfg.dynamic = false;

    // Load shared weightless OpenCL Q-tiled FlashAttention kernel ONCE (1.2 KB!)
    // Note: MiniMax-H3 DiT is trained in BF16 and overflows OpenCL FP16 (max 65504) -> NaN/black frames
    // (verified on Adreno 740: Precision_Normal produced black frames with only 2.8% speedup). Keep FP32.
    std::string tilePath = mModelPath + "/attn_tile.mnn";
    std::unique_ptr<Module> attnTileMod(
        Module::load({"q_chunk", "k", "v"}, {"attn_out"}, tilePath.c_str(), runtime_manager_, &cfg));
    if (!attnTileMod) {
        MNN_ERROR("PiH3Diffusion: failed to load %s\n", tilePath.c_str());
        return false;
    }

    // Choose head-chunk size + Q-tile size so OpenCL K/V + scores stay compact even at 1.0 MP x 5s (~28.8k tokens):
    // - headChunk=8 (7 groups) shrinks GPU K/V mirror 7x (1.65 GB -> 236 MB at 28.8k tokens) with exact FP32 math!
    // - qTileSize scales so [headChunk, qTileSize, totalTokens] * 4 bytes <= 130 MB.
    const int headChunk = (totalTokens <= 4096) ? kNumHeads : ((totalTokens <= 16384) ? 14 : 8);
    const int qTileSize =
    (totalTokens <= 1024) ? totalTokens : ((totalTokens <= 4096) ? 256 : ((totalTokens <= 16384) ? 128 : 128));
    const int ffnChunk = std::max(512, req.ffnChunkSize);
    MNN_PRINT(
        "PiH3Diffusion: BF16 CPU buffers + Head-Chunked FP32 OpenCL Attn (tokens=%d, headChunk=%d, qTile=%d, "
        "ffnChunk=%d, Power_High)\n",
        totalTokens, headChunk, qTileSize, ffnChunk);

    for (int step = 0; step < steps; ++step) {
        if (mCancelled.load())
            return false;

        const float rawT = std::max(0.0f, 1.0f - step * baseSeg);
        const float nextRawT = (step == steps - 1) ? 0.0f : std::max(0.0f, 1.0f - (step + 1) * baseSeg);
        const float sigmaVideo = applyFlowShift(rawT, 12.0f);
        const float sigmaVideoNext = applyFlowShift(nextRawT, 12.0f);
        const float dtVideo = sigmaVideo - sigmaVideoNext;

        const float sigmaAudio = applyFlowShift(rawT, 3.0f);
        const float sigmaAudioNext = applyFlowShift(nextRawT, 3.0f);
        const float dtAudio = sigmaAudio - sigmaAudioNext;

        // Official transformer timestep convention: t = 1 - sigma
        const float tVideo = 1.0f - sigmaVideo;
        const float tAudio = 1.0f - sigmaAudio;
        const float tText = 1.0f;

        // 1. Input projection -> packed hidden [TEXT, COND_VIDEO, AUDIO, VIDEO] stored in BF16 (50% CPU RAM)
        std::vector<uint16_t> hidden(static_cast<size_t>(totalTokens) * kHiddenSize, 0);
        {
            std::string inProjPath = mModelPath + "/dit_in_proj_" + mQuantTag + ".mnn";
            if (!fileExists(inProjPath))
                inProjPath = mModelPath + "/dit_in_proj.mnn";
            std::unique_ptr<Module> inMod(Module::load({"video_latents", "audio_latents", "text_embeds"},
                                                       {"hidden_states"}, inProjPath.c_str(), runtime_manager_, &cfg));
            if (!inMod)
                return false;

            // Concatenate [COND_VIDEO, VIDEO] so dit_in_proj projects both via video_patch_proj
            const int allVideoTokens = condTokens + videoTokens;
            std::vector<float> allVideoLatent(static_cast<size_t>(allVideoTokens) * videoPatchDim);
            if (condTokens > 0) {
                std::memcpy(allVideoLatent.data(), condVideoLatent.data(),
                            static_cast<size_t>(condTokens) * videoPatchDim * sizeof(float));
            }
            std::memcpy(allVideoLatent.data() + static_cast<size_t>(condTokens) * videoPatchDim, videoLatent.data(),
                        static_cast<size_t>(videoTokens) * videoPatchDim * sizeof(float));

            auto vVid =
                _Const(allVideoLatent.data(), {1, allVideoTokens, videoPatchDim}, NCHW, halide_type_of<float>());
            auto vAud = _Const(audioLatent.data(), {1, std::max(1, audioTokens), kAudioInChannels}, NCHW,
                               halide_type_of<float>());
            auto vTxt = _Const(textEmbeds.data(), {1, textLen, kTextDim}, NCHW, halide_type_of<float>());
            auto outs = inMod->onForward({vVid, vAud, vTxt});
            if (outs.empty() || !outs[0].get())
                return false;
            const float* rawOut = outs[0]->readMap<float>();
            // dit_in_proj outputs [COND_VIDEO, VIDEO, AUDIO, TEXT]; reorder & pack BF16 -> [TEXT, COND_VIDEO, AUDIO,
            // VIDEO]
            const size_t cOff = 0;
            const size_t vOff = static_cast<size_t>(condTokens) * kHiddenSize;
            const size_t aOff = static_cast<size_t>(allVideoTokens) * kHiddenSize;
            const size_t tOff = static_cast<size_t>(allVideoTokens + std::max(1, audioTokens)) * kHiddenSize;
            packFp32ToBf16(rawOut + tOff, hidden.data(), static_cast<size_t>(textLen) * kHiddenSize);
            if (condTokens > 0) {
                packFp32ToBf16(rawOut + cOff, hidden.data() + static_cast<size_t>(textLen) * kHiddenSize,
                               static_cast<size_t>(condTokens) * kHiddenSize);
            }
            if (audioTokens > 0) {
                packFp32ToBf16(rawOut + aOff, hidden.data() + static_cast<size_t>(textLen + condTokens) * kHiddenSize,
                               static_cast<size_t>(audioTokens) * kHiddenSize);
            }
            packFp32ToBf16(rawOut + vOff,
                           hidden.data() + static_cast<size_t>(textLen + condTokens + audioTokens) * kHiddenSize,
                           static_cast<size_t>(videoTokens) * kHiddenSize);
            outs.clear();
            inMod.reset();
            releaseLayerMemory();
        }

        // 1b. Run 2-layer MiniMaxH3TokenRefiner on text stream (prefer INT8 for small aux module quality)
        {
            std::string refinerPath = mModelPath + "/token_refiner_int8.mnn";
            if (!fileExists(refinerPath))
                refinerPath = mModelPath + "/token_refiner_" + mQuantTag + ".mnn";
            if (!fileExists(refinerPath))
                refinerPath = mModelPath + "/token_refiner_int4.mnn";
            if (!fileExists(refinerPath))
                refinerPath = mModelPath + "/token_refiner.mnn";
            if (fileExists(refinerPath) && textLen > 0) {
                std::unique_ptr<Module> refMod(
                    Module::load({"text_embeds"}, {"refined_text"}, refinerPath.c_str(), runtime_manager_, &cfg));
                if (refMod) {
                    std::vector<float> txtFp32(static_cast<size_t>(textLen) * kHiddenSize);
                    unpackBf16ToFp32(hidden.data(), txtFp32.data(), txtFp32.size());
                    auto vTxt = _Const(txtFp32.data(), {1, textLen, kHiddenSize}, NCHW, halide_type_of<float>());
                    auto outs = refMod->onForward({vTxt});
                    if (!outs.empty() && outs[0].get()) {
                        const float* ptr = outs[0]->readMap<float>();
                        if (ptr) {
                            packFp32ToBf16(ptr, hidden.data(), static_cast<size_t>(textLen) * kHiddenSize);
                        }
                    }
                    outs.clear();
                    refMod.reset();
                    releaseLayerMemory();
                }
            }
        }

        // Reusable small chunk FP32 staging buffers (only ~22 MB for ffnChunk=1024)
        std::vector<float> chunkHiddenFp32(static_cast<size_t>(ffnChunk) * kHiddenSize);
        std::vector<float> chunkAttnFp32(static_cast<size_t>(ffnChunk) * kInnerDim);

        // 2. Strict Layer-by-Layer Streaming across 50 Split DiT blocks (QKV -> OpenCL Tiled Attn -> Chunked FFN)
        for (int layer = 0; layer < mNumLayers; ++layer) {
            if (mCancelled.load())
                return false;

            if (progressCb) {
                PiH3Progress p;
                p.stage = "dit_denoise";
                p.currentStep = step + 1;
                p.totalSteps = steps;
                p.currentLayer = layer + 1;
                p.totalLayers = mNumLayers;
                float frac = static_cast<float>(step * mNumLayers + layer) / static_cast<float>(steps * mNumLayers);
                p.overallPercent = 15 + static_cast<int>(frac * 70.0f);
                p.message = "Step " + std::to_string(step + 1) + "/" + std::to_string(steps) + " • Layer " +
                            std::to_string(layer + 1) + "/" + std::to_string(mNumLayers);
                progressCb(p);
            }

            // Official AdaLN modulation (P0 #4):
            //   mod[0] = video (tag=0 @ tVideo), mod[1] = text (tag=1 @ tVideo), mod[2] = audio (tag=2 @ tAudio)
            //   cond rows (I2VA/FL2VA) use tag=0 @ max(tVideo, 0.999) via separate adalnModCond
            std::vector<float> modVid, modAud, modCond;
            loadAdaLnTableForLayer(layer, tVideo, modVid);
            loadAdaLnTableForLayer(layer, tAudio, modAud);
            const size_t modSlot = static_cast<size_t>(6) * kHiddenSize;
            std::vector<float> adalnMod(3 * modSlot);
            std::memcpy(adalnMod.data() + 0 * modSlot, modVid.data() + 0 * modSlot, modSlot * sizeof(float));
            std::memcpy(adalnMod.data() + 1 * modSlot, modVid.data() + 1 * modSlot, modSlot * sizeof(float));
            std::memcpy(adalnMod.data() + 2 * modSlot, modAud.data() + 2 * modSlot, modSlot * sizeof(float));
            std::vector<float> adalnModCond;
            if (condTokens > 0) {
                loadAdaLnTableForLayer(layer, std::max(tVideo, 0.999f), modCond);
                adalnModCond = adalnMod;
                std::memcpy(adalnModCond.data() + 0 * modSlot, modCond.data() + 0 * modSlot, modSlot * sizeof(float));
            }

            // Helper: split [0..totalTokens) into non-cond and cond ranges so cond rows get exact t=0.999 modulation
            std::vector<std::tuple<int, int, bool>> segRanges;
            if (condTokens > 0) {
                if (textLen > 0)
                    segRanges.emplace_back(0, textLen, false);
                segRanges.emplace_back(textLen, textLen + condTokens, true);
                if (textLen + condTokens < totalTokens)
                    segRanges.emplace_back(textLen + condTokens, totalTokens, false);
            } else {
                segRanges.emplace_back(0, totalTokens, false);
            }

            // 2a. QKV projection (chunked over tokens, packed into BF16 [56, N, 128] for Q, K, V)
            const size_t qkvElems = static_cast<size_t>(kNumHeads) * totalTokens * kHeadDim;
            std::vector<uint16_t> qBuf(qkvElems), kBuf(qkvElems), vBuf(qkvElems);
            {
                std::string qkvPath = formatSplitFilename(mModelPath, layer, "qkv", mQuantTag);
                std::unique_ptr<Module> qkvMod(Module::load({"hidden_states", "adaln_mod", "modality_ids"},
                                                            {"q", "k", "v"}, qkvPath.c_str(), runtime_manager_, &cfg));
                if (!qkvMod) {
                    MNN_ERROR("PiH3Diffusion: failed to load %s\n", qkvPath.c_str());
                    return false;
                }
                auto vModMain = _Const(adalnMod.data(), {3, 6, kHiddenSize}, NCHW, halide_type_of<float>());
                VARP vModCond = (condTokens > 0)
                                    ? _Const(adalnModCond.data(), {3, 6, kHiddenSize}, NCHW, halide_type_of<float>())
                                    : vModMain;
                for (const auto& seg : segRanges) {
                    int segStart = std::get<0>(seg);
                    int segEnd = std::get<1>(seg);
                    VARP vModUse = std::get<2>(seg) ? vModCond : vModMain;
                    for (int off = segStart; off < segEnd; off += ffnChunk) {
                        int len = std::min(ffnChunk, segEnd - off);
                        unpackBf16ToFp32(hidden.data() + static_cast<size_t>(off) * kHiddenSize,
                                         chunkHiddenFp32.data(), static_cast<size_t>(len) * kHiddenSize);
                        auto vH = _Const(chunkHiddenFp32.data(), {1, len, kHiddenSize}, NCHW, halide_type_of<float>());
                        auto vMids = _Const(modalityIds.data() + off, {len}, NCHW, halide_type_of<int>());
                        auto outs = qkvMod->onForward({vH, vModUse, vMids});
                        if (outs.size() < 3)
                            return false;
                        const float* pq = outs[0]->readMap<float>();
                        const float* pk = outs[1]->readMap<float>();
                        const float* pv = outs[2]->readMap<float>();
                        for (int h = 0; h < kNumHeads; ++h) {
                            const size_t dstOff = (static_cast<size_t>(h) * totalTokens + off) * kHeadDim;
                            const size_t srcOff = static_cast<size_t>(h) * len * kHeadDim;
                            const size_t count = static_cast<size_t>(len) * kHeadDim;
                            packFp32ToBf16(pq + srcOff, qBuf.data() + dstOff, count);
                            packFp32ToBf16(pk + srcOff, kBuf.data() + dstOff, count);
                            packFp32ToBf16(pv + srcOff, vBuf.data() + dstOff, count);
                        }
                    }
                }
                qkvMod.reset();
                releaseLayerMemory();
            }

            // Apply exact 96-dim MiniMax-H3 3D RoPE in-place on BF16 Q/K (FP32 trig math)
            applyMiniMaxH3RopeInPlaceBf16(qBuf.data(), kNumHeads, totalTokens, kHeadDim, ropeCos96, ropeSin96);
            applyMiniMaxH3RopeInPlaceBf16(kBuf.data(), kNumHeads, totalTokens, kHeadDim, ropeCos96, ropeSin96);

            // 2b. Head-Chunked + Q-Tiled OpenCL FP32 FlashAttention (tiny GPU K/V footprint even at 28.8k tokens!)
            std::vector<uint16_t> attnOut(static_cast<size_t>(totalTokens) * kInnerDim);
            {
                        std::vector<float> kGroupFp32(static_cast<size_t>(headChunk) * totalTokens * kHeadDim);
                        std::vector<float> vGroupFp32(static_cast<size_t>(headChunk) * totalTokens * kHeadDim);
                        std::vector<float> qTileFp32(static_cast<size_t>(headChunk) * qTileSize * kHeadDim);
                        for (int hOff = 0; hOff < kNumHeads; hOff += headChunk) {
                            const int bh = std::min(headChunk, kNumHeads - hOff);
                            const size_t kvGroupElems = static_cast<size_t>(bh) * totalTokens * kHeadDim;
                            const size_t kvSrcOff = static_cast<size_t>(hOff) * totalTokens * kHeadDim;
                            unpackBf16ToFp32(kBuf.data() + kvSrcOff, kGroupFp32.data(), kvGroupElems);
                            unpackBf16ToFp32(vBuf.data() + kvSrcOff, vGroupFp32.data(), kvGroupElems);
                            {
                                auto vK = _Const(kGroupFp32.data(), {1, bh, totalTokens, kHeadDim}, NCHW,
                                                 halide_type_of<float>());
                                auto vV = _Const(vGroupFp32.data(), {1, bh, totalTokens, kHeadDim}, NCHW,
                                                 halide_type_of<float>());
                                for (int qOff = 0; qOff < totalTokens; qOff += qTileSize) {
                                    const int bq = std::min(qTileSize, totalTokens - qOff);
                                    for (int h = 0; h < bh; ++h) {
                                        unpackBf16ToFp32(qBuf.data() +
                                                             (static_cast<size_t>(hOff + h) * totalTokens + qOff) *
                                                                 kHeadDim,
                                                         qTileFp32.data() + static_cast<size_t>(h) * bq * kHeadDim,
                                                         static_cast<size_t>(bq) * kHeadDim);
                                    }
                                    auto vQ =
                                        _Const(qTileFp32.data(), {1, bh, bq, kHeadDim}, NCHW, halide_type_of<float>());
                                    auto outs = attnTileMod->onForward({vQ, vK, vV});
                                    if (outs.empty() || !outs[0].get()) {
                                        MNN_ERROR(
                                            "PiH3Diffusion: attn_tile forward failed at layer=%d hOff=%d qOff=%d\n",
                                            layer, hOff, qOff);
                                        return false;
                                    }
                                    const float* po = outs[0]->readMap<float>(); // [1, bh, bq, 128]
                                    for (int i = 0; i < bq; ++i) {
                                        uint16_t* dst = attnOut.data() + static_cast<size_t>(qOff + i) * kInnerDim +
                                                        hOff * kHeadDim;
                                        for (int h = 0; h < bh; ++h) {
                                            packFp32ToBf16(po + (static_cast<size_t>(h) * bq + i) * kHeadDim,
                                                           dst + h * kHeadDim, kHeadDim);
                                        }
                                    }
                                }
                            }
                                if (headChunk < kNumHeads) {
                                    releaseLayerMemory();
                                }
                            }
                        }
                        qBuf.clear();
                        qBuf.shrink_to_fit();
                        kBuf.clear();
                        kBuf.shrink_to_fit();
                        vBuf.clear();
                        vBuf.shrink_to_fit();
                        releaseLayerMemory();

                        // 2c. OutProj + Chunked SwiGLU FFN
                        {
                            std::string ffnPath = formatSplitFilename(mModelPath, layer, "ffn", mQuantTag);
                            std::unique_ptr<Module> ffnMod(
                                Module::load({"hidden_states", "attn_out", "adaln_mod", "modality_ids"}, {"hidden_out"},
                                             ffnPath.c_str(), runtime_manager_, &cfg));
                            if (!ffnMod) {
                                MNN_ERROR("PiH3Diffusion: failed to load %s\n", ffnPath.c_str());
                                return false;
                            }
                            auto vModMain = _Const(adalnMod.data(), {3, 6, kHiddenSize}, NCHW, halide_type_of<float>());
                            VARP vModCond =
                                (condTokens > 0)
                                    ? _Const(adalnModCond.data(), {3, 6, kHiddenSize}, NCHW, halide_type_of<float>())
                                    : vModMain;
                            for (const auto& seg : segRanges) {
                                int segStart = std::get<0>(seg);
                                int segEnd = std::get<1>(seg);
                                VARP vModUse = std::get<2>(seg) ? vModCond : vModMain;
                                for (int off = segStart; off < segEnd; off += ffnChunk) {
                                    int len = std::min(ffnChunk, segEnd - off);
                                    unpackBf16ToFp32(hidden.data() + static_cast<size_t>(off) * kHiddenSize,
                                                     chunkHiddenFp32.data(), static_cast<size_t>(len) * kHiddenSize);
                                    unpackBf16ToFp32(attnOut.data() + static_cast<size_t>(off) * kInnerDim,
                                                     chunkAttnFp32.data(), static_cast<size_t>(len) * kInnerDim);
                                    auto vH = _Const(chunkHiddenFp32.data(), {1, len, kHiddenSize}, NCHW,
                                                     halide_type_of<float>());
                                    auto vA = _Const(chunkAttnFp32.data(), {1, len, kInnerDim}, NCHW,
                                                     halide_type_of<float>());
                                    auto vMids = _Const(modalityIds.data() + off, {len}, NCHW, halide_type_of<int>());
                                    auto outs = ffnMod->onForward({vH, vA, vModUse, vMids});
                                    if (outs.empty() || !outs[0].get())
                                        return false;
                                    packFp32ToBf16(outs[0]->readMap<float>(),
                                                   hidden.data() + static_cast<size_t>(off) * kHiddenSize,
                                                   static_cast<size_t>(len) * kHiddenSize);
                                }
                            }
                            ffnMod.reset();
                            releaseLayerMemory();
                        }
                    }

                    const size_t audioRowStart = static_cast<size_t>(textLen + condTokens);
                    const size_t videoRowStart = static_cast<size_t>(textLen + condTokens + audioTokens);

                    if (step == steps - 1) {
                        finalVideoFeaturesOut.resize(static_cast<size_t>(videoTokens) * kHiddenSize);
                        unpackBf16ToFp32(hidden.data() + videoRowStart * kHiddenSize, finalVideoFeaturesOut.data(),
                                         finalVideoFeaturesOut.size());
                    }

                    // 3. Output projection & Official Euler Flow Update (chunked to avoid 619 MB spike, prefer INT8
                    // out_proj)
                    {
                        std::string outProjPath = mModelPath + "/dit_out_proj_int8.mnn";
                        if (!fileExists(outProjPath))
                            outProjPath = mModelPath + "/dit_out_proj_" + mQuantTag + ".mnn";
                        if (!fileExists(outProjPath))
                            outProjPath = mModelPath + "/dit_out_proj.mnn";
                        std::unique_ptr<Module> outMod(Module::load({"hidden_states"}, {"video_vel", "audio_vel"},
                                                                    outProjPath.c_str(), runtime_manager_, &cfg));
                        if (!outMod)
                            return false;

                            // Project video tokens in chunks
                            for (int off = 0; off < videoTokens; off += ffnChunk) {
                                int len = std::min(ffnChunk, videoTokens - off);
                                unpackBf16ToFp32(hidden.data() + (videoRowStart + off) * kHiddenSize,
                                                 chunkHiddenFp32.data(), static_cast<size_t>(len) * kHiddenSize);
                                auto vVidH = _Const(chunkHiddenFp32.data(), {1, len, kHiddenSize}, NCHW,
                                                    halide_type_of<float>());
                                auto vOuts = outMod->onForward({vVidH});
                                if (vOuts.empty() || !vOuts[0].get())
                                    return false;
                                const float* vVel = vOuts[0]->readMap<float>();
                                const size_t base = static_cast<size_t>(off) * videoPatchDim;
                                const size_t cnt = static_cast<size_t>(len) * videoPatchDim;
                                for (size_t i = 0; i < cnt; ++i) {
                                    videoLatent[base + i] += dtVideo * vVel[i];
                                }
                            }

                            // Project audio tokens (P0 #6: Step 2 audio uses norm_out(t_a=0.4) via dit_out_proj_t04_int8.mnn)
                            if (audioTokens > 0) {
                                Module* audOutMod = outMod.get();
                                std::unique_ptr<Module> outModT04;
                                if (step > 0 && std::fabs(tAudio - 0.4f) < 0.05f) {
                                    std::string t04Path = mModelPath + "/dit_out_proj_t04_int8.mnn";
                                    if (fileExists(t04Path)) {
                                        outModT04.reset(Module::load({"hidden_states"}, {"video_vel", "audio_vel"},
                                                                     t04Path.c_str(), runtime_manager_, &cfg));
                                        if (outModT04)
                                            audOutMod = outModT04.get();
                                    }
                                }
                                std::vector<float> audFp32(static_cast<size_t>(audioTokens) * kHiddenSize);
                                unpackBf16ToFp32(hidden.data() + audioRowStart * kHiddenSize, audFp32.data(),
                                                 audFp32.size());
                                auto vAudH = _Const(audFp32.data(), {1, audioTokens, kHiddenSize}, NCHW,
                                                    halide_type_of<float>());
                                auto aOuts = audOutMod->onForward({vAudH});
                                if (aOuts.size() >= 2 && aOuts[1].get()) {
                                    const float* aVel = aOuts[1]->readMap<float>();
                                    for (size_t i = 0; i < static_cast<size_t>(audioTokens) * kAudioInChannels; ++i) {
                                        audioLatent[i] += dtAudio * aVel[i];
                                    }
                                }
                            }

                            outMod.reset();
                            releaseLayerMemory();
                        }
                    }

                    attnTileMod.reset();
                    releaseLayerMemory();
                    finalAudioLatentOut = std::move(audioLatent);
                    return true;
                }

                bool PiH3Diffusion::runDwdDecode(const std::vector<float>& videoFeatures, int tLat, int hLat, int wLat,
                                                 int width, int height, const std::string& outputDir,
                                                 PiH3ProgressCallback progressCb) {
                    AUTOTIME;
                    Module::Config cfg;
                    cfg.shapeMutable = true;
                    cfg.dynamic = false;

                    const int hTok = hLat / kPatchH;
                    const int wTok = wLat / kPatchW;
                    const size_t tokensPerLatentFrame = static_cast<size_t>(hTok) * wTok;
                    const size_t framePixels = static_cast<size_t>(3) * height * width;

                    // Official P0 #2: True 5-latent block windowed SolH3DWDHead with first_frame_proj_out (17k+5 frames)
                    std::string dwdInPath = mModelPath + "/dwd_in_int8.mnn";
                    std::string dwdTilePath = mModelPath + "/dwd_attn_tile.mnn";
                    std::string dwdFirstPath = mModelPath + "/dwd_out_first_int8.mnn";
                    std::string dwdRestPath = mModelPath + "/dwd_out_rest_int8.mnn";
                    std::string dwdRegPath = mModelPath + "/dwd_register_tokens.bin";
                    if (fileExists(dwdInPath) && fileExists(dwdTilePath) && fileExists(dwdFirstPath) &&
                        fileExists(dwdRestPath) && fileExists(mModelPath + "/dwd_block_0_qkv_int8.mnn")) {
                        MNN_PRINT("PiH3Diffusion: running official 5-latent windowed SolH3DWDHead (tLat=%d, %dx%d)\n",
                                  tLat, width, height);
                        constexpr int kSolHeads = 32;
                        constexpr int kSolHeadDim = 64;
                        constexpr int kSolDim = kSolHeads * kSolHeadDim; // 2048
                        constexpr int kSolWindow = 16;
                        constexpr int kSolBlock = 5;
                        constexpr int kSolTShift = 2;
                        constexpr int kSolChunk = 2048;
                        constexpr int kSolQTile = 256;
                        static constexpr float kRgbMean[3] = {-0.03f, -0.088f, -0.188f};
                        static constexpr float kRgbStd[3] = {0.458f, 0.448f, 0.450f};

                        // Load 4 pretrained register tokens [4, 2048]
                        std::vector<float> regTokens(4 * kSolDim, 0.0f);
                        if (fileExists(dwdRegPath)) {
                            std::ifstream rfs(dwdRegPath, std::ios::binary);
                            rfs.read(reinterpret_cast<char*>(regTokens.data()), regTokens.size() * sizeof(float));
                        }

                        // Precompute Sol 3D RoPE inv_freq: 1 / 100^(6*k/48), k=0..7
                        double invFreq[8];
                        for (int k = 0; k < 8; ++k) {
                            invFreq[k] = 1.0 / std::pow(100.0, (6.0 * k) / 48.0);
                        }

                        std::unique_ptr<Module> dwdAttnMod(
                            Module::load({"q", "k", "v"}, {"attn_out"}, dwdTilePath.c_str(), runtime_manager_, &cfg));
                        if (!dwdAttnMod)
                            return false;

                        const int hw = hLat * wLat;
                        const int totalBlocks = (tLat + kSolBlock - 1) / kSolBlock;
                        int frameIdx = 0;

                        for (int bIdx = 0; bIdx < totalBlocks; ++bIdx) {
                            if (mCancelled.load())
                                return false;
                            const int tStart = bIdx * kSolBlock;
                            const int nLat = std::min(kSolBlock, tLat - tStart);
                            const int localTokens = nLat * hw;
                            const int totalTok = localTokens + 5; // +4 register + 1 zero token

                            if (progressCb) {
                                PiH3Progress p;
                                p.stage = "dwd_decode";
                                p.currentLayer = bIdx + 1;
                                p.totalLayers = totalBlocks;
                                p.overallPercent = 85 + static_cast<int>(10.0f * bIdx / std::max(1, totalBlocks));
                                p.message = "DWD 5-Latent Block " + std::to_string(bIdx + 1) + "/" +
                                            std::to_string(totalBlocks) + " (" + std::to_string(nLat) + " latents)";
                                progressCb(p);
                            }

                            // 1. dwd_norm_out(t_v=1/7) + feature_expand -> [nLat, hLat, wLat, 2048] + 5 global tokens
                            std::vector<float> x(static_cast<size_t>(totalTok) * kSolDim, 0.0f);
                            {
                                std::unique_ptr<Module> inMod(Module::load(
                                    {"video_features"}, {"expanded"}, dwdInPath.c_str(), runtime_manager_, &cfg));
                                if (!inMod)
                                    return false;
                                const int inTokCount = nLat * static_cast<int>(tokensPerLatentFrame);
                                const float* srcBase =
                                    videoFeatures.data() + static_cast<size_t>(tStart) * tokensPerLatentFrame * kHiddenSize;
                                for (int off = 0; off < inTokCount; off += kSolChunk) {
                                    int len = std::min(kSolChunk, inTokCount - off);
                                    auto vIn = _Const(srcBase + static_cast<size_t>(off) * kHiddenSize,
                                                      {1, len, kHiddenSize}, NCHW, halide_type_of<float>());
                                    auto outs = inMod->onForward({vIn});
                                    if (outs.empty() || !outs[0].get())
                                        return false;
                                    const float* expPtr = outs[0]->readMap<float>(); // [1, len, 4*2048]
                                    for (int i = 0; i < len; ++i) {
                                        const int flatIn = off + i;
                                        const int lt = flatIn / static_cast<int>(tokensPerLatentFrame);
                                        const int rem = flatIn % static_cast<int>(tokensPerLatentFrame);
                                        const int hy = rem / wTok;
                                        const int wx = rem % wTok;
                                        // view(2, 2, 2048) -> (lt, hy*2 + ry, wx*2 + rx, 2048)
                                        for (int ry = 0; ry < 2; ++ry) {
                                            for (int rx = 0; rx < 2; ++rx) {
                                                const int dstRow = (lt * hLat + hy * 2 + ry) * wLat + (wx * 2 + rx);
                                                const float* srcSub =
                                                    expPtr + (static_cast<size_t>(i) * 4 + ry * 2 + rx) * kSolDim;
                                                std::memcpy(x.data() + static_cast<size_t>(dstRow) * kSolDim, srcSub,
                                                            kSolDim * sizeof(float));
                                            }
                                        }
                                    }
                                }
                                // Append 4 register_tokens (5th global row remains zero)
                                std::memcpy(x.data() + static_cast<size_t>(localTokens) * kSolDim, regTokens.data(),
                                            4 * kSolDim * sizeof(float));
                                inMod.reset();
                                releaseLayerMemory();
                            }

                            // 2. 8 SolH3 blocks with exact 3D RoPE + 16x16 shifted-window local+global attention
                            for (int blk = 0; blk < 8; ++blk) {
                                if (mCancelled.load())
                                    return false;
                                const int shiftS = (blk % 2 == 0) ? 0 : (kSolWindow / 2);
                                const int shiftT = (blk % 2 == 0) ? 0 : kSolTShift;

                                // 2a. QKV projection (chunked)
                                const size_t qkvSize = static_cast<size_t>(kSolHeads) * totalTok * kSolHeadDim;
                                std::vector<float> qBuf(qkvSize), kBuf(qkvSize), vBuf(qkvSize);
                                {
                                    std::string qPath = mModelPath + "/dwd_block_" + std::to_string(blk) + "_qkv_int8.mnn";
                                    std::unique_ptr<Module> qMod(
                                        Module::load({"x"}, {"q", "k", "v"}, qPath.c_str(), runtime_manager_, &cfg));
                                    if (!qMod)
                                        return false;
                                    for (int off = 0; off < totalTok; off += kSolChunk) {
                                        int len = std::min(kSolChunk, totalTok - off);
                                        auto vX = _Const(x.data() + static_cast<size_t>(off) * kSolDim,
                                                         {1, len, kSolDim}, NCHW, halide_type_of<float>());
                                        auto outs = qMod->onForward({vX});
                                        if (outs.size() < 3)
                                            return false;
                                        const float* pq = outs[0]->readMap<float>();
                                        const float* pk = outs[1]->readMap<float>();
                                        const float* pv = outs[2]->readMap<float>();
                                        for (int h = 0; h < kSolHeads; ++h) {
                                            const size_t dOff = (static_cast<size_t>(h) * totalTok + off) * kSolHeadDim;
                                            const size_t sOff = static_cast<size_t>(h) * len * kSolHeadDim;
                                            const size_t bytes = static_cast<size_t>(len) * kSolHeadDim * sizeof(float);
                                            std::memcpy(qBuf.data() + dOff, pq + sOff, bytes);
                                            std::memcpy(kBuf.data() + dOff, pk + sOff, bytes);
                                            std::memcpy(vBuf.data() + dOff, pv + sOff, bytes);
                                        }
                                    }
                                    qMod.reset();
                                    releaseLayerMemory();
                                }

                                // 2b. Apply exact 3D Sol RoPE to local tokens [0..localTokens-1] (global tokens unrotated)
                                std::vector<float> cos24(static_cast<size_t>(localTokens) * 24);
                                std::vector<float> sin24(static_cast<size_t>(localTokens) * 24);
                                const int numWinY = (hLat + shiftS + kSolWindow - 1) / kSolWindow;
                                const int numWinX = (wLat + shiftS + kSolWindow - 1) / kSolWindow;
                                std::vector<std::vector<int>> winIndices(static_cast<size_t>(numWinY) * numWinX);
                                for (int t = 0; t < nLat; ++t) {
                                    const double lt = static_cast<double>((t + shiftT) % kSolBlock);
                                    const double tn = (lt + 0.5) / 5.0 * 2.0 - 1.0;
                                    for (int y = 0; y < hLat; ++y) {
                                        const int wy = (y + shiftS) / kSolWindow;
                                        const double ly = static_cast<double>((y + shiftS) % kSolWindow);
                                        const double yn = (ly + 0.5) / static_cast<double>(kSolWindow) * 2.0 - 1.0;
                                        for (int px = 0; px < wLat; ++px) {
                                            const int wx = (px + shiftS) / kSolWindow;
                                            const double lx = static_cast<double>((px + shiftS) % kSolWindow);
                                            const double xn = (lx + 0.5) / static_cast<double>(kSolWindow) * 2.0 - 1.0;
                                            const int tok = (t * hLat + y) * wLat + px;
                                            winIndices[wy * numWinX + wx].push_back(tok);
                                            float* cRow = cos24.data() + static_cast<size_t>(tok) * 24;
                                            float* sRow = sin24.data() + static_cast<size_t>(tok) * 24;
                                            for (int k = 0; k < 8; ++k) {
                                                double at = 2.0 * M_PI * tn * invFreq[k];
                                                double ay = 2.0 * M_PI * yn * invFreq[k];
                                                double ax = 2.0 * M_PI * xn * invFreq[k];
                                                cRow[k] = static_cast<float>(std::cos(at));
                                                sRow[k] = static_cast<float>(std::sin(at));
                                                cRow[8 + k] = static_cast<float>(std::cos(ay));
                                                sRow[8 + k] = static_cast<float>(std::sin(ay));
                                                cRow[16 + k] = static_cast<float>(std::cos(ax));
                                                sRow[16 + k] = static_cast<float>(std::sin(ax));
                                            }
                                        }
                                    }
                                }
                                auto applySolRope = [&](std::vector<float>& qk) {
                                    for (int h = 0; h < kSolHeads; ++h) {
                                        for (int tok = 0; tok < localTokens; ++tok) {
                                            float* row = qk.data() + (static_cast<size_t>(h) * totalTok + tok) * kSolHeadDim;
                                            const float* c = cos24.data() + static_cast<size_t>(tok) * 24;
                                            const float* s = sin24.data() + static_cast<size_t>(tok) * 24;
                                            for (int j = 0; j < 24; ++j) {
                                                float x1 = row[j];
                                                float x2 = row[j + 24];
                                                row[j] = x1 * c[j] - x2 * s[j];
                                                row[j + 24] = x2 * c[j] + x1 * s[j];
                                            }
                                        }
                                    }
                                };
                                applySolRope(qBuf);
                                applySolRope(kBuf);

                                // 2c. Exact Windowed Local (+5 Global) Attention & Global-to-All Attention (< 60 MB GPU peak!)
                                std::vector<float> attnOut(static_cast<size_t>(totalTok) * kSolDim, 0.0f);
                                for (const auto& wIdx : winIndices) {
                                    if (wIdx.empty())
                                        continue;
                                    const int nw = static_cast<int>(wIdx.size());
                                    const int nkv = nw + 5;
                                    std::vector<float> kWin(static_cast<size_t>(kSolHeads) * nkv * kSolHeadDim);
                                    std::vector<float> vWin(static_cast<size_t>(kSolHeads) * nkv * kSolHeadDim);
                                    for (int h = 0; h < kSolHeads; ++h) {
                                        const float* khSrc = kBuf.data() + static_cast<size_t>(h) * totalTok * kSolHeadDim;
                                        const float* vhSrc = vBuf.data() + static_cast<size_t>(h) * totalTok * kSolHeadDim;
                                        float* khDst = kWin.data() + static_cast<size_t>(h) * nkv * kSolHeadDim;
                                        float* vhDst = vWin.data() + static_cast<size_t>(h) * nkv * kSolHeadDim;
                                        for (int i = 0; i < nw; ++i) {
                                            std::memcpy(khDst + static_cast<size_t>(i) * kSolHeadDim,
                                                        khSrc + static_cast<size_t>(wIdx[i]) * kSolHeadDim,
                                                        kSolHeadDim * sizeof(float));
                                            std::memcpy(vhDst + static_cast<size_t>(i) * kSolHeadDim,
                                                        vhSrc + static_cast<size_t>(wIdx[i]) * kSolHeadDim,
                                                        kSolHeadDim * sizeof(float));
                                        }
                                        // Append 5 global K/V tokens
                                        std::memcpy(khDst + static_cast<size_t>(nw) * kSolHeadDim,
                                                    khSrc + static_cast<size_t>(localTokens) * kSolHeadDim,
                                                    5 * kSolHeadDim * sizeof(float));
                                        std::memcpy(vhDst + static_cast<size_t>(nw) * kSolHeadDim,
                                                    vhSrc + static_cast<size_t>(localTokens) * kSolHeadDim,
                                                    5 * kSolHeadDim * sizeof(float));
                                    }
                                    auto vKw = _Const(kWin.data(), {1, kSolHeads, nkv, kSolHeadDim}, NCHW, halide_type_of<float>());
                                    auto vVw = _Const(vWin.data(), {1, kSolHeads, nkv, kSolHeadDim}, NCHW, halide_type_of<float>());
                                    std::vector<float> qTile(static_cast<size_t>(kSolHeads) * std::min(kSolQTile, nw) * kSolHeadDim);
                                    for (int qOff = 0; qOff < nw; qOff += kSolQTile) {
                                        const int bq = std::min(kSolQTile, nw - qOff);
                                        for (int h = 0; h < kSolHeads; ++h) {
                                            const float* qhSrc = qBuf.data() + static_cast<size_t>(h) * totalTok * kSolHeadDim;
                                            float* qhDst = qTile.data() + static_cast<size_t>(h) * bq * kSolHeadDim;
                                            for (int i = 0; i < bq; ++i) {
                                                std::memcpy(qhDst + static_cast<size_t>(i) * kSolHeadDim,
                                                            qhSrc + static_cast<size_t>(wIdx[qOff + i]) * kSolHeadDim,
                                                            kSolHeadDim * sizeof(float));
                                            }
                                        }
                                        auto vQw = _Const(qTile.data(), {1, kSolHeads, bq, kSolHeadDim}, NCHW, halide_type_of<float>());
                                        auto outs = dwdAttnMod->onForward({vQw, vKw, vVw});
                                        if (outs.empty() || !outs[0].get())
                                            return false;
                                        const float* po = outs[0]->readMap<float>();
                                        for (int i = 0; i < bq; ++i) {
                                            float* dst = attnOut.data() + static_cast<size_t>(wIdx[qOff + i]) * kSolDim;
                                            for (int h = 0; h < kSolHeads; ++h) {
                                                std::memcpy(dst + h * kSolHeadDim,
                                                            po + (static_cast<size_t>(h) * bq + i) * kSolHeadDim,
                                                            kSolHeadDim * sizeof(float));
                                            }
                                        }
                                    }
                                }
                                // 5 global tokens attend to all totalTok tokens
                                {
                                    std::vector<float> qGlob(static_cast<size_t>(kSolHeads) * 5 * kSolHeadDim);
                                    for (int h = 0; h < kSolHeads; ++h) {
                                        std::memcpy(qGlob.data() + static_cast<size_t>(h) * 5 * kSolHeadDim,
                                                    qBuf.data() + (static_cast<size_t>(h) * totalTok + localTokens) * kSolHeadDim,
                                                    5 * kSolHeadDim * sizeof(float));
                                    }
                                    auto vQg = _Const(qGlob.data(), {1, kSolHeads, 5, kSolHeadDim}, NCHW, halide_type_of<float>());
                                    auto vKa = _Const(kBuf.data(), {1, kSolHeads, totalTok, kSolHeadDim}, NCHW, halide_type_of<float>());
                                    auto vVa = _Const(vBuf.data(), {1, kSolHeads, totalTok, kSolHeadDim}, NCHW, halide_type_of<float>());
                                    auto outs = dwdAttnMod->onForward({vQg, vKa, vVa});
                                    if (outs.empty() || !outs[0].get())
                                        return false;
                                    const float* po = outs[0]->readMap<float>();
                                    for (int i = 0; i < 5; ++i) {
                                        float* dst = attnOut.data() + static_cast<size_t>(localTokens + i) * kSolDim;
                                        for (int h = 0; h < kSolHeads; ++h) {
                                            std::memcpy(dst + h * kSolHeadDim,
                                                        po + (static_cast<size_t>(h) * 5 + i) * kSolHeadDim,
                                                        kSolHeadDim * sizeof(float));
                                        }
                                    }
                                }
                                qBuf.clear();
                                qBuf.shrink_to_fit();
                                kBuf.clear();
                                kBuf.shrink_to_fit();
                                vBuf.clear();
                                vBuf.shrink_to_fit();
                                releaseLayerMemory();

                                // 2d. FFN + residuals (chunked)
                                {
                                    std::string fPath = mModelPath + "/dwd_block_" + std::to_string(blk) + "_ffn_int8.mnn";
                                    std::unique_ptr<Module> fMod(
                                        Module::load({"x", "attn_out"}, {"x_out"}, fPath.c_str(), runtime_manager_, &cfg));
                                    if (!fMod)
                                        return false;
                                    for (int off = 0; off < totalTok; off += kSolChunk) {
                                        int len = std::min(kSolChunk, totalTok - off);
                                        auto vX = _Const(x.data() + static_cast<size_t>(off) * kSolDim,
                                                         {1, len, kSolDim}, NCHW, halide_type_of<float>());
                                        auto vA = _Const(attnOut.data() + static_cast<size_t>(off) * kSolDim,
                                                         {1, len, kSolDim}, NCHW, halide_type_of<float>());
                                        auto outs = fMod->onForward({vX, vA});
                                        if (outs.empty() || !outs[0].get())
                                            return false;
                                        std::memcpy(x.data() + static_cast<size_t>(off) * kSolDim,
                                                    outs[0]->readMap<float>(),
                                                    static_cast<size_t>(len) * kSolDim * sizeof(float));
                                    }
                                    fMod.reset();
                                    releaseLayerMemory();
                                }
                            }

                            // 3. Output projection:
                            //    - Block latent 0 -> first_frame_proj_out (1 frame)
                            //    - Block latents 1..nLat-1 -> proj_out (4 frames each)
                            std::vector<float> frameChw(framePixels);
                            // 3a. Latent 0 -> 1 frame
                            {
                                std::unique_ptr<Module> outFirstMod(
                                    Module::load({"x"}, {"pix"}, dwdFirstPath.c_str(), runtime_manager_, &cfg));
                                if (!outFirstMod)
                                    return false;
                                auto vX0 = _Const(x.data(), {1, hw, kSolDim}, NCHW, halide_type_of<float>());
                                auto outs = outFirstMod->onForward({vX0});
                                if (outs.empty() || !outs[0].get())
                                    return false;
                                const float* pix = outs[0]->readMap<float>(); // [1, H*W, 3*1*16*16]
                                for (int y = 0; y < hLat; ++y) {
                                    for (int px = 0; px < wLat; ++px) {
                                        const float* cell = pix + static_cast<size_t>(y * wLat + px) * 768;
                                        for (int c = 0; c < 3; ++c) {
                                            for (int py = 0; py < 16; ++py) {
                                                const int oy = y * 16 + py;
                                                float* dstRow = frameChw.data() +
                                                                (static_cast<size_t>(c) * height + oy) * width + px * 16;
                                                const float* srcRow = cell + (c * 16 + py) * 16;
                                                for (int pxx = 0; pxx < 16; ++pxx) {
                                                    float v = srcRow[pxx] * kRgbStd[c] + kRgbMean[c];
                                                    dstRow[pxx] = std::max(-1.0f, std::min(1.0f, v));
                                                }
                                            }
                                        }
                                    }
                                }
                                saveRgbFramePng(frameChw.data(), height, width, formatFrameFilename(outputDir, frameIdx++));
                                outFirstMod.reset();
                                releaseLayerMemory();
                            }
                            // 3b. Latents 1..nLat-1 -> 4 frames each
                            if (nLat > 1) {
                                std::unique_ptr<Module> outRestMod(
                                    Module::load({"x"}, {"pix"}, dwdRestPath.c_str(), runtime_manager_, &cfg));
                                if (!outRestMod)
                                    return false;
                                for (int t = 1; t < nLat; ++t) {
                                    auto vXt = _Const(x.data() + static_cast<size_t>(t) * hw * kSolDim,
                                                      {1, hw, kSolDim}, NCHW, halide_type_of<float>());
                                    auto outs = outRestMod->onForward({vXt});
                                    if (outs.empty() || !outs[0].get())
                                        return false;
                                    const float* pix = outs[0]->readMap<float>(); // [1, H*W, 3*4*16*16]
                                    for (int f = 0; f < 4; ++f) {
                                        for (int y = 0; y < hLat; ++y) {
                                            for (int px = 0; px < wLat; ++px) {
                                                const float* cell = pix + static_cast<size_t>(y * wLat + px) * 3072;
                                                for (int c = 0; c < 3; ++c) {
                                                    for (int py = 0; py < 16; ++py) {
                                                        const int oy = y * 16 + py;
                                                        float* dstRow = frameChw.data() +
                                                                        (static_cast<size_t>(c) * height + oy) * width +
                                                                        px * 16;
                                                        const float* srcRow = cell + ((c * 4 + f) * 16 + py) * 16;
                                                        for (int pxx = 0; pxx < 16; ++pxx) {
                                                            float v = srcRow[pxx] * kRgbStd[c] + kRgbMean[c];
                                                            dstRow[pxx] = std::max(-1.0f, std::min(1.0f, v));
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        saveRgbFramePng(frameChw.data(), height, width,
                                                        formatFrameFilename(outputDir, frameIdx++));
                                    }
                                }
                                outRestMod.reset();
                                releaseLayerMemory();
                            }
                        }

                        dwdAttnMod.reset();
                        releaseLayerMemory();
                        MNN_PRINT("PiH3Diffusion: 5-latent windowed SolH3DWDHead saved %d frames\n", frameIdx);
                        return true;
                    }

                    // Fallback: Legacy monolithic dwd_refiner (T=1)
                    std::string dwdPath = mModelPath + "/dwd_refiner_int8.mnn";
                    if (!fileExists(dwdPath))
                        dwdPath = mModelPath + "/dwd_refiner_" + mQuantTag + ".mnn";
                    if (!fileExists(dwdPath))
                        dwdPath = mModelPath + "/dwd_refiner.mnn";

                    std::shared_ptr<Executor::RuntimeManager> dwdRt = runtime_manager_;
                    if (mBackendType == MNN_FORWARD_OPENCL && (hLat * wLat > 2400)) {
                        ScheduleConfig cpuCfg;
                        BackendConfig cpuBc;
                        cpuCfg.type = MNN_FORWARD_CPU;
                        cpuCfg.numThread = 6;
                        cpuBc.precision = BackendConfig::Precision_High;
                        cpuBc.memory = BackendConfig::Memory_Low;
                        cpuBc.power = BackendConfig::Power_High;
                        cpuCfg.backendConfig = &cpuBc;
                        dwdRt.reset(Executor::RuntimeManager::createRuntimeManager(cpuCfg));
                        if (!dwdRt)
                            dwdRt = runtime_manager_;
                    }

                    std::unique_ptr<Module> dwdMod(
                        Module::load({"video_features"}, {"rgb_frames"}, dwdPath.c_str(), dwdRt, &cfg));
                    if (!dwdMod)
                        return false;

                    int frameIdx = 0;
                    for (int t = 0; t < tLat; ++t) {
                        if (mCancelled.load())
                            return false;
                        if (progressCb) {
                            PiH3Progress p;
                            p.stage = "dwd_decode";
                            p.currentLayer = t + 1;
                            p.totalLayers = tLat;
                            p.overallPercent = 85 + static_cast<int>(10.0f * t / std::max(1, tLat));
                            p.message = "DWD Decoding chunk " + std::to_string(t + 1) + "/" + std::to_string(tLat);
                            progressCb(p);
                        }
                        const float* chunkPtr =
                            videoFeatures.data() + static_cast<size_t>(t) * tokensPerLatentFrame * kHiddenSize;
                        auto vFeat = _Const(chunkPtr, {1, 1, hTok, wTok, kHiddenSize}, NCHW, halide_type_of<float>());
                        auto outs = dwdMod->onForward({vFeat});
                        if (outs.empty() || !outs[0].get())
                            return false;
                        const float* rgbChunk = outs[0]->readMap<float>();
                        for (int f = 0; f < kTemporalDownsample; ++f) {
                            saveRgbFramePng(rgbChunk + static_cast<size_t>(f) * framePixels, height, width,
                                            formatFrameFilename(outputDir, frameIdx++));
                        }
                    }

                    dwdMod.reset();
                    releaseLayerMemory();
                    return true;
                }

                bool PiH3Diffusion::runAudioVaeDecode(const std::vector<float>& audioLatent, int audioTokens,
                                                      const std::string& wavOutPath) {
                    AUTOTIME;
                    if (audioTokens <= 0 || audioLatent.empty())
                        return true;
                    Module::Config cfg;
                    cfg.shapeMutable = true;
                    cfg.dynamic = false;
                    std::string audioPath = mModelPath + "/audio_vae_decoder_" + mQuantTag + ".mnn";
                    if (!fileExists(audioPath))
                        audioPath = mModelPath + "/audio_vae_decoder.mnn";

                    std::unique_ptr<Module> audioMod(
                        Module::load({"audio_latent"}, {"waveform"}, audioPath.c_str(), runtime_manager_, &cfg));
                    if (!audioMod)
                        return true;

                    auto vAud =
                        _Const(audioLatent.data(), {1, audioTokens, kAudioInChannels}, NCHW, halide_type_of<float>());
                    auto outs = audioMod->onForward({vAud});
                    if (outs.empty() || !outs[0].get())
                        return false;

                    auto info = outs[0]->getInfo();
                    std::vector<float> pcm(info->size);
                    std::memcpy(pcm.data(), outs[0]->readMap<float>(), info->size * sizeof(float));
                    audioMod.reset();
                    releaseLayerMemory();
                    return writeStereoWav32k(pcm, kAudioSampleRate, wavOutPath);
                }

                bool PiH3Diffusion::runPiH3(const PiH3Request& req, PiH3ProgressCallback progressCb) {
                    mCancelled.store(false);
                    ensureDir(req.outputDir);

                    if (progressCb) {
                        PiH3Progress p;
                        p.stage = "text_encode";
                        p.overallPercent = 2;
                        p.message = "Encoding prompt with Qwen3-VL-4B...";
                        progressCb(p);
                    }
                    std::vector<float> textEmbeds;
                    int textLen = 0;
                    std::string binPath = req.precomputedTextBinPath;
                    if (binPath.empty() && req.prompt.size() > 4 &&
                        req.prompt.compare(req.prompt.size() - 4, 4, ".bin") == 0 && fileExists(req.prompt)) {
                        binPath = req.prompt;
                    }
                    if (!binPath.empty() && fileExists(binPath)) {
                        std::ifstream tfs(binPath, std::ios::binary);
                        int32_t hdr[2] = {0, 0};
                        tfs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
                        if (hdr[0] > 0 && hdr[1] == kTextDim) {
                            textLen = hdr[0];
                            textEmbeds.resize(static_cast<size_t>(textLen) * kTextDim);
                            tfs.read(reinterpret_cast<char*>(textEmbeds.data()), textEmbeds.size() * sizeof(float));
                            MNN_PRINT("PiH3Diffusion: loaded precomputed text bin %s (%d tokens)\n", binPath.c_str(),
                                      textLen);
                        }
                    }
                    if (textEmbeds.empty()) {
                        if (!runTextEncode(req.prompt, textEmbeds, textLen))
                            return false;
                        // Write-through cache: persist text encoder output binary so identical prompts skip Qwen3-VL-4B
                        if (!binPath.empty() && textLen > 0 && !textEmbeds.empty()) {
                            std::string tmpPath = binPath + ".tmp";
                            std::ofstream ofs(tmpPath, std::ios::binary);
                            if (ofs.is_open()) {
                                int32_t hdr[2] = {textLen, kTextDim};
                                ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                                ofs.write(reinterpret_cast<const char*>(textEmbeds.data()),
                                          textEmbeds.size() * sizeof(float));
                                ofs.close();
                                if (ofs.good()) {
                                    std::rename(tmpPath.c_str(), binPath.c_str());
                                    MNN_PRINT("PiH3Diffusion: cached text encoder bin -> %s (%d tokens)\n",
                                              binPath.c_str(), textLen);
                                }
                            }
                        }
                    }
                    if (mCancelled.load())
                        return false;

                    // Switch OpenCL RuntimeManager to Precision_High (FP32 activations) for DiT + DWD
                    {
                        ScheduleConfig ditCfg;
                        BackendConfig ditBc;
                        ditCfg.type = mBackendType;
                        ditBc.memory = BackendConfig::Memory_Low;
                        ditBc.power = BackendConfig::Power_High;
                        ditBc.precision = BackendConfig::Precision_High;
                        if (ditCfg.type == MNN_FORWARD_OPENCL) {
                            ditCfg.mode = MNN_GPU_MEMORY_BUFFER | MNN_GPU_TUNING_FAST;
                        } else {
                            ditCfg.numThread = 6;
                        }
                        ditCfg.backendConfig = &ditBc;
                        runtime_manager_.reset(Executor::RuntimeManager::createRuntimeManager(ditCfg));
                        if (ditCfg.type == MNN_FORWARD_OPENCL) {
                            runtime_manager_->setCache(mModelPath + "/.tempcache_pih3_fp32");
                        }
                    }

                    std::vector<float> firstLatent, lastLatent;
                    if (req.mode == PiH3Mode::I2VA || req.mode == PiH3Mode::FL2VA) {
                        if (progressCb) {
                            PiH3Progress p;
                            p.stage = "vae_encode";
                            p.overallPercent = 8;
                            p.message = "Encoding first frame...";
                            progressCb(p);
                        }
                        if (!runVideoVaeEncode(req.firstFramePath, req.width, req.height, firstLatent))
                            return false;
                    }
                    if (req.mode == PiH3Mode::FL2VA) {
                        if (progressCb) {
                            PiH3Progress p;
                            p.stage = "vae_encode";
                            p.overallPercent = 12;
                            p.message = "Encoding last frame...";
                            progressCb(p);
                        }
                        if (!runVideoVaeEncode(req.lastFramePath, req.width, req.height, lastLatent))
                            return false;
                    }
                    if (mCancelled.load())
                        return false;

                    std::vector<float> finalVideoFeatures, finalAudioLatent;
                    if (!runDitLayerStreaming(req, textEmbeds, textLen, firstLatent, lastLatent, finalVideoFeatures,
                                              finalAudioLatent, progressCb)) {
                        return false;
                    }
                    if (mCancelled.load())
                        return false;

                    const int alignedFrames = alignFrameCount(req.frames);
                    const int tLat = videoLatentT(alignedFrames);
                    const int hLat = req.height / 16;
                    const int wLat = req.width / 16;
                    if (!runDwdDecode(finalVideoFeatures, tLat, hLat, wLat, req.width, req.height, req.outputDir,
                                      progressCb)) {
                        return false;
                    }

                    if (req.enableAudio && !finalAudioLatent.empty()) {
                        if (progressCb) {
                            PiH3Progress p;
                            p.stage = "audio_decode";
                            p.overallPercent = 96;
                            p.message = "Decoding 32kHz stereo audio...";
                            progressCb(p);
                        }
                        int audioTokens = static_cast<int>(finalAudioLatent.size() / kAudioInChannels);
                        runAudioVaeDecode(finalAudioLatent, audioTokens, req.outputDir + "/audio.wav");
                    }

                    if (progressCb) {
                        PiH3Progress p;
                        p.stage = "done";
                        p.overallPercent = 100;
                        p.message = "Inference complete";
                        progressCb(p);
                    }
                    return true;
                }

                bool PiH3Diffusion::run(const std::string prompt, const std::string imagePath, int iterNum,
                                        int randomSeed, std::function<void(int)> progressCallback) {
                    return runVideo(prompt, imagePath, 832, 608, 120, iterNum > 0 ? iterNum : 2, randomSeed, 1.0f,
                                    progressCallback);
                }

                bool PiH3Diffusion::run(const VARP, const std::string&, const std::string&, const std::string&, int,
                                        int, int, int, bool, float, std::function<void(int)>) {
                    return false;
                }

                bool PiH3Diffusion::runVideo(const std::string& prompt, const std::string& outputDir, int width,
                                             int height, int frames, int steps, int seed, float,
                                             std::function<void(int)> progressCallback) {
                    PiH3Request req;
                    req.mode = PiH3Mode::T2VA;
                    req.prompt = prompt;
                    req.outputDir = outputDir;
                    req.width = width;
                    req.height = height;
                    req.frames = frames;
                    req.steps = steps;
                    req.seed = seed;
                    return runPiH3(req, [&](const PiH3Progress& p) {
                        if (progressCallback)
                            progressCallback(p.overallPercent);
                    });
                }

                bool PiH3Diffusion::runImageToVideo(const std::string& prompt, const std::string& inputImagePath,
                                                    const std::string& outputDir, int width, int height, int frames,
                                                    int steps, int seed, float,
                                                    std::function<void(int)> progressCallback) {
                    PiH3Request req;
                    req.mode = PiH3Mode::I2VA;
                    req.prompt = prompt;
                    req.firstFramePath = inputImagePath;
                    req.outputDir = outputDir;
                    req.width = width;
                    req.height = height;
                    req.frames = frames;
                    req.steps = steps;
                    req.seed = seed;
                    return runPiH3(req, [&](const PiH3Progress& p) {
                        if (progressCallback)
                            progressCallback(p.overallPercent);
                    });
                }

            } // namespace DIFFUSION
        } // namespace MNN
