//
//  pih3_diffusion.cpp
//
//  pi-H3 1.5 (MiniMax-H3 FL2VA Pruned + 2-Step pi-Flow v2 + SolH3DWDHead)
//  Layer-Streaming OpenCL Video+Audio Diffusion Engine with Q-Tiled FlashAttention
//
#include "diffusion/pih3_diffusion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <sys/stat.h>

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
        float r = (chwData[0 * hw + i] * 0.5f + 0.5f) * 255.0f;
        float g = (chwData[1 * hw + i] * 0.5f + 0.5f) * 255.0f;
        float b = (chwData[2 * hw + i] * 0.5f + 0.5f) * 255.0f;
        bgr[i * 3 + 0] = static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, b)));
        bgr[i * 3 + 1] = static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, g)));
        bgr[i * 3 + 2] = static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, r)));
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
void applyMiniMaxH3RopeInPlace(float* qk, int numHeads, int seqLen, int headDim, const std::vector<float>& cos96,
                               const std::vector<float>& sin96) {
    const int half = kRopeRotDim / 2; // 48
    for (int h = 0; h < numHeads; ++h) {
        for (int n = 0; n < seqLen; ++n) {
            float* row = qk + (static_cast<size_t>(h) * seqLen + n) * headDim;
            const float* c = cos96.data() + static_cast<size_t>(n) * kRopeRotDim;
            const float* s = sin96.data() + static_cast<size_t>(n) * kRopeRotDim;
            for (int k = 0; k < half; ++k) {
                float x1 = row[k];
                float x2 = row[k + half];
                row[k] = x1 * c[k] - x2 * s[k];
                row[k + half] = x2 * c[k + half] + x1 * s[k + half];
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
    mVocab.reserve(static_cast<size_t>(vocabSize));
    for (int id = 0; id < vocabSize && std::getline(ifs, line); ++id) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
            mVocab[line] = id;
    }
    mTokenizerLoaded = !mVocab.empty();
    MNN_PRINT("PiH3Diffusion: loaded %zu Qwen3 BPE tokens from tokenizer.txt\n", mVocab.size());
    return mTokenizerLoaded;
}

std::vector<int> PiH3Diffusion::tokenize(const std::string& text) const {
    std::vector<int> ids;
    auto encodeText = [&](const std::string& raw) {
        if (!mTokenizerLoaded) {
            for (unsigned char c : raw)
                ids.push_back(static_cast<int>(c));
            return;
        }
        std::string bpe;
        bpe.reserve(raw.size() * 2);
        for (unsigned char c : raw) {
            if (c == ' ') {
                bpe.push_back(static_cast<char>(0xC4));
                bpe.push_back(static_cast<char>(0xA0));
            } else if (c == '\n') {
                bpe.push_back(static_cast<char>(0xC4));
                bpe.push_back(static_cast<char>(0x8A));
            } else
                bpe.push_back(static_cast<char>(c));
        }
        const size_t n = bpe.size();
        size_t pos = 0;
        while (pos < n) {
            size_t maxLen = std::min<size_t>(32, n - pos);
            int matchedId = -1;
            size_t matchedLen = 0;
            for (size_t len = maxLen; len >= 1; --len) {
                auto it = mVocab.find(bpe.substr(pos, len));
                if (it != mVocab.end()) {
                    matchedId = it->second;
                    matchedLen = len;
                    break;
                }
            }
            if (matchedId >= 0) {
                ids.push_back(matchedId);
                pos += matchedLen;
            } else {
                ids.push_back(static_cast<unsigned char>(bpe[pos]));
                pos += 1;
            }
        }
    };

    // Official MiniMax-H3 & ClipProj tokenization: raw text, NO chat template, NO special tokens
    encodeText(text);
    if (ids.empty()) {
        ids.push_back(151643); // PAD_TOKEN
    }
    if (ids.size() > 256)
        ids.resize(256);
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
    if (!img.get())
        return false;
    img = resize(img, {width, height});
    img = cvtColor(img, COLOR_BGR2RGB);
    const uint8_t* ptr = img->readMap<uint8_t>();
    const int hw = height * width;
    // Official MiniMax-H3 VAE expects ImageNet-normalized RGB over [0, 1]
    static constexpr float kImgMean[3] = {0.485f, 0.456f, 0.406f};
    static constexpr float kImgStd[3] = {0.229f, 0.224f, 0.225f};
    std::vector<float> chw(static_cast<size_t>(3) * hw);
    for (int i = 0; i < hw; ++i) {
        chw[0 * hw + i] = (ptr[i * 3 + 0] / 255.0f - kImgMean[0]) / kImgStd[0];
        chw[1 * hw + i] = (ptr[i * 3 + 1] / 255.0f - kImgMean[1]) / kImgStd[1];
        chw[2 * hw + i] = (ptr[i * 3 + 2] / 255.0f - kImgMean[2]) / kImgStd[2];
    }

    Module::Config cfg;
    cfg.shapeMutable = true;
    cfg.dynamic = false;
    std::string vaePath = mModelPath + "/video_vae_encoder_" + mQuantTag + ".mnn";
    if (!fileExists(vaePath))
        vaePath = mModelPath + "/video_vae_encoder.mnn";
    std::unique_ptr<Module> vaeMod(Module::load({"image"}, {"latent"}, vaePath.c_str(), runtime_manager_, &cfg));
    if (!vaeMod)
        return false;

    auto vImg = _Const(chw.data(), {1, 3, 1, height, width}, NCHW, halide_type_of<float>());
    auto outs = vaeMod->onForward({vImg});
    if (outs.empty() || !outs[0].get())
        return false;

    // Official AutoencoderKLMiniMaxH3 per-channel normalization (vae/config.json)
    static constexpr float kLatentMean[24] = {
        0.858090341091156f,   -0.9606591463088989f,  1.0661640167236328f,  -0.5090325474739075f,
        -0.2727581858634949f, -1.3675414323806763f,  -0.2553254961967468f, -0.26907554268836975f,
        -0.5376840829849243f, -0.0464097298681736f,  0.6657370328903198f,  0.19690127670764923f,
        -0.5460608005523682f, -0.4035342037677765f,  -0.23683024942874908f, 0.25928452610969543f,
        -0.30133944749832153f, 0.211341992020607f,   -1.1206848621368408f, 0.3581933379173279f,
        -0.04225143790245056f, 0.2604829967021942f,  0.22864092886447906f, 0.7056031823158264f
    };
    static constexpr float kLatentStd[24] = {
        1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
        1.5636216402053833f, 2.194143533706665f,  0.9653137922286987f, 1.0569885969161987f,
        0.841948926448822f,  0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
        0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
        2.961095094680786f,  2.7694199085235595f, 3.0496184825897215f, 2.1088054180145265f,
        3.276226282119751f,  3.1627357006073f,    2.2816812992095947f, 2.6127843856811525f
    };

    const float* raw = outs[0]->readMap<float>(); // [1, 24, 1, hLat, wLat]
    const int hLat = height / 16;
    const int wLat = width / 16;
    const int hTok = hLat / kPatchH;
    const int wTok = wLat / kPatchW;
    const int patchDim = kVideoInChannels * kPatchH * kPatchW; // 96
    latentOut.resize(static_cast<size_t>(hTok) * wTok * patchDim);

    // Official patchify_video: [1, C, 1, hTok*2, wTok*2] -> einsum("nctrhpwq->nthwcrpq") -> [hTok*wTok, C*2*2]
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
                        dst[(c * kPatchH + ph) * kPatchW + pw] = (v - mean) * invStd;
                    }
                }
            }
        }
    }

    outs.clear();
    vaeMod.reset();
    releaseLayerMemory();
    return true;
}

// Official MiniMaxH3RotaryPosEmbed + PackedLayout:
// packed order [TEXT | COND_VIDEO | AUDIO | VIDEO], 96 rotary dims (3 * 16 * 2)
void PiH3Diffusion::computeMMRoPE(int tLat, int hTok, int wTok, int audioTokens, int textTokens,
                                  const std::vector<int>& condFrameIndices,
                                  std::vector<float>& cosOut, std::vector<float>& sinOut) const {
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
    const int tLat = std::max(1, req.frames / kTemporalDownsample);
    const int hLat = req.height / 16;
    const int wLat = req.width / 16;
    const int hTok = hLat / kPatchH;
    const int wTok = wLat / kPatchW;
    const int videoTokens = tLat * hTok * wTok;
    const float durationSec = static_cast<float>(req.frames) / static_cast<float>(kFps);
    const int audioTokens =
        req.enableAudio ? std::max(1, static_cast<int>(durationSec * kAudioSampleRate / kAudioHopLength)) : 0;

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
        // Official visual_cond_noise_aug = 0.999 with deterministic seed restart
        std::mt19937 condRng(req.seed >= 0 ? static_cast<uint32_t>(req.seed) : 42u);
        std::normal_distribution<float> condNorm(0.0f, 1.0f);
        constexpr float kVisCondAug = 0.999f;
        for (size_t i = 0; i < singleFramePatchElems; ++i) {
            condVideoLatent[base + i] = kVisCondAug * lat[i] + (1.0f - kVisCondAug) * condNorm(condRng);
        }
    };
    if (req.mode == PiH3Mode::I2VA || req.mode == PiH3Mode::FL2VA) {
        appendCondFrame(0, firstFrameLatent);
    }
    if (req.mode == PiH3Mode::FL2VA && req.frames > 1) {
        appendCondFrame(req.frames - 1, lastFrameLatent);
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

    // Packed sequence order: [TEXT (tag=1), COND_VIDEO (tag=1 @ t=1.0), AUDIO (tag=2), VIDEO (tag=0)]
    std::vector<int> modalityIds(totalTokens, 0);
    for (int i = 0; i < textLen + condTokens; ++i)
        modalityIds[i] = 1;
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
    std::string tilePath = mModelPath + "/attn_tile.mnn";
    std::unique_ptr<Module> attnTileMod(
        Module::load({"q_chunk", "k", "v"}, {"attn_out"}, tilePath.c_str(), runtime_manager_, &cfg));
    if (!attnTileMod) {
        MNN_ERROR("PiH3Diffusion: failed to load %s\n", tilePath.c_str());
        return false;
    }

    // Choose Q-tile size so [56, Bq, totalTokens] * 4 bytes stays well under 220 MB on Adreno OpenCL!
    const int qTileSize = (totalTokens <= 1024) ? totalTokens : ((totalTokens <= 4096) ? 256 : 64);
    const int ffnChunk = std::max(512, req.ffnChunkSize);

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

        // 1. Input projection -> packed hidden [TEXT, AUDIO, VIDEO]
        std::vector<float> hidden(static_cast<size_t>(totalTokens) * kHiddenSize, 0.0f);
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

            auto vVid = _Const(allVideoLatent.data(), {1, allVideoTokens, videoPatchDim}, NCHW, halide_type_of<float>());
            auto vAud = _Const(audioLatent.data(), {1, std::max(1, audioTokens), kAudioInChannels}, NCHW,
                               halide_type_of<float>());
            auto vTxt = _Const(textEmbeds.data(), {1, textLen, kTextDim}, NCHW, halide_type_of<float>());
            auto outs = inMod->onForward({vVid, vAud, vTxt});
            if (outs.empty() || !outs[0].get())
                return false;
            const float* rawOut = outs[0]->readMap<float>();
            // dit_in_proj outputs [COND_VIDEO, VIDEO, AUDIO, TEXT]; reorder to official [TEXT, COND_VIDEO, AUDIO, VIDEO]
            const size_t rowBytes = kHiddenSize * sizeof(float);
            const size_t cOff = 0;
            const size_t vOff = static_cast<size_t>(condTokens) * kHiddenSize;
            const size_t aOff = static_cast<size_t>(allVideoTokens) * kHiddenSize;
            const size_t tOff = static_cast<size_t>(allVideoTokens + std::max(1, audioTokens)) * kHiddenSize;
            std::memcpy(hidden.data(), rawOut + tOff, static_cast<size_t>(textLen) * rowBytes);
            if (condTokens > 0) {
                std::memcpy(hidden.data() + static_cast<size_t>(textLen) * kHiddenSize, rawOut + cOff,
                            static_cast<size_t>(condTokens) * rowBytes);
            }
            if (audioTokens > 0) {
                std::memcpy(hidden.data() + static_cast<size_t>(textLen + condTokens) * kHiddenSize, rawOut + aOff,
                            static_cast<size_t>(audioTokens) * rowBytes);
            }
            std::memcpy(hidden.data() + static_cast<size_t>(textLen + condTokens + audioTokens) * kHiddenSize,
                        rawOut + vOff, static_cast<size_t>(videoTokens) * rowBytes);
            outs.clear();
            inMod.reset();
            releaseLayerMemory();
        }

        // 1b. Run 2-layer MiniMaxH3TokenRefiner on text stream (if present)
        {
            std::string refinerPath = mModelPath + "/token_refiner_" + mQuantTag + ".mnn";
            if (!fileExists(refinerPath))
                refinerPath = mModelPath + "/token_refiner_int4.mnn";
            if (!fileExists(refinerPath))
                refinerPath = mModelPath + "/token_refiner.mnn";
            if (fileExists(refinerPath) && textLen > 0) {
                std::unique_ptr<Module> refMod(
                    Module::load({"text_embeds"}, {"refined_text"}, refinerPath.c_str(), runtime_manager_, &cfg));
                if (refMod) {
                    auto vTxt = _Const(hidden.data(), {1, textLen, kHiddenSize}, NCHW, halide_type_of<float>());
                    auto outs = refMod->onForward({vTxt});
                    if (!outs.empty() && outs[0].get()) {
                        const float* ptr = outs[0]->readMap<float>();
                        if (ptr) {
                            std::memcpy(hidden.data(), ptr, static_cast<size_t>(textLen) * kHiddenSize * sizeof(float));
                        }
                    }
                    outs.clear();
                    refMod.reset();
                    releaseLayerMemory();
                }
            }
        }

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

            // Build combined 3-modality AdaLN table: mod[0]=video(tVideo), mod[1]=text(tText), mod[2]=audio(tAudio)
            std::vector<float> modVid, modTxt, modAud;
            loadAdaLnTableForLayer(layer, tVideo, modVid);
            loadAdaLnTableForLayer(layer, tText, modTxt);
            loadAdaLnTableForLayer(layer, tAudio, modAud);
            const size_t modSlot = static_cast<size_t>(6) * kHiddenSize;
            std::vector<float> adalnMod(3 * modSlot);
            std::memcpy(adalnMod.data() + 0 * modSlot, modVid.data() + 0 * modSlot, modSlot * sizeof(float));
            std::memcpy(adalnMod.data() + 1 * modSlot, modTxt.data() + 1 * modSlot, modSlot * sizeof(float));
            std::memcpy(adalnMod.data() + 2 * modSlot, modAud.data() + 2 * modSlot, modSlot * sizeof(float));

            // 2a. QKV projection (chunked over tokens if needed, outputs [56, N, 128] for Q, K, V)
            const size_t qkvElems = static_cast<size_t>(kNumHeads) * totalTokens * kHeadDim;
            std::vector<float> qBuf(qkvElems), kBuf(qkvElems), vBuf(qkvElems);
            {
                std::string qkvPath = formatSplitFilename(mModelPath, layer, "qkv", mQuantTag);
                std::unique_ptr<Module> qkvMod(Module::load({"hidden_states", "adaln_mod", "modality_ids"},
                                                            {"q", "k", "v"}, qkvPath.c_str(), runtime_manager_, &cfg));
                if (!qkvMod) {
                    MNN_ERROR("PiH3Diffusion: failed to load %s\n", qkvPath.c_str());
                    return false;
                }
                auto vMod = _Const(adalnMod.data(), {3, 6, kHiddenSize}, NCHW, halide_type_of<float>());
                for (int off = 0; off < totalTokens; off += ffnChunk) {
                    int len = std::min(ffnChunk, totalTokens - off);
                    auto vH = _Const(hidden.data() + static_cast<size_t>(off) * kHiddenSize, {1, len, kHiddenSize},
                                     NCHW, halide_type_of<float>());
                    auto vMids = _Const(modalityIds.data() + off, {len}, NCHW, halide_type_of<int>());
                    auto outs = qkvMod->onForward({vH, vMod, vMids});
                    if (outs.size() < 3)
                        return false;
                    const float* pq = outs[0]->readMap<float>();
                    const float* pk = outs[1]->readMap<float>();
                    const float* pv = outs[2]->readMap<float>();
                    for (int h = 0; h < kNumHeads; ++h) {
                        std::memcpy(qBuf.data() + (static_cast<size_t>(h) * totalTokens + off) * kHeadDim,
                                    pq + static_cast<size_t>(h) * len * kHeadDim,
                                    static_cast<size_t>(len) * kHeadDim * sizeof(float));
                        std::memcpy(kBuf.data() + (static_cast<size_t>(h) * totalTokens + off) * kHeadDim,
                                    pk + static_cast<size_t>(h) * len * kHeadDim,
                                    static_cast<size_t>(len) * kHeadDim * sizeof(float));
                        std::memcpy(vBuf.data() + (static_cast<size_t>(h) * totalTokens + off) * kHeadDim,
                                    pv + static_cast<size_t>(h) * len * kHeadDim,
                                    static_cast<size_t>(len) * kHeadDim * sizeof(float));
                    }
                }
                qkvMod.reset();
                releaseLayerMemory();
            }

            // Apply exact 96-dim MiniMax-H3 3D RoPE in-place
            applyMiniMaxH3RopeInPlace(qBuf.data(), kNumHeads, totalTokens, kHeadDim, ropeCos96, ropeSin96);
            applyMiniMaxH3RopeInPlace(kBuf.data(), kNumHeads, totalTokens, kHeadDim, ropeCos96, ropeSin96);

            // 2b. Q-Tiled OpenCL FlashAttention (never allocates [56, N, N]!)
            std::vector<float> attnOut(static_cast<size_t>(totalTokens) * kInnerDim);
            {
                auto vK = _Const(kBuf.data(), {1, kNumHeads, totalTokens, kHeadDim}, NCHW, halide_type_of<float>());
                auto vV = _Const(vBuf.data(), {1, kNumHeads, totalTokens, kHeadDim}, NCHW, halide_type_of<float>());
                std::vector<float> qTileBuf(static_cast<size_t>(kNumHeads) * qTileSize * kHeadDim);
                for (int qOff = 0; qOff < totalTokens; qOff += qTileSize) {
                    int bq = std::min(qTileSize, totalTokens - qOff);
                    for (int h = 0; h < kNumHeads; ++h) {
                        std::memcpy(qTileBuf.data() + static_cast<size_t>(h) * bq * kHeadDim,
                                    qBuf.data() + (static_cast<size_t>(h) * totalTokens + qOff) * kHeadDim,
                                    static_cast<size_t>(bq) * kHeadDim * sizeof(float));
                    }
                    auto vQ = _Const(qTileBuf.data(), {1, kNumHeads, bq, kHeadDim}, NCHW, halide_type_of<float>());
                    auto outs = attnTileMod->onForward({vQ, vK, vV});
                    if (outs.empty() || !outs[0].get()) {
                        MNN_ERROR("PiH3Diffusion: attn_tile forward failed at layer=%d qOff=%d\n", layer, qOff);
                        return false;
                    }
                    const float* po = outs[0]->readMap<float>(); // [1, 56, bq, 128]
                    for (int i = 0; i < bq; ++i) {
                        float* dst = attnOut.data() + static_cast<size_t>(qOff + i) * kInnerDim;
                        for (int h = 0; h < kNumHeads; ++h) {
                            std::memcpy(dst + h * kHeadDim, po + (static_cast<size_t>(h) * bq + i) * kHeadDim,
                                        kHeadDim * sizeof(float));
                        }
                    }
                }
            }
            qBuf.clear();
            qBuf.shrink_to_fit();
            kBuf.clear();
            kBuf.shrink_to_fit();
            vBuf.clear();
            vBuf.shrink_to_fit();

            // 2c. OutProj + Chunked SwiGLU FFN
            {
                std::string ffnPath = formatSplitFilename(mModelPath, layer, "ffn", mQuantTag);
                std::unique_ptr<Module> ffnMod(Module::load({"hidden_states", "attn_out", "adaln_mod", "modality_ids"},
                                                            {"hidden_out"}, ffnPath.c_str(), runtime_manager_, &cfg));
                if (!ffnMod) {
                    MNN_ERROR("PiH3Diffusion: failed to load %s\n", ffnPath.c_str());
                    return false;
                }
                auto vMod = _Const(adalnMod.data(), {3, 6, kHiddenSize}, NCHW, halide_type_of<float>());
                for (int off = 0; off < totalTokens; off += ffnChunk) {
                    int len = std::min(ffnChunk, totalTokens - off);
                    auto vH = _Const(hidden.data() + static_cast<size_t>(off) * kHiddenSize, {1, len, kHiddenSize},
                                     NCHW, halide_type_of<float>());
                    auto vA = _Const(attnOut.data() + static_cast<size_t>(off) * kInnerDim, {1, len, kInnerDim}, NCHW,
                                     halide_type_of<float>());
                    auto vMids = _Const(modalityIds.data() + off, {len}, NCHW, halide_type_of<int>());
                    auto outs = ffnMod->onForward({vH, vA, vMod, vMids});
                    if (outs.empty() || !outs[0].get())
                        return false;
                    std::memcpy(hidden.data() + static_cast<size_t>(off) * kHiddenSize, outs[0]->readMap<float>(),
                                static_cast<size_t>(len) * kHiddenSize * sizeof(float));
                }
                ffnMod.reset();
                releaseLayerMemory();
            }
        }

        const size_t audioRowStart = static_cast<size_t>(textLen + condTokens);
        const size_t videoRowStart = static_cast<size_t>(textLen + condTokens + audioTokens);

        if (step == steps - 1) {
            finalVideoFeaturesOut.resize(static_cast<size_t>(videoTokens) * kHiddenSize);
            std::memcpy(finalVideoFeaturesOut.data(), hidden.data() + videoRowStart * kHiddenSize,
                        finalVideoFeaturesOut.size() * sizeof(float));
        }

        // 3. Output projection & Official Euler Flow Update (noise_pred = -output -> latent += dt * output)
        {
            std::string outProjPath = mModelPath + "/dit_out_proj_" + mQuantTag + ".mnn";
            if (!fileExists(outProjPath))
                outProjPath = mModelPath + "/dit_out_proj.mnn";
            std::unique_ptr<Module> outMod(Module::load({"hidden_states"}, {"video_vel", "audio_vel"},
                                                        outProjPath.c_str(), runtime_manager_, &cfg));
            if (!outMod)
                return false;

            // Project video tokens
            auto vVidH = _Const(hidden.data() + videoRowStart * kHiddenSize, {1, videoTokens, kHiddenSize}, NCHW,
                                halide_type_of<float>());
            auto vOuts = outMod->onForward({vVidH});
            if (vOuts.empty() || !vOuts[0].get())
                return false;
            const float* vVel = vOuts[0]->readMap<float>();
            for (size_t i = 0; i < videoLatent.size(); ++i) {
                videoLatent[i] += dtVideo * vVel[i];
            }

            // Project audio tokens
            if (audioTokens > 0) {
                auto vAudH = _Const(hidden.data() + audioRowStart * kHiddenSize, {1, audioTokens, kHiddenSize}, NCHW,
                                    halide_type_of<float>());
                auto aOuts = outMod->onForward({vAudH});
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
    finalAudioLatentOut = std::move(audioLatent);
    return true;
}

bool PiH3Diffusion::runDwdDecode(const std::vector<float>& videoFeatures, int tLat, int hLat, int wLat, int width,
                                 int height, const std::string& outputDir, PiH3ProgressCallback progressCb) {
    AUTOTIME;
    Module::Config cfg;
    cfg.shapeMutable = true;
    cfg.dynamic = false;
    std::string dwdPath = mModelPath + "/dwd_refiner_" + mQuantTag + ".mnn";
    if (!fileExists(dwdPath))
        dwdPath = mModelPath + "/dwd_refiner.mnn";

    std::unique_ptr<Module> dwdMod(
        Module::load({"video_features"}, {"rgb_frames"}, dwdPath.c_str(), runtime_manager_, &cfg));
    if (!dwdMod)
        return false;

    const int hTok = hLat / kPatchH;
    const int wTok = wLat / kPatchW;
    const size_t tokensPerLatentFrame = static_cast<size_t>(hTok) * wTok;
    const size_t framePixels = static_cast<size_t>(3) * height * width;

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
        const float* chunkPtr = videoFeatures.data() + static_cast<size_t>(t) * tokensPerLatentFrame * kHiddenSize;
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

    auto vAud = _Const(audioLatent.data(), {1, audioTokens, kAudioInChannels}, NCHW, halide_type_of<float>());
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
    if (binPath.empty() && req.prompt.size() > 4 && req.prompt.compare(req.prompt.size() - 4, 4, ".bin") == 0 &&
        fileExists(req.prompt)) {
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
            MNN_PRINT("PiH3Diffusion: loaded precomputed text bin %s (%d tokens)\n", binPath.c_str(), textLen);
        }
    }
    if (textEmbeds.empty()) {
        if (!runTextEncode(req.prompt, textEmbeds, textLen))
            return false;
    }
    if (mCancelled.load())
        return false;

    // Switch OpenCL RuntimeManager to Precision_High (FP32 activations) for DiT + DWD
    {
        ScheduleConfig ditCfg;
        BackendConfig ditBc;
        ditCfg.type = mBackendType;
        ditBc.memory = BackendConfig::Memory_Low;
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
    if (!runDitLayerStreaming(req, textEmbeds, textLen, firstLatent, lastLatent, finalVideoFeatures, finalAudioLatent,
                              progressCb)) {
        return false;
    }
    if (mCancelled.load())
        return false;

    const int tLat = std::max(1, req.frames / kTemporalDownsample);
    const int hLat = req.height / 16;
    const int wLat = req.width / 16;
    if (!runDwdDecode(finalVideoFeatures, tLat, hLat, wLat, req.width, req.height, req.outputDir, progressCb)) {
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

bool PiH3Diffusion::run(const std::string prompt, const std::string imagePath, int iterNum, int randomSeed,
                        std::function<void(int)> progressCallback) {
    return runVideo(prompt, imagePath, 832, 608, 120, iterNum > 0 ? iterNum : 2, randomSeed, 1.0f, progressCallback);
}

bool PiH3Diffusion::run(const VARP, const std::string&, const std::string&, const std::string&, int, int, int, int,
                        bool, float, std::function<void(int)>) {
    return false;
}

bool PiH3Diffusion::runVideo(const std::string& prompt, const std::string& outputDir, int width, int height, int frames,
                             int steps, int seed, float, std::function<void(int)> progressCallback) {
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
                                    const std::string& outputDir, int width, int height, int frames, int steps,
                                    int seed, float, std::function<void(int)> progressCallback) {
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
