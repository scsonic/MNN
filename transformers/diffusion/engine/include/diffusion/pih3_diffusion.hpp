//
//  pih3_diffusion.hpp
//
//  pi-H3 (MiniMax-H3 FL2VA Pruned + 2-Step pi-Flow v2 + DWD)
//  Layer-Streaming OpenCL Video+Audio Diffusion Engine for Android (8GB/12GB RAM)
//
#ifndef MNN_PIH3_DIFFUSION_HPP
#define MNN_PIH3_DIFFUSION_HPP

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "diffusion/diffusion.hpp"

namespace MNN {
namespace DIFFUSION {

enum class PiH3Mode {
    T2VA = 0,   // Text to Video + Audio
    I2VA = 1,   // First Frame + Text to Video + Audio
    FL2VA = 2   // First & Last Frame + Text to Video + Audio
};

struct PiH3Request {
    PiH3Mode mode = PiH3Mode::T2VA;
    std::string prompt;
    std::string precomputedTextBinPath; // Optional: load [int32 L, int32 5120, float32 data] directly to skip Qwen3-VL-4B
    std::string firstFramePath;
    std::string lastFramePath;
    std::string outputDir;
    int width = 832;            // Multiple of 32
    int height = 608;           // Multiple of 32
    int frames = 120;           // 5s @ 24fps (multiple of 4)
    int steps = 2;              // 2 or 4 (pi-H3 distilled)
    int seed = 42;
    bool enableAudio = true;
    int ffnChunkSize = 2048;    // Token chunking for low-RAM FFN
};

struct PiH3Progress {
    std::string stage;          // "text_encode", "vae_encode", "dit_denoise", "dwd_decode", "audio_decode", "done"
    int currentStep = 0;        // 1..steps
    int totalSteps = 2;
    int currentLayer = 0;       // 1..50
    int totalLayers = 50;
    int overallPercent = 0;     // 0..100
    std::string message;
};

using PiH3ProgressCallback = std::function<void(const PiH3Progress&)>;

class MNN_PUBLIC PiH3Diffusion : public Diffusion {
public:
    PiH3Diffusion(std::string modelPath, DiffusionModelType modelType, MNNForwardType backendType, int memoryMode);
    virtual ~PiH3Diffusion();

    virtual bool load() override;

    virtual bool run(const std::string prompt, const std::string imagePath, int iterNum, int randomSeed,
                     std::function<void(int)> progressCallback) override;

    virtual bool run(const VARP input_embeds, const std::string& mode, const std::string& inputImagePath,
                     const std::string& outputImagePath, int width, int height, int iterNum, int randomSeed,
                     bool use_cfg, float cfg_scale, std::function<void(int)> progressCallback) override;

    virtual bool runVideo(const std::string& prompt, const std::string& outputDir, int width, int height, int frames,
                          int steps, int seed, float cfgScale, std::function<void(int)> progressCallback) override;

    virtual bool runImageToVideo(const std::string& prompt, const std::string& inputImagePath,
                                 const std::string& outputDir, int width, int height, int frames,
                                 int steps, int seed, float cfgScale,
                                 std::function<void(int)> progressCallback) override;

    // Primary Pi-H3 entry point supporting T2VA / I2VA / FL2VA with fine-grained layer progress
    bool runPiH3(const PiH3Request& req, PiH3ProgressCallback progressCb);

    // Cancel an in-flight generation cleanly between layers
    void cancel() { mCancelled.store(true); }
    bool isCancelled() const { return mCancelled.load(); }

    // Configuration setters
    void setTextEncoderDir(const std::string& dir) { mTextEncoderDir = dir; }
    void setNumLayers(int numLayers) { mNumLayers = numLayers; }

    // Official MiniMax-H3 frame & latent alignment: F = 17*k + 5, T_lat = ((F - 5) / 17) * 5 + 2
    static int alignFrameCount(int frames) {
        if (frames <= 5)
            return 5;
        int rem = (frames - 5) % 17;
        return (rem == 0) ? frames : (frames + (17 - rem));
    }
    static int videoLatentT(int frames) {
        int f = alignFrameCount(frames);
        return (f <= 5) ? 2 : (((f - 5) / 17) * 5 + 2);
    }

    // Static model architecture constants (MiniMax-H3 FL2VA Pruned)
    static constexpr int kDefaultNumLayers = 50;
    static constexpr int kHiddenSize = 5376;
    static constexpr int kNumHeads = 56;
    static constexpr int kHeadDim = 128;
    static constexpr int kInnerDim = kNumHeads * kHeadDim; // 7168
    static constexpr int kFfnDim = 14336;
    static constexpr int kVideoInChannels = 24;
    static constexpr int kAudioInChannels = 32;
    static constexpr int kTextDim = 5120;
    static constexpr int kPatchH = 2;
    static constexpr int kPatchW = 2;
    static constexpr int kSpatialDownsample = 32; // VAE 16x * Patch 2x
    static constexpr int kTemporalDownsample = 4;
    static constexpr int kFps = 24;
    static constexpr int kAudioSampleRate = 32000;
    static constexpr int kAudioHopLength = 800;

private:
    bool detectModelLayout();
    bool loadTokenizer();
    std::vector<int> tokenize(const std::string& text) const;

    // Stage 1: Qwen3-VL-4B MNN + MiniMax-H3 Projection Adapter -> [L_txt, 5120]
    bool runTextEncode(const std::string& prompt, std::vector<float>& textEmbedsOut, int& seqLenOut);

    // Stage 2: Video VAE Encoder (I2VA / FL2VA only) -> [24, 1, H/16, W/16]
    bool runVideoVaeEncode(const std::string& imagePath, int width, int height, std::vector<float>& latentOut);

    // Stage 3: Layer-Streaming 50-Block DiT (2-step / 4-step pi-Flow v2)
    bool runDitLayerStreaming(const PiH3Request& req,
                              const std::vector<float>& textEmbeds, int textLen,
                              const std::vector<float>& firstFrameLatent,
                              const std::vector<float>& lastFrameLatent,
                              std::vector<float>& finalVideoFeaturesOut,
                              std::vector<float>& finalAudioLatentOut,
                              PiH3ProgressCallback progressCb);

    // Stage 4a: DWD Pixel Refiner (replaces 10GB Video VAE Decoder)
    bool runDwdDecode(const std::vector<float>& videoFeatures, int tLat, int hLat, int wLat,
                      int width, int height, const std::string& outputDir,
                      PiH3ProgressCallback progressCb);

    // Stage 4b: Audio VAE Decoder -> 32kHz Stereo WAV
    bool runAudioVaeDecode(const std::vector<float>& audioLatent, int audioTokens,
                           const std::string& wavOutPath);

    // Helper: 3D MM-RoPE for packed [TEXT | COND_VIDEO | AUDIO | VIDEO] tokens
    void computeMMRoPE(int tLat, int hTok, int wTok, int audioTokens, int textTokens,
                       const std::vector<int>& condFrameIndices,
                       std::vector<float>& cosOut, std::vector<float>& sinOut) const;

    // Helper: Load pre-pruned AdaLN modulation table for (layerIdx, timestep)
    bool loadAdaLnTableForLayer(int layerIdx, float rawT, std::vector<float>& modOut) const;

    // Helper: Force MNN + OpenCL memory garbage collection between layers
    void releaseLayerMemory();

    std::string mQuantTag = "int4";
    std::string mTextEncoderDir;
    int mNumLayers = kDefaultNumLayers;
    std::atomic<bool> mCancelled{false};

    std::unordered_map<std::string, int> mVocab;
    std::unordered_map<std::string, int> mBpeRanks;
    std::vector<std::pair<std::string, int>> mSpecialTokens;
    bool mTokenizerLoaded = false;
};

} // namespace DIFFUSION
} // namespace MNN

#endif // MNN_PIH3_DIFFUSION_HPP
