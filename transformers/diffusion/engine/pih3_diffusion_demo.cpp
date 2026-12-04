#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>

#include "diffusion/pih3_diffusion.hpp"

using namespace MNN::DIFFUSION;

int main(int argc, const char* argv[]) {
    if (argc < 10) {
        fprintf(stdout,
                "Usage:\n"
                "  ./pih3_diffusion_demo <model_dir> <backend:0=CPU,3=OpenCL> <mode:t2va|i2va|fl2va> "
                "<steps:2|4> <seed> <W> <H> <frames> <out_dir> [first_img] [last_img] <prompt>\n");
        return 0;
    }

    std::string modelDir = argv[1];
    auto backend = static_cast<MNNForwardType>(atoi(argv[2]));
    std::string modeStr = argv[3];
    int steps = atoi(argv[4]);
    int seed = atoi(argv[5]);
    int width = atoi(argv[6]);
    int height = atoi(argv[7]);
    int frames = atoi(argv[8]);
    std::string outDir = argv[9];

    PiH3Request req;
    req.steps = steps;
    req.seed = seed;
    req.width = width;
    req.height = height;
    req.frames = frames;
    req.outputDir = outDir;

    int promptStart = 10;
    if (modeStr == "i2va" && argc >= 12) {
        req.mode = PiH3Mode::I2VA;
        req.firstFramePath = argv[10];
        promptStart = 11;
    } else if (modeStr == "fl2va" && argc >= 13) {
        req.mode = PiH3Mode::FL2VA;
        req.firstFramePath = argv[10];
        req.lastFramePath = argv[11];
        promptStart = 12;
    } else {
        req.mode = PiH3Mode::T2VA;
    }

    for (int i = promptStart; i < argc; ++i) {
        if (!req.prompt.empty()) req.prompt += " ";
        req.prompt += argv[i];
    }

    std::unique_ptr<PiH3Diffusion> diff(new PiH3Diffusion(modelDir, PI_H3, backend, 0));
    if (!diff->load()) return -1;

    bool ok = diff->runPiH3(req, [](const PiH3Progress& p) {
        printf("[%3d%%] [%s] %s\n", p.overallPercent, p.stage.c_str(), p.message.c_str());
        fflush(stdout);
    });
    return ok ? 0 : -1;
}
