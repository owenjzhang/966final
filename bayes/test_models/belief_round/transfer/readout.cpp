// Step the repository's one-state circular learner. A temporary update from
// the neutral prior permits the latest feedback to affect this choice alone.
#include "learner.hpp"
#include <algorithm>
#include <memory>

using em::Learner;
using namespace em::detail;

static void reset(Learner& learner) {
    std::fill_n(learner.space_, M, 1.0/M);
    std::fill_n(learner.yhat_, SPEC, 0.0);
    std::fill_n(learner.chat_, sizeof(learner.chat_)/sizeof(double), 0.0);
}

// The previous posterior is needed for the core's narrow-tail repair.
static void branch(const Learner& neutral, Learner& transient, bool has_past) {
    std::copy_n(neutral.space_, M, transient.space_);
    if (has_past) {
        std::copy_n(neutral.post_, M, transient.post_);
        transient.scale_ = neutral.scale_;
    }
}

static double step(Learner& learner, double beam, int slot, bool has_past) {
    const double total = learner.update1(beam, slot, has_past);
    if (!(total > 0 && std::isfinite(total))) return NAN;
    learner.scale_ = 1.0/total;
    learner.predict1(learner.scale_);
    // Expected payoff tables for the two widths in the core's even-degree FFT.
    double* reward = learner.coarse_;
    return *std::max_element(reward + M/2, reward + M)
            - *std::max_element(reward, reward + M/2);
}

extern "C" int transfer_contrasts(const double* beams, const unsigned char* hit,
                                  int blocks, int trials, double sd, double beta,
                                  double* result) {
    auto neutral = std::make_unique<Learner>();
    auto persistent = std::make_unique<Learner>();
    auto transient = std::make_unique<Learner>();
    for (Learner* learner : {neutral.get(), persistent.get(), transient.get()}) {
        learner->set_model(sd, sd, 15, 15);
        learner->prepare(0, beta);
        learner->prepare(1, 1);
    }
    for (int b = 0; b < blocks; ++b) {
        reset(*neutral);
        reset(*persistent);
        reset(*transient);
        for (int t = 0; t < trials; ++t) {
            const int k = b*trials + t;
            if (!hit[k]) branch(*neutral, *transient, t > 0);
            const double n = step(*neutral, beams[k], 1, t > 0);
            const double p = step(*persistent, beams[k], hit[k], t > 0);
            const double i = hit[k] ? n : step(*transient, beams[k], 0, t > 0);
            if (!std::isfinite(n+i+p)) return k+1;
            result[3*k] = n;
            result[3*k+1] = i;
            result[3*k+2] = p;
        }
    }
    return 0;
}
