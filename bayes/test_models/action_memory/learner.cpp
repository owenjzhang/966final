// The core's single-channel block loop, with a rotating reference frame.
// -fno-access-control lets this translation unit call the existing trial-level
// core methods, which the public block API does not expose.
#include "learner.hpp"

#include <algorithm>
#include <limits>

extern "C" int action_memory(const double* obs, const double* paddle, int blocks, int trials,
                             double noise, double drift, double weight, double* ideal) {
    using namespace em::detail;
    auto learner = std::make_unique<em::Learner>();
    learner->set_model(noise, noise, drift, drift);
    learner->prepare(0, 1.0);
    constexpr double rad = 3.14159265358979323846 / 180.0;
    double sine[M], cosine[M];
    for (int k = 0; k < M; ++k) {
        sine[k] = std::sin(k * rad);
        cosine[k] = std::cos(k * rad);
    }
    for (int b = 0; b < blocks; ++b) {
        std::fill_n(learner->space_, M, 1.0 / M);
        std::memset(learner->yhat_, 0, SPEC * sizeof(double));
        std::memset(learner->chat_, 0, sizeof learner->chat_);
        double origin = 0;
        for (int t = 0; t < trials; ++t) {
            const int i = b * trials + t;
            // The prior is uniform on a block's first trial. Afterwards its
            // circular mean in world coordinates is mean_local + origin.
            if (t && weight != 0) {
                double x = 0, y = 0;
                for (int k = 0; k < M; ++k) {
                    x += learner->space_[k] * cosine[k];
                    y += learner->space_[k] * sine[k];
                }
                if (std::hypot(x, y) > 1e-12) {
                    const double mean_world = origin + std::atan2(y, x) / rad;
                    origin = std::remainder(origin + weight * circ_diff(paddle[i], mean_world), 360.0);
                }
            }
            // Rigidly rotating the coordinate grid preserves all prior masses
            // and their pairwise angular distances, including fractional shifts.
            const double sum = learner->update1(obs[i] - origin, 0, t > 0);
            if (!(sum > 0 && std::isfinite(sum))) return i + 1;
            learner->scale_ = 1.0 / sum;
            learner->predict1(learner->scale_);
            double loc;
            learner->choose1(&loc, nullptr);
            ideal[i] = std::fmod(loc + origin + 360.0, 360.0);
        }
    }
    return 0;
}
