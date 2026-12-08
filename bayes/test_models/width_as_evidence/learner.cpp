// Reuse the core's beam update, switching diffusion, reward optimizer and fitted
// response density. Clang's access-control flag exposes the single-trial steps.
#include "core.cpp"
#include <numeric>

static_assert(em::detail::P_CHANGE == 1.0 / 16.0);

extern "C" int cue_locations(const double* obs, const double* width, int blocks, int trials,
                             double sd, double odds, int transient,
                             double* out, double* posterior_high) {
    using namespace em::detail;
    auto learner = std::make_unique<em::Learner>();
    learner->set_model(sd, 2 * sd, 15, 15);
    learner->prepare(0, 1);
    std::vector<double> raw_high(2 * M);
    for (int b = 0; b < blocks; ++b) {
        std::fill_n(learner->space_, 4 * M, 1.0 / (4 * M));
        for (int t = 0; t < trials; ++t) {
            int i = b * trials + t;
            double total = learner->update(obs[i], 0, t > 0);
            if (!(total > 0 && std::isfinite(total))) return i + 1;
            double* high = learner->post_ + 2 * M;
            if (odds != 1 && transient) std::copy_n(high, 2 * M, raw_high.data());
            // The width and beam likelihoods multiply pointwise. Applying
            // width here preserves the core's tail repair before normalization.
            double multiplier = width[i] > 90 ? odds : 1.0 / odds;
            if (multiplier != 1) {
                for (int m = 0; m < 2 * M; ++m) high[m] *= multiplier;
            }
            double high_mass = std::accumulate(high, high + 2 * M, 0.0);
            learner->scale_ = multiplier == 1 ? 1.0 / total :
                1.0 / (high_mass + std::accumulate(learner->post_, high, 0.0));
            posterior_high[i] = high_mass * learner->scale_;
            learner->predict(learner->scale_);
            learner->choose(out + i, nullptr);
            if (multiplier != 1 && transient) {
                // Restore the width-blind state exactly before the next trial.
                std::copy_n(raw_high.data(), 2 * M, high);
                learner->scale_ = 1.0 / total;
                learner->predict(learner->scale_);
            }
        }
    }
    return 0;
}

extern "C" void paper_folds(const double* obs, const double* paddle, const double* ideal,
                            int blocks, int trials, int folds,
                            double* train, double* test, double* params) {
    int m = trials - 1, n = blocks * m;
    std::vector<double> miss(n), stay(n), cosine(n);
    std::vector<unsigned char> group(n, 0);
    for (int b = 0; b < blocks; ++b) {
        int start = b * trials;
        cos_errors(paddle + start, ideal + start, trials, cosine.data() + b * m);
        for (int t = 0; t < m; ++t) {
            int i = start + t;
            miss[b * m + t] = std::abs(circ_diff(obs[i], paddle[i]));
            stay[b * m + t] = em::log_stay_density(paddle[i + 1], paddle[i]);
        }
    }
    em::fit_folds_grouped(miss.data(), stay.data(), cosine.data(), group.data(),
                          blocks, m, folds, 1, train, test, params);
}
