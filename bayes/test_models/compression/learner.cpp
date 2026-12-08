// Built with -fno-access-control so this small extension can reuse the project's
// single-channel prediction, stable surprise repair, and exact reward search.
#include "../../core/learner.hpp"
#include <algorithm>
#include <vector>

namespace {
using em::detail::M;

// Mass of a normal interval; use survival probabilities in the positive tail.
double interval(double lo, double hi, double sd) {
    using em::detail::normal_cdf;
    if (lo > 0) return normal_cdf(-lo / sd) - normal_cdf(-hi / sd);
    return normal_cdf(hi / sd) - normal_cdf(lo / sd);
}

// Integrate the core's circular-distance Gaussian over the physical paddle.
// Its constant of normalization cancels in the interval posterior.
double catch_mass(double rel, double half, double sd) {
    const double lo = rel - half, hi = rel + half;
    if (lo < -180) return interval(-180, hi, sd) + interval(lo + 360, 180, sd);
    if (hi > 180) return interval(lo, 180, sd) + interval(-180, hi - 360, sd);
    return interval(lo, hi, sd);
}
}

extern "C" int compressed_ideals(const double* obs, const double* paddle, const double* width,
                                 int n, double sd, const double* retains, int nq, double* ideals) {
    using namespace em::detail;
    em::Learner learner;
    learner.set_model(sd, sd, 15, 15);
    learner.prepare(0, 1.0);
    std::vector<double> masses(n * M);
    std::vector<bool> caught(n);
    for (int t = 0; t < n; ++t) {
        caught[t] = std::abs(circ_diff(obs[t], paddle[t])) < width[t] / 2;
        if (caught[t]) {
            for (int m = 0; m < M; ++m) {
                masses[t * M + m] = catch_mass(circ_diff(paddle[t], m), width[t] / 2, sd);
            }
        }
    }
    for (int i = 0; i < nq; ++i) {
        const double q = retains[i];
        std::fill_n(learner.space_, M, 1.0 / M);
        std::memset(learner.yhat_, 0, SPEC * sizeof(double));
        std::memset(learner.chat_, 0, sizeof learner.chat_);
        for (int t = 0; t < n; ++t) {
            if (!caught[t] || q == 1) {
                const double sum = learner.update1(obs[t], 0, t > 0);
                if (!(sum > 0)) return 1;
                learner.scale_ = 1 / sum;
            } else {
                const int whole = learner.likelihood1(obs[t], 0);
                const double* coarse = masses.data() + t * M;
                double exact_z = learner.multiply1(whole);
                double coarse_z = dot360(learner.space_, coarse);
                if (t > 0 && ((q > 0 && exact_z < REPAIR_BELOW) || coarse_z < REPAIR_BELOW)) {
                    // The interval likelihood can remain substantial well outside
                    // the exact beam's repair window. Repair the entire prior.
                    for (int m = 0; m < M; ++m) {
                        learner.space_[m] = learner.scale_ * dot360(
                            learner.post_, learner.tab_->kernel_space[0] + (M - m));
                    }
                    exact_z = learner.multiply1(whole);
                    coarse_z = dot360(learner.space_, coarse);
                }
                if (!(coarse_z > 0) || (q > 0 && !(exact_z > 0))) return 1;
                const double exact_weight = q > 0 ? q / exact_z : 0;
                for (int m = 0; m < M; ++m) {
                    learner.next_[m] = exact_weight * learner.next_[m]
                                     + (1 - q) / coarse_z * learner.space_[m] * coarse[m];
                }
                std::swap(learner.post_, learner.next_);
                learner.scale_ = 1;
            }
            learner.predict1(learner.scale_);
            learner.choose1(ideals + i * n + t, nullptr);
        }
    }
    return 0;
}
