// Immediate-only evidence is read from a fork of the unweighted history.
#include "learner.hpp"
#include <algorithm>

extern "C" void histories(const double* obs, const unsigned char* hit, int blocks, int n,
                          double sd, double beta, double* durable, double* immediate) {
    using namespace em::detail;
    const double weights[2] = {beta, 1.};
    auto main = std::make_unique<em::Learner>();
    auto branch = std::make_unique<em::Learner>();
    main->set_model(sd, sd, 15., 15.);
    branch->set_model(sd, sd, 15., 15.);
    main->prepare(1, 1.);
    branch->prepare(0, beta);
    for (int b = 0; b < blocks; ++b) {
        const int base = b * n;
        main->ideal_locations(obs + base, hit + base, n, weights, 2, durable + base);
        if (beta == 1.) {
            std::copy_n(durable + base, n, immediate + base);
            continue;
        }
        std::fill_n(main->space_, M, 1. / M);
        std::fill_n(main->yhat_, SPEC, 0.);
        std::fill_n(main->chat_, M, 0.);
        std::fill_n(branch->yhat_, SPEC, 0.);
        std::fill_n(branch->chat_, M, 0.);
        for (int t = 0; t < n; ++t) {
            const int i = base + t;
            if (!hit[i]) {
                std::copy_n(main->space_, M, branch->space_);
                if (t) {
                    std::copy_n(main->post_, M, branch->post_);
                    branch->scale_ = main->scale_;
                }
                branch->scale_ = 1. / branch->update1(obs[i], 0, t > 0);
                branch->predict1(branch->scale_);
                branch->choose1(immediate + i, nullptr);
            }
            main->scale_ = 1. / main->update1(obs[i], 1, t > 0);
            main->predict1(main->scale_);
            if (hit[i]) main->choose1(immediate + i, nullptr);
        }
    }
}
