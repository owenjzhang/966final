// The first action uses the calibrated posterior. Change only its stored
// conditional location precision, preserving the four hidden-channel masses.
#include "learner.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>

extern "C" int reset_targets(const double* obs, int blocks, int n, double low,
                             double high, double power, double* out) {
    using namespace em::detail;
    auto l = std::make_unique<em::Learner>();
    l->set_model(low, high, 15, 15);
    l->prepare(0, 1.);
    const bool single = low == high;
    const int channels = single ? 1 : 4;
    for (int b = 0; b < blocks; ++b) {
        std::fill_n(l->space_, channels*M, 1./(channels*M));
        std::memset(l->yhat_, 0, SPEC*sizeof(double));
        std::memset(l->chat_, 0, sizeof l->chat_);
        for (int t=0; t<n; ++t) {
            const int i = b*n+t;
            const double sum = single ? l->update1(obs[i], 0, t>0) : l->update(obs[i], 0, t>0);
            if (!(sum>0 && std::isfinite(sum))) return i+1;
            l->scale_ = 1./sum;
            if (single) {
                l->predict1(l->scale_);
                l->choose1(out+i, nullptr);
            } else {
                l->predict(l->scale_);
                l->choose(out+i, nullptr);
            }
            if (t==0 && power!=1.) {
                for (int c=0; c<channels; ++c) {
                    double* p = l->post_ + c*M;
                    const double mass = std::accumulate(p,p+M,0.);
                    const double sd = c>=2 ? high : low;
                    // The first prior is uniform. Rebuild from the log kernel
                    // so broadening even a very narrow first beam is accurate.
                    for (int j=0; j<M; ++j) {
                        const double z=circ_diff(j,obs[i])/sd;
                        p[j]=std::exp(-.5*power*z*z);
                    }
                    const double correction = mass/std::accumulate(p,p+M,0.);
                    for (int j=0; j<M; ++j) p[j]*=correction;
                }
                if (single) l->predict1(l->scale_);
                else l->predict(l->scale_);
            }
        }
    }
    return 0;
}
