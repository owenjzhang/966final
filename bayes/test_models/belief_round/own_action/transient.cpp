// An identically parameterized current-report rival. Only the orthodox state persists.
#include "learner.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" int transient(const double* obs, const double* paddle, int blocks, int trials,
                         double noise, double drift, double r, double* ideal) {
    using namespace em::detail;
    auto history = std::make_unique<em::Learner>();
    auto report = std::make_unique<em::Learner>();
    for (auto* learner : {history.get(), report.get()}) {
        learner->set_model(noise, noise, drift, drift);
        learner->prepare(0, 1.);
    }
    constexpr double rad = 3.14159265358979323846 / 180.;
    double sine[M], cosine[M];
    for (int k=0; k<M; ++k) {
        sine[k] = std::sin(k*rad);
        cosine[k] = std::cos(k*rad);
    }
    for (int b=0; b<blocks; ++b) {
        std::fill_n(history->space_, M, 1./M);
        std::memset(history->yhat_, 0, SPEC*sizeof(double));
        std::memset(history->chat_, 0, sizeof history->chat_);
        std::memset(report->yhat_, 0, SPEC*sizeof(double));
        std::memset(report->chat_, 0, sizeof report->chat_);
        for (int t=0; t<trials; ++t) {
            const int i = b*trials+t;
            std::copy_n(history->space_, M, report->space_);
            if (t) {
                // The previous posterior is needed only for the core's exact-tail repair.
                std::copy_n(history->post_, M, report->post_);
                report->scale_ = history->scale_;
            }
            double origin=0;
            if (t && r) {
                double x=0, y=0;
                for (int k=0; k<M; ++k) {
                    x += history->space_[k]*cosine[k];
                    y += history->space_[k]*sine[k];
                }
                if (std::hypot(x,y)>1e-12)
                    origin=r*circ_diff(paddle[i], std::atan2(y,x)/rad);
            }
            const double h = history->update1(obs[i],0,t>0);
            const double q = report->update1(obs[i]-origin,0,t>0);
            if (!(h>0 && q>0 && std::isfinite(q) && std::isfinite(h))) return i+1;
            history->scale_=1./h;
            history->predict1(history->scale_);
            report->predict1(1./q);
            double loc;
            report->choose1(&loc,nullptr);
            ideal[i]=std::fmod(loc+origin+360.,360.);
        }
    }
    return 0;
}
