// Trial-level hooks in the shared core are private; build with -fno-access-control.
#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <vector>

extern "C" int retention(const double* beams, const unsigned char* attenuate, int blocks,
                         int n, double sd, double weight, double* ideal) {
    using namespace em::detail;
    auto learner = std::make_unique<em::Learner>();
    learner->set_model(sd, sd, 15, 15);
    learner->prepare(0, 1);
    learner->prepare(1, weight);
    alignas(64) double prior[M];
    for (int b=0; b<blocks; ++b) {
        std::fill_n(learner->space_, M, 1.0/M);
        std::memset(learner->yhat_, 0, SPEC*sizeof(double));
        std::memset(learner->chat_, 0, sizeof learner->chat_);
        for (int t=0; t<n; ++t) {
            const int i=b*n+t;
            const double old_scale=learner->scale_;
            std::copy_n(learner->space_, M, prior);
            double z=learner->update1(beams[i], 0, t>0);
            if (!(z>0 && std::isfinite(z))) return i+1;
            learner->scale_=1/z;
            learner->predict1(learner->scale_);
            learner->choose1(ideal+i, nullptr);

            // The current scored aim is already written. Replace only the state
            // passed forward, starting from exactly the same pre-beam prior.
            if (t+1<n && weight!=1 && attenuate[i]) {
                std::copy_n(prior, M, learner->space_);
                std::swap(learner->post_, learner->next_);
                learner->scale_=old_scale;
                z=learner->update1(beams[i], 1, t>0);
                if (!(z>0 && std::isfinite(z))) return i+1;
                learner->scale_=1/z;
                learner->predict1(learner->scale_);
            }
        }
    }
    return 0;
}

extern "C" void train_folds(const double* obs, const double* paddle, const double* ideal,
                            int blocks, int n, double* train, double* theta) {
    const int m=n-1, total=blocks*m;
    std::vector<double> miss(total), stay(total), cosine(total), scratch(3*total), test(5);
    for (int b=0; b<blocks; ++b) for (int t=0; t<m; ++t) {
        int j=b*m+t, i=b*n+t;
        miss[j]=std::abs(em::detail::circ_diff(obs[i],paddle[i]));
        stay[j]=em::log_stay_density(paddle[i+1],paddle[i]);
        cosine[j]=std::cos(3.14159265358979323846/180*em::detail::circ_diff(paddle[i+1],ideal[i]));
    }
    em::fit_folds(miss.data(),stay.data(),cosine.data(),blocks,m,5,scratch.data(),train,test.data(),theta);
}
