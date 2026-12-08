// Use the original circular filter for both the durable and the one-step readout.
#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <vector>

extern "C" void histories(const double* obs, const double* encoded, int blocks, int n,
                          double sd, int transient, double* aim) {
    using namespace em::detail;
    auto main = std::make_unique<em::Learner>();
    auto scratch = std::make_unique<em::Learner>();
    main->set_model(sd, sd, 15., 15.);
    scratch->set_model(sd, sd, 15., 15.);
    main->prepare(0, 1.);
    scratch->prepare(0, 1.);
    std::vector<unsigned char> cond(n, 0);
    const double beta = 1.;
    for (int b=0; b<blocks; ++b) {
        int base=b*n;
        if (!transient) {
            main->ideal_locations(encoded+base, cond.data(), n, &beta, 1, aim+base);
            continue;
        }
        std::fill_n(main->space_, M, 1./M);
        std::fill_n(main->yhat_, SPEC, 0.);
        std::fill_n(main->chat_, M, 0.);
        std::fill_n(scratch->yhat_, SPEC, 0.);
        std::fill_n(scratch->chat_, M, 0.);
        for (int t=0; t<n; ++t) {
            const int i=base+t;
            bool shift=encoded[i]!=obs[i];
            if (shift) {
                std::copy_n(main->space_, M, scratch->space_);
                if (t) {
                    std::copy_n(main->post_, M, scratch->post_);
                    scratch->scale_=main->scale_;
                }
                scratch->scale_=1./scratch->update1(encoded[i], 0, t>0);
                scratch->predict1(scratch->scale_);
                scratch->choose1(aim+i, nullptr);
            }
            main->scale_=1./main->update1(obs[i], 0, t>0);
            main->predict1(main->scale_);
            if (!shift) main->choose1(aim+i, nullptr);
        }
    }
}
extern "C" void paper_fits(const double* obs,const double* paddle,const double* ideal,
                           int B,int n,double* train,double* theta) {
    const int m=n-1, total=B*m;
    std::vector<double> miss(total), stay(total), cosine(total), scratch(3*total), test(5);
    for (int b=0; b<B; ++b) for (int t=0; t<m; ++t) {
        int j=b*m+t, i=b*n+t;
        miss[j]=std::abs(em::detail::circ_diff(obs[i],paddle[i]));
        stay[j]=em::log_stay_density(paddle[i+1],paddle[i]);
        cosine[j]=std::cos(3.14159265358979323846/180*em::detail::circ_diff(paddle[i+1],ideal[i]));
    }
    em::fit_folds(miss.data(),stay.data(),cosine.data(),B,m,5,scratch.data(),train,test.data(),theta);
}
