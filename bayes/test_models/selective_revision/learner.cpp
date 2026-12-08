// Block wrapper around the shared single-channel Bayesian learner.
#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <numeric>
#include <vector>

namespace {
using em::Learner;
using namespace em::detail;

// Core's reward maximizer prunes cells using their upper bounds; suppressing
// the other width's coarse bounds excludes just that width from the search.
double fixed_width_value(Learner& l, int width) {
    double saved[M/2];
    double* other = l.coarse_ + (1-width)*(M/2);
    std::copy_n(other, M/2, saved);
    std::fill_n(other, M/2, -1e6);
    double loc;
    l.choose1(&loc, nullptr);
    std::copy_n(saved, M/2, other);
    return l.reward_at1(std::lround(loc*FINE), width);
}

double stay_value(Learner& l, double center, double sd, int width) {
    const int tenth = std::lround(center*FINE);
    if (std::abs(center*FINE-tenth) < 1e-11)
        return l.reward_at1((tenth%(M*FINE)+M*FINE)%(M*FINE), width);
    double value = 0;
    for (int k=0; k<M; ++k)
        value += l.space_[k]*expected_reward(circ_diff(center, k), sd, width);
    return value;
}
}

extern "C" int selective(const double* obs, const double* paddle, const double* widths,
                         int blocks, int n, double sd, double cost, int transient,
                         double* ideal, double* benefit, double* optimum, double* stay) {
    using namespace em::detail;
    auto l = std::make_unique<em::Learner>();
    l->set_model(sd, sd, 15, 15);
    l->prepare(0, 1.);
    double prior[M], exact[M];
    for (int b=0; b<blocks; ++b) {
        std::fill_n(l->space_, M, 1./M);
        std::memset(l->yhat_, 0, SPEC*sizeof(double));
        std::memset(l->chat_, 0, sizeof l->chat_);
        for (int t=0; t<n; ++t) {
            int i=b*n+t;
            int w=widths[i]>90;
            if (std::abs(widths[i]-WIDTH[w])>1e-8) return i+1;
            // A gated update keeps parts of the previous prior indefinitely.
            // Repair tiny Fourier tails before they enter either branch.
            if (cost>0 && t>0) l->exact_tails1();
            double sum = l->update1(obs[i], 0, t>0 && cost==0);
            if (!(sum>0 && std::isfinite(sum))) return i+1;
            std::copy_n(l->space_, M, prior);
            l->scale_=1./sum;
            l->predict1(l->scale_);
            optimum[i]=fixed_width_value(*l, w);
            stay[i]=stay_value(*l, paddle[i], sd, w);
            benefit[i]=std::max(0., optimum[i]-stay[i]);
            if (cost==0) {
                l->choose1(ideal+i, nullptr);
                continue;
            }
            const double g=benefit[i]/(benefit[i]+cost);
            const double prior_sum=std::accumulate(prior, prior+M, 0.);
            for (int k=0; k<M; ++k) {
                exact[k]=l->post_[k]*l->scale_;
                l->post_[k]=g*exact[k]+(1.-g)*prior[k]/prior_sum;
            }
            l->scale_=1./std::accumulate(l->post_, l->post_+M, 0.);
            l->predict1(l->scale_);
            auto extremes=std::minmax_element(l->space_, l->space_+M);
            if (*extremes.second-*extremes.first < 1e-14) ideal[i]=paddle[i];
            else l->choose1(ideal+i, nullptr);
            if (transient) {
                std::copy_n(exact, M, l->post_);
                l->scale_=1.;
                l->predict1(1.);
            }
        }
    }
    return 0;
}

// Original three nuisance parameters fitted independently on training blocks.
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
