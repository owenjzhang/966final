#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <vector>

// Recovering the old posterior after computing a temporary aim provides the
// immediate-only rival. All stored posteriors use the same ordinary beam.
extern "C" int histories(const double* beam, const double* paddle, const double* width,
                         int blocks, int n, double sd, double amplitude, int arm,
                         int transient, double* ideal, double* reset_p) {
    using namespace em::detail;
    auto model = std::make_unique<em::Learner>();
    auto& l = *model;
    l.set_model(sd, sd, 15., 15.);
    l.prepare(0, 1.);
    double ordinary[M];
    for (int b = 0; b < blocks; ++b) {
        std::fill_n(l.space_, M, 1./M);
        std::memset(l.yhat_, 0, SPEC*sizeof(double));
        std::memset(l.chat_, 0, sizeof l.chat_);
        for (int t = 0; t < n; ++t) {
            int i = b*n+t;
            double e = std::abs(circ_diff(beam[i], paddle[i]));
            double gate = arm == 0 ? (e >= width[i]/2) :
                          arm == 1 ? e*e/(e*e+45.*45.) : 1.;
            double h = amplitude*gate;
            double sum = l.update1(beam[i], 0, t>0);
            double ordinary_sum = sum;
            if (!(sum>0 && std::isfinite(sum))) return i+1;
            reset_p[i] = 0;
            if (h>0) {
                if (transient) std::copy_n(l.post_, M, ordinary);
                int whole = int(std::floor(beam[i]));
                double reset_mass = 0;
                sum = 0;
                for (int m = 0; m < M; ++m) {
                    int offset = m-whole;
                    if (offset<0) offset += M;
                    double fresh = h*l.lik_[0][offset]/M;
                    l.post_[m] = (1.-h)*l.post_[m] + fresh;
                    reset_mass += fresh;
                    sum += l.post_[m];
                }
                reset_p[i] = reset_mass/sum;
            }
            l.scale_ = 1./sum;
            l.predict1(l.scale_);
            l.choose1(ideal+i, nullptr);
            if (transient && h>0) {
                std::copy_n(ordinary, M, l.post_);
                l.scale_ = 1./ordinary_sum;
                l.predict1(l.scale_);
            }
        }
    }
    return 0;
}
extern "C" void fits(const double* obs, const double* paddle, const double* ideal,
                     int blocks, int n, double* train, double* theta) {
    int m=n-1, size=blocks*m;
    std::vector<double> miss(size), stay(size), cosine(size), a(size), b(size), c(size);
    for (int block=0; block<blocks; ++block) for (int t=0; t<m; ++t) {
        int i=block*n+t, j=block*m+t;
        miss[j]=std::abs(em::detail::circ_diff(obs[i],paddle[i]));
        stay[j]=em::log_stay_density(paddle[i+1],paddle[i]);
        cosine[j]=std::cos(3.14159265358979323846/180*em::detail::circ_diff(paddle[i+1],ideal[i]));
    }
    for (int f=0; f<5; ++f) {
        int k=0;
        for (int block=0; block<blocks; ++block) if (block%5!=f) {
            std::copy_n(miss.data()+block*m,m,a.data()+k);
            std::copy_n(stay.data()+block*m,m,b.data()+k);
            std::copy_n(cosine.data()+block*m,m,c.data()+k);
            k+=m;
        }
        const auto fit=em::fit_response(a.data(), b.data(), c.data(), k);
        train[f]=fit.loglik;
        theta[3*f]=fit.params.sigma_resp;
        theta[3*f+1]=fit.params.p_stay_lapse;
        theta[3*f+2]=fit.params.move_sd_deg;
    }
}
