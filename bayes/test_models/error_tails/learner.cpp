// Uses core's single-channel drift, numerical tail repair and reward search.
#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <vector>

namespace {
using namespace em::detail;
constexpr int N = M * FINE;

// The exact generalized-Gaussian catch integrals are supplied on every 0.1-degree
// offset. Bound the second differences on this finite grid after smoothing by
// drift. A convex combination over previous posterior states obeys the same
// bound, making the original core's quadratic interpolation bound valid on-grid.
void replace_rewards(Tables& tab, const double* reward) {
    for (int w = 0; w < 2; ++w) {
        const double* values = reward + w*N;
        double smoothed[N], row[M], spectrum[SPEC], smooth[M];
        for (int r = 0; r < FINE; ++r) {
            for (int j = 0; j < 2*M; ++j)
                tab.fine[0][w][r][j] = values[((2*M-j)%M)*FINE+r];
            for (int j = 0; j < M; ++j) row[j] = values[j*FINE+r];
            fft360::rfft(row, spectrum);
            for (int k = 0; k < SPEC; ++k) spectrum[k] *= tab.kernel_hat[0][k];
            if (r == 0) {
                for (int k = 0; k < SPEC/2; ++k) {
                    tab.kernel_reward_hat[w][2*k] = spectrum[2*k];
                    tab.kernel_reward_hat[w][2*k+1] = spectrum[2*k];
                }
            }
            fft360::irfft(spectrum, smooth);
            for (int j = 0; j < M; ++j) smoothed[j*FINE+r] = smooth[j];
        }
        double max_curve = 0;
        for (int j = 0; j < N; ++j) {
            double diff = smoothed[(j+1)%N] - 2*smoothed[j] + smoothed[(j+N-1)%N];
            max_curve = std::max(max_curve, std::abs(diff)*FINE*FINE);
        }
        tab.ubound[0][0][w] = max_curve + 1e-8;
    }
}

double quartic_update(em::Learner& l, double obs, double scale, bool repair) {
    constexpr int count = M;
    const int whole = (int)std::floor(obs);
    for (int e = 0; e < M; ++e) {
        double d = obs-whole-e;
        if (d < -180) d += 360;
        double z = d/scale;
        double square = z*z;
        l.arg_[e] = -square*square;
    }
#ifdef EM_HAVE_VVEXP
    vvexp(l.lik_[0], l.arg_, &count);
#else
    for (int e = 0; e < M; ++e) l.lik_[0][e] = std::exp(l.arg_[e]);
#endif
    double sum = l.multiply1(whole);
    if (sum < REPAIR_BELOW && repair) {
        l.exact_prior1(whole);
        sum = l.multiply1(whole);
    }
    std::swap(l.post_, l.next_);
    return sum;
}
}

extern "C" int histories(const double* obs, int blocks, int n, double sd, int p,
                         double scale, const double* rewards, int diagnostic,
                         double* ideal, double* widths, double* z) {
    using namespace em::detail;
    auto l = std::make_unique<em::Learner>();
    std::unique_ptr<Tables> custom;
    // For custom tables the only core ingredient retained is the fixed drift.
    l->set_model(p == 2 ? sd : 20., p == 2 ? sd : 20., 15., 15.);
    if (p == 4) {
        custom = std::make_unique<Tables>(*l->tab_);
        replace_rewards(*custom, rewards);
        l->tab_ = custom.get();
    }
    l->prepare(0, 1.);
    constexpr double radians = 3.14159265358979323846/180.;
    double cosines[M], sines[M];
    for (int m = 0; m < M; ++m) {
        cosines[m] = std::cos(m*radians);
        sines[m] = std::sin(m*radians);
    }
    for (int b = 0; b < blocks; ++b) {
        std::fill_n(l->space_, M, 1./M);
        std::memset(l->yhat_, 0, SPEC*sizeof(double));
        std::memset(l->chat_, 0, sizeof l->chat_);
        for (int t = 0; t < n; ++t) {
            int i = b*n+t;
            if (!(obs[i]>=0 && obs[i]<360)) return i+1;
            if (diagnostic) {
                double x = dot360(l->space_,cosines), y = dot360(l->space_,sines);
                double source_var = -2*std::log(std::min(1.,std::hypot(x,y)))/(radians*radians);
                z[i] = t ? circ_diff(obs[i],std::atan2(y,x)/radians)/std::sqrt(sd*sd+source_var) : NAN;
            }
            double sum = p==2 ? l->update1(obs[i],0,t>0) : quartic_update(*l,obs[i],scale,t>0);
            if (!(sum>0 && std::isfinite(sum))) return i+1;
            l->scale_ = 1./sum;
            l->predict1(l->scale_);
            l->choose1(ideal+i,widths+i);
        }
    }
    return 0;
}

// Training-only optimizer, with a fresh fit for each fold, using the paper's
// three response parameters. No held-out data are passed to the optimizer.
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
