// Compile against the same continuous Bayesian filter and response likelihood as the archive.
#include "core.cpp"

extern "C" void ordinary_ideals(const double* obs, int blocks, int trials,
                                const double* point, double* out) {
    auto learner = std::make_unique<em::Learner>();
    set_model_for_point(*learner, point);
    std::vector<unsigned char> cond(trials, 0);
    for (int b = 0; b < blocks; ++b)
        ideal_for_point(*learner, point, obs + b * trials, cond.data(), trials, out + b * trials);
}

extern "C" double fit_on_training(const double* obs, const double* paddle,
                                  const double* aim, int blocks, int trials, double* params) {
    const int n = blocks * (trials - 1);
    std::vector<double> miss(n), stay(n), cosine(n);
    for (int b = 0; b < blocks; ++b) {
        const int row = b * (trials - 1), start = b * trials;
        cos_errors(paddle + start, aim + start, trials, cosine.data() + row);
        for (int t = 0; t < trials - 1; ++t) {
            const int i = start + t;
            miss[row + t] = std::abs(circ_diff(obs[i], paddle[i]));
            stay[row + t] = em::log_stay_density(paddle[i + 1], paddle[i]);
        }
    }
    auto fit = em::fit_response(miss.data(), stay.data(), cosine.data(), n);
    params[0] = fit.params.sigma_resp;
    params[1] = fit.params.p_stay_lapse;
    params[2] = fit.params.move_sd_deg;
    return fit.loglik;
}
