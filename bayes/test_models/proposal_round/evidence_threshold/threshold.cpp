#include <algorithm>
#include "response.hpp"

extern "C" double training_fit(const double* error, const double* stay, const double* cosine,
                               int n, double* pars) {
    const auto fit = em::fit_response(error, stay, cosine, n);
    pars[0] = fit.params.sigma_resp;
    pars[1] = fit.params.p_stay_lapse;
    pars[2] = fit.params.move_sd_deg;
    return fit.loglik;
}
extern "C" void score(const double* error, const double* stay, const double* cosine,
                      int n, const double* pars, double* out) {
    em::location_loglik(error, stay, cosine, n, {pars[0], pars[1], pars[2]}, out);
}
extern "C" void components(const double* current, const double* next, const double* ideal,
                           int n, double* stay, double* cosine) {
    for (int i = 0; i < n; ++i) {
        stay[i] = em::log_stay_density(next[i], current[i]);
        cosine[i] = std::cos(em::response_detail::circ_diff(next[i], ideal[i])
                             * (em::response_detail::kPi / 180.0));
    }
}
