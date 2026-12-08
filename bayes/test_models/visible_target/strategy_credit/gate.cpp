// Likelihood for a gate between two complete, normalized response densities.
// Both densities include the same stay component, which cancels in their difference.
#include <algorithm>
#include <cmath>

extern "C" double evaluate_gate(const double* rows, int count, int terms,
                                double base_logit, const double* coef,
                                double* gradient, double* scores) {
    std::fill_n(gradient, terms, 0.);
    double total = 0.;
    for (int i = 0; i < count; ++i) {
        // log scale, rescaled analog density, rescaled copy density, four predictors
        const double* row = rows + 7*i;
        double eta = base_logit;
        for (int j = 0; j < terms; ++j) eta += coef[j]*row[3+j];
        double odds = std::exp(-std::abs(eta));
        double low = odds/(1+odds), high = 1/(1+odds);
        double copy = eta < 0 ? low : high, analog = eta < 0 ? high : low;
        double mix = analog*row[1] + copy*row[2];
        scores[i] = row[0] + std::log(mix);
        total += scores[i];
        double derivative = (row[2] - row[1])*copy*analog/mix;
        for (int j = 0; j < terms; ++j) gradient[j] += derivative*row[3+j];
    }
    return total;
}
