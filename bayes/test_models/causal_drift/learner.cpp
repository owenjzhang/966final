// Independent Bernoulli mixture on the latent source displacement. The beam
// emission and action utilities come from the fixed-noise observer.
#include "learner.hpp"
#include <algorithm>
#include <limits>

using namespace em::detail;


// Search the original two-width, 0.1-degree utility grid. The second-derivative
// bound for the mixture is the weighted sum of the component bounds.
static double choose(const Tables& table, const double* prior, const double* prior_hat, double h) {
    double values[2][M], spectrum[SPEC];
    double best = -std::numeric_limits<double>::infinity();
    int best_index = 0;
    for (int w = 0; w < 2; ++w) {
        for (int i = 0; i < SPEC; ++i) spectrum[i] = prior_hat[i] * table.reward_hat[0][w][i];
        fft360::irfft(spectrum, values[w]);
        best = std::max(best, *std::max_element(values[w], values[w] + M));
    }
    double floor = best - SLACK;
    best = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < M; ++j) {
        for (int w = 0; w < 2; ++w) {
            double a = values[w][j], b = values[w][(j + 1) % M];
            double curve = (1 - h) * table.ubound[0][0][w] + h * table.ubound[0][1][w];
            if (std::max(a, b) + curve / 8 < floor) continue;
            for (int r = 0; r < FINE; ++r) {
                double d = r / static_cast<double>(FINE);
                if (a + (b - a) * d + curve * d * (1 - d) / 2 < floor) continue;
                double value = dot360(prior, table.fine[0][w][r] + M - j);
                int index = FINE * j + r;
                if (value > best || (value == best && index < best_index)) {
                    best = value;
                    best_index = index;
                    floor = std::max(floor, value - SLACK);
                }
            }
        }
    }
    return 0.1 * best_index;
}

extern "C" void drift_filter(const double* obs, int blocks, int trials, double noise_sd,
                             double ordinary_sd, double jump_sd, double h,
                             double* ideals, double* jump_probability) {
    const auto& table = tables(noise_sd, noise_sd, ordinary_sd, jump_sd);
    double regular[M], jump[M], post[M], like[M], mix[M], spectrum[SPEC], spec[SPEC], mix_hat[SPEC];
    for (int b = 0; b < blocks; ++b) {
        std::fill(regular, regular + M, 1.0 / M);
        std::fill(jump, jump + M, 1.0 / M);
        for (int t = 0; t < trials; ++t) {
            int index = b * trials + t;
            for (int i = 0; i < M; ++i) {
                double z = circ_diff(obs[index], i) / noise_sd;
                like[i] = std::exp(-0.5 * z * z);
            }
            // Restore relative precision after an exceptional beam at h=0.
            // post still holds the posterior from the preceding time step.
            if (t && (1 - h) * dot360(regular, like) + h * dot360(jump, like) < REPAIR_BELOW) {
                for (int i = 0; i < M; ++i) {
                    regular[i] = dot360(post, table.kernel_space[0] + M - i);
                    jump[i] = dot360(post, table.kernel_space[1] + M - i);
                }
            }
            double small_evidence = (1 - h) * dot360(regular, like);
            double large_evidence = h * dot360(jump, like);
            double evidence = small_evidence + large_evidence;
            jump_probability[index] = large_evidence / evidence;
            for (int i = 0; i < M; ++i)
                post[i] = ((1 - h) * regular[i] + h * jump[i]) * like[i] / evidence;
            fft360::rfft(post, spectrum);
            for (int i = 0; i < SPEC; ++i) {
                spec[i] = spectrum[i] * table.kernel_hat[0][i];
                mix_hat[i] = (1 - h) * spec[i];
            }
            fft360::irfft(spec, regular);
            for (int i = 0; i < SPEC; ++i) {
                spec[i] = spectrum[i] * table.kernel_hat[1][i];
                mix_hat[i] += h * spec[i];
            }
            fft360::irfft(spec, jump);
            for (int i = 0; i < M; ++i) mix[i] = (1 - h) * regular[i] + h * jump[i];
            ideals[index] = choose(table, mix, mix_hat, h);
        }
    }
}
