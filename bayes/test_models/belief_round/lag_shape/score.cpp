// Rows cache log-mass constants and concentrations for the four parent components.
#include <algorithm>
#include <cmath>
constexpr double rad = 3.14159265358979323846 / 180;
extern "C" double evaluate(const double* rows, int n, double gain, double momentum, double* gradient, double* logs) {
    double total = 0, grad_gain = 0, grad_momentum = 0;
    for (int i = 0; i < n; ++i) {
        const double* r = rows + 12*i;
        double z1 = rad * (r[0] - gain*r[2] - momentum*r[1]);
        double z2 = rad * (r[0] - gain*r[3] - momentum*r[1]);
        double c1 = std::cos(z1)-1, c2 = std::cos(z2)-1;
        double a = r[4], b = r[5] + r[8]*c1, c = r[6] + r[9]*c1, d = r[7] + r[10]*c2;
        double top = std::max({a,b,c,d});
        double ea = std::exp(a-top), eb = std::exp(b-top), ec = std::exp(c-top), ed = std::exp(d-top);
        double den = ea+eb+ec+ed;
        logs[i] = top + std::log(den);
        total += logs[i];
        double delta1 = rad * std::sin(z1)*(eb*r[8]+ec*r[9])/den;
        double delta2 = rad * std::sin(z2)*ed*r[10]/den;
        grad_gain += delta1*r[2] + delta2*r[3];
        grad_momentum += (delta1+delta2)*r[1];
    }
    gradient[0]=grad_gain;
    gradient[1]=grad_momentum;
    return total;
}
