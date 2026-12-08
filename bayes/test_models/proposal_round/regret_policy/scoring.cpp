#include "response.hpp"
#include <algorithm>

// rows: absolute beam error (degrees), stay log density, actual,
// ideal displacement and repair (all three displacements in radians).
extern "C" double score(const double *rows,int n,const double *x,double *gradient,double *trial){
    using namespace em::response_detail;
    std::fill(gradient,gradient+5,0.);
    double sigma=std::exp(x[0]),lapse=x[1],k=std::exp(x[2]);
    auto bes=bessel(k);
    double z0=180/sigma, norm=normal_table()(z0), denom_der=-z0*std::exp(-0.5*z0*z0)*kInvSqrt2Pi;
    double total=0.;
    for(int i=0;i<n;++i){
        const double *r=rows+5*i;
        double z=r[0]/sigma, q=normal_table()(z)/norm, p=(1-lapse)*q;
        double err=r[2]-x[3]*r[3]-x[4]*r[4], cm=std::cos(err)-1;
        double stay=std::log1p(-p)+r[1], move=std::log(p)+k*cm-kLog360-bes.log_i0e;
        double ll=std::max(move,stay)+std::log1p(std::exp(-std::abs(move-stay)));
        total+=ll;
        trial[i]=ll;
        if(p==0) continue;
        double wm=std::exp(move-ll);
        double dp=(wm-p)/(p*(1-p));
        gradient[0]+=dp*(1-lapse)*(-z*std::exp(-.5*z*z)*kInvSqrt2Pi-q*denom_der)/norm;
        gradient[1]-=dp*q;
        gradient[2]+=wm*k*(cm+bes.one_minus_ratio);
        double dangle=wm*k*std::sin(err);
        gradient[3]+=dangle*r[3];
        gradient[4]+=dangle*r[4];
    }
    return total;
}
