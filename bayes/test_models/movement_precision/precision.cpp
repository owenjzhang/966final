// Response likelihood with a common intended-amplitude slope for both scatter components.
#include "response.hpp"
#include <algorithm>
#include <array>

using namespace em::response_detail;
namespace {
constexpr double rad = kPi / 180;
struct Point { double k, z, dk, dz; }; // concentration, log normalizer, derivatives w.r.t. SD
Point exact(double sd) {
    const double s = sd * rad, r = std::exp(-0.5*s*s);
    const double k = sd < 285 ? kappa_from_move_sd(sd) : 2*r + r*r*r;
    const auto b = bessel(k);
    const double rp = b.one_minus_ratio*(2-b.one_minus_ratio) - r/k;
    const double dk = -rad*s*r/rp;
    return {k,kLog360+b.log_i0e,dk,-b.one_minus_ratio*dk};
}
// Hermite interpolation of the original circular-SD inverse and log normalizer.
constexpr double spacing = .02, start = .48;
struct Table {
    std::vector<Point> knots;
    Table() { for(int i=0;i<=40001;i++) knots.push_back(exact(start+i*spacing)); }
    Point get(double sd) const {
        double u = (sd-start)/spacing; int i = static_cast<int>(u); double t=u-i;
        const auto &a=knots[i], &b=knots[i+1];
        auto interp = [&](double y, double v, double d, double e) {
            double c1=spacing*d, c2=3*(v-y)-spacing*(2*d+e), c3=2*(y-v)+spacing*(d+e);
            return std::array<double,2>{y+t*(c1+t*(c2+t*c3)),(c1+t*(2*c2+3*t*c3))/spacing};
        };
        auto k=interp(a.k,b.k,a.dk,b.dk), z=interp(a.z,b.z,a.dz,b.dz);
        return {k[0],z[0],k[1],z[1]};
    }
};
const Table& table(){static const Table t; return t;}
}

// rows: absolute miss, log-stay density, cos(error)-1, squared intended amplitude.
// x: log gate SD, stay lapse, log floor SD, (k/.2)^2, broad fraction, log width ratio.
extern "C" double score(const double* rows,int n,const double* x,int mixture,int strict,
                        double* grad,double* per_row) {
    double sigma=std::exp(x[0]), lapse=x[1], s0=std::exp(x[2]);
    double ratio=std::exp(x[5]), frac=mixture?x[4]:0;
    double z0=180/sigma, nz=normal_table()(z0), phi0=z0*kInvSqrt2Pi*std::exp(-.5*z0*z0);
    double sum=0;
    std::fill_n(grad,6,0.);
    const Point fixed=exact(s0), fixedwide=exact(s0*ratio);
    for(int i=0;i<n;i++) {
        auto a=rows+4*i;
        double z=a[0]/sigma, ng=normal_table()(z)/nz, p=(1-lapse)*ng;
        if(p==0){per_row[i]=a[1];sum+=a[1];continue;}
        double term=.04*a[3], sd=std::sqrt(s0*s0+x[3]*term);
        auto lookup=[&](double s){return strict?exact(s):table().get(s);};
        auto base=x[3]==0?fixed:lookup(sd);
        double m=base.k*a[2]-base.z;
        auto wide=base; double w=m;
        if(mixture){wide=x[3]==0?fixedwide:lookup(sd*ratio); w=wide.k*a[2]-wide.z;}
        double ls=a[1]+std::log1p(-p), lp=std::log(p);
        double lmain=lp+m+std::log1p(-frac);
        double lwide=frac>0?lp+w+std::log(frac):-INFINITY;
        double top=std::max({ls,lmain,lwide});
        double stay=std::exp(ls-top), main=std::exp(lmain-top), broad=std::exp(lwide-top);
        double d=stay+main+broad, l=top+std::log(d);
        sum+=l; per_row[i]=l;
        double wm=main/d, wb=broad/d, dp=(wm+wb)/p-(stay/d)/(1-p);
        grad[0]+=dp*(1-lapse)*(ng*phi0-z*kInvSqrt2Pi*std::exp(-.5*z*z))/nz;
        grad[1]-=dp*ng;
        double gm=wm*sd*(base.dk*a[2]-base.dz);
        double gw=wb*sd*ratio*(wide.dk*a[2]-wide.dz);
        grad[2]+=(gm+gw)*s0*s0/(sd*sd);
        grad[3]+=(gm+gw)*.5*term/(sd*sd);
        if(mixture) {
            grad[4]+=std::exp(std::min(600.,lp+w-l))-std::exp(std::min(600.,lp+m-l));
            grad[5]+=gw;
        }
    }
    return sum;
}
