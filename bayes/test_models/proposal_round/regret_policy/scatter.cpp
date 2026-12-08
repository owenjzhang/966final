// Reuse the existing inverse circular-SD table and strict von Mises normalizer.
#include "../../movement_precision/precision.cpp"

extern "C" double with_scatter(const double *rows,int n,const double *x,int strict,double *g,double *terms){
    std::fill_n(g,6,0.);
    double sigma=std::exp(x[0]), lapse=x[1], floor=std::exp(x[2]), total=0;
    double z0=180/sigma, norm=normal_table()(z0);
    double dnorm=-z0*std::exp(-.5*z0*z0)*kInvSqrt2Pi;
    for(int i=0;i<n;++i){
        const double *r=rows+5*i;
        double z=r[0]/sigma, q=normal_table()(z)/norm, p=(1-lapse)*q;
        double aim=x[3]*r[3]+x[4]*r[4], excursion=circ_diff(aim/rad,0);
        double err=r[2]-aim, cm=std::cos(err)-1, sd=std::hypot(floor,.2*std::sqrt(x[5])*excursion);
        auto b=strict?exact(sd):table().get(sd);
        double stay=std::log1p(-p)+r[1], move=std::log(p)+b.k*cm-b.z;
        double ll=std::max(stay,move)+std::log1p(std::exp(-std::abs(stay-move)));
        terms[i]=ll; total+=ll;
        if(p==0) continue;
        double wm=std::exp(move-ll), dp=(wm-p)/(p*(1-p));
        g[0]+=dp*(1-lapse)*(-z*std::exp(-.5*z*z)*kInvSqrt2Pi-q*dnorm)/norm;
        g[1]-=dp*q;
        double dsd=wm*(b.dk*cm-b.dz)/sd;
        g[2]+=dsd*floor*floor;
        double da=wm*b.k*std::sin(err)+dsd*.04*x[5]*excursion/rad;
        g[3]+=da*r[3]; g[4]+=da*r[4];
        g[5]+=dsd*.02*excursion*excursion;
    }
    return total;
}
