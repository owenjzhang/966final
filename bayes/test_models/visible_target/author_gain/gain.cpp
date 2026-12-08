#include "response.hpp"
#include <algorithm>
#include <cmath>
using namespace em::response_detail;

extern "C" double evaluate_gain(const double* rows,int n,const double* x,double* grad,double* score){
    std::fill_n(grad,5,0.);
    const double rad=kPi/180., w=x[4]<-25 ? 0. : 1./(1.+std::exp(-x[4]));
    double logw[2]={std::log1p(-w),w ? std::log(w) : -INFINITY};
    double k[2],norm[2],dk[2],one_minus_ratio[2];
    for(int j=0;j<2;++j){
        const double v=std::exp(2*x[2+j]);
        k[j]=kKappaNoMove/(1.+v);
        auto b=bessel(k[j]);
        norm[j]=-kLog360-b.log_i0e;
        dk[j]=-2*k[j]*v/(1+v);
        one_minus_ratio[j]=b.one_minus_ratio;
    }
    double total=0;
    for(int i=0;i<n;++i){
        // row contains solved movement, target displacement, log move probability, log stay joint density
        const double* r=rows+4*i;
        double c[2],s[2],joint[2];
        for(int j=0;j<2;++j){
            const double err=rad*(r[0]-x[j]*r[1]);
            c[j]=std::cos(err)-1.;
            s[j]=std::sin(err);
            joint[j]=r[2]+logw[j]+norm[j]+k[j]*c[j];
        }
        double top=std::max({r[3],joint[0],joint[1]});
        double a=std::exp(joint[0]-top),b=std::exp(joint[1]-top);
        double sum=std::exp(r[3]-top)+a+b;
        score[i]=top+std::log(sum);
        total+=score[i];
        const double resp[2]={a/sum,b/sum};
        for(int j=0;j<2;++j){
            grad[j]+=resp[j]*k[j]*s[j]*rad*r[1];
            grad[2+j]+=resp[j]*dk[j]*(c[j]+one_minus_ratio[j]);
        }
        grad[4]+=resp[1]-w*(resp[0]+resp[1]);
    }
    return total;
}
