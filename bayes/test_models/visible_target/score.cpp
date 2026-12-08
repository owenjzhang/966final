// Exact normalized circular likelihood and its analytical first derivatives.
#include "response.hpp"
#include <algorithm>
#include <array>
using namespace em::response_detail;
namespace {
constexpr double rad=kPi/180., cap=3283., clip=9.21024036697585;
double logistic(double x){return 1/(1+std::exp(-x));}
struct Density {double logp, dwidth, dmu;};
Density vm(double delta,double var){
    double k=cap/(1+var), c=std::cos(delta*rad)-1;
    auto b=bessel(k);
    return {k*c-kLog360-b.log_i0e,-2*k*var/(1+var)*(c+b.one_minus_ratio),k*rad*std::sin(delta*rad)};
}
}
// arms: 0 null, 1 beam, 2 executed, 3 lag, 4 ideal, 5 edge, 6 scaled beam, 7 smooth gain, 8 scaled ideal.
// row: movement, 5 gate columns, 3 planned-movement columns, beam, lag, ideal, edge, surprise.
extern "C" double evaluate(const double* rows,int n,const double* x,int arm,double* grad,double* ll){
    std::fill_n(grad,16,0);
    double total=0, m2=std::exp(2*x[8]), v0=std::exp(2*x[9]), ratio2=std::exp(2*x[10]), wide=logistic(x[11]);
    bool mixture=(arm>=1&&arm<=6)||arm==8;
    double weight=mixture&&x[13]>-25?logistic(x[13]):0, extra_var=mixture?std::exp(2*x[14]):1;
    for(int t=0;t<n;t++){
        auto r=rows+14*t;
        double eta=0, planned=0;
        for(int j=0;j<5;j++)eta+=r[1+j]*x[j];
        for(int j=0;j<3;j++)planned+=r[6+j]*x[5+j];
        double g=arm==7&&x[13]>-25?logistic(x[13]+x[14]*r[13]):0;
        double gap=arm==7?circ_diff(r[9],planned):0;
        planned+=g*gap;
        double sign=(planned>0)-(planned<0), root=std::sqrt(planned*planned+m2), mu=sign*root;
        double p=logistic(std::clamp(eta,-clip,clip)), growth=std::log1p(std::abs(mu)/15);
        double var=v0*std::exp(2*x[12]*growth);
        auto a=vm(r[0]-mu,var), b=vm(r[0]-mu,var*ratio2), stay=vm(r[0],0);
        double target=arm==2?mu:arm==3?r[10]:arm==4?r[11]:arm==5?r[12]:arm==6?x[15]*r[9]:arm==8?x[15]*r[11]:r[9];
        auto extra=vm(r[0]-target,extra_var);
        std::array<double,4> term={std::log1p(-p)+stay.logp,std::log(p*(1-weight)*(1-wide))+a.logp,
                                  std::log(p*(1-weight)*wide)+b.logp,weight?std::log(p*weight)+extra.logp:-INFINITY};
        double top=*std::max_element(term.begin(),term.end()), sum=0;
        for(auto& j:term){j=std::exp(j-top);sum+=j;}
        total+=(ll[t]=top+std::log(sum));
        for(auto& j:term)j/=sum;
        double narrow_r=term[1],wide_r=term[2],extra_r=term[3];
        double dgate=std::abs(eta)<clip?1-term[0]-p:0;
        for(int j=0;j<5;j++)grad[j]+=dgate*r[j+1];
        double wa=narrow_r*a.dwidth, wb=wide_r*b.dwidth;
        double dmu=narrow_r*a.dmu+wide_r*b.dmu+(wa+wb)*x[12]*sign/(15+std::abs(mu))+(arm==2?extra_r*extra.dmu:0);
        double dplanned=dmu*std::abs(planned)/root;
        for(int j=0;j<3;j++)grad[5+j]+=dplanned*(1-g)*r[6+j];
        grad[8]+=dmu*sign*m2/root;
        grad[9]+=wa+wb;
        grad[10]+=wb;
        grad[11]+=wide_r-wide*(wide_r+narrow_r);
        grad[12]+=(wa+wb)*growth;
        if(mixture){
            grad[13]+=extra_r-weight*(1-term[0]);
            grad[14]+=extra_r*extra.dwidth;
            if(arm==6||arm==8)grad[15]+=extra_r*extra.dmu*r[arm==6?9:11];
        }
        if(arm==7){
            double dg=dplanned*gap*g*(1-g);
            grad[13]+=dg;grad[14]+=dg*r[13];
        }
    }
    return total;
}
