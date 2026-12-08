#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void history(const double* obs,int blocks,int n,double sd,double* ideal,double* surprise) {
    using namespace em::detail;
    auto learner=std::make_unique<em::Learner>();
    learner->set_model(sd,sd,15.,15.);
    learner->prepare(0,1.);
    const double normalizer=sd*std::sqrt(2.*em::response_detail::kPi)*std::erf(180./(sd*std::sqrt(2.)));
    for(int b=0;b<blocks;b++) {
        std::fill_n(learner->space_,M,1./M);
        std::memset(learner->yhat_,0,SPEC*sizeof(double));
        std::memset(learner->chat_,0,sizeof learner->chat_);
        for(int t=0;t<n;t++) {
            int i=b*n+t;
            double evidence=learner->update1(obs[i],0,t>0);
            surprise[i]=-std::log(evidence/normalizer);
            learner->scale_=1./evidence;
            learner->predict1(learner->scale_);
            learner->choose1(ideal+i,nullptr);
        }
    }
}

extern "C" double to_kappa(double sd) {return em::response_detail::kappa_from_move_sd(sd);}
inline double logadd(double a,double b) {
    return std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));
}
struct Step {
    double w,q,post,prev,emission_grad[2][5];
};
extern "C" double evaluate(const double* rows,int blocks,int n,const double* x,double* gradient,
                           double* outputs) {
    using namespace em::response_detail;
    std::fill_n(gradient,10,0.);
    const double sigma=std::exp(x[0]), lapse=x[1], kappa=std::exp(x[2]);
    const double z0=180./sigma, norm=normal_table()(z0), norm_der=-z0*kInvSqrt2Pi*std::exp(-.5*z0*z0);
    const auto bes=bessel(kappa);
    const double nc=kLog360+bes.log_i0e;
    std::vector<Step> steps(n);
    double total=0.;
    for(int b=0;b<blocks;b++) {
        double previous=.5;
        for(int t=0;t<n;t++) {
            auto& s=steps[t];
            const int i=b*n+t;
            const double* r=rows+8*i;
            const double z=r[0]/sigma, cdf=normal_table()(z)/norm;
            double p=(1.-lapse)*cdf;
            double dp_logsigma=(1.-lapse)*(-z*kInvSqrt2Pi*std::exp(-.5*z*z)-cdf*norm_der)/norm;
            double ll[2];
            for(int j=0;j<2;j++) {
                double multiplier=j ? 1. : x[4], pp=multiplier*p;
                double angle=r[2]-x[3]*r[3];
                double cm1=j ? r[7] : std::cos(angle)-1.;
                double moved=std::log(pp)+kappa*cm1-nc;
                double stayed=std::log1p(-pp)+r[1];
                ll[j]=logadd(stayed,moved);
                double move_weight=std::exp(moved-ll[j]);
                double dlog_dp=pp>0 ? move_weight/pp-(1.-move_weight)/(1.-pp) : 0.;
                auto* g=s.emission_grad[j];
                g[0]=dlog_dp*multiplier*dp_logsigma;
                g[1]=-dlog_dp*multiplier*cdf;
                g[2]=move_weight*kappa*(cm1+bes.one_minus_ratio);
                g[3]=j ? 0. : move_weight*kappa*std::sin(angle)*r[3];
                g[4]=j ? 0. : dlog_dp*p;
            }
            s.prev=previous;
            s.q=1.e-10+(1.-2.e-10)/(1.+std::exp(-(x[5]+x[6]*r[4]+x[7]*r[5]+x[8]*r[6])));
            s.w=t ? x[9]*previous+(1.-x[9])*s.q : s.q;
            double track=std::log(s.w)+ll[1];
            double score=logadd(track,std::log1p(-s.w)+ll[0]);
            previous=s.post=std::exp(track-score);
            outputs[5*i]=score;
            outputs[5*i+1]=s.w;
            outputs[5*i+2]=s.post;
            outputs[5*i+3]=s.q;
            outputs[5*i+4]=ll[1]-ll[0];
            total+=score;
        }
        // Backpropagate through the causal filtering recursion, separately by block.
        double adjoint=0.;
        for(int t=n-1;t>=0;t--) {
            const double* r=rows+8*(b*n+t);
            const auto& s=steps[t];
            double next_der=adjoint*s.post*(1.-s.post);
            double g1=s.post+next_der;
            for(int k=0;k<5;k++)
                gradient[k]+=(1.-g1)*s.emission_grad[0][k]+g1*s.emission_grad[1][k];
            double dw=(s.post-s.w+next_der)/(s.w*(1.-s.w));
            double gate=dw*(t ? 1.-x[9] : 1.)*(s.q-1.e-10)*(1.-1.e-10-s.q)/(1.-2.e-10);
            gradient[5]+=gate; gradient[6]+=gate*r[4]; gradient[7]+=gate*r[5]; gradient[8]+=gate*r[6];
            if(t) gradient[9]+=dw*(s.prev-s.q);
            adjoint=dw*x[9];
        }
    }
    return total;
}
