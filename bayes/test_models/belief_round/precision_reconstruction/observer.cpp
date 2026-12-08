// Circular prior rotations of a prescribed amount. Transient rotations affect only the current readout.
#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" int observe(const double* beam, const double* cue, int blocks, int trials,
                       double sd, double beta, int durable, double* target) {
    using namespace em::detail;
    auto memory=std::make_unique<em::Learner>();
    auto readout=std::make_unique<em::Learner>();
    for(auto* p:{memory.get(),readout.get()}) {
        p->set_model(sd,sd,15.,15.);
        p->prepare(0,1.);
    }
    for(int b=0;b<blocks;++b) {
        std::fill_n(memory->space_,M,1./M);
        std::memset(memory->yhat_,0,SPEC*sizeof(double));
        std::memset(memory->chat_,0,sizeof memory->chat_);
        std::memset(readout->yhat_,0,SPEC*sizeof(double));
        std::memset(readout->chat_,0,sizeof readout->chat_);
        double origin=0.;
        for(int t=0;t<trials;++t) {
            const int i=b*trials+t;
            double dest=std::remainder(origin+(t? beta*cue[i] : 0.),360.);
            auto* p=durable ? memory.get() : readout.get();
            if(!durable) {
                std::copy_n(memory->space_,M,readout->space_);
                if(t) {
                    std::copy_n(memory->post_,M,readout->post_);
                    readout->scale_=memory->scale_;
                }
                const double z=memory->update1(beam[i],0,t>0);
                if(!(z>0 && std::isfinite(z))) return i+1;
                memory->scale_=1./z;
                memory->predict1(memory->scale_);
            } else {
                origin=dest;
            }
            const double z=p->update1(beam[i]-dest,0,t>0);
            if(!(z>0 && std::isfinite(z))) return i+1;
            p->scale_=1./z;
            p->predict1(p->scale_);
            double loc;
            p->choose1(&loc,nullptr);
            target[i]=std::fmod(loc+dest+360.,360.);
        }
    }
    return 0;
}

// Evaluate the common rich policy, keeping the archived forward state and its two gates fixed.
// row fields: observed move, half paddle width, recent gain, four log component weights.
extern "C" void score(const double* rows,const double* shift,int n,const double* x,
                      double gain,double* logs) {
    using namespace em::response_detail;
    constexpr double rad=kPi/180.;
    const double rate=std::exp(2*x[9]),ratio=std::exp(2*x[10]),floor=std::exp(x[8]);
    const double extra=3283./(1+std::exp(2*x[14]));
    const double uniform=-kLog360;
    const double stay_norm=uniform-bessel(3283.).log_i0e;
    const double extra_norm=uniform-bessel(extra).log_i0e;
    for(int i=0;i<n;++i) {
        const double* r=rows+7*i;
        const double inside=std::clamp(shift[i],-r[1],r[1]);
        const double v=(x[5]+r[2]*x[7])*inside+x[6]*(shift[i]-inside);
        const double planned=(v>0?1.:(v<0?-1.:0.))*std::hypot(v,floor);
        const double variance=rate*std::exp(2*x[12]*std::log1p(std::abs(planned)/15.));
        const double kn=3283./(1+variance),kw=3283./(1+variance*ratio);
        const double c=std::cos(rad*(r[0]-planned))-1.;
        const double v0=r[3]+stay_norm+3283.*(std::cos(rad*r[0])-1.);
        const double v1=r[4]+uniform-bessel(kn).log_i0e+kn*c;
        const double v2=r[5]+uniform-bessel(kw).log_i0e+kw*c;
        const double v3=r[6]+extra_norm+extra*(std::cos(rad*(r[0]-gain*shift[i]))-1.);
        const double top=std::max({v0,v1,v2,v3});
        logs[i]=top+std::log(std::exp(v0-top)+std::exp(v1-top)+std::exp(v2-top)+std::exp(v3-top));
    }
}
