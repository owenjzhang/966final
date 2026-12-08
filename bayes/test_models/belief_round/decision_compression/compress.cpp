// Read and modify the core's normalized posterior in its native state space.
#include "learner.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace {
using namespace em::detail;
struct CircularMoments {
    double x[M], y[M];
    CircularMoments() {
        for (int j=0;j<M;++j) {
            x[j]=std::cos(j*3.14159265358979323846/180.);
            y[j]=std::sin(j*3.14159265358979323846/180.);
        }
    }
    double center(const double* p,int channels,double mass,double beam,int* fallback) const {
        double cx=0,cy=0;
        for (int j=0;j<M;++j) {
            double location_mass=p[j];
            for (int c=1;c<channels;++c) location_mass+=p[c*M+j];
            cx+=x[j]*location_mass;
            cy+=y[j]*location_mass;
        }
        if (std::hypot(cx,cy)<1e-12*mass) {
            ++*fallback;
            return beam;
        }
        return std::fmod(std::atan2(cy,cx)*180./3.14159265358979323846+360.,360.);
    }
};
void flatten(double* posterior,int channels,double center,int width,double strength) {
    const int start=(int(std::ceil(center-.5*width))+2*M)%M;
    for (int c=0;c<channels;++c) {
        double* p=posterior+c*M;
        double mass=0;
        for (int k=0;k<width;++k) mass+=p[(start+k)%M];
        const double add=strength*mass/width;
        for (int k=0;k<width;++k) {
            int j=(start+k)%M;
            p[j]=(1-strength)*p[j]+add;
        }
    }
}
}
extern "C" void coarsen(double* p,int channels,double center,int width,double strength) {
    flatten(p,channels,center,width,strength);
}
// mode 0: durable; mode 1: current only; mode 2: carry only immediately preceding
// compression into the current readout, which itself receives normal compression.
extern "C" int trajectories(const double* obs,const double* paddle,const double* width,
                            int blocks,int n,double low,double high,double strength,int mode,
                            int region,double* mean,double* utility,double* optimal_width,int* fallback) {
    using namespace em::detail;
    auto l=std::make_unique<em::Learner>();
    auto scratch=std::make_unique<em::Learner>();
    const bool single=low==high;
    const int channels=single?1:4;
    const int bins=channels*M;
    for (auto* f:{l.get(),scratch.get()}) {
        f->set_model(low,high,15.,15.);
        f->prepare(0,1.);
    }
    const CircularMoments moment;
    std::array<double,4*M> ordinary{};
    auto predict=[&](auto& f){ if(single) f.predict1(f.scale_); else f.predict(f.scale_); };
    auto update=[&](auto& f,double beam,bool can_repair){
        double s=single?f.update1(beam,0,can_repair):f.update(beam,0,can_repair);
        f.scale_=1./s;
        return s;
    };
    auto compress=[&](auto& f,double s,int i){
        if (strength==0.) return;
        const double center=region==1?moment.center(f.post_,channels,s,obs[i],fallback):paddle[i];
        flatten(f.post_,channels,center,region==3?M:region==2?90:int(std::lround(width[i])),strength);
    };
    auto read=[&](auto& f,double s,int i){
        mean[i]=moment.center(f.post_,channels,s,obs[i],fallback);
        predict(f);
        if(single) f.choose1(utility+i,optimal_width+i); else f.choose(utility+i,optimal_width+i);
    };
    for (int b=0;b<blocks;++b) {
        for (auto* f:{l.get(),scratch.get()}) {
            std::fill_n(f->space_,bins,1./bins);
            std::fill_n(f->yhat_,SPEC,0.);
            std::fill_n(f->chat_,M,0.);
        }
        for(int t=0;t<n;++t) {
            const int i=b*n+t;
            if(mode==2 && t) {
                const double s=update(*scratch,obs[i],true);
                if (!(s>0 && std::isfinite(s))) return i+1;
                compress(*scratch,s,i);
                read(*scratch,s,i);
            }
            const double s=update(*l,obs[i],t>0);
            if (!(s>0 && std::isfinite(s))) return i+1;
            if (mode) std::copy_n(l->post_,bins,ordinary.data());
            compress(*l,s,i);
            if (mode!=2 || !t) read(*l,s,i);
            if (mode==2) {
                std::copy_n(l->post_,bins,scratch->post_);
                scratch->scale_=l->scale_;
                predict(*scratch);
            }
            if(mode) {
                std::copy_n(ordinary.data(),bins,l->post_);
                predict(*l);
            }
        }
    }
    return 0;
}
