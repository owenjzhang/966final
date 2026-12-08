#include "learner.hpp"
#include "response.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <vector>
using Vec = std::array<double,360>;
constexpr int M=360,N=3600,W=2,K=6;
using em::detail::circ_diff;
using em::detail::expected_reward;
constexpr double rad=3.14159265358979323846/180.;
inline int mod(int i) { return (i+360)%360; }

struct Reward {
    double sd;
    Vec sin_,cos_;
    double rw[W][10][2*M], spec[W][2*fft360::NC], wt[10][K], err[W][10], linear[W];
    Reward(double noise):sd(noise) {
        for (int j=0;j<M;j++) {sin_[j]=std::sin(rad*j);cos_[j]=std::cos(rad*j);}
        for(int r=0;r<10;r++) for(int i=0;i<K;i++) {
            double l=1.;
            for(int v=0;v<K;v++) if(v!=i) l*=(r/10.-(v-2))/(i-v);
            wt[r][i]=l;
        }
        for(int w=0;w<2;w++) {
            Vec g;
            for(int r=0;r<10;r++) for(int j=0;j<M;j++) {
                const double val=expected_reward(circ_diff(j+r/10.,0.),sd,w);
                rw[w][r][mod(-j)]=rw[w][r][mod(-j)+M]=val;
                if(!r) g[j]=val;
            }
            fft360::rfft(g.data(),spec[w]);
            linear[w]=0.;
            for(int r=1;r<10;r++) {
                err[w][r]=0.;
                for(int j=0;j<M;j++) {
                    double v=0.;
                    for(int k=0;k<K;k++) v+=wt[r][k]*g[mod(j+k-2)];
                    const double exact=rw[w][r][mod(-j)];
                    err[w][r]=std::max(err[w][r],exact-v);
                    linear[w]=std::max(linear[w],exact-((1.-r/10.)*g[j]+(r/10.)*g[mod(j+1)]));
                }
            }
        }
    }
    double choose(const Vec& p) const {
        double a[2*fft360::NC],out[2*fft360::NC],coarse[2][360];
        fft360::rfft(p.data(),a);
        double best=-1e50;
        int bestkey=100000;
        for(int w=0;w<2;w++) {
            for(int k=0;k<2*fft360::NC;k+=2) {
                out[k]=a[k]*spec[w][k]-a[k+1]*spec[w][k+1];
                out[k+1]=a[k]*spec[w][k+1]+a[k+1]*spec[w][k];
            }
            fft360::irfft(out,coarse[w]);
            for(int j=0;j<M;j++) {
                const int key=j*20+w;
                if(coarse[w][j]>best || (coarse[w][j]==best && key<bestkey)) {
                    best=coarse[w][j];bestkey=key;
                }
            }
        }
        // Bounds from the largest interpolation error over every kernel offset.
        // Convex averaging by a nonnegative probability vector preserves each bound.
        for(int w=0;w<2;w++) for(int j=0;j<M;j++) {
            auto c=coarse[w];
            if(std::max(c[j],c[mod(j+1)])+linear[w]+1e-11<best) continue;
            for(int r=1;r<10;r++) {
                double approx=0.;
                for(int k=0;k<K;k++) approx+=wt[r][k]*c[mod(j+k-2)];
                if(approx+err[w][r]+1e-11<best) continue;
                double v=0.;
                const double* row=rw[w][r]+M-j;
                for(int z=0;z<M;z++) v+=p[z]*row[z];
                const int key=(j*10+r)*2+w;
                if(v>best || (v==best && key<bestkey)) {best=v;bestkey=key;}
            }
        }
        return .1*(bestkey/2);
    }
    double recenter(const Vec& p, double paddle) const {
        double x=0,y=0;
        for(int k=0;k<M;k++){x+=p[k]*cos_[k];y+=p[k]*sin_[k];}
        return std::hypot(x,y)<1e-12 ? 0. : circ_diff(paddle,std::atan2(y,x)/rad);
    }
    void next(const Vec& p, double obs, Vec& q) const {
        double total=0;
        for(int k=0;k<M;k++) {
            const double e=circ_diff(obs,k)/sd;
            q[k]=p[k]*std::exp(-.5*e*e);total+=q[k];
        }
        for(auto& v:q) v=v*(15./16./total)+1./(16*M);
    }
};

extern "C" void aims(const double* obs,const double* pad,int blocks,int t,double sd,double* out) {
    auto r=std::make_unique<Reward>(sd);
    for(int b=0;b<blocks;b++) {
        Vec p,q,tr;
        p.fill(1./M);q.fill(1./M);
        for(int j=0;j<t;j++) {
            const int i=b*t+j;
            const double a=j?r->recenter(q,pad[i]):0.;
            const double c=j?r->recenter(p,pad[i]):0.;
            if(j) r->next(p,obs[i]-c,tr);
            r->next(p,obs[i],p);
            r->next(q,obs[i]-a,q);
            const double normal=r->choose(p);
            out[i*3]=normal;
            out[i*3+1]=j?std::fmod(r->choose(q)+a+360.,360.):normal;
            out[i*3+2]=j?std::fmod(r->choose(tr)+c+360.,360.):normal;
        }
    }
}
extern "C" void cv(const double* diff,const double* stay,const double* cs,double* train,double* params) {
    double held[5];
    std::vector<double> work(3*15*99);
    em::fit_folds(diff,stay,cs,15,99,5,work.data(),train,held,params);
}
