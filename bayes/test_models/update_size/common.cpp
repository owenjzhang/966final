// Exact single-channel Bayesian filtering with per-trial readout and retained likelihood powers.
#include "learner.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

namespace {
using em::Learner;
using namespace em::detail;
struct Filter {
    std::unique_ptr<Learner> p=std::make_unique<Learner>();
    int cursor=0;
    Filter(double sd,double drift) { p->set_model(sd,sd,drift,drift); }
    void reset(){
        std::fill_n(p->space_,M,1./M);
        std::memset(p->yhat_,0,SPEC*sizeof(double));
        std::memset(p->chat_,0,sizeof p->chat_);
    }
    bool update(double beam,double beta,bool prev){
        int slot=0;
        while(slot<MAX_CONDITIONS && p->beta_[slot]!=beta) ++slot;
        if(slot==MAX_CONDITIONS) {
            slot=cursor;
            cursor=(cursor+1)%MAX_CONDITIONS;
            p->prepare(slot,beta);
        }
        const double sum=p->update1(beam,slot,prev);
        if(!(sum>0 && std::isfinite(sum))) return false;
        p->scale_=1/sum;
        p->predict1(p->scale_);
        return true;
    }
    void from(const Filter& memory,bool prev){
        std::copy_n(memory.p->space_,M,p->space_);
        if(prev) {
            std::copy_n(memory.p->post_,M,p->post_);
            p->scale_=memory.p->scale_;
        }
    }
};
}
extern "C" int update_trajectories(const double* beams,const double* beta,const double* retained,
                                    int blocks,int trials,double sd,double drift,double* out){
    Filter mem(sd,drift);
    std::unique_ptr<Filter> report;
    for(int b=0;b<blocks;++b){
        mem.reset();
        if(report) report->reset();
        for(int t=0;t<trials;++t){
            const int j=b*trials+t;
            if(beta[j]!=retained[j]){
                if(!report){ report=std::make_unique<Filter>(sd,drift); report->reset(); }
                report->from(mem,t>0);
                if(!report->update(beams[j],beta[j],t>0)) return j+1;
                report->p->choose1(out+j,nullptr);
            }
            if(!mem.update(beams[j],retained[j],t>0)) return j+1;
            if(beta[j]==retained[j]) mem.p->choose1(out+j,nullptr);
        }
    }
    return 0;
}
extern "C" void kalman_trajectories(const double* beams,const double* beta,const double* retained,
                                    int blocks,int trials,double sd,double drift,double* out){
    const double variance=sd*sd, process=drift*drift;
    for(int b=0;b<blocks;++b){
        const int i=b*trials;
        double mean=beams[i],post_var=variance/retained[i];
        out[i]=mean;
        for(int t=1;t<trials;++t){
            int j=i+t;
            const double v=post_var+process;
            const double innovation=em::detail::circ_diff(beams[j],mean);
            const double read_variance=variance/beta[j], memory_variance=variance/retained[j];
            const double read_gain=v/(v+read_variance),mem_gain=v/(v+memory_variance);
            out[j]=std::fmod(mean+read_gain*innovation+360.,360.);
            mean=std::fmod(mean+mem_gain*innovation+360.,360.);
            post_var=memory_variance*mem_gain;
        }
    }
}
