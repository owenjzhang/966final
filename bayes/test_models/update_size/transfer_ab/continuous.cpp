#include "../../belief_round/paddle_prior_transfer/cp.cpp"
#include <map>
#include <limits>

struct Block {
    int t;
    const Reward* rew;
    std::vector<Vec> log_likelihood, likelihood, base_priors;
    std::vector<signed char> cue;
    std::vector<double> base_aim;
    int first;
    Block(int n,const double* obs,const signed char* c,const Reward* reward):t(n),rew(reward),
        log_likelihood(t),likelihood(t),base_priors(t),cue(c,c+n),base_aim(t),first(t) {
        Vec old,post;
        old.fill(1./360);
        for(int j=0;j<t;j++) {
            if(first==t && c[j]>=2) first=j;
            base_priors[j]=old;
            for(int k=0;k<360;k++){
                const double e=circ_diff(obs[j],k)/reward->sd;
                log_likelihood[j][k]=-.5*e*e;
            }
            const double max=*std::max_element(log_likelihood[j].begin(),log_likelihood[j].end());
            for(int k=0;k<360;k++){
                log_likelihood[j][k]-=max;
                likelihood[j][k]=std::exp(log_likelihood[j][k]);
            }
            update(old,likelihood[j],post);
            base_aim[j]=reward->choose(post);
            old=post;
        }
    }
    static void update(const Vec& p,const Vec& l,Vec& post) {
        double s=0;
        for(int k=0;k<360;k++){post[k]=p[k]*l[k];s+=post[k];}
        for(double& v:post) v=v*(15./16./s)+1./5760.;
    }
    void run(double A,double B,double* out) const {
        std::copy(base_aim.begin(),base_aim.end(),out);
        if((A==1 && B==1) || first==t) return;
        Vec post,prior=base_priors[first],powered;
        bool aligned=true;
        for(int j=first;j<t;j++) {
            const double beta=cue[j]==2?A:(cue[j]==3?B:1.);
            if(aligned && beta==1.) continue;
            if(aligned) {prior=base_priors[j];aligned=false;}
            if(beta==1.) update(prior,likelihood[j],post);
            else {
                for(int k=0;k<360;k++) powered[k]=std::exp(beta*log_likelihood[j][k]);
                update(prior,powered,post);
            }
            if(j+1<t && post==base_priors[j+1]) aligned=true;
            else out[j]=rew->choose(post);
            prior=post;
        }
    }
};
struct Batch {
    std::map<int,std::unique_ptr<Reward>> tables;
    std::vector<Block> blocks;
};
extern "C" void* create(const double* obs,const signed char* cat,const int* sd,int n,int t) {
    auto batch=std::make_unique<Batch>();
    for(int b=0;b<n;b++){
        if(!batch->tables.count(sd[b])) batch->tables[sd[b]]=std::make_unique<Reward>(sd[b]);
        batch->blocks.emplace_back(t,obs+b*t,cat+b*t,batch->tables[sd[b]].get());
    }
    return batch.release();
}
extern "C" void destroy(Batch* batch) {delete batch;}
extern "C" void continuous(Batch* batch,double A,double B,double* out) {
    for(const auto& b:batch->blocks){b.run(A,B,out);out+=b.t;}
}
