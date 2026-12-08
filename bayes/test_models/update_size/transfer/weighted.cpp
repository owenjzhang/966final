// Reuse the verified per-degree CP reward objective on the original 0.1-degree grid.
#include "../../belief_round/paddle_prior_transfer/cp.cpp"
#include <map>

extern "C" void cp_trajectory(const double* obs,const signed char* category,int blocks,int t,
                              double sd,const int* exponents,const int* retained,double* aim) {
    static std::map<int,std::unique_ptr<Reward>> tables;
    const int key=std::lround(sd*1000);
    if(!tables.count(key)) tables[key]=std::make_unique<Reward>(sd);
    const auto& reward=*tables.at(key);
    // Cache one person's likelihood array across candidate settings.
    static std::vector<double> likelihood;
    static std::vector<double> last_obs;
    static double last_sd=-1;
    const int n=blocks*t;
    if(sd!=last_sd || last_obs.size()!=n || !std::equal(obs,obs+n,last_obs.begin())) {
        last_sd=sd;
        last_obs.assign(obs,obs+n);
        likelihood.resize(size_t(n)*17*M);
        for(int i=0;i<n;i++) for(int k=0;k<M;k++) {
            double d=circ_diff(obs[i],k)/sd;
            for(int q=-8;q<=8;q++)
                likelihood[(size_t(i)*17+q+8)*M+k]=std::exp(-.5*d*d*std::exp2(q/4.));
        }
    }
    auto advance=[](const Vec& p,const double* l,Vec& future) {
        double sum=0.;
        for(int k=0;k<M;k++) {future[k]=p[k]*l[k];sum+=future[k];}
        for(double& x:future) x=x*(15./16./sum)+1./(16*M);
    };
    for(int b=0;b<blocks;b++) {
        Vec prior,readout;
        prior.fill(1./M);
        for(int j=0;j<t;j++) {
            const int i=b*t+j,cat=category[i];
            const int q=exponents[cat],h=retained[cat];
            const double* base=likelihood.data()+(size_t(i)*17+8)*M;
            advance(prior,base+q*M,readout);
            aim[i]=reward.choose(readout);
            if(q==h) prior=readout;
            else advance(prior,base+h*M,prior);
        }
    }
}
