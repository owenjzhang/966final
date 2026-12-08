// The build adds a declaration of this friend in a private copy of Learner.
// Probe the current observation against the unchanged prefix without O(T^2) replay.
#include "learner_probe.hpp"
#include <memory>
#include <stdexcept>
namespace em {
class OrientationProbe {
public:
    static void run(const double* neutral, const double* warped, int n, double sd,
                    double* result) {
        auto ordinary = std::make_unique<Learner>();
        auto probe = std::make_unique<Learner>();
        for(auto* l : {ordinary.get(),probe.get()}) {
            l->set_model(sd,sd,15,15);
            l->prepare(0,1.);
            std::fill_n(l->space_,detail::M,1./detail::M);
            std::fill_n(l->post_,detail::M,0.);
            std::memset(l->yhat_,0,detail::SPEC*sizeof(double));
            std::memset(l->chat_,0,sizeof l->chat_);
        }
        for(int t=0;t<n;++t) {
            std::copy_n(ordinary->space_,detail::M,probe->space_);
            std::copy_n(ordinary->post_,detail::M,probe->post_);
            probe->scale_=ordinary->scale_;
            probe->scale_=1./probe->update1(warped[t],0,t>0);
            probe->predict1(probe->scale_);
            probe->choose1(result+t,nullptr);
            ordinary->scale_=1./ordinary->update1(neutral[t],0,t>0);
            ordinary->predict1(ordinary->scale_);
        }
    }
};
}
extern "C" void current_only(const double* obs,const double* changed,int n,double sd,double* out) {
    em::OrientationProbe::run(obs,changed,n,sd,out);
}
