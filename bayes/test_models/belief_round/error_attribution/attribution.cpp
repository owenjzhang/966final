#include "learner.hpp"
#include <algorithm>
#include <array>

namespace {
using namespace em::detail;
constexpr int CODES=25;
// A first-beam neutral code and the lag-placebo codes can exceed the core's eight
// physical table slots. Install a saved, unmodified core likelihood table on demand.
struct Bank {
    std::array<double,CODES> weights;
    std::array<bool,CODES> tabled;
    std::array<std::array<double,M>,CODES> gauss;
    Bank(em::Learner& l,const double* v) {
        for (int c=0;c<CODES;++c) {
            weights[c]=v[c];
            l.prepare(0,v[c]);
            tabled[c]=l.tabled_[0];
            if(tabled[c]) std::copy_n(l.gauss_[0][0],M,gauss[c].begin());
        }
    }
    int install(em::Learner& l,int c) const {
        const int slot=c%8;
        if (l.beta_[slot]!=weights[c]) {
            l.beta_[slot]=weights[c];
            l.tabled_[slot]=tabled[c];
            if(tabled[c]) std::copy_n(gauss[c].begin(),M,l.gauss_[slot][0]);
        }
        return slot;
    }
};
}

extern "C" void trajectory(const double* obs,const unsigned char* code,int blocks,int n,
                           double sd,const double* retained,const double* readout,double* aim) {
    using namespace em::detail;
    auto main=std::make_unique<em::Learner>();
    auto probe=std::make_unique<em::Learner>();
    main->set_model(sd,sd,15.,15.);
    probe->set_model(sd,sd,15.,15.);
    Bank mb(*main,retained),pb(*probe,readout);
    for(int b=0;b<blocks;++b){
        std::fill_n(main->space_,M,1./M);
        for(auto* l:{main.get(),probe.get()}){
            std::fill_n(l->yhat_,SPEC,0.);
            std::fill_n(l->chat_,M,0.);
        }
        for(int t=0;t<n;++t){
            const int i=b*n+t,c=code[i];
            const bool differs=retained[c]!=readout[c];
            if(differs){
                std::copy_n(main->space_,M,probe->space_);
                if(t){
                    std::copy_n(main->post_,M,probe->post_);
                    probe->scale_=main->scale_;
                }
                probe->scale_=1./probe->update1(obs[i],pb.install(*probe,c),t>0);
                probe->predict1(probe->scale_);
                probe->choose1(aim+i,nullptr);
            }
            main->scale_=1./main->update1(obs[i],mb.install(*main,c),t>0);
            main->predict1(main->scale_);
            if(!differs) main->choose1(aim+i,nullptr);
        }
    }
}
