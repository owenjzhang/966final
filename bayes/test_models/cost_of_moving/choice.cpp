// Reuse the filter, reward tables, exact tie convention and response profiler.
#include "core.cpp"
#include <numeric>

namespace {
using namespace em::detail;
constexpr int centers = M * FINE;
constexpr int cells = M / 2;
inline int wrap_index(int i) { return (i + centers) % centers; }

int choose_cost(em::Learner& learner, double old, double lambda, const double* distance) {
    // On a 2-degree arc the reward is bounded above by its chord plus
    // .5*max|U''|. Subtracting linear distance preserves the bound except
    // at the old center's cusp. At the antipode the subtracted cost is convex.
    double best = -INFINITY;
    int winner = 0;
    auto check = [&](int i, int w, double score) {
        if (score > best || (score == best && i < winner)) { best = score; winner = i; }
    };
    int old_cell = static_cast<int>(old / 2);
    double scores[2][cells+1];
    for (int w = 0; w < 2; ++w) {
        const double* reward = learner.coarse_ + w*cells;
        double* s = scores[w];
        for (int c = 0; c < cells; ++c) s[c] = reward[c] - lambda * distance[c];
        s[cells] = s[0];
        const int top = std::max_element(s, s+cells) - s;
        check(20*top,w,learner.reward_at1(20*top,w) - lambda*distance[top]);
        int near_old = wrap_index(std::lround(10*old));
        check(near_old,w,learner.reward_at1(near_old,w) - lambda*std::abs(em::detail::circ_diff(near_old*.1,old)));
    }
    for (int w = 0; w < 2; ++w) {
        const double* s = scores[w];
        const double bend = learner.tab_->ubound[0][0][w];
        for (int c = 0; c < cells; ++c) {
            const double cusp = c == old_cell ? 2*lambda : 0;
            if (std::max(s[c],s[c+1]) + .5*bend + cusp < best - SLACK) continue;
            for (int j = 0; j < 20; ++j) {
                const int index = 20*c + j;
                const double a = .05 * j;
                const double d = std::abs(em::detail::circ_diff(.1*index,old));
                const double chord = (1-a)*learner.coarse_[w*cells+c] +
                                      a*learner.coarse_[w*cells+(c+1)%cells];
                if (chord + 2*bend*a*(1-a) - lambda*d < best - SLACK) continue;
                check(index,w,learner.reward_at1(index,w) - lambda*d);
            }
        }
    }
    return winner;
}
}  // namespace

// Positive policies are costs; negative policies encode the pullback fraction.
// All requested policies share one forward filter and reward surface per trial.
extern "C" int predict_actions(const double* obs, const double* paddle, int blocks, int trials,
                               double sd, int n, const double* policies, double* out,
                               double* ideal, double* curvature) {
    using namespace em::detail;
    auto learner = std::make_unique<em::Learner>();
    learner->set_model(sd,sd,15,15);
    learner->prepare(0,1);
    int total = blocks*trials;
    for (int b=0; b<blocks; ++b) {
        std::fill_n(learner->space_,M,1.0/M);
        std::memset(learner->yhat_,0,SPEC*sizeof(double));
        std::memset(learner->chat_,0,sizeof learner->chat_);
        for (int t=0; t<trials; ++t) {
            const int i=b*trials+t;
            const double sum=learner->update1(obs[i],0,t>0);
            if (!(sum>0 && std::isfinite(sum))) return i+1;
            learner->scale_=1/sum;
            learner->predict1(learner->scale_);
            double width;
            learner->choose1(ideal+i,&width);
            const int index=std::lround(ideal[i]*10), w=width>90;
            curvature[i]=2*learner->reward_at1(index,w)-learner->reward_at1(wrap_index(index-10),w)
                        -learner->reward_at1(wrap_index(index+10),w);
            double old=std::fmod(paddle[i],360.0);
            if(old<0) old+=360;
            double distance[cells];
            for(int c=0;c<cells;++c) {
                double d=std::abs(2*c-old);
                distance[c]=std::min(d,360-d);
            }
            for(int k=0;k<n;++k) {
                double p=policies[k], aim=ideal[i];
                if(p>0) aim=.1*choose_cost(*learner,old,p,distance);
                if(p<0) aim=std::fmod(360+old+(1+p)*em::detail::circ_diff(aim,old),360);
                out[k*total+i]=aim;
            }
        }
    }
    return 0;
}

extern "C" void fit_actions(const double* obs, const double* paddle, const double* aims,
                            int blocks, int trials, int n, double* train, double* test, double* params) {
    int m=trials-1, nr=blocks*m;
    std::vector<double> miss(nr), stay(nr), cosine(nr);
    std::vector<unsigned char> group(nr,0);
    for(int b=0;b<blocks;++b) for(int t=0;t<m;++t) {
        int i=b*trials+t, r=b*m+t;
        miss[r]=std::abs(em::detail::circ_diff(obs[i],paddle[i]));
        stay[r]=em::log_stay_density(paddle[i+1],paddle[i]);
    }
    for(int k=0;k<n;++k) {
        for(int b=0;b<blocks;++b) cos_errors(paddle+b*trials,aims+(k*blocks+b)*trials,trials,cosine.data()+b*m);
        em::fit_folds_grouped(miss.data(),stay.data(),cosine.data(),group.data(),blocks,m,5,1,
                              train+5*k,test+5*k,params+15*k);
    }
}

// Start the inner optimizer from training data only. Two copies of the same
// 12 training blocks let the shared two-fold fitter solve that objective on
// each fold. It only uses the duplicated union to initialize the optimization.
// No information from the three real test blocks enters this workspace.
extern "C" void fit_training_only(const double* obs, const double* paddle, const double* aims,
                                  int blocks, int trials, int n, double* train, double* test, double* params) {
    const int m=trials-1, nr=(blocks-blocks/5)*m;
    std::vector<double> miss(2*nr), stay(2*nr), cosine(2*nr);
    std::vector<unsigned char> group(2*nr,0);
    std::vector<double> per_trial(m);
    for(int f=0;f<5;++f) {
        int r=0;
        for(int b=0;b<blocks;++b) if(b%5!=f) {
            for(int t=0;t<m;++t,++r) {
                const int i=b*trials+t;
                miss[r]=std::abs(em::detail::circ_diff(obs[i],paddle[i]));
                stay[r]=em::log_stay_density(paddle[i+1],paddle[i]);
            }
        }
        std::copy_n(miss.data(),nr,miss.data()+nr);
        std::copy_n(stay.data(),nr,stay.data()+nr);
        for(int k=0;k<n;++k) {
            int row=0;
            for(int b=0;b<blocks;++b) if(b%5!=f) {
                cos_errors(paddle+b*trials,aims+(k*blocks+b)*trials,trials,cosine.data()+row);
                row+=m;
            }
            std::copy_n(cosine.data(),nr,cosine.data()+nr);
            double ll[2], dummy[2], fitted[6];
            em::fit_folds_grouped(miss.data(),stay.data(),cosine.data(),group.data(),2,nr,2,1,ll,dummy,fitted);
            train[5*k+f]=ll[0];
            std::copy_n(fitted,3,params+15*k+3*f);
            double held=0;
            for(int b=f;b<blocks;b+=5)
                held+=em_block_loglik(obs+b*trials,paddle+b*trials,aims+(k*blocks+b)*trials,
                                      trials,group.data(),1,fitted,per_trial.data());
            test[5*k+f]=held;
        }
    }
}
