// Reuse the exact core filtering implementation. Retain caches only at tagged time points.
#include "../common.cpp"

extern "C" int capture(const double* beam,const int* tags,int blocks,int trials,double sd,double* cache){
    Filter memory(sd,15.0);
    int saved=0;
    for(int b=0;b<blocks;++b){
        memory.reset();
        for(int t=0;t<trials;++t){
            int j=b*trials+t;
            if(tags[j]){
                if(t<2) return -1;
                double* dest=cache+saved*(2*M+1);
                std::copy_n(memory.p->space_,M,dest);
                std::copy_n(memory.p->post_,M,dest+M);
                dest[2*M]=memory.p->scale_;
                ++saved;
            }
            if(!memory.update(beam[j],1.,t>0))return -2;
        }
    }
    return saved;
}

extern "C" int aims(const double* cache,const double* beams,int n,double sd,double beta,double* out){
    Filter report(sd,15.0);
    for(int i=0;i<n;++i){
        const double* src=cache+i*(2*M+1);
        std::copy_n(src,M,report.p->space_);
        std::copy_n(src+M,M,report.p->post_);
        report.p->scale_=src[2*M];
        if(!report.update(beams[i],beta,true))return i+1;
        report.p->choose1(out+i,nullptr);
    }
    return 0;
}
