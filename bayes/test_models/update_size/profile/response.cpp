#include "response.hpp"
extern "C" double refit(const double* miss,const double* log_stay,const double* cos_err,int n,double* out){
    const auto fit=em::fit_response(miss,log_stay,cos_err,n);
    out[0]=fit.params.sigma_resp;
    out[1]=fit.params.p_stay_lapse;
    out[2]=fit.params.move_sd_deg;
    return fit.loglik;
}
