#include "rhoc/opening_reference.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <algorithm>
using Clock=std::chrono::steady_clock;
using namespace rhoc;
#if !defined(EIGEN_RUNTIME_NO_MALLOC) || defined(NDEBUG)
#error "Benchmark requires active Eigen runtime malloc assertions"
#endif
int main(){
    constexpr int P=30,W=60,K=2000;
    std::mt19937 rng(172443);std::normal_distribution<double> gauss;
    std::array<Vec<P>,W+K> inputs;
    for(auto& x:inputs)for(auto& a:x)a=gauss(rng)*1e-4;
    Rolling<P,W> roll; Cleaner<P> clean;
    for(int i=0;i<W;++i)roll.update(inputs[i]);
    Mat<P> branch=Mat<P>::Constant(.1/P);
    Vec<P> x=Vec<P>::Zero(), prev=Vec<P>::Constant(1.0/P);
    std::vector<double> elapsed(K), rolling(K), spectral(K), qp(K);
    Eigen::internal::set_is_malloc_allowed(false);
    double maxerr=0,worstsum=0;
    const Vec<P> zero=Vec<P>::Zero();std::array<int,23> steps{};
    const auto stationary=allocate_fast<P>(Mat<P>::Identity(),prev,.15,zero);
    if (stationary.iterations!=1 || stationary.residual>1e-12 ||
        (stationary.weights-prev).cwiseAbs().maxCoeff()>1e-12)return 2;
    for(int i=0;i<K;++i){
        auto a=Clock::now();
        const auto& row=inputs[W+i];
        roll.update(row);
        x=.9*x+.1*row.cwiseAbs();
        auto S=roll.covariance();
        const double gate=(branch*x).sum();
        auto b=Clock::now();
        Mat<P> R=clean.compute(S,double(P)/W,.08);
        if(gate>1e-4) R.diagonal().array()+=1e-10;
        auto c=Clock::now();
        const auto opt=allocate_fast<P>(R,prev,.15,zero);
        prev=opt.weights; ++steps[opt.iterations];
        auto d=Clock::now();
        auto us=[](auto l,auto r){return std::chrono::duration<double,std::micro>(r-l).count();};
        elapsed[i]=us(a,d);rolling[i]=us(a,b);spectral[i]=us(b,c);qp[i]=us(c,d);
        worstsum=std::max(worstsum,std::abs(prev.sum()-1.));
        if(i%50==0){
            Vec<P> mean=Vec<P>::Zero();
            for(int k=i+1;k<=i+W;++k)mean+=inputs[k];
            mean/=W;
            Mat<P> exact=Mat<P>::Zero();
            for(int k=i+1;k<=i+W;++k){
                const Vec<P> z=inputs[k]-mean;
                exact.noalias()+=z*z.transpose();
            }
            exact/=W-1;
            maxerr=std::max(maxerr,(S-exact).cwiseAbs().maxCoeff());
        }
    }
    // Exercise the full-session bound under the Eigen guard without mixing
    // an accelerated L1 solve into the matched quadratic latency comparison.
    Vec<P> spread=Vec<P>::Constant(1e-5);
    const auto live=allocate_session<P>(roll.covariance(),prev,spread,.15,.04);
    if (std::abs(live.weights.sum()-1.)>1e-12 || !std::isfinite(live.residual) ||
        live.iterations<1 || live.iterations>120)return 3;
    Eigen::internal::set_is_malloc_allowed(true);
    auto print=[](std::vector<double>& v){std::sort(v.begin(),v.end()); std::cout<<"["<<v[v.size()/2]<<","<<v[v.size()*95/100]<<","<<v[v.size()*99/100]<<"]";};
    std::cout<<"{\"synthetic_fixture\":true,\"eigen_allocation_guard\":true,\"n_steps\":"<<K<<",\"rolling_cov_abs_error\":"<<maxerr<<",\"weight_sum_max_error\":"<<worstsum<<",\"rolling_and_intensity_us\":";
    print(rolling);std::cout<<",\"spectral_us\":";print(spectral);std::cout<<",\"qp_us\":";print(qp);std::cout<<",\"all_us\":";print(elapsed);std::cout<<",\"allocation_iterations\":[";
    for(std::size_t i=0;i<steps.size();++i){if(i)std::cout<<",";std::cout<<steps[i];}
    std::cout<<"]}\n";
    return maxerr>1e-13||worstsum>1e-7?1:0;
}
