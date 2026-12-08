#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace rhoc {
template<int P,int W> struct Rolling {
    using V=Eigen::Matrix<double,P,1>;
    using M=Eigen::Matrix<double,P,P>;
    std::array<V,W> ring{};
    V s=V::Zero();
    M a=M::Zero();
    int i=0,n=0;
    void update(const Eigen::Ref<const V>& x) {
        if(n==W){s-=ring[i];a.noalias()-=ring[i]*ring[i].transpose();}
        else ++n;
        ring[i]=x;i=(i+1)%W;s+=x;a.noalias()+=x*x.transpose();
    }
    M covariance() const {
        if (n<2) throw std::logic_error("rolling covariance needs at least two observations");
        return (a-s*s.transpose()/n)/(n-1);
    }
};
template<int P> using Vec=Eigen::Matrix<double,P,1>;
template<int P> using Mat=Eigen::Matrix<double,P,P>;
template<int P> Vec<P> project(const Vec<P>& y,double cap){
    double lo=y.minCoeff()-cap,hi=y.maxCoeff();
    for(int j=0;j<35;++j){
        double z=(lo+hi)*.5;
        if((y.array()-z).max(0.).min(cap).sum()>1.)lo=z;else hi=z;
    }
    return (y.array()-(lo+hi)*.5).max(0.).min(cap).matrix();
}
template<int P,typename Derived> Vec<P> allocate(const Eigen::MatrixBase<Derived>& cov,const Vec<P>& old,double cap){
    Mat<P> m=cov/std::max(cov.trace()/P,1e-16);
    const double L=m.cwiseAbs().rowwise().sum().maxCoeff()+.06;
    Vec<P> x=old;
    for(int j=0;j<22;++j)x=project<P>(x-(m*x+.06*(x-old))/L,cap);
    return x;
}
// Safeguarded semismooth root solve: the threshold map is continuous,
// decreasing and piecewise affine. A final bisection gives a precision bound.
template<int P,bool Banded=true> Vec<P> prox_capped_l1(const Vec<P>& y, const Vec<P>& anchor,
                                     const Vec<P>& band, double cap) {
    const Vec<P> left=y-band, right=y+band;
    double lo=left.minCoeff()-cap, hi=right.maxCoeff()+cap;
    double z=std::clamp((y.sum()-1.)/P,lo,hi);
    Vec<P> w;
    for(int j=0;j<64;++j) {
        double sum=0.;
        int slope=0;
        for(int k=0;k<P;++k) {
            const double above=left[k]-z, below=right[k]-z;
            double a=above;
            bool active=true;
            if constexpr(Banded) {
                const bool up=above>anchor[k], down=below<anchor[k];
                a=up?above:(down?below:anchor[k]);
                active=up||down;
            }
            w[k]=std::clamp(a,0.,cap);
            sum+=w[k];
            slope+=int(active && 0.<a && a<cap);
        }
        const double f=sum-1.;
        if(std::abs(f)<=4e-15 || lo==hi)return w;
        if(f>0.)lo=z;else hi=z;
        const double next=slope>0?z+f/slope:z;
        z=(j<12 && next>lo && next<hi)?next:(lo+hi)*.5;
    }
    return w;
}
template<int P> struct Allocation {
    Vec<P> weights;
    int iterations;
    double residual;
};
// Dimensionless variance and quadratic regularization, plus optional L1
// penalties on change from the marked pre-trade holdings.
template<int P,typename Derived> Allocation<P> allocate_fast(const Eigen::MatrixBase<Derived>& cov, const Vec<P>& old,
                                            double cap, const Vec<P>& linear,
                                            double lam=.06, double tol=1e-9,
                                            int max_iter=22) {
    const Mat<P> m=cov/std::max(cov.trace()/P,1e-16);
    const double L=std::max(m.cwiseAbs().rowwise().sum().maxCoeff()+lam,1e-9);
    const Vec<P> band=linear/L;
    const bool has_band=(linear.array()!=0.).any();
    Vec<P> x=old;
    double residual=std::numeric_limits<double>::infinity();
    for(int j=1;j<=max_iter;++j) {
        const Vec<P> y=x-(m*x+lam*(x-old))/L;
        const Vec<P> next=has_band?prox_capped_l1<P,true>(y,old,band,cap)
                                  :prox_capped_l1<P,false>(y,old,band,cap);
        residual=L*(next-x).template lpNorm<Eigen::Infinity>();
        x=next;
        if(residual<=tol)return {x,j,residual};
    }
    return {x,max_iter,residual};
}
// Match the study's accelerated projected solver, including restart and
// displacement stopping rule. The returned residual is a final, unscaled
// fixed-point displacement, not the tolerance tested during accelerated steps.
template<int P,typename Derived>
Allocation<P> allocate_session(const Eigen::MatrixBase<Derived>& cov,
                               const Vec<P>& old, const Vec<P>& spread_and_fee,
                               double cap, double lam, int limit=120, double tol=1e-8) {
    const double scale=std::max(cov.trace()/P,1e-16), l2=lam<0.?.06:0.;
    const Mat<P> m=cov/scale;
    const double L=std::max(m.cwiseAbs().rowwise().sum().maxCoeff()+l2,1e-9);
    const Vec<P> band=(std::max(0.,lam)/std::sqrt(5.*scale)/L)*spread_and_fee;
    const bool has_band=(band.array()!=0.).any();
    const auto prox=[&](const Vec<P>& y){
        return has_band?prox_capped_l1<P,true>(y,old,band,cap)
                       :prox_capped_l1<P,false>(y,old,band,cap);
    };
    Vec<P> x=old, z=old;
    double acc=1.;
    int n=0;
    while(n<(lam<0.?22:limit)){
        const Vec<P> next=prox(z-(m*z+l2*(z-old))/L);
        const Vec<P> step=next-x;
        double a=(1.+std::sqrt(1.+4.*acc*acc))*.5;
        if(lam<0.||(z-next).dot(step)>0.)a=1.;
        z=next+((a>1.)?(acc-1.)/a:0.)*step;
        acc=a;
        x=next;
        ++n;
        if(lam>=0. && step.template lpNorm<Eigen::Infinity>()<=tol)break;
    }
    const Vec<P> fix=prox(x-(m*x+l2*(x-old))/L);
    return {x,n,(x-fix).template lpNorm<Eigen::Infinity>()};
}
template<int P> struct Cleaner {
    Eigen::SelfAdjointEigenSolver<Mat<P>> eig;
    template<typename Derived> Mat<P> compute(const Eigen::MatrixBase<Derived>& S, double q, double eta){
        auto sd=S.diagonal().array().max(1e-16).sqrt().matrix().eval();
        const Vec<P> inv=sd.cwiseInverse();
        const Mat<P> C=inv.asDiagonal()*S*inv.asDiagonal();
        eig.compute(C);
        if(eig.info()!=Eigen::Success)throw std::runtime_error("symmetric eigensolver failed");
        const auto& ev=eig.eigenvalues();
        const auto& U=eig.eigenvectors();
        Vec<P> v;
        for(int j=0;j<P;++j){
            const Eigen::Array<double,P,1> d=ev.array()-ev[j];
            const Eigen::Array<double,P,1> recip=(d.square()+eta*eta).inverse();
            const double re=(d*recip).sum(), im=eta*recip.sum();
            const double a=1.-q-(q/P)*(ev[j]*re-eta*im);
            const double b=(q/P)*(ev[j]*im+eta*re);
            v[j]=std::max(ev[j],1e-8)/std::max(a*a+b*b,1e-10);
        }
        v*=ev.sum()/v.sum();
        Mat<P> R=U*v.asDiagonal()*U.transpose();
        R.diagonal().array()+=1e-8;
        return sd.asDiagonal()*R*sd.asDiagonal();
    }
};
}
