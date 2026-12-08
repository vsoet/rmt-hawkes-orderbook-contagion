#pragma once
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
namespace rhoc {
template<int P,int W> struct Rolling {
    using V=Eigen::Matrix<double,P,1>;
    using M=Eigen::Matrix<double,P,P>;
    std::array<V,W> ring{};
    V s=V::Zero();
    M a=M::Zero();
    int i=0,n=0;
    void update(const V& x) {
        if(n==W){s-=ring[i];a.noalias()-=ring[i]*ring[i].transpose();}
        else ++n;
        ring[i]=x;i=(i+1)%W;s+=x;a.noalias()+=x*x.transpose();
    }
    M covariance() const {return (a-s*s.transpose()/n)/(n-1);}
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
template<int P> Vec<P> allocate(const Mat<P>& cov,const Vec<P>& old,double cap){
    Mat<P> m=cov/std::max(cov.trace()/P,1e-16);
    const double L=m.cwiseAbs().rowwise().sum().maxCoeff()+.06;
    Vec<P> x=old;
    for(int j=0;j<22;++j)x=project<P>(x-(m*x+.06*(x-old))/L,cap);
    return x;
}
template<int P> struct Cleaner {
    Eigen::SelfAdjointEigenSolver<Mat<P>> eig;
    Mat<P> compute(const Mat<P>& S, double q, double eta){
        auto sd=S.diagonal().array().max(1e-16).sqrt().matrix().eval();
        const Vec<P> inv=sd.cwiseInverse();
        const Mat<P> C=inv.asDiagonal()*S*inv.asDiagonal();
        eig.compute(C);
        if(eig.info()!=Eigen::Success)std::abort();
        const auto& ev=eig.eigenvalues();
        const auto& U=eig.eigenvectors();
        Vec<P> v;
        for(int j=0;j<P;++j){
            std::complex<double> z(ev[j],eta), m(0.,0.);
            for(int k=0;k<P;++k)m+=1./(ev[k]-z);
            m/=P;
            v[j]=std::max(ev[j],1e-8)/std::max(std::norm(1.-q-q*z*m),1e-10);
        }
        v*=ev.sum()/v.sum();
        Mat<P> R=U*v.asDiagonal()*U.transpose();
        R.diagonal().array()+=1e-8;
        return sd.asDiagonal()*R*sd.asDiagonal();
    }
};
}
