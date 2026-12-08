#include "rhoc/opening_reference.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace rhoc;
namespace {
constexpr int p = 30;
using Array = py::array_t<double, py::array::c_style>;
using RowMajor = Eigen::Matrix<double,p,p,Eigen::RowMajor>;
using MatrixView = Eigen::Map<const RowMajor>;
using VectorView = Eigen::Map<const Vec<p>>;
MatrixView matrix(const Array& a) {
    if (a.ndim()!=2 || a.shape(0)!=p || a.shape(1)!=p)
        throw py::value_error("expected a C-contiguous float64 (30,30) matrix");
    MatrixView v(a.data());
    if (!v.allFinite() || !v.isApprox(v.transpose(),1e-12) || (v.diagonal().array()<0.).any())
        throw py::value_error("expected finite symmetric covariance with nonnegative diagonal");
    return v;
}
VectorView vector(const Array& a) {
    if (a.ndim()!=1 || a.shape(0)!=p)
        throw py::value_error("expected a C-contiguous float64 (30,) vector");
    VectorView v(a.data());
    if (!v.allFinite()) throw py::value_error("vector must be finite");
    return v;
}
Array to_array(const Mat<p>& x) {
    Array out({p,p});
    Eigen::Map<RowMajor>(out.mutable_data())=x;
    return out;
}
Array to_array(const Vec<p>& x) {
    Array out(p);
    Eigen::Map<Vec<p>>(out.mutable_data())=x;
    return out;
}
void check_cap(double cap) {
    if (!std::isfinite(cap) || cap<1./p || cap>1.)
        throw py::value_error("cap must be in [1/30,1]");
}
template<int W> void rolling(py::module_& m, const char* name) {
    using R=Rolling<p,W>;
    py::class_<R>(m,name)
        .def(py::init<>())
        .def("update",[](R& r,const Array& row){r.update(vector(row));},py::arg("row").noconvert())
        .def("covariance",[](const R& r){return to_array(r.covariance());})
        .def_property_readonly("size",[](const R& r){return r.n;});
}
}
PYBIND11_MODULE(_rhoc_native,m) {
    m.doc()="Fixed 30-name kernels; contiguous float64 NumPy inputs are mapped without conversion";
    m.attr("assets")=p;
    rolling<40>(m,"Rolling40");
    rolling<60>(m,"Rolling60");
    rolling<120>(m,"Rolling120");
    py::class_<Cleaner<p>>(m,"Cleaner")
        .def(py::init<>())
        .def("compute",[](Cleaner<p>& c,const Array& S,double q,double eta) {
            if (!(q>0.) || !std::isfinite(q) || !(eta>0.) || !std::isfinite(eta))
                throw py::value_error("q and eta must be finite and positive");
            return to_array(c.compute(matrix(S),q,eta));
        },py::arg("covariance").noconvert(),py::arg("q"),py::arg("eta"));
    m.def("allocate_legacy",[](const Array& cov,const Array& old,double cap) {
        check_cap(cap);
        return to_array(allocate<p>(matrix(cov),vector(old),cap));
    },py::arg("covariance").noconvert(),py::arg("old").noconvert(),py::arg("cap"));
    m.def("allocate_session",[](const Array& cov,const Array& old,const Array& spread_and_fee,
                               double cap,double penalty,int max_iter,double tol) {
        check_cap(cap);
        const auto spreads=vector(spread_and_fee);
        if((spreads.array()<0.).any() || !std::isfinite(penalty) || !std::isfinite(tol) ||
           max_iter<1 || tol<0.)
            throw py::value_error("invalid spread, penalty, tolerance, or step limit");
        const auto a=allocate_session<p>(matrix(cov),vector(old),spreads,cap,penalty,max_iter,tol);
        return py::make_tuple(to_array(a.weights),a.iterations,a.residual);
    },py::arg("covariance").noconvert(),py::arg("old").noconvert(),
      py::arg("spread_and_fee").noconvert(),py::arg("cap"),py::arg("penalty"),
      py::arg("max_iter")=120,py::arg("tol")=1e-8);
    m.def("allocate",[](const Array& cov,const Array& old,double cap,const Array& penalty,
                       double lam,double tol,int limit) {
        check_cap(cap);
        const auto v=vector(penalty);
        if ((v.array()<0.).any() || !std::isfinite(lam) || lam<0. ||
            !std::isfinite(tol) || tol<0. || limit<1)
            throw py::value_error("invalid penalty, tolerance, or step limit");
        const auto a=allocate_fast<p>(matrix(cov),vector(old),cap,v,lam,tol,limit);
        return py::make_tuple(to_array(a.weights),a.iterations,a.residual);
    },py::arg("covariance").noconvert(),py::arg("old").noconvert(),py::arg("cap"),
      py::arg("penalty").noconvert(),py::arg("lam")=.06,py::arg("tol")=1e-9,
      py::arg("max_iter")=22);
}
