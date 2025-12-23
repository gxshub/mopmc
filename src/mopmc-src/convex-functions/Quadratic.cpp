//
// Created by guoxin on 22/12/25.
//

#include "Quadratic.h"

namespace mopmc::optimization::convex_functions {

    template<typename V>
    Quadratic<V>::Quadratic(const Vector<V> &gradVec, const Matrix<V> &hessian, V constant) : BaseConvexFunction<V>() {

        if (hessian.rows() != hessian.cols()) {
            throw std::logic_error("Hessian must be a square matrix.");
        }
        if (!hessian.isApprox(hessian.transpose())) {
            throw std::logic_error("Hessian must be a symmetric matrix.");
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(hessian);
        bool isPositiveSemiDefinite = (solver.eigenvalues().array() >= 0).all();
        if (!isPositiveSemiDefinite) {
            throw std::logic_error("Hessian must be positive semi definite.");
        }

        if (hessian.rows() != gradVec.size()) {
            throw std::logic_error("Hessian's dimension does not match gradient vector's size");
        }

        this->gradVector = gradVec;
        this->hessian = hessian;
        this->constant = constant;
        this->dimension = gradVec.size();
    }

    template<typename V>
    V Quadratic<V>::value(const Vector<V> &x) {
        V secondOrderTerm = static_cast<V>(0.5) * x.transpose() * this->hessian * x;
        V linearTerm = this->gradVector.dot(x);
        return secondOrderTerm + linearTerm + this->constant;
    }

    template<typename V>
    Vector<V> Quadratic<V>::gradient(const Vector<V> &x) {
        return  this->hessian * x + this->gradVector;
    }

    template class Quadratic<double>;
}
