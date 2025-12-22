//
// Created by guoxin on 22/12/25.
//

#include "Quadratic.h"

namespace mopmc::optimization::convex_functions {

    template<typename V>
    Quadratic<V>::Quadratic(const Vector<V> &gradVec, const Matrix<V> &hessian) : BaseConvexFunction<V>() {
        this->gradVector = gradVec;
        this->hessian = hessian;
        this->constant = static_cast<V>(0);
    }

    template<typename V>
    Quadratic<V>::Quadratic(const Vector<V> &gradVec, const Matrix<V> &hessian, V constant) : BaseConvexFunction<V>() {
        this->gradVector = gradVec;
        this->hessian = hessian;
        this->constant = constant;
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
