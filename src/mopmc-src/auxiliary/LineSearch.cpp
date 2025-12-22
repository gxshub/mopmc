//
// Created by guoxin on 26/11/23.
//

#include "LineSearch.h"
#include <iostream>

namespace mopmc::optimization::optimizers {

    template<typename V>
    using Vector = Eigen::Matrix<V, Eigen::Dynamic, 1>;

    template<typename V>
    LineSearcher<V>::LineSearcher(convex_functions::BaseConvexFunction<V> *f) : f_(f) {}

    template<typename V>
    V LineSearcher<V>::findOptimalRelativeDistance(const Vector<V>& vLeft, const Vector<V>& vRight, V lambdaMax) {

        const V epsilon = 1e-6;
        this->vLeft_ = vLeft;
        this->vRight_ = vRight;
        V lambda0 = 0., lambda1 = lambdaMax;
        if (dg(lambda0) * dg(lambda1) >= 0.) {
            if (g(lambda0) <= g(lambda1)) {
                return lambda0;
            } else {
                return lambda1;
            }
        }
        uint64_t iter = 0;
        while (lambda1 - lambda0 > epsilon) {
            if (dg(lambda0) * dg(0.5 * (lambda0 + lambda1)) > 0) {
                lambda0 = 0.5 * (lambda0 + lambda1);
            } else if (dg(lambda0) * dg(0.5 * (lambda0 + lambda1)) < 0) {
                lambda1 = 0.5 * (lambda0 + lambda1);
            } else {
                break;
            }
            ++iter;
        }
        return 0.5 * (lambda0 + lambda1);
    }

    template<typename V>
    Vector<V> LineSearcher<V>::findOptimalValueBetween(Vector<V> vLeft, Vector<V> vRight) {
        V lambda_opt = findOptimalRelativeDistance(vLeft, vRight);
        return (1.0 - lambda_opt) * vLeft + lambda_opt * vRight;
    }

    template<typename V>
    V LineSearcher<V>::g(V lambda) {
        assert(lambda >= 0 && lambda <= 1);
        Vector<V> vOut = (1.0 - lambda) * vLeft_ + lambda * vRight_;
        return this->f_->value(vOut);
    }

    template<typename V>
    V LineSearcher<V>::dg(V lambda) {
        Vector<V> v = (1. - lambda) * vLeft_ + lambda * vRight_;
        return this->f_->gradient(v).dot(vRight_ - vLeft_);
    }

    template class LineSearcher<double>;

}
