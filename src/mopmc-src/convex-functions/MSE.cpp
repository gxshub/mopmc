//
// Created by guoxin on 18/12/23.
//

#include "MSE.h"

namespace mopmc::optimization::convex_functions {

    template<typename V>
    MSE<V>::MSE(const Vector<V> &params, const uint64_t &dim) : BaseConvexFunction<V>() {
        if (params.size() != dim) {
            throw std::logic_error("Number of parameters does not equal the dimension.");
        }
        this->parameters = params;
        this->dimension  = dim;
    }

    template<typename V>
    MSE<V>::MSE(const uint64_t &dim) : BaseConvexFunction<V>() {
        this->parameters = Vector<V>::Zero(dim);
        this->dimension  = dim;
    }

    template<typename V>
    V MSE<V>::value(const Vector<V> &x) {
        V y = static_cast<V>(0.);
        for (uint_fast64_t i = 0; i < x.size(); ++i) {
            y += std::pow(x(i) - this->parameters(i), 2);
        }
        return y / this->dimension;
    }

    template<typename V>
    Vector<V> MSE<V>::gradient(const Vector<V> &x) {
        Vector<V> y(x.size());
        for (uint_fast64_t i = 0; i < x.size(); ++i) {
            y(i) = 2 * (x(i) - this->parameters(i));
        }
        return y / this->dimension;
    }

    template<typename V>
    Vector<V> MSE<V>::getGradientVector() {
        int n = this->dimension;
        Vector<V> gv(n);
        for (size_t i=0; i<n; ++i) {
            gv(i) = V(-2 * this->parameters(i));
        }
        return gv;
    }

    template<typename V>
    Matrix<V> MSE<V>::getHessianMatrix() {
        int n = this->dimension;
        Matrix<V> H = 2 * Matrix<V>::Identity(n, n);
        return H;
    }

    template<typename V>
    RMSE<V>::RMSE(const Vector<V> &params, const uint64_t &dim) : BaseConvexFunction<V>() {
        if (params.size() != dim) {
            throw std::logic_error("Number of parameters does not equal the dimension.");
        }
        this->parameters = params;
        this->dimension  = dim;
    }

    template<typename V>
    V RMSE<V>::value(const Vector<V> &x) {
        V y = static_cast<V>(0.);
        for (uint_fast64_t i = 0; i < x.size(); ++i) {
            y += std::pow(x(i) - this->parameters(i), 2);
        }
        return std::sqrt(y / this->dimension);
    }

    template<typename V>
    Vector<V> RMSE<V>::gradient(const Vector<V> &x) {
        V currentVal = this->value(x);
        if (currentVal < 1e-18) return Vector<V>::Zero(x.size());

        Vector<V> grad(x.size());
        for (uint_fast64_t i = 0; i < x.size(); ++i) {
            grad(i) = 2.0 * (x(i) - this->parameters(i));
        }
        grad /= static_cast<V>(this->dimension);

        // Chain Rule: (1 / (2 * sqrt(MSE))) * MSE_gradient
        return grad / (2.0 * currentVal);
    }

    template class MSE<double>;
    template class RMSE<double>;
}// namespace mopmc::optimization::convex_functions