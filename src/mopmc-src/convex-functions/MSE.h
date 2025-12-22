//
// Created by guoxin on 18/12/23.
//

#ifndef MOPMC_MSE_H
#define MOPMC_MSE_H

#include "BaseConvexFunction.h"

namespace mopmc::optimization::convex_functions {

    template<typename V>
    class MSE : public BaseConvexFunction<V> {
    public:
        explicit MSE(const uint64_t &dim);
        explicit MSE(const Vector<V> &params, const uint64_t &dim);

        V value(const Vector<V> &x) override;
        Vector<V> gradient(const Vector<V> &x) override;
        Vector<V> getGradientVector() override;
        Matrix<V> getHessianMatrix() override;

    };

    template<typename V>
    class RMSE : public BaseConvexFunction<V> {
    public:
        explicit RMSE(const Vector<V> &params, const uint64_t &dim);
        V value(const Vector<V> &x) override;
        Vector<V> gradient(const Vector<V> &x) override;
    };
}// namespace mopmc::optimization::convex_functions


#endif//MOPMC_MSE_H
