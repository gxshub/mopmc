//
// Created by guoxin on 22/12/25.
//

#ifndef MOPMC_QUADRATIC_H
#define MOPMC_QUADRATIC_H

#include "BaseConvexFunction.h"

namespace mopmc::optimization::convex_functions {

    template<typename V>
    class Quadratic : public BaseConvexFunction<V> {
    public:
        explicit Quadratic(const Vector<V> &gradVec, const Matrix<V> &hessian);
        explicit Quadratic(const Vector<V> &gradVec, const Matrix<V> &hessian, V constant);

        V value(const Vector<V> &x) override;
        Vector<V> gradient(const Vector<V> &x) override;

    };
}


#endif //MOPMC_QUADRATIC_H
