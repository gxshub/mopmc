//
// Created by guoxin on 10/12/23.
//

#include "BaseConvexFunction.h"

namespace mopmc::optimization::convex_functions {

    template<typename V>
    V BaseConvexFunction<V>::value(const std::vector<V> &x) {
        std::vector<V> z = x;
        Vector<V> z1 = VectorMap<V>(z.data(), z.size());
        return this->value(z1);
    }

    template<typename V>
    std::vector<V> BaseConvexFunction<V>::gradient(const std::vector<V> &x) {
        std::vector<V> z = x;
        Vector<V> z1 = VectorMap<V>(z.data(), z.size());
        Vector<V> z2 = this->gradient(z1);
        return std::vector<V>(z2.data(), z2.data() + z2.size());
    }

    template class BaseConvexFunction<double>;
}