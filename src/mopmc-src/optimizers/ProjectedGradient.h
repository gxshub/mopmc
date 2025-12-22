//
// Created by guoxin on 26/01/24.
//

#ifndef MOPMC_PROJECTEDGRADIENT_H
#define MOPMC_PROJECTEDGRADIENT_H

#include "BaseOptimizer.h"
#include "mopmc-src/auxiliary/LineSearch.h"
#include "mopmc-src/convex-functions/BaseConvexFunction.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cassert>
#include <set>
#include <vector>

namespace mopmc::optimization::optimizers {

    template<typename V>
    class ProjectedGradient : public BaseOptimizer<V> {
    public:
        explicit ProjectedGradient() = default;
        explicit ProjectedGradient(mopmc::optimization::convex_functions::BaseConvexFunction<V> *f) : BaseOptimizer<V>(f) {
            this->lineSearcher = mopmc::optimization::optimizers::LineSearcher<V>(f);
        };

        int minimize(Vector<V> &point,
                     const std::vector<Vector<V>> &BoundaryPoints,
                     const std::vector<Vector<V>> &Directions) override;
        mopmc::optimization::optimizers::LineSearcher<V> lineSearcher;

    private:
        Vector<V> dykstrasProjection(const Vector<V> &point,
                                     const std::vector<Vector<V>> &BoundaryPoints,
                                     const std::vector<Vector<V>> &Directions);

        Vector<V> halfspaceProjection(const Vector<V> &point,
                                      const Vector<V> &boundaryPoint,
                                      const Vector<V> &direction);

    };
}// namespace mopmc::optimization::optimizers


#endif//MOPMC_PROJECTEDGRADIENT_H
