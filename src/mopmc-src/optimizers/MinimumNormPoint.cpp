//
// Created by guoxin on 30/03/24.
//

#include "MinimumNormPoint.h"
#include "MaximumMarginSeparationHyperplane.h"
#include "mopmc-src/auxiliary/Lincom.h"
#include "mopmc-src/auxiliary/Sorting.h"
#include "mopmc-src/auxiliary/Trigonometry.h"
#include "mopmc-src/convex-functions/MSE.h"
#include <cmath>
#include <iostream>

namespace mopmc::optimization::optimizers {

    template<typename V>
    int MinimumNormPoint<V>::optimizeSeparationDirection(Vector<V> &sepDirection,
                                                           Vector<V> &optimum,
                                                           V &margin,
                                                           const std::vector<Vector<V>> &Vertices,
                                                           const Vector<V> &pivot) {
        assert(pivot.size() == optimum.size());
        V eps = static_cast<V>(1e-8);

        // Use a local object to prevent memory leaks
        mopmc::optimization::convex_functions::MSE<V> localFn(pivot, pivot.size());
        auto* originalFn = this->fn;
        this->fn = &localFn;
        this->lineSearcher = mopmc::optimization::optimizers::LineSearcher<V>(this->fn);

        initialize(Vertices);

        if (Vertices.size() == 1) {
            optimum = Vertices[0];
            Vector<V> diff = pivot - Vertices[0];
            V norm = diff.template lpNorm<1>();
            sepDirection = (norm > 0) ? diff / norm : diff; // Added zero-check
            this->fn = originalFn;
            return EXIT_SUCCESS;
        }

        const uint64_t maxIter0 = 1000;
        const uint64_t maxIter1 = 500;
        uint64_t t = 0;

        // Stage 1: Simplex Gradient Descent
        while (t < maxIter0) {
            xCurrent = xNew;
            dXCurrent = this->fn->gradient(xCurrent);
            performSimplexGradientDescent(Vertices);

            if (std::abs(this->fn->value(xCurrent) - this->fn->value(xNew)) < 1e-13) break;
            t++;
        }

        // Stage 2: Max Margin refinement
        bool hasFoundMaxMarginSepHp = false;
        uint64_t t1 = 0;
        while (t1 < maxIter1) {
            xCurrent = xNew;
            auto pair = getMaximumMarginPoint(Vertices, pivot - xCurrent, pivot);

            if (pair.second > eps) {
                const int64_t idx = pair.first;
                V gamma = this->lineSearcher.findOptimalRelativeDistance(xCurrent, Vertices[idx], 1.0);

                xNew = (static_cast<V>(1.0) - gamma) * xCurrent + gamma * Vertices[idx];
                this->alpha *= (static_cast<V>(1.0) - gamma);
                this->alpha(idx) += gamma;
                //this->activeVertices.insert(idx); // added
            } else {
                hasFoundMaxMarginSepHp = true;
                break;
            }
            t1++;
        }

        sepDirection = pivot - xNew;
        optimum = xNew;
        this->fn = originalFn; // Restore original pointer

        return hasFoundMaxMarginSepHp ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    template<typename V>
    std::pair<int64_t, V> MinimumNormPoint<V>::getMaximumMarginPoint(const std::vector<Vector<V>> &Vertices,
                                                                       const Vector<V> &direction,
                                                                       const Vector<V> &point){
        const V delta = 1e-12;
        int64_t idx = -1;
        V margin = 0;
        for (int64_t i = 0; i < Vertices.size(); ++i) {
            if (Vertices[i].dot(direction) - point.dot(direction) > margin) {

                idx = i;
                margin = Vertices[i].dot(direction) - point.dot(direction);
            }
        }
        return {idx, margin};
    };

    template<typename V>
    void MinimumNormPoint<V>::initialize(const std::vector<Vector<V>> &Vertices) {
        if (Vertices.empty())
            throw std::runtime_error("The set of vertices cannot be empty");
        //initial size is 0
        const auto prvSize = size;
        //update size
        size = Vertices.size();
        dimension = Vertices[0].size();
        if (xCurrent.size() != dimension) {
            xCurrent.resize(dimension);
            xNew.resize(dimension);
            xNewTmp.resize(dimension);
        }
        alpha.conservativeResize(size);
        for (uint64_t i = prvSize; i < size; ++i) {
            alpha(i) = static_cast<V>(0.);
        }
        if (prvSize == 0) {
            alpha(0) = static_cast<V>(1.);
            activeVertices.insert(0);
        }
        xNew = mopmc::optimization::auxiliary::LinearCombination<V>::combine(Vertices, alpha);
    }

    template<typename V>
    void MinimumNormPoint<V>::performSimplexGradientDescent(const std::vector<Vector<V>> &Vertices) {
        const V epsilon = 1e-12;

        // 1. Performance Optimization: Use a boolean mask for O(1) active set lookups
        // This replaces the O(log N) std::set::count calls inside the nested loops.
        std::vector<bool> isActive(size, false);
        for (uint64_t idx : activeVertices) {
            if (idx < size) isActive[idx] = true;
        }

        Vector<V> dAlpha = Vector<V>::Zero(size);
        for (int64_t i = 0; i < size; ++i) {
            dAlpha(i) = dXCurrent.dot(Vertices[i]); //
        }

        auto sortedIndices = mopmc::optimization::auxiliary::Sorting<V>::ascendingArgsort(dAlpha);
        Vector<V> dAlphaTmp(size);
        int64_t offsetIndex;
        int64_t numActiveAndBelow = 0;
        int64_t currentNumNull = size - activeVertices.size();

        // 2. Optimized Loop Logic: Identify the projection offset
        for (offsetIndex = 0; offsetIndex < size; ++offsetIndex) {
            uint64_t pivotIdx = sortedIndices[offsetIndex];
            V pivotVal = dAlpha(pivotIdx);

            V currentSum = 0;
            for (uint64_t i = 0; i < size; ++i) {
                uint64_t idx = sortedIndices[i];
                // Use the O(1) mask here
                if (i < offsetIndex || isActive[idx]) {
                    dAlphaTmp(idx) = dAlpha(idx) - pivotVal;
                    currentSum += dAlphaTmp(idx);
                } else {
                    dAlphaTmp(idx) = 0.0;
                }
            }

            if (currentSum <= 0) break;

            if (!isActive[pivotIdx]) {
                currentNumNull -= 1;
            }
        }

        // 3. Correctness: Handle the "Stall" condition
        // If offsetIndex is 0, no direction improves the objective within the simplex.
        if (offsetIndex == 0) {
            dAlpha.setZero();
            xNew = xCurrent;
            return;
        }

        const V offset = dAlphaTmp.sum() / static_cast<V>(size - currentNumNull);
        for (int64_t i = 0; i < size; ++i) {
            uint64_t idx = sortedIndices[i];
            if (i < offsetIndex || isActive[idx]) {
                dAlphaTmp(idx) -= offset;
            }
        }

        V dAlphaTmpNorm = dAlphaTmp.template lpNorm<1>();
        if (dAlphaTmpNorm < epsilon) {
            return;
        } else {
            dAlpha = dAlphaTmp / dAlphaTmpNorm;
        }

        // 4. Step Size Calculation
        V step = std::numeric_limits<V>::max();
        uint64_t resetIndex = size;
        for (uint64_t i = 0; i < size; ++i) {
            if (dAlpha(i) > 0.0) {
                V currentStep = alpha(i) / dAlpha(i);
                if (currentStep < step) {
                    step = currentStep;
                    resetIndex = i;
                }
            }
        }

        if (resetIndex == size) return;

        xNewTmp = xCurrent;
        for (uint64_t i = 0; i < size; ++i) {
            if (std::abs(dAlpha(i)) > 1e-18) {
                xNewTmp -= (step * dAlpha(i)) * Vertices[i];
            }
        }

        V gamma = 1.0;
        if (this->fn->value(xCurrent) >= this->fn->value(xNewTmp)) {
            xNew = xNewTmp;
            activeVertices.erase(resetIndex); // Vertex hit the boundary
        } else {
            gamma = this->lineSearcher.findOptimalRelativeDistance(xCurrent, xNewTmp, 1.0);
            xNew = (1.0 - gamma) * xCurrent + gamma * xNewTmp;
        }

        // Update weights and synchronize the active set
        alpha -= (gamma * step) * dAlpha;
        for (uint64_t i = 0; i < size; ++i) {
            if (dAlpha(i) < -1e-15 && !isActive[i]) {
                activeVertices.insert(i);
            }
        }

        // 5. Stability: Robust Simplex Normalization
        // Catch drift in both directions (sum > 1.0 or sum < 1.0)
        V aSum = alpha.sum();
        if (std::abs(aSum - 1.0) > 1e-14) {
            alpha /= aSum;
        }
    }

    template class MinimumNormPoint<double>;
}// namespace mopmc::optimization::optimizers
