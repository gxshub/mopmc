//
// Created by guoxin on 24/11/23.
//

#include "FrankWolfeMethod.h"
#include "mopmc-src/auxiliary/Lincom.h"
#include "mopmc-src/auxiliary/Sorting.h"
#include "mopmc-src/auxiliary/Trigonometry.h"
#include "mopmc-src/convex-functions/MSE.h"
#include <cmath>
#include <iostream>

namespace mopmc::optimization::optimizers {

    template<typename V>
    int FrankWolfeMethod<V>::minimize(Vector<V> &point, const std::vector<Vector<V>> &Vertices) {
        initialize(Vertices);
        const uint64_t maxIter = 1000;
        const V gapTolerance = 1e-8;
        uint64_t t = 0;

        while (t < maxIter) {
            xCurrent = xNew;
            dXCurrent = this->fn->gradient(xCurrent);

            // Correctness: Use Duality Gap for reliable termination
            V gap = computeFWGap(Vertices);
            if (gap < gapTolerance) {
                break;
            }

            switch (this->fwOption) {
                case SIMPLEX_GD:
                    performSimplexGradientDescent(Vertices);
                    break;
                case AWAY_STEP:
                    performForwardOrAwayStepDescent(Vertices);
                    break;
            }

            // Performance: Maintain simplex integrity by re-normalising alpha
            V alphaSum = alpha.sum();
            if (std::abs(alphaSum - 1.0) > 1e-14) {
                alpha /= alphaSum;
            }

            ++t;
        }
        point = xNew;
        return 0;
    }

    template<typename V>
    int FrankWolfeMethod<V>::minimize(Vector<V> &point, const std::vector<Vector<V>> &Vertices, const Vector<V> &pivot) {
        assert(pivot.size() == point.size());

        // Resource Safety: Local instance avoids heap allocation/leaks
        mopmc::optimization::convex_functions::MSE<V> tempFn(pivot, pivot.size());
        auto* originalFn = this->fn;
        this->fn = &tempFn;

        int status = this->minimize(point, Vertices);

        this->fn = originalFn; // Restore previous state
        return status;
    }

    template<typename V>
    V FrankWolfeMethod<V>::computeFWGap(const std::vector<Vector<V>> &Vertices) {
        V minDot = std::numeric_limits<V>::max();
        for (const auto& v : Vertices) {
            V currentDot = dXCurrent.dot(v);
            if (currentDot < minDot) {
                minDot = currentDot;
            }
        }
        return dXCurrent.dot(xCurrent) - minDot;
    }

    template<typename V>
    void FrankWolfeMethod<V>::performSimplexGradientDescent(const std::vector<Vector<V>> &Vertices) {
        Vector<V> dAlpha = Vector<V>::Zero(size);
        for (int64_t i = 0; i < size; ++i) {
            dAlpha(i) += dXCurrent.dot(Vertices[i]);
        }
        auto sortedIndices = mopmc::optimization::auxiliary::Sorting<V>::ascendingArgsort(dAlpha);
        Vector<V> dAlphaTmp(size);
        int64_t offsetIndex, numNullVertices = size - activeVertices.size();
        for (offsetIndex = 0; offsetIndex < size; ++offsetIndex) {
            for (uint64_t i = 0; i < size; ++i) {
                if (i < offsetIndex || activeVertices.count(sortedIndices[i])) {
                    dAlphaTmp(sortedIndices[i]) = dAlpha(sortedIndices[i]) - dAlpha(sortedIndices[offsetIndex]);
                } else {
                    dAlphaTmp(sortedIndices[i]) = static_cast<V>(0.);
                }
            }
            if (dAlphaTmp.sum() <= 0) {
                break;
            }
            if (!activeVertices.count(sortedIndices[offsetIndex])) {
                numNullVertices -= 1;
            }
        }
        if (offsetIndex == 0) {
            dAlpha.setZero();
            xNew = xCurrent; //added
            return;
        }
        const V offset = dAlphaTmp.sum() / (size - numNullVertices);
        for (int64_t i = 0; i < size; ++i) {
            if (i < offsetIndex || activeVertices.count(sortedIndices[i])) {
                dAlphaTmp(sortedIndices[i]) -= offset;
            }
        }
        if (dAlphaTmp.isZero()) {
            return;
        } else {
            dAlpha = dAlphaTmp / dAlphaTmp.template lpNorm<1>();
        }
        /*
        const V offset = dAlpha.sum() / (size - numNullVertices);
        for (int64_t i = 0; i < size; ++i) {
            if (i < offsetIndex || activeVertices.count(sortedIndices[i])) {
                dAlpha(sortedIndices[i]) -= offset;
            } else {
                dAlpha(sortedIndices[i]) = 0.;
            }
        }
         */
        V step = std::numeric_limits<V>::max();
        uint64_t resetIndex = size;
        for (uint64_t vertexIndex = 0; vertexIndex < size; ++vertexIndex) {
            if (dAlpha(vertexIndex) > 0.) {
                if (alpha(vertexIndex) / dAlpha(vertexIndex) < step) {
                    step = alpha(vertexIndex) / dAlpha(vertexIndex);
                    resetIndex = vertexIndex;
                }
            }
        }
        assert(resetIndex != size);
        xNewTmp = xCurrent;
        for (uint64_t i = 0; i < size; ++i) {
            xNewTmp -= (step * dAlpha(i)) * Vertices[i];
        }
        V gamma = static_cast<V>(1.0);
        if (this->fn->value(xCurrent) >= this->fn->value(xNewTmp)) {
            xNew = xNewTmp;
            activeVertices.erase(resetIndex);
        } else {
            gamma = this->lineSearcher.findOptimalRelativeDistance(xCurrent, xNewTmp, 1.0);
            xNew = (static_cast<V>(1.) - gamma) * xCurrent + gamma * xNewTmp;
        }
        alpha -= (gamma * step) * dAlpha;
        for (uint64_t i = 0; i < size; ++i) {
            if (dAlpha(i) < 0. && !activeVertices.count(i)) {
                activeVertices.insert(i);
            }
        }
        //rescale alpha to reduce rounding error
        if (alpha.sum() < 1.0) {
            alpha /= alpha.sum();
        }
    }

    template<typename V>
    void FrankWolfeMethod<V>::performForwardOrAwayStepDescent(const std::vector<Vector<V>> &Vertices) {
        V gamma, gammaMax, epsFwd, epsAwy;
        uint64_t fwdInd{}, awyInd{};
        Vector<V> fwdVec, awyVec;
        bool isFwd{};
        checkForwardStep(Vertices, fwdInd, fwdVec, epsFwd);
        checkAwayStep(Vertices, awyInd, awyVec, epsAwy);
        forwardOrAwayStepUpdate(fwdInd, fwdVec, awyInd, awyVec, gamma, gammaMax, isFwd);
    }

    template<typename V>
    void FrankWolfeMethod<V>::checkAwayStep(const std::vector<Vector<V>> &Vertices, uint64_t &awyInd, Vector<V> &awyVec, V &awyEps) {
        awyInd = 0;
        V inc = std::numeric_limits<V>::min();
        for (auto j: this->activeVertices) {
            if (Vertices[j].dot(dXCurrent) > inc) {
                inc = Vertices[j].dot(dXCurrent);
                awyInd = j;
            }
        }
        awyVec = xCurrent - Vertices[awyInd];
        awyEps = static_cast<V>(-1.) * dXCurrent.dot(xCurrent - Vertices[awyInd]);
    }

    template<typename V>
    void FrankWolfeMethod<V>::checkForwardStep(const std::vector<Vector<V>> &Vertices, uint64_t &fwdInd, Vector<V> &fwdVec, V &fwdEps) {
        fwdInd = 0;
        V dec = std::numeric_limits<V>::max();
        for (uint_fast64_t i = 0; i < Vertices.size(); ++i) {
            if (Vertices[i].dot(dXCurrent) < dec) {
                dec = Vertices[i].dot(dXCurrent);
                fwdInd = i;
            }
        }
        fwdVec = (Vertices[fwdInd] - xCurrent);
        fwdEps = static_cast<V>(-1.) * dXCurrent.dot(Vertices[fwdInd] - xCurrent);
    }

    template<typename V>
    void FrankWolfeMethod<V>::forwardOrAwayStepUpdate(uint64_t &fwdInd, Vector<V> &fwdVec,
                                                        uint64_t &awyInd, Vector<V> &awyVec,
                                                        V &gamma, V &gammaMax, bool &isFwd) {
        if (static_cast<V>(-1.) * dXCurrent.dot(fwdVec - awyVec) >= 0.) {
            isFwd = true;
            xNewTmp = xCurrent + fwdVec;
            gammaMax = static_cast<V>(1.);
        } else {
            isFwd = false;
            xNewTmp = xCurrent + awyVec;
            gammaMax = this->alpha(awyInd) / (static_cast<V>(1.) - this->alpha(awyInd));
        }

        gamma = this->lineSearcher.findOptimalRelativeDistance(xCurrent, xNewTmp, gammaMax);

        if (isFwd) {
            if (gamma == gammaMax) {
                this->activeVertices.clear();
                this->activeVertices.insert(fwdInd);
            } else {
                this->activeVertices.insert(fwdInd);
            }

            for (uint_fast64_t l = 0; l < this->size; ++l) {
                if (l != fwdInd) {
                    this->alpha(l) = (static_cast<V>(1.) - gamma) * this->alpha(l);
                }
            }
            this->alpha(fwdInd) = (static_cast<V>(1.) - gamma) * this->alpha(fwdInd) + gamma;
        } else {
            if (gamma == gammaMax) {
                this->activeVertices.erase(awyInd);
            }
            for (uint_fast64_t l = 0; l < this->size; ++l) {
                if (l != awyInd) {
                    this->alpha(l) = (static_cast<V>(1.) + gamma) * this->alpha(l);
                }
            }
            this->alpha(awyInd) = (static_cast<V>(1.) + gamma) * this->alpha(awyInd) - gamma;
        }
        xNew = (static_cast<V>(1.) - gamma) * xCurrent + gamma * xNewTmp;
    }

    template<typename V>
    void FrankWolfeMethod<V>::initialize(const std::vector<Vector<V>> &Vertices) {
        if (Vertices.empty())
            throw std::runtime_error("The set of vertices cannot be empty");
        const auto sizePrv = size;
        size = Vertices.size();
        dimension = Vertices[0].size();
        xCurrent.resize(dimension);
        xNew.resize(dimension);
        xNewTmp.resize(dimension);
        alpha.conservativeResize(size);
        for (uint64_t i = sizePrv; i < size; ++i) {
            alpha(i) = static_cast<V>(0.);
        }
        if (sizePrv == 0) {
            alpha(0) = static_cast<V>(1.);
            activeVertices.insert(0);
        }
        xNew = mopmc::optimization::auxiliary::LinearCombination<V>::combine(Vertices, alpha);
    }

    template class FrankWolfeMethod<double>;
}// namespace mopmc::optimization::optimizers
