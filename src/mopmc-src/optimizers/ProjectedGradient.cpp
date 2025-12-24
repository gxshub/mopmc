//
//Created by guoxin on 26/01/24.
//

#include "ProjectedGradient.h"
#include "HalfspacesIntersection.h"
#include "mopmc-src/helper/Printer.h"
#include "lp_lib.h"
#include <iostream>

namespace mopmc::optimization::optimizers {

    template<typename V>
    int ProjectedGradient<V>::minimize(Vector<V> &point,
                                       const std::vector<Vector<V>> &BoundaryPoints,
                                       const std::vector<Vector<V>> &Directions) {
        const uint64_t maxIter = 500;
        const V tol = 1e-9;
        const V feasibilityTol = 1e-8; // Must match ConvexQuery check

        const V beta = 0.5;  // Step size reduction factor

        for (uint64_t t = 0; t < maxIter; ++t) {
            Vector<V> xCurrent = point;
            Vector<V> grad = this->fn->gradient(xCurrent);

            V stepSize = 1.0;
            Vector<V> xProposed = xCurrent;
            bool foundFeasibleStep = false;

            // 1. Backtracking Line Search with Feasibility Guard
            while (stepSize > 1e-12) {
                Vector<V> xG = xCurrent - stepSize * grad;
                xProposed = dykstrasProjection(xG, BoundaryPoints, Directions);

                // Ensure Dykstra actually landed inside ALL halfspaces
                bool isProposedFeasible = true;
                for (size_t i = 0; i < Directions.size(); ++i) {
                    if (Directions[i].dot(xProposed - BoundaryPoints[i]) > feasibilityTol) {
                        isProposedFeasible = false;
                        break;
                    }
                }

                if (isProposedFeasible) {
                    V actualReduction = this->fn->value(xCurrent) - this->fn->value(xProposed);

                    // If xCurrent was already infeasible, any feasible xProposed is an improvement
                    if (actualReduction >= -1e-14) {
                        foundFeasibleStep = true;
                        break;
                    }
                }

                stepSize *= beta;
            }

            // 2. Update point only if we found a valid step
            if (foundFeasibleStep) {
                point = xProposed;
            } else {
                // We couldn't find a strictly feasible better point.
                // We stay at the current point and stop the optimization.
                std::cout << "[Projected Gradient] Warning: Could not find a feasible descent step. Stalling.\n";
                return EXIT_SUCCESS;
            }

            // 3. Convergence Check
            if ((point - xCurrent).template lpNorm<Eigen::Infinity>() < tol) {
                return EXIT_SUCCESS;
            }
        }

        return EXIT_SUCCESS;
    }

    template<typename V>
    Vector<V> ProjectedGradient<V>::dykstrasProjection(const Vector<V> &point,
                                                         const std::vector<Vector<V>> &BoundaryPoints,
                                                         const std::vector<Vector<V>> &Directions) {
        const uint64_t numConstraints = Directions.size();
        if (numConstraints == 0) return point;

        // --- Optimization: Quick Interior Check ---
        bool isFeasible = true;
        for (uint64_t i = 0; i < numConstraints; ++i) {
            if (Directions[i].dot(point - BoundaryPoints[i]) > 1e-13) {
                isFeasible = false;
                break;
            }
        }
        if (isFeasible) return point;

        // --- Standard Dykstra's Algorithm ---
        const uint64_t dim = point.size();
        Vector<V> U = point; // Current projected estimate

        // Residuals: one for each halfspace constraint
        std::vector<Vector<V>> Z(numConstraints, Vector<V>::Zero(dim));

        const uint64_t maxIter = 500; // Usually converges very fast for halfspaces
        const V tolerance = 1e-12;

        for (uint64_t iter = 0; iter < maxIter; ++iter) {
            Vector<V> U_old = U;

            for (uint64_t i = 0; i < numConstraints; ++i) {
                // 1. Add the specific residual for this constraint back to the point
                Vector<V> T = U + Z[i];

                // 2. Project T onto the i-th halfspace
                U = halfspaceProjection(T, BoundaryPoints[i], Directions[i]);

                // 3. Update the residual for this specific constraint
                Z[i] = T - U;
            }

            // Convergence check: total movement in one full cycle
            if ((U - U_old).template lpNorm<Eigen::Infinity>() < tolerance) {
                break;
            }
        }

        return U;
    }


    template<typename V>
    Vector<V> ProjectedGradient<V>::halfspaceProjection(const Vector<V> &point,
                                                          const Vector<V> &boundaryPoint,
                                                          const Vector<V> &direction) {
        V sqNorm = direction.squaredNorm();
        if (sqNorm < 1e-18) return point;

        // Calculate signed distance: <w, x - r>
        V dist = direction.dot(point - boundaryPoint);

        // If dist <= 0, the point is already in the feasible halfspace
        if (dist <= 1e-15) {
            return point;
        }

        // Projection: x - (dist/||w||^2) * w
        return point - (dist / sqNorm) * direction;
    }

    template class ProjectedGradient<double>;
}// namespace mopmc::optimization::optimizers