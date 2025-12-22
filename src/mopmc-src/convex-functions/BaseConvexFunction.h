//
// Created by guoxin on 21/11/23.
//

#ifndef MOPMC_BASECONVEXFUNCTION_H
#define MOPMC_BASECONVEXFUNCTION_H

#include <Eigen/Dense>
#include <utility>

namespace mopmc::optimization::convex_functions {

    template<typename V>
    using Vector = Eigen::Matrix<V, Eigen::Dynamic, 1>;
    template<typename V>
    using VectorMap = Eigen::Map<Eigen::Matrix<V, Eigen::Dynamic, 1>>;
    template<typename V>
    using Matrix = Eigen::Matrix<V, Eigen::Dynamic, Eigen::Dynamic>;

    template<typename V>
    class BaseConvexFunction {
    public:
        explicit BaseConvexFunction() = default;
        virtual ~BaseConvexFunction() = default;
        explicit BaseConvexFunction(const Vector<V> &params) : parameters(params), dimension(params.size()) {}
        explicit BaseConvexFunction(const uint64_t dim) : dimension(dim){
            parameters = Vector<V>::Zero(dim);
        }

        virtual V value(const Vector<V> &x) = 0;
        virtual Vector<V> gradient(const Vector<V> &x) = 0;

        V value(const std::vector<V> &x);
        std::vector<V> gradient(const std::vector<V> &x);

        virtual Vector<V> gradientVector() {
            throw std::logic_error("method returning gradient vector not implemented");
            // or return Vector<V>{};
        }

        virtual Matrix<V> hessianMatrix() {
            throw std::logic_error("method returning hessian matrix not implemented");
            // or return Matrix<V>{};
        }

        uint64_t dimension{};
        Vector<V> parameters{};
    };
}// namespace mopmc::optimization::convex_functions

#endif//MOPMC_BASECONVEXFUNCTION_H
