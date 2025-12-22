//
// Created by guoxin on 21/11/23.
//

#ifndef MOPMC_BASECONVEXFUNCTION_H
#define MOPMC_BASECONVEXFUNCTION_H

#include <Eigen/Dense>
#include <optional>
#include <utility>
#include <vector>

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

        virtual V value(const Vector<V> &x) = 0;
        virtual Vector<V> gradient(const Vector<V> &x) = 0;

        V value(const std::vector<V> &x) {
            std::vector<V> z = x;
            Vector<V> z1 = VectorMap<V>(z.data(), z.size());
            return this->value(z1);
        };

        std::vector<V> gradient(const std::vector<V> &x) {
            std::vector<V> z = x;
            Vector<V> z1 = VectorMap<V>(z.data(), z.size());
            Vector<V> z2 = this->gradient(z1);
            return std::vector<V>(z2.data(), z2.data() + z2.size());
        };

        virtual Vector<V> getGradientVector() {
            throw std::logic_error("method returning gradient vector not implemented");
            // or return Vector<V>{};
        }

        virtual Matrix<V> getHessianMatrix() {
            throw std::logic_error("method returning hessian matrix not implemented");
            // or return Matrix<V>{};
        }

        uint64_t dimension{};

    protected:
        Vector<V> parameters;
        Vector<V> gradVector{};
        Matrix<V> hessian{};
        V constant{};
    };
}// namespace mopmc::optimization::convex_functions

#endif//MOPMC_BASECONVEXFUNCTION_H
