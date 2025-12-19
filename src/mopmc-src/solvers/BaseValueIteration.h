//
// Created by guoxin on 12/12/23.
//

#ifndef MOPMC_BASEVALUEITERATION_H
#define MOPMC_BASEVALUEITERATION_H

#include <vector>
#include <Eigen/Dense>

namespace mopmc::value_iteration {

    template<typename V>
    using Vector = Eigen::Matrix<V, Eigen::Dynamic, 1>;

    template<typename V>
    class BaseVIHandler {
    public:
        BaseVIHandler() = default;
        virtual ~BaseVIHandler() = default;

        virtual int initialize() { return 0; }
        virtual int exit() { return 0; }

        virtual int valueIteration(const std::vector<V>& w) { return 0; }

        [[nodiscard]] virtual const std::vector<V>& getResults() const = 0;
        [[nodiscard]] virtual const std::vector<int>& getScheduler() const = 0;

        virtual int valueIteration(const Vector<V>& w) {
            std::vector<V> w1(w.data(), w.data() + w.size());
            return valueIteration(w1);
        }

        Eigen::Map<const Vector<V>> getEigenVecResults() const {
            const auto& r = getResults();
            return Eigen::Map<const Vector<V>>(r.data(), r.size());
        }
    };

}

#endif //MOPMC_BASEVALUEITERATION_H
