//
// Created by guoxin on 22/12/25.
//

#ifndef MOPMC_QUADRATICFROMJSON_H
#define MOPMC_QUADRATICFROMJSON_H

#include <json.hpp>
#include <fstream>
#include <iostream>
#include "../convex-functions/Quadratic.h"

using json = nlohmann::json;
using namespace mopmc::optimization::convex_functions;

namespace mopmc::helper {

    template<typename V>
    std::unique_ptr<BaseConvexFunction<V>> createQuadraticFromJson(const std::string &filePath) {
        std::ifstream file(filePath);


        if (!file.is_open()) {
            std::cerr << "Error: Cannot open file " << filePath << "\n";
            return nullptr;
        }

        if (file.peek() == std::ifstream::traits_type::eof()) {
            std::cerr << "Error: File is empty " << filePath << "\n";
            return nullptr;
        }

        json j;
        file >> j;

        // 1. Extract Constant
        V constant = j.at("constant").get<V>();

        // 2. Extract Gradient Vector
        std::vector<V> gradStdVec = j.at("gradVector").get<std::vector<V>>();
        Vector<V> gradVector = Eigen::Map<Vector<V>>(gradStdVec.data(), gradStdVec.size());

        // 3. Extract Hessian Matrix
        std::vector<std::vector<V>> hessianStdVec = j.at("hessian").get<std::vector<std::vector<V>>>();
        size_t rows = hessianStdVec.size();
        size_t cols = (rows > 0) ? hessianStdVec[0].size() : 0;

        Matrix<V> hessian(rows, cols);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j_idx = 0; j_idx < cols; ++j_idx) {
                hessian(i, j_idx) = hessianStdVec[i][j_idx];
            }
        }

        // 4. Return the Quadratic object
        return std::make_unique<Quadratic<V>>(gradVector, hessian, constant);
    }
}
#endif //MOPMC_QUADRATICFROMJSON_H
