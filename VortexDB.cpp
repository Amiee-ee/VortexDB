#include <iostream>
#include <random>
#include "hnsw/hnsw.h"

int main() {
    using namespace hnsw;
    const int dim = 8;
    const int n_points = 1000;
    const int n_query = 5;
    const int k = 5;

    HnswIndex index(dim, /*maxM=*/16, /*efConstruction=*/200, /*seed=*/1234);

    // 生成随机向量并插入
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d01(0.0f, 1.0f);
    for (int i = 0; i < n_points; ++i) {
        std::vector<float> v(dim);
        for (int j = 0; j < dim; ++j) v[j] = d01(rng);
        index.addPoint(v);
    }

    std::cout << "Indexed " << index.size() << " vectors (dim=" << dim << ").\n";

    // 随机查询
    for (int q = 0; q < n_query; ++q) {
        std::vector<float> query(dim);
        for (int j = 0; j < dim; ++j) query[j] = d01(rng);
        auto res = index.searchKnn(query, k, /*ef=*/100);
        std::cout << "Query " << q << " top-" << k << " results:\n";
        for (size_t i = 0; i < res.size(); ++i) {
            std::cout << "  rank " << i << ": id=" << res[i].id << " dist=" << res[i].dist << "\n";
        }
    }

    return 0;
}

