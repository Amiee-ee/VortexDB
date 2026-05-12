#ifndef HNSW_H
#define HNSW_H

#include <vector>
#include <random>
#include <mutex>

namespace hnsw {

using DistT = float;

struct Neighbor {
    int id;
    DistT dist; // note: squared L2 distance for internal ops; caller may take sqrt if needed
};

class HnswIndex {
public:
    HnswIndex(int dim, int maxM = 16, int ef_construction = 200, unsigned seed = 100);

    int size() const;

    // 添加点（接受 std::vector<float>）
    int addPoint(const std::vector<DistT>& vec);

    // 精确暴力检索 baseline（top-k）
    std::vector<Neighbor> bruteKnn(const std::vector<DistT>& query, int k) const;

    // 单层 NSW 搜索，使用 ef 控制 beam 宽度
    std::vector<Neighbor> searchKnn(const std::vector<DistT>& query, int k, int ef) const;

    // 对一组查询计算 recall@k（相对于 bruteKnn）
    float recallAgainstBrute(const std::vector<std::vector<DistT>>& queries, int k, int ef) const;

private:
    int dim_;   //向量维度
    int maxM_;  //每层最大邻居数
    int efConstruction_;    //候选集大小

    // SoA 向量存储，连续布局：data_[id*dim_ + d]
    std::vector<DistT> data_;

    struct Node {
        int level; // 该节点的层数，单层实现时 level 默认为 0
        std::vector<std::vector<int>> links; // links[level] 是该层的邻居列表
    };
    std::vector<Node> nodes_;   //每个节点：层数＋各层邻居列表

    int enterpoint_; // 入口点 id，-1 表示空
    int maxLevel_; // 当前最高层数（单层时为 0）

    mutable std::mutex mtx_;//线程安全锁
    std::mt19937 rng_;
    std::uniform_real_distribution<float> dist01_;

    int randomLevel();

    // distance helpers (返回 squared L2)
    DistT distL2sq_point_vec(int id, const std::vector<DistT>& q) const;
    DistT distL2sq_point_point(int id1, int id2) const;
    DistT distL2sq_vec_vec(const std::vector<DistT>& a, const std::vector<DistT>& b) const;

    // 连接工具（双向、限制 maxM）
    void connectNeighbors(int srcId, const std::vector<int>& neighbors, int level);

    // 启发式邻居选择（HNSW 风格）：给定候选集（已按到 src 的距离升序），选择至多 M 个
    std::vector<int> selectNeighborsHeuristic(const std::vector<int>& candidates, int M, int srcId) const;
};

} // namespace hnsw

#endif // HNSW_H
