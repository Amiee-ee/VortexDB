#include "hnsw/hnsw.h"
#include <queue>
#include <cmath>
#include <algorithm>
#include <limits>
#include <unordered_set>
#include <stdexcept>

namespace hnsw {

HnswIndex::HnswIndex(int dim, int maxM, int ef_construction, unsigned seed)
    : dim_(dim), maxM_(maxM), efConstruction_(ef_construction),
      enterpoint_(-1), maxLevel_(0), rng_(seed), dist01_(0.0f, 1.0f)
{
    if (dim_ <= 0) throw std::invalid_argument("dim must be positive");
}

int HnswIndex::size() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return static_cast<int>(nodes_.size());
}

int HnswIndex::randomLevel() {
    /*int level = 0;
    while (dist01_(rng_) < 0.5f) ++level;*/
    // 使用指数分布： level = floor(-log(u) * (1 / log(M)))
    if (maxM_ <= 1) return 0;
    float u = dist01_(rng_);
    if (u <= 0.0f) u = std::numeric_limits<float>::min();
    double mult = 1.0 / std::log(static_cast<double>(maxM_));
    int level = static_cast<int>(std::floor(-std::log(static_cast<double>(u)) * mult));
    if (level < 0) level = 0;
    const int MAX_LEVEL = 32; // 安全上界，防止极端情况
    if (level > MAX_LEVEL) level = MAX_LEVEL;
    return level;
}

hnsw::DistT HnswIndex::distL2sq_vec_vec(const std::vector<DistT>& a, const std::vector<DistT>& b) const {
    DistT s = 0;
    for (int i = 0; i < dim_; ++i) {
        DistT d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

hnsw::DistT HnswIndex::distL2sq_point_vec(int id, const std::vector<DistT>& q) const {
    const DistT* p = &data_[static_cast<size_t>(id) * dim_];
    DistT s = 0;
    for (int i = 0; i < dim_; ++i) {
        DistT d = p[i] - q[i];
        s += d * d;
    }
    return s;
}

hnsw::DistT HnswIndex::distL2sq_point_point(int id1, int id2) const {
    const DistT* p1 = &data_[static_cast<size_t>(id1) * dim_];
    const DistT* p2 = &data_[static_cast<size_t>(id2) * dim_];
    DistT s = 0;
    for (int i = 0; i < dim_; ++i) {
        DistT d = p1[i] - p2[i];
        s += d * d;
    }
    return s;
}

int HnswIndex::addPoint(const std::vector<DistT>& vec) {
    if (static_cast<int>(vec.size()) != dim_) throw std::runtime_error("Vector dimension mismatch");
    std::lock_guard<std::mutex> lock(mtx_);

    int curId = static_cast<int>(nodes_.size());

    // append data
    data_.insert(data_.end(), vec.begin(), vec.end());

    // create node
    Node node;
    node.level = randomLevel();
    node.links.clear();
    node.links.resize(node.level + 1); // 单层或多层准备
    nodes_.push_back(std::move(node));

    // first element
    if (enterpoint_ == -1) {
        enterpoint_ = curId;
        maxLevel_ = nodes_[curId].level;
        return curId;
    }

    // --- 简化的单层/多层下降：先从当前最大层贪心下降到 insert 层（保守实现） ---
    int ep = enterpoint_;
    for (int level = maxLevel_; level > nodes_[curId].level; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (level >= static_cast<int>(nodes_[ep].links.size())) break;
            for (int nb : nodes_[ep].links[level]) {
                DistT distEp = distL2sq_point_vec(ep, vec);
                DistT distNb = distL2sq_point_vec(nb, vec);
                if (distNb < distEp) {
                    ep = nb;
                    changed = true;
                }
            }
        }
    }

    // 对于每一层（从 insert 层向下到 0），做基于 efConstruction 的局部搜索得到候选集并建立连接
    for (int level = std::min(nodes_[curId].level, maxLevel_); level >= 0; --level) {
        // best-first 搜索以收集 efConstruction 个候选（按到新点的距离）
        using PQItem = std::pair<DistT,int>;
        auto cmpMax = [](const PQItem& a, const PQItem& b){ return a.first < b.first; }; // max-heap
        std::priority_queue<PQItem, std::vector<PQItem>, decltype(cmpMax)> candidates(cmpMax);
        std::unordered_set<int> visited;

        DistT distEp = distL2sq_point_vec(ep, vec);
        candidates.push({distEp, ep});
        visited.insert(ep);

        // simple expansion until candidates.size >= efConstruction or exhausted
        while (!candidates.empty() && static_cast<int>(visited.size()) < efConstruction_) {
            auto top = candidates.top(); candidates.pop();
            int cur = top.second;
            if (level >= static_cast<int>(nodes_[cur].links.size())) continue;
            for (int nb : nodes_[cur].links[level]) {
                if (visited.insert(nb).second) {
                    DistT d = distL2sq_point_vec(nb, vec);
                    candidates.push({d, nb});
                }
            }
        }

        // extract candidate ids and sort by distance ascending
        std::vector<int> candIds;
        candIds.reserve(candidates.size());
        while (!candidates.empty()) {
            candIds.push_back(candidates.top().second);
            candidates.pop();
        }
        // they were popped in arbitrary order; ensure sorted ascending by distance
        std::sort(candIds.begin(), candIds.end(), [&](int a, int b) {
            return distL2sq_point_vec(a, vec) < distL2sq_point_vec(b, vec);
        });

        // apply heuristic选择邻居
        std::vector<int> selected = selectNeighborsHeuristic(candIds, maxM_, curId);

        // 双向连接
        connectNeighbors(curId, selected, level);
    }

    // 更新入口点/最大层（若有更高层）
    if (nodes_[curId].level > maxLevel_) {
        enterpoint_ = curId;
        maxLevel_ = nodes_[curId].level;
    }

    return curId;
}

void HnswIndex::connectNeighbors(int srcId, const std::vector<int>& neighbors, int level) {
    Node& src = nodes_[srcId];
    if (static_cast<int>(src.links.size()) <= level) src.links.resize(level + 1);
    auto& linkList = src.links[level];
    for (int nid : neighbors) {
        if (std::find(linkList.begin(), linkList.end(), nid) == linkList.end()) {
            linkList.push_back(nid);
            if (static_cast<int>(linkList.size()) > maxM_) linkList.resize(maxM_);
        }
        Node& other = nodes_[nid];
        if (static_cast<int>(other.links.size()) <= level) other.links.resize(level + 1);
        auto& otherLinks = other.links[level];
        if (std::find(otherLinks.begin(), otherLinks.end(), srcId) == otherLinks.end()) {
            otherLinks.push_back(srcId);
            if (static_cast<int>(otherLinks.size()) > maxM_) otherLinks.resize(maxM_);
        }
    }
}

std::vector<int> HnswIndex::selectNeighborsHeuristic(const std::vector<int>& candidates, int M, int srcId) const {
    std::vector<int> selected;
    selected.reserve(std::min<int>(M, static_cast<int>(candidates.size())));

    for (int cand : candidates) {
        if (static_cast<int>(selected.size()) >= M) break;
        bool good = true;
        DistT dist_c_src = distL2sq_point_point(cand, srcId);
        for (int s : selected) {
            DistT dist_s_c = distL2sq_point_point(s, cand);
            if (dist_s_c < dist_c_src) {
                good = false; // cand 被已有 selected 遮挡
                break;
            }
        }
        if (good) selected.push_back(cand);
    }
    return selected;
}

std::vector<Neighbor> HnswIndex::bruteKnn(const std::vector<DistT>& query, int k) const {
    if (static_cast<int>(query.size()) != dim_) throw std::runtime_error("Query dimension mismatch");
    std::lock_guard<std::mutex> lock(mtx_);
    using PQItem = std::pair<DistT,int>;
    auto cmp = [](const PQItem& a, const PQItem& b){ return a.first < b.first; }; // max-heap
    std::priority_queue<PQItem, std::vector<PQItem>, decltype(cmp)> pq(cmp);

    for (int id = 0; id < static_cast<int>(nodes_.size()); ++id) {
        DistT d = distL2sq_point_vec(id, query);
        if (static_cast<int>(pq.size()) < k) {
            pq.push({d, id});
        } else if (d < pq.top().first) {
            pq.pop();
            pq.push({d, id});
        }
    }
    std::vector<Neighbor> out;
    while (!pq.empty()) {
        out.push_back({ pq.top().second, pq.top().first });
        pq.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<Neighbor> HnswIndex::searchKnn(const std::vector<DistT>& query, int k, int ef) const {
    if (static_cast<int>(query.size()) != dim_) throw std::runtime_error("Query dimension mismatch");
    std::lock_guard<std::mutex> lock(mtx_);
    if (enterpoint_ == -1) return {};

    // 从入口点贪心下降到层 0（如果多层存在）
    int ep = enterpoint_;
    for (int level = maxLevel_; level > 0; --level) {
        bool changed = true;
        while (changed) {
            changed = false;
            if (level >= static_cast<int>(nodes_[ep].links.size())) break;
            for (int nb : nodes_[ep].links[level]) {
                DistT distEp = distL2sq_point_vec(ep, query);
                DistT distNb = distL2sq_point_vec(nb, query);
                if (distNb < distEp) {
                    ep = nb;
                    changed = true;
                }
            }
        }
    }

    // 层 0 的 beam / ef 搜索
    using PQItem = std::pair<DistT,int>;
    auto cmpMax = [](const PQItem& a, const PQItem& b){ return a.first < b.first; }; // max-heap
    auto cmpMin = [](const PQItem& a, const PQItem& b){ return a.first > b.first; }; // min-heap

    std::priority_queue<PQItem, std::vector<PQItem>, decltype(cmpMax)> candidates(cmpMax);
    std::priority_queue<PQItem, std::vector<PQItem>, decltype(cmpMin)> result(cmpMin);
    std::unordered_set<int> visited;

    DistT distEp = distL2sq_point_vec(ep, query);
    candidates.push({distEp, ep});
    result.push({distEp, ep});
    visited.insert(ep);

    while (!candidates.empty()) {
        auto cur = candidates.top();
        DistT curDist = cur.first;
        int curId = cur.second;
        candidates.pop();

        DistT worst = result.top().first;
        if (curDist > worst && static_cast<int>(result.size()) >= ef) break;

        if (!nodes_[curId].links.empty()) {
            for (int nb : nodes_[curId].links[0]) {
                if (visited.insert(nb).second) {
                    DistT d = distL2sq_point_vec(nb, query);
                    if (static_cast<int>(result.size()) < ef || d < result.top().first) {
                        result.push({d, nb});
                        candidates.push({d, nb});
                        if (static_cast<int>(result.size()) > ef) result.pop();
                    }
                }
            }
        }
    }

    // 输出 top-k（按距离升序），注意 result 存储的是 squared distance
    std::vector<Neighbor> out;
    while (!result.empty()) {
        out.push_back({ result.top().second, result.top().first });
        result.pop();
    }
    std::reverse(out.begin(), out.end());
    if (static_cast<int>(out.size()) > k) out.resize(k);
    return out;
}

float HnswIndex::recallAgainstBrute(const std::vector<std::vector<DistT>>& queries, int k, int ef) const {
    int qn = static_cast<int>(queries.size());
    if (qn == 0) return 0.0f;
    int totalHits = 0;
    for (const auto& q : queries) {
        auto gt = bruteKnn(q, k);
        auto res = searchKnn(q, k, ef);
        std::unordered_set<int> gtIds;
        for (auto &n : gt) gtIds.insert(n.id);
        int hits = 0;
        for (auto &n : res) if (gtIds.count(n.id)) ++hits;
        totalHits += hits;
    }
    return static_cast<float>(totalHits) / (qn * k);
}

} // namespace hnsw
