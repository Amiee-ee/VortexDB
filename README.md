
# HNSW （单层 NSW -> 多层 HNSW）

本文档记录了在不依赖 hnswlib 的前提下，从头实现 HNSW（先单层 NSW，再逐步加入多层结构）的复现过程、设计决策和验证方法。目标是在 CMake 3.20 + Visual Studio 2022 环境下，使用 C++14 实现并且能通过召回率（recall）验证与 hnswlib 基准对齐。

## 目录
- 概览
- 实现列表（逐步）
- 关键数据结构与布局
- 构建与运行（VS2022 + CMake 3.20）
- 验证与度量（召回率测试）
- 实验建议与调参
- 下一步计划

## 概览
实现包括：
- SoA 向量存储（SIMD 友好）
- 精确暴力检索（`bruteKnn`）作为 Ground Truth
- 单层 NSW 的插入与搜索（`addPoint`、`searchKnn`），使用 beam/ef 控制
- 启发式邻居剪枝（`selectNeighborsHeuristic`）遵循 HNSW 论文思想
- 多层层级分配（论文式指数衰减分布）雏形，支持自顶向下贪心下降与层级插入逻辑

核心实现位于：
- `include/hnsw/hnsw.h`
- `src/hnsw.cpp`

## 实现详述
1) **SoA 向量存储**
   - 使用 `std::vector<float> data_` 连续存放所有向量：点 `id` 的第 `d` 维在 `data_[id * dim + d]`。
   - 好处：便于将来用 SIMD（AVX）批量计算距离，缓存友好。

2) **暴力检索基线 `bruteKnn`**
   - 计算所有点与查询向量的平方 L2 距离，返回精确 Top-K。
   - 用于后续召回率评估（ground truth），避免 sqrt 开销，内部使用 squared distance 比较。

3) **单层 NSW（近似图）**
   - `addPoint`：为新点分配随机层（当前实现使用论文推荐的指数衰减），从入口点自顶向下贪心下降到插入层，然后在每个层使用基于 `efConstruction` 的 best-first 扩展收集候选。
   - `searchKnn`：从入口点贪心下降到层 0，然后在层 0 使用 best-first（candidates/result）并由 `ef` 控制搜索宽度。
   - 使用 `selectNeighborsHeuristic` 对候选集进行启发式剪枝，避免邻居集中在同一方向，近似 hnswlib 的选择策略。

4) **启发式邻居剪枝**
   - 遍历按距离升序的候选列表；对候选 c，如果存在已选 s 使 dist(s,c) < dist(c,src)，则拒绝 c（被遮挡）。
   - 保持最多 `M` 个邻居（`maxM_`）。

5) **多层结构（当前已加入层级分配与入口点更新）**
   - `randomLevel()` 使用 `level = floor(-log(u) * (1/log(M)))` 的方式生成，带上界保护极端值。
   - 插入时：若新节点层级高于当前最大层，插入后更新 `enterpoint_` 和 `maxLevel_`。

## 构建与运行（VS2022 + CMake 3.20）
1. 打开 Visual Studio 2022 -> 打开 CMake 项目（`CMakeLists.txt` 在工程根目录）。
2. 配置 CMake 生成器为 Visual Studio 2022，C++14 标准在 `CMakeLists.txt` 中设置：

   set(CMAKE_CXX_STANDARD 14)
   set(CMAKE_CXX_STANDARD_REQUIRED ON)

3. 在解决方案资源管理器中展开项目，编译并运行测试可执行文件（或新建小的 test 程序验证 `bruteKnn` 与 `searchKnn`）。

示例：编写一个小程序生成随机向量、批量插入，再对若干查询同时运行 `bruteKnn` 与 `searchKnn`，并打印 recall@k 随 ef 变化。

## 验证与度量
- 使用 `bruteKnn` 作为 ground truth，计算 recall@k：
recall = (# of retrieved neighbors ∩ ground_truth) / k
- 提议实验：固定数据集（例如 N=10000, dim=128），挑选 Q=100 随机查询，绘制不同 `ef`（例如 10, 50, 100, 200, 500）下的 recall@1/5/10。
- 目标：在合理的 `ef` 下，单层或多层实现能达到与 hnswlib 相近的 recall 曲线。

## 实验建议与调参
- `maxM_`（邻居数）影响索引连通性与查询速度，常见取值 8、16、32。
- `efConstruction_` 影响构建质量，较大值可提高 recall 但构建更慢。
- `ef`（查询时）直接影响召回与延迟，建议交叉验证选择合适 `ef`。
- 为减少随机波动，使用固定随机种子（`HnswIndex(..., seed)`）。

## 下一步计划（推荐顺序）
1. 完善 neighbor 侧剪枝：当其它节点的邻居数超过 M 时，用启发式剪枝替换以保持每个节点度上界。 
2. 添加单元测试与基准：生成固定随机数据集、绘制 recall 曲线并保存为 CSV 以便比较。  
3. 性能优化：将 `distL2sq_point_vec` 批量化或用 AVX 指令集实现，加速构建与查询。  
4. 并行构建策略（批量插入并行化）并评估锁粒度对性能的影响。

---


