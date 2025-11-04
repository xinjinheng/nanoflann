#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "include/nanoflann.hpp"

namespace py = pybind11;

// 定义一个适配器类，用于将NumPy数组转换为nanoflann可以使用的格式
template <typename T>
struct NumpyArrayAdaptor {
    const py::array_t<T, py::array::c_style | py::array::forcecast> &array;
    
    NumpyArrayAdaptor(const py::array_t<T, py::array::c_style | py::array::forcecast> &a) : array(a) {
        if (array.ndim() != 2) {
            throw std::runtime_error("Array must be 2-dimensional");
        }
    }
    
    // 返回数据点的数量
    inline size_t kdtree_get_point_count() const {
        return array.shape(0);
    }
    
    // 返回第idx个数据点的第dim个分量
    inline T kdtree_get_pt(const size_t idx, const size_t dim) const {
        return array.at(idx, dim);
    }
    
    // 可选的边界框计算
    template <class BBOX>
    bool kdtree_get_bbox(BBOX &bb) const {
        return false; // 让nanoflann自己计算边界框
    }
};

// 定义KDTree类模板
template <typename T, typename DistanceMetric>
class KDTree {
public:
    using IndexType = nanoflann::KDTreeSingleIndexAdaptor<
        DistanceMetric,
        NumpyArrayAdaptor<T>,
        -1, // 动态维度
        size_t
    >;
    
    KDTree(py::array_t<T, py::array::c_style | py::array::forcecast> &array, size_t leaf_max_size = 10, size_t n_thread_build = 1) :
        adaptor(array),
        index(array.shape(1), adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(leaf_max_size))
    {
        index.params.n_thread_build = n_thread_build;
        index.buildIndex();
    }
    
    // 使用自动调优参数的构造函数
    KDTree(py::array_t<T, py::array::c_style | py::array::forcecast> &array, bool autotune, size_t leaf_max_size_hint = 10, size_t n_thread_build_hint = 0) :
        adaptor(array)
    {
        if (autotune) {
            // 使用自动调优参数
            nanoflann::KDTreeSingleIndexAdaptorParams params = 
                nanoflann::autotune_index_params(adaptor, array.shape(1), leaf_max_size_hint, n_thread_build_hint);
            index = IndexType(array.shape(1), adaptor, params);
        } else {
            // 使用手动指定参数
            index = IndexType(array.shape(1), adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(leaf_max_size_hint));
            index.params.n_thread_build = n_thread_build_hint;
        }
        index.buildIndex();
    }
    
    // KNN搜索
    py::tuple knn_search(py::array_t<T, py::array::c_style | py::array::forcecast> &query, size_t k, float eps = 0.0) {
        if (query.ndim() != 2) {
            throw std::runtime_error("Query array must be 2-dimensional");
        }
        
        size_t n_queries = query.shape(0);
        size_t dim = query.shape(1);
        
        if (dim != index.veclen()) {
            throw std::runtime_error("Query dimension does not match index dimension");
        }
        
        // 准备输出数组
        py::array_t<size_t> indices({n_queries, k});
        py::array_t<T> distances({n_queries, k});
        
        // 创建搜索参数
        nanoflann::SearchParameters params;
        params.eps = eps;
        
        // 执行KNN搜索
        for (size_t i = 0; i < n_queries; ++i) {
            const T *query_ptr = query.data(i, 0);
            
            nanoflann::KNNResultSet<T> result_set(k);
            result_set.init(indices.mutable_data(i, 0), distances.mutable_data(i, 0));
            
            index.findNeighbors(result_set, query_ptr, params);
        }
        
        return py::make_tuple(indices, distances);
    }
    
    // 使用自动调优搜索参数的KNN搜索
    py::tuple knn_search_autotune(py::array_t<T, py::array::c_style | py::array::forcecast> &query, size_t k, float eps_hint = -1, bool sorted = true) {
        if (query.ndim() != 2) {
            throw std::runtime_error("Query array must be 2-dimensional");
        }
        
        size_t n_queries = query.shape(0);
        size_t dim = query.shape(1);
        
        if (dim != index.veclen()) {
            throw std::runtime_error("Query dimension does not match index dimension");
        }
        
        // 准备输出数组
        py::array_t<size_t> indices({n_queries, k});
        py::array_t<T> distances({n_queries, k});
        
        // 使用自动调优搜索参数
        nanoflann::SearchParameters params = 
            nanoflann::autotune_search_params(adaptor, dim, eps_hint, sorted);
        
        // 执行KNN搜索
        for (size_t i = 0; i < n_queries; ++i) {
            const T *query_ptr = query.data(i, 0);
            
            nanoflann::KNNResultSet<T> result_set(k);
            result_set.init(indices.mutable_data(i, 0), distances.mutable_data(i, 0));
            
            index.findNeighbors(result_set, query_ptr, params);
        }
        
        return py::make_tuple(indices, distances);
    }
    
    // 半径搜索
    py::tuple radius_search(py::array_t<T, py::array::c_style | py::array::forcecast> &query, T radius, float eps = 0.0, bool sorted = true) {
        if (query.ndim() != 2) {
            throw std::runtime_error("Query array must be 2-dimensional");
        }
        
        size_t n_queries = query.shape(0);
        size_t dim = query.shape(1);
        
        if (dim != index.veclen()) {
            throw std::runtime_error("Query dimension does not match index dimension");
        }
        
        // 准备输出列表
        py::list indices_list;
        py::list distances_list;
        
        // 创建搜索参数
        nanoflann::SearchParameters params;
        params.eps = eps;
        params.sorted = sorted;
        
        // 执行半径搜索
        for (size_t i = 0; i < n_queries; ++i) {
            const T *query_ptr = query.data(i, 0);
            
            std::vector<nanoflann::ResultItem<size_t, T>> result;
            nanoflann::RadiusResultSet<T, size_t> result_set(radius, result);
            
            index.findNeighbors(result_set, query_ptr, params);
            
            if (sorted) {
                // 对结果进行排序
                std::sort(result.begin(), result.end(), nanoflann::IndexDist_Sorter());
            }
            
            // 提取索引和距离
            py::array_t<size_t> indices({result.size()});
            py::array_t<T> distances({result.size()});
            
            for (size_t j = 0; j < result.size(); ++j) {
                indices.mutable_data(j) = result[j].first;
                distances.mutable_data(j) = result[j].second;
            }
            
            indices_list.append(indices);
            distances_list.append(distances);
        }
        
        return py::make_tuple(indices_list, distances_list);
    }
    
    // 使用自动调优搜索参数的半径搜索
    py::tuple radius_search_autotune(py::array_t<T, py::array::c_style | py::array::forcecast> &query, T radius, float eps_hint = -1, bool sorted_hint = true) {
        if (query.ndim() != 2) {
            throw std::runtime_error("Query array must be 2-dimensional");
        }
        
        size_t n_queries = query.shape(0);
        size_t dim = query.shape(1);
        
        if (dim != index.veclen()) {
            throw std::runtime_error("Query dimension does not match index dimension");
        }
        
        // 准备输出列表
        py::list indices_list;
        py::list distances_list;
        
        // 使用自动调优搜索参数
        nanoflann::SearchParameters params = 
            nanoflann::autotune_search_params(adaptor, dim, eps_hint, sorted_hint);
        
        // 执行半径搜索
        for (size_t i = 0; i < n_queries; ++i) {
            const T *query_ptr = query.data(i, 0);
            
            std::vector<nanoflann::ResultItem<size_t, T>> result;
            nanoflann::RadiusResultSet<T, size_t> result_set(radius, result);
            
            index.findNeighbors(result_set, query_ptr, params);
            
            if (params.sorted) {
                // 对结果进行排序
                std::sort(result.begin(), result.end(), nanoflann::IndexDist_Sorter());
            }
            
            // 提取索引和距离
            py::array_t<size_t> indices({result.size()});
            py::array_t<T> distances({result.size()});
            
            for (size_t j = 0; j < result.size(); ++j) {
                indices.mutable_data(j) = result[j].first;
                distances.mutable_data(j) = result[j].second;
            }
            
            indices_list.append(indices);
            distances_list.append(distances);
        }
        
        return py::make_tuple(indices_list, distances_list);
    }
    
private:
    NumpyArrayAdaptor<T> adaptor;
    IndexType index;
};

// 定义动态KDTree类模板
template <typename T, typename DistanceMetric>
class DynamicKDTree {
public:
    using IndexType = nanoflann::KDTreeSingleIndexDynamicAdaptor<
        DistanceMetric,
        NumpyArrayAdaptor<T>,
        -1, // 动态维度
        size_t
    >;
    
    DynamicKDTree(py::array_t<T, py::array::c_style | py::array::forcecast> &array, size_t leaf_max_size = 10) :
        adaptor(array),
        index(array.shape(1), adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(leaf_max_size))
    {
    }
    
    // 添加点
    void add_points(py::array_t<T, py::array::c_style | py::array::forcecast> &new_points) {
        if (new_points.ndim() != 2) {
            throw std::runtime_error("New points array must be 2-dimensional");
        }
        
        size_t dim = new_points.shape(1);
        if (dim != index.dim_) {
            throw std::runtime_error("New points dimension does not match index dimension");
        }
        
        // 获取现有数组的大小
        size_t existing_size = adaptor.array.shape(0);
        
        // 调整原始数组的大小
        py::array_t<T, py::array::c_style> resized_array({existing_size + new_points.shape(0), dim});
        
        // 复制现有数据
        std::memcpy(resized_array.mutable_data(), adaptor.array.data(), existing_size * dim * sizeof(T));
        
        // 复制新数据
        std::memcpy(resized_array.mutable_data() + existing_size * dim, new_points.data(), new_points.shape(0) * dim * sizeof(T));
        
        // 更新适配器
        adaptor = NumpyArrayAdaptor<T>(resized_array);
        
        // 添加新点到索引
        index.addPoints(existing_size, existing_size + new_points.shape(0) - 1);
    }
    
    // 删除点
    void remove_point(size_t idx) {
        index.removePoint(idx);
    }
    
    // KNN搜索
    py::tuple knn_search(py::array_t<T, py::array::c_style | py::array::forcecast> &query, size_t k, float eps = 0.0) {
        if (query.ndim() != 2) {
            throw std::runtime_error("Query array must be 2-dimensional");
        }
        
        size_t n_queries = query.shape(0);
        size_t dim = query.shape(1);
        
        if (dim != index.dim_) {
            throw std::runtime_error("Query dimension does not match index dimension");
        }
        
        // 准备输出数组
        py::array_t<size_t> indices({n_queries, k});
        py::array_t<T> distances({n_queries, k});
        
        // 创建搜索参数
        nanoflann::SearchParameters params;
        params.eps = eps;
        
        // 执行KNN搜索
        for (size_t i = 0; i < n_queries; ++i) {
            const T *query_ptr = query.data(i, 0);
            
            nanoflann::KNNResultSet<T> result_set(k);
            result_set.init(indices.mutable_data(i, 0), distances.mutable_data(i, 0));
            
            index.findNeighbors(result_set, query_ptr, params);
        }
        
        return py::make_tuple(indices, distances);
    }
    
    // 半径搜索
    py::tuple radius_search(py::array_t<T, py::array::c_style | py::array::forcecast> &query, T radius, float eps = 0.0, bool sorted = true) {
        if (query.ndim() != 2) {
            throw std::runtime_error("Query array must be 2-dimensional");
        }
        
        size_t n_queries = query.shape(0);
        size_t dim = query.shape(1);
        
        if (dim != index.dim_) {
            throw std::runtime_error("Query dimension does not match index dimension");
        }
        
        // 准备输出列表
        py::list indices_list;
        py::list distances_list;
        
        // 创建搜索参数
        nanoflann::SearchParameters params;
        params.eps = eps;
        params.sorted = sorted;
        
        // 执行半径搜索
        for (size_t i = 0; i < n_queries; ++i) {
            const T *query_ptr = query.data(i, 0);
            
            std::vector<nanoflann::ResultItem<size_t, T>> result;
            nanoflann::RadiusResultSet<T, size_t> result_set(radius, result);
            
            index.findNeighbors(result_set, query_ptr, params);
            
            if (sorted) {
                // 对结果进行排序
                std::sort(result.begin(), result.end(), nanoflann::IndexDist_Sorter());
            }
            
            // 提取索引和距离
            py::array_t<size_t> indices({result.size()});
            py::array_t<T> distances({result.size()});
            
            for (size_t j = 0; j < result.size(); ++j) {
                indices.mutable_data(j) = result[j].first;
                distances.mutable_data(j) = result[j].second;
            }
            
            indices_list.append(indices);
            distances_list.append(distances);
        }
        
        return py::make_tuple(indices_list, distances_list);
    }
    
private:
    NumpyArrayAdaptor<T> adaptor;
    IndexType index;
};

// 定义Python模块
PYBIND11_MODULE(nanoflann_python, m) {
    m.doc() = "nanoflann Python bindings";
    
    // 为不同的距离度量和数据类型创建KDTree类
    
    // L2距离
    py::class_<KDTree<float, nanoflann::metric_L2>>(m, "KDTreeL2Float")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<float, nanoflann::metric_L2>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<float, nanoflann::metric_L2>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<float, nanoflann::metric_L2>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<float, nanoflann::metric_L2>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    py::class_<KDTree<double, nanoflann::metric_L2>>(m, "KDTreeL2Double")
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<double, nanoflann::metric_L2>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<double, nanoflann::metric_L2>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<double, nanoflann::metric_L2>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<double, nanoflann::metric_L2>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    // L1距离
    py::class_<KDTree<float, nanoflann::metric_L1>>(m, "KDTreeL1Float")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<float, nanoflann::metric_L1>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<float, nanoflann::metric_L1>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<float, nanoflann::metric_L1>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<float, nanoflann::metric_L1>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    py::class_<KDTree<double, nanoflann::metric_L1>>(m, "KDTreeL1Double")
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<double, nanoflann::metric_L1>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<double, nanoflann::metric_L1>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<double, nanoflann::metric_L1>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<double, nanoflann::metric_L1>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    // 余弦距离
    py::class_<KDTree<float, nanoflann::metric_Cosine>>(m, "KDTreeCosineFloat")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<float, nanoflann::metric_Cosine>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<float, nanoflann::metric_Cosine>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<float, nanoflann::metric_Cosine>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<float, nanoflann::metric_Cosine>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    py::class_<KDTree<double, nanoflann::metric_Cosine>>(m, "KDTreeCosineDouble")
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<double, nanoflann::metric_Cosine>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<double, nanoflann::metric_Cosine>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<double, nanoflann::metric_Cosine>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<double, nanoflann::metric_Cosine>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    // 汉明距离（仅支持整数类型）
    py::class_<KDTree<uint8_t, nanoflann::metric_Hamming>>(m, "KDTreeHammingUInt8")
        .def(py::init<py::array_t<uint8_t, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<uint8_t, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<uint8_t, nanoflann::metric_Hamming>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<uint8_t, nanoflann::metric_Hamming>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<uint8_t, nanoflann::metric_Hamming>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<uint8_t, nanoflann::metric_Hamming>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    py::class_<KDTree<uint32_t, nanoflann::metric_Hamming>>(m, "KDTreeHammingUInt32")
        .def(py::init<py::array_t<uint32_t, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<uint32_t, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<uint32_t, nanoflann::metric_Hamming>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<uint32_t, nanoflann::metric_Hamming>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<uint32_t, nanoflann::metric_Hamming>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<uint32_t, nanoflann::metric_Hamming>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    // SE(3)距离
    py::class_<KDTree<float, nanoflann::metric_SE3>>(m, "KDTreeSE3Float")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<float, nanoflann::metric_SE3>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<float, nanoflann::metric_SE3>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<float, nanoflann::metric_SE3>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<float, nanoflann::metric_SE3>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    py::class_<KDTree<double, nanoflann::metric_SE3>>(m, "KDTreeSE3Double")
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, size_t, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10, py::arg("n_thread_build") = 1)
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, bool, size_t, size_t>(),
             py::arg("array"), py::arg("autotune"), py::arg("leaf_max_size_hint") = 10, py::arg("n_thread_build_hint") = 0)
        .def("knn_search", &KDTree<double, nanoflann::metric_SE3>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("knn_search_autotune", &KDTree<double, nanoflann::metric_SE3>::knn_search_autotune,
             py::arg("query"), py::arg("k"), py::arg("eps_hint") = -1, py::arg("sorted") = true)
        .def("radius_search", &KDTree<double, nanoflann::metric_SE3>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true)
        .def("radius_search_autotune", &KDTree<double, nanoflann::metric_SE3>::radius_search_autotune,
             py::arg("query"), py::arg("radius"), py::arg("eps_hint") = -1, py::arg("sorted_hint") = true);
    
    // 动态KDTree
    // L2距离
    py::class_<DynamicKDTree<float, nanoflann::metric_L2>>(m, "DynamicKDTreeL2Float")
        .def(py::init<py::array_t<float, py::array::c_style | py::array::forcecast> &, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10)
        .def("add_points", &DynamicKDTree<float, nanoflann::metric_L2>::add_points,
             py::arg("new_points"))
        .def("remove_point", &DynamicKDTree<float, nanoflann::metric_L2>::remove_point,
             py::arg("idx"))
        .def("knn_search", &DynamicKDTree<float, nanoflann::metric_L2>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("radius_search", &DynamicKDTree<float, nanoflann::metric_L2>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true);
    
    py::class_<DynamicKDTree<double, nanoflann::metric_L2>>(m, "DynamicKDTreeL2Double")
        .def(py::init<py::array_t<double, py::array::c_style | py::array::forcecast> &, size_t>(),
             py::arg("array"), py::arg("leaf_max_size") = 10)
        .def("add_points", &DynamicKDTree<double, nanoflann::metric_L2>::add_points,
             py::arg("new_points"))
        .def("remove_point", &DynamicKDTree<double, nanoflann::metric_L2>::remove_point,
             py::arg("idx"))
        .def("knn_search", &DynamicKDTree<double, nanoflann::metric_L2>::knn_search,
             py::arg("query"), py::arg("k"), py::arg("eps") = 0.0)
        .def("radius_search", &DynamicKDTree<double, nanoflann::metric_L2>::radius_search,
             py::arg("query"), py::arg("radius"), py::arg("eps") = 0.0, py::arg("sorted") = true);
}