#include "reporecall/hnsw_index.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#ifdef REPORECALL_WITH_HNSWLIB
#include <hnswlib/hnswlib.h>
#endif

namespace reporecall {

#ifdef REPORECALL_WITH_HNSWLIB

struct HnswIndex::Implementation {
  explicit Implementation(const std::size_t dimensions)
      : space(dimensions) {}

  hnswlib::InnerProductSpace space;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> index;
};

HnswIndex::HnswIndex(
    const std::vector<Document>& documents,
    const VectorTable& vectors,
    const std::size_t connections,
    const std::size_t construction_ef,
    const std::size_t search_ef)
    : document_count_(documents.size()),
      dimensions_(vectors.dimensions),
      search_ef_(search_ef),
      implementation_(std::make_unique<Implementation>(dimensions_)) {
  if (documents.empty() || dimensions_ == 0 || connections == 0 || construction_ef == 0 ||
      search_ef == 0) {
    throw std::invalid_argument("HNSW parameters, documents, and dimensions must be positive");
  }
  implementation_->index = std::make_unique<hnswlib::HierarchicalNSW<float>>(
      &implementation_->space,
      document_count_,
      connections,
      construction_ef,
      100);
  for (std::size_t document_index = 0; document_index < documents.size(); ++document_index) {
    const auto vector = normalized_copy(vectors.row_copy(documents[document_index].id));
    implementation_->index->addPoint(vector.data(), document_index);
  }
  implementation_->index->setEf(search_ef_);
}

HnswIndex::~HnswIndex() = default;
HnswIndex::HnswIndex(HnswIndex&&) noexcept = default;
HnswIndex& HnswIndex::operator=(HnswIndex&&) noexcept = default;

std::vector<ScoredDocument> HnswIndex::search(
    const std::vector<float>& query_vector, const std::size_t top_k) const {
  if (query_vector.size() != dimensions_) {
    throw std::invalid_argument("HNSW query vector dimensions do not match the index");
  }
  if (top_k == 0) {
    return {};
  }
  if (top_k > search_ef_) {
    throw std::invalid_argument("HNSW top_k cannot exceed the configured search ef");
  }
  const auto query = normalized_copy(query_vector);
  const std::size_t retained = std::min(top_k, document_count_);
  auto neighbors = implementation_->index->searchKnn(query.data(), retained);
  std::vector<ScoredDocument> results;
  results.reserve(neighbors.size());
  while (!neighbors.empty()) {
    const auto [distance, label] = neighbors.top();
    neighbors.pop();
    if (label >= document_count_) {
      throw std::runtime_error("HNSW returned an out-of-range document label");
    }
    results.push_back(ScoredDocument{label, 1.0 - static_cast<double>(distance)});
  }
  std::sort(results.begin(), results.end(), [](const auto& left, const auto& right) {
    if (left.score != right.score) {
      return left.score > right.score;
    }
    return left.document_index < right.document_index;
  });
  return results;
}

bool hnsw_backend_available() noexcept {
  return true;
}

#else

struct HnswIndex::Implementation {};

HnswIndex::HnswIndex(
    const std::vector<Document>&,
    const VectorTable&,
    const std::size_t,
    const std::size_t,
    const std::size_t) {
  throw std::runtime_error(
      "HNSW support is not compiled; run `make hnsw-build` or enable REPORECALL_ENABLE_HNSW");
}

HnswIndex::~HnswIndex() = default;
HnswIndex::HnswIndex(HnswIndex&&) noexcept = default;
HnswIndex& HnswIndex::operator=(HnswIndex&&) noexcept = default;

std::vector<ScoredDocument> HnswIndex::search(
    const std::vector<float>&, const std::size_t) const {
  throw std::runtime_error("HNSW support is not compiled");
}

bool hnsw_backend_available() noexcept {
  return false;
}

#endif

}  // namespace reporecall

