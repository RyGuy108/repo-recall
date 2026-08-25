#pragma once

#include "reporecall/corpus.hpp"
#include "reporecall/dense_index.hpp"
#include "reporecall/types.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace reporecall {

class HnswIndex final : public DenseSearchIndex {
 public:
  HnswIndex(
      const std::vector<Document>& documents,
      const VectorTable& vectors,
      std::size_t connections = 16,
      std::size_t construction_ef = 200,
      std::size_t search_ef = 50);
  ~HnswIndex() override;

  HnswIndex(const HnswIndex&) = delete;
  HnswIndex& operator=(const HnswIndex&) = delete;
  HnswIndex(HnswIndex&&) noexcept;
  HnswIndex& operator=(HnswIndex&&) noexcept;

  [[nodiscard]] std::vector<ScoredDocument> search(
      const std::vector<float>& query_vector, std::size_t top_k) const override;
  [[nodiscard]] std::size_t document_count() const noexcept override { return document_count_; }
  [[nodiscard]] std::size_t dimensions() const noexcept override { return dimensions_; }
  [[nodiscard]] std::size_t search_ef() const noexcept { return search_ef_; }

 private:
  struct Implementation;

  std::size_t document_count_{};
  std::size_t dimensions_{};
  std::size_t search_ef_{};
  std::unique_ptr<Implementation> implementation_;
};

[[nodiscard]] bool hnsw_backend_available() noexcept;

}  // namespace reporecall

