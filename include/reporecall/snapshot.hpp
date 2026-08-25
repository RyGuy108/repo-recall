#pragma once

#include "reporecall/bm25.hpp"
#include "reporecall/dense_index.hpp"
#include "reporecall/types.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace reporecall {

class SearchSnapshot {
 public:
  SearchSnapshot(
      std::uint64_t generation,
      std::shared_ptr<const std::vector<Document>> documents,
      std::shared_ptr<const Bm25Index> bm25,
      std::shared_ptr<const DenseSearchIndex> dense = nullptr);

  [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }
  [[nodiscard]] const std::vector<Document>& documents() const noexcept { return *documents_; }
  [[nodiscard]] const Bm25Index& bm25() const noexcept { return *bm25_; }
  [[nodiscard]] const DenseSearchIndex* dense() const noexcept { return dense_.get(); }

 private:
  std::uint64_t generation_{};
  std::shared_ptr<const std::vector<Document>> documents_;
  std::shared_ptr<const Bm25Index> bm25_;
  std::shared_ptr<const DenseSearchIndex> dense_;
};

class SnapshotStore {
 public:
  explicit SnapshotStore(std::shared_ptr<const SearchSnapshot> initial);

  [[nodiscard]] std::shared_ptr<const SearchSnapshot> load() const noexcept;
  void publish(std::shared_ptr<const SearchSnapshot> replacement);

 private:
  mutable std::shared_ptr<const SearchSnapshot> current_;
};

}  // namespace reporecall
