#pragma once

#include "reporecall/corpus.hpp"
#include "reporecall/types.hpp"

#include <cstddef>
#include <filesystem>
#include <vector>

namespace reporecall {

class DenseSearchIndex {
 public:
  virtual ~DenseSearchIndex() = default;
  [[nodiscard]] virtual std::vector<ScoredDocument> search(
      const std::vector<float>& query_vector, std::size_t top_k) const = 0;
  [[nodiscard]] virtual std::size_t document_count() const noexcept = 0;
  [[nodiscard]] virtual std::size_t dimensions() const noexcept = 0;
};

class DenseIndex final : public DenseSearchIndex {
 public:
  DenseIndex(const std::vector<Document>& documents, const VectorTable& vectors);

  [[nodiscard]] std::vector<ScoredDocument> search(
      const std::vector<float>& query_vector, std::size_t top_k) const override;
  [[nodiscard]] std::size_t document_count() const noexcept override { return document_count_; }
  [[nodiscard]] std::size_t dimensions() const noexcept override { return dimensions_; }

 private:
  std::size_t document_count_{};
  std::size_t dimensions_{};
  std::vector<float> normalized_vectors_;
};

class MappedDenseIndex final : public DenseSearchIndex {
 public:
  MappedDenseIndex(const std::filesystem::path& path, const std::vector<Document>& documents);
  ~MappedDenseIndex() override;

  MappedDenseIndex(const MappedDenseIndex&) = delete;
  MappedDenseIndex& operator=(const MappedDenseIndex&) = delete;
  MappedDenseIndex(MappedDenseIndex&& other) noexcept;
  MappedDenseIndex& operator=(MappedDenseIndex&& other) noexcept;

  [[nodiscard]] std::vector<ScoredDocument> search(
      const std::vector<float>& query_vector, std::size_t top_k) const override;
  [[nodiscard]] std::size_t document_count() const noexcept override { return document_count_; }
  [[nodiscard]] std::size_t dimensions() const noexcept override { return dimensions_; }
  [[nodiscard]] std::size_t mapped_bytes() const noexcept { return mapping_size_; }

 private:
  void release() noexcept;

  int file_descriptor_{-1};
  void* mapping_{nullptr};
  std::size_t mapping_size_{};
  std::size_t document_count_{};
  std::size_t dimensions_{};
  const float* vectors_{nullptr};
};

void write_dense_index(
    const std::filesystem::path& path,
    const std::vector<Document>& documents,
    const VectorTable& vectors);

[[nodiscard]] std::vector<float> normalized_copy(const std::vector<float>& values);

}  // namespace reporecall
