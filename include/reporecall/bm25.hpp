#pragma once

#include "reporecall/types.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace reporecall {

class Bm25Index {
 public:
  explicit Bm25Index(
      const std::vector<Document>& documents,
      double k1 = 1.2,
      double b = 0.75,
      std::size_t thread_count = 1);

  [[nodiscard]] static Bm25Index load(const std::filesystem::path& path);
  void save(const std::filesystem::path& path) const;

  [[nodiscard]] std::vector<ScoredDocument> search(
      std::string_view query, std::size_t top_k) const;
  [[nodiscard]] std::size_t document_count() const noexcept { return document_lengths_.size(); }
  [[nodiscard]] std::size_t vocabulary_size() const noexcept { return postings_.size(); }
  [[nodiscard]] std::size_t posting_count() const noexcept { return posting_count_; }
  [[nodiscard]] double average_document_length() const noexcept { return average_document_length_; }
  [[nodiscard]] bool matches_documents(const std::vector<Document>& documents) const noexcept;

 private:
  struct Posting {
    std::size_t document_index{};
    std::size_t term_frequency{};
  };

  Bm25Index() = default;

  double k1_{1.2};
  double b_{0.75};
  double average_document_length_{};
  std::size_t posting_count_{};
  std::vector<std::string> document_ids_;
  std::vector<std::size_t> document_lengths_;
  std::unordered_map<std::string, std::vector<Posting>> postings_;
};

}  // namespace reporecall
