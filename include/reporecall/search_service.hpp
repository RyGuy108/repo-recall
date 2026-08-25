#pragma once

#include "reporecall/service.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace reporecall {

struct SearchRequest {
  std::string query;
  RetrievalMode mode{RetrievalMode::hybrid};
  std::size_t top_k{5};
};

struct SearchHit {
  std::size_t rank{};
  std::string id;
  double score{};
  std::string repository;
  std::string title;
  std::string url;
};

struct SearchResponse {
  std::uint64_t generation{};
  RetrievalMode mode{RetrievalMode::hybrid};
  std::string query;
  std::vector<SearchHit> hits;
};

class SearchService {
 public:
  explicit SearchService(ServiceConfig config);
  ~SearchService();
  SearchService(SearchService&&) noexcept;
  SearchService& operator=(SearchService&&) noexcept;
  SearchService(const SearchService&) = delete;
  SearchService& operator=(const SearchService&) = delete;

  [[nodiscard]] SearchResponse search(const SearchRequest& request) const;
  [[nodiscard]] std::uint64_t reload();
  [[nodiscard]] std::uint64_t generation() const noexcept;
  [[nodiscard]] std::size_t document_count() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace reporecall
