#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace reporecall {

struct Document {
  std::string id;
  std::string kind;
  std::string repository;
  std::string timestamp;
  std::string title;
  std::string text;
  std::vector<std::string> files;
  std::string url;
};

struct Query {
  std::string id;
  std::string split;
  std::string repository;
  std::string timestamp;
  std::string text;
  std::vector<std::string> relevant_ids;
};

struct ScoredDocument {
  std::size_t document_index{};
  double score{};
};

enum class RetrievalMode { bm25, dense, hybrid };

[[nodiscard]] std::string to_string(RetrievalMode mode);
[[nodiscard]] RetrievalMode parse_retrieval_mode(const std::string& value);

}  // namespace reporecall

