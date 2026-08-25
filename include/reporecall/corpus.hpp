#pragma once

#include "reporecall/types.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace reporecall {

struct VectorTable {
  std::size_t dimensions{};
  std::vector<std::string> ids;
  std::vector<float> values;
  std::unordered_map<std::string, std::size_t> row_by_id;

  [[nodiscard]] std::size_t rows() const noexcept { return ids.size(); }
  [[nodiscard]] std::vector<float> row_copy(std::size_t row) const;
  [[nodiscard]] std::vector<float> row_copy(const std::string& id) const;
};

[[nodiscard]] std::vector<Document> load_documents(const std::filesystem::path& path);
[[nodiscard]] std::vector<Query> load_queries(const std::filesystem::path& path);
[[nodiscard]] VectorTable load_vectors(const std::filesystem::path& path);
[[nodiscard]] std::vector<std::string> parse_delimited_list(const std::string& value, char delimiter);

}  // namespace reporecall

