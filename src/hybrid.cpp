#include "reporecall/hybrid.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace reporecall {

std::vector<ScoredDocument> reciprocal_rank_fusion(
    const std::vector<ScoredDocument>& sparse,
    const std::vector<ScoredDocument>& dense,
    const std::size_t top_k,
    const double rank_constant,
    const double sparse_weight,
    const double dense_weight) {
  if (rank_constant < 0.0 || sparse_weight < 0.0 || dense_weight < 0.0) {
    throw std::invalid_argument("fusion parameters must be non-negative");
  }
  if (sparse_weight == 0.0 && dense_weight == 0.0) {
    throw std::invalid_argument("at least one fusion weight must be positive");
  }
  std::unordered_map<std::size_t, double> scores;
  for (std::size_t rank = 0; rank < sparse.size(); ++rank) {
    scores[sparse[rank].document_index] +=
        sparse_weight / (rank_constant + static_cast<double>(rank + 1));
  }
  for (std::size_t rank = 0; rank < dense.size(); ++rank) {
    scores[dense[rank].document_index] +=
        dense_weight / (rank_constant + static_cast<double>(rank + 1));
  }

  std::vector<ScoredDocument> results;
  results.reserve(scores.size());
  for (const auto& [document_index, score] : scores) {
    results.push_back(ScoredDocument{document_index, score});
  }
  const auto better = [](const ScoredDocument& left, const ScoredDocument& right) {
    if (left.score != right.score) {
      return left.score > right.score;
    }
    return left.document_index < right.document_index;
  };
  const std::size_t retained = std::min(top_k, results.size());
  std::partial_sort(results.begin(), results.begin() + static_cast<std::ptrdiff_t>(retained), results.end(), better);
  results.resize(retained);
  return results;
}

}  // namespace reporecall
