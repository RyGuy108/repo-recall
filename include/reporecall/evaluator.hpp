#pragma once

#include "reporecall/bm25.hpp"
#include "reporecall/corpus.hpp"
#include "reporecall/dense_index.hpp"
#include "reporecall/types.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace reporecall {

struct EvaluationOptions {
  RetrievalMode mode{RetrievalMode::bm25};
  std::size_t top_k{5};
  std::size_t repetitions{1};
  std::string split{"all"};
  double rrf_rank_constant{60.0};
  double sparse_weight{1.0};
  double dense_weight{1.0};
};

struct QueryDiagnostic {
  std::string query_id;
  std::string split;
  std::vector<std::string> relevant_ids;
  std::vector<std::string> retrieved_ids;
  std::size_t relevant_retrieved{};
  std::size_t first_relevant_rank{};
};

struct EvaluationReport {
  RetrievalMode mode{RetrievalMode::bm25};
  std::string split;
  std::size_t query_count{};
  std::size_t timed_searches{};
  std::size_t top_k{};
  double recall_at_k{};
  double mean_reciprocal_rank{};
  double p50_microseconds{};
  double p95_microseconds{};
  double p99_microseconds{};
  double queries_per_second{};
  double user_cpu_seconds{};
  double system_cpu_seconds{};
  std::uint64_t peak_resident_bytes{};
  double rrf_rank_constant{60.0};
  double sparse_weight{1.0};
  double dense_weight{1.0};
  std::vector<QueryDiagnostic> diagnostics;
};

[[nodiscard]] EvaluationReport evaluate(
    const std::vector<Document>& documents,
    const std::vector<Query>& queries,
    const Bm25Index& bm25,
    const DenseSearchIndex* dense,
    const VectorTable* query_vectors,
    const EvaluationOptions& options);

[[nodiscard]] std::vector<ScoredDocument> retrieve(
    const Bm25Index& bm25,
    const DenseSearchIndex* dense,
    RetrievalMode mode,
    const std::string& query_text,
    const std::optional<std::vector<float>>& query_vector,
    std::size_t top_k,
    std::size_t document_count,
    double rrf_rank_constant = 60.0,
    double sparse_weight = 1.0,
    double dense_weight = 1.0);

}  // namespace reporecall
