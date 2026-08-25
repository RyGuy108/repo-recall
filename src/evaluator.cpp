#include "reporecall/evaluator.hpp"

#include "reporecall/hybrid.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#if defined(__APPLE__) || defined(__unix__)
#include <sys/resource.h>
#endif

namespace reporecall {
namespace {

[[nodiscard]] double percentile(std::vector<double> values, const double quantile) {
  if (values.empty()) {
    return 0.0;
  }
  std::sort(values.begin(), values.end());
  const double position = quantile * static_cast<double>(values.size() - 1);
  const auto lower = static_cast<std::size_t>(std::floor(position));
  const auto upper = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return values[lower] + (values[upper] - values[lower]) * fraction;
}

struct ProcessUsage {
  double user_seconds{};
  double system_seconds{};
  std::uint64_t peak_resident_bytes{};
};

[[nodiscard]] ProcessUsage process_usage() noexcept {
#if defined(__APPLE__) || defined(__unix__)
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return {};
  }
  const auto seconds = [](const timeval& value) {
    return static_cast<double>(value.tv_sec) + static_cast<double>(value.tv_usec) / 1'000'000.0;
  };
  std::uint64_t resident =
      usage.ru_maxrss > 0 ? static_cast<std::uint64_t>(usage.ru_maxrss) : 0;
#if !defined(__APPLE__)
  resident *= 1024;
#endif
  return {
      .user_seconds = seconds(usage.ru_utime),
      .system_seconds = seconds(usage.ru_stime),
      .peak_resident_bytes = resident,
  };
#else
  return {};
#endif
}

}  // namespace

std::vector<ScoredDocument> retrieve(
    const Bm25Index& bm25,
    const DenseSearchIndex* dense,
    const RetrievalMode mode,
    const std::string& query_text,
    const std::optional<std::vector<float>>& query_vector,
    const std::size_t top_k,
    const std::size_t document_count,
    const double rrf_rank_constant,
    const double sparse_weight,
    const double dense_weight) {
  if (mode == RetrievalMode::bm25) {
    return bm25.search(query_text, top_k);
  }
  if (dense == nullptr || !query_vector.has_value()) {
    throw std::invalid_argument("dense and hybrid retrieval require a dense index and query vector");
  }
  if (mode == RetrievalMode::dense) {
    return dense->search(*query_vector, top_k);
  }

  const std::size_t multiplier = top_k > document_count / 10 ? document_count : top_k * 10;
  const std::size_t candidate_depth = std::min(document_count, std::max(top_k, multiplier));
  return reciprocal_rank_fusion(
      bm25.search(query_text, candidate_depth),
      dense->search(*query_vector, candidate_depth),
      top_k,
      rrf_rank_constant,
      sparse_weight,
      dense_weight);
}

EvaluationReport evaluate(
    const std::vector<Document>& documents,
    const std::vector<Query>& queries,
    const Bm25Index& bm25,
    const DenseSearchIndex* dense,
    const VectorTable* query_vectors,
    const EvaluationOptions& options) {
  if (options.top_k == 0 || options.repetitions == 0) {
    throw std::invalid_argument("top_k and repetitions must be positive");
  }
  if (options.mode != RetrievalMode::bm25 && (dense == nullptr || query_vectors == nullptr)) {
    throw std::invalid_argument("dense and hybrid evaluation require document and query vectors");
  }

  std::unordered_map<std::string, std::size_t> document_index_by_id;
  for (std::size_t index = 0; index < documents.size(); ++index) {
    document_index_by_id.emplace(documents[index].id, index);
  }

  std::vector<const Query*> selected_queries;
  for (const Query& query : queries) {
    if (options.split == "all" || query.split == options.split) {
      selected_queries.push_back(&query);
    }
  }
  if (selected_queries.empty()) {
    throw std::invalid_argument("no queries match split " + options.split);
  }
  const ProcessUsage usage_before = process_usage();

  double recall_sum = 0.0;
  double reciprocal_rank_sum = 0.0;
  std::vector<double> durations_microseconds;
  durations_microseconds.reserve(selected_queries.size() * options.repetitions);
  std::vector<QueryDiagnostic> diagnostics;
  diagnostics.reserve(selected_queries.size());

  for (std::size_t repetition = 0; repetition < options.repetitions; ++repetition) {
    for (const Query* query : selected_queries) {
      std::optional<std::vector<float>> query_vector;
      if (options.mode != RetrievalMode::bm25) {
        query_vector = query_vectors->row_copy(query->id);
      }

      const auto start = std::chrono::steady_clock::now();
      const auto results = retrieve(
          bm25,
          dense,
          options.mode,
          query->text,
          query_vector,
          options.top_k,
          documents.size(),
          options.rrf_rank_constant,
          options.sparse_weight,
          options.dense_weight);
      const auto elapsed = std::chrono::steady_clock::now() - start;
      durations_microseconds.push_back(
          std::chrono::duration<double, std::micro>(elapsed).count());

      if (repetition != 0) {
        continue;
      }
      std::unordered_set<std::size_t> relevant;
      for (const auto& identifier : query->relevant_ids) {
        const auto found = document_index_by_id.find(identifier);
        if (found == document_index_by_id.end()) {
          throw std::invalid_argument(
              "query " + query->id + " references missing document " + identifier);
        }
        relevant.insert(found->second);
      }

      std::size_t relevant_retrieved = 0;
      std::size_t first_relevant_rank = 0;
      std::vector<std::string> retrieved_ids;
      retrieved_ids.reserve(results.size());
      for (std::size_t rank = 0; rank < results.size(); ++rank) {
        retrieved_ids.push_back(documents[results[rank].document_index].id);
        if (relevant.contains(results[rank].document_index)) {
          ++relevant_retrieved;
          if (first_relevant_rank == 0) {
            first_relevant_rank = rank + 1;
          }
        }
      }
      recall_sum += static_cast<double>(relevant_retrieved) / static_cast<double>(relevant.size());
      if (first_relevant_rank != 0) {
        reciprocal_rank_sum += 1.0 / static_cast<double>(first_relevant_rank);
      }
      diagnostics.push_back(QueryDiagnostic{
          .query_id = query->id,
          .split = query->split,
          .relevant_ids = query->relevant_ids,
          .retrieved_ids = std::move(retrieved_ids),
          .relevant_retrieved = relevant_retrieved,
          .first_relevant_rank = first_relevant_rank,
      });
    }
  }

  const double total_microseconds = [&durations_microseconds]() {
    double sum = 0.0;
    for (const double value : durations_microseconds) {
      sum += value;
    }
    return sum;
  }();
  const double query_count = static_cast<double>(selected_queries.size());
  const double timed_searches = static_cast<double>(durations_microseconds.size());
  const ProcessUsage usage_after = process_usage();
  return EvaluationReport{
      .mode = options.mode,
      .split = options.split,
      .query_count = selected_queries.size(),
      .timed_searches = durations_microseconds.size(),
      .top_k = options.top_k,
      .recall_at_k = recall_sum / query_count,
      .mean_reciprocal_rank = reciprocal_rank_sum / query_count,
      .p50_microseconds = percentile(durations_microseconds, 0.50),
      .p95_microseconds = percentile(durations_microseconds, 0.95),
      .p99_microseconds = percentile(durations_microseconds, 0.99),
      .queries_per_second = total_microseconds > 0.0 ? timed_searches * 1'000'000.0 / total_microseconds : 0.0,
      .user_cpu_seconds = std::max(0.0, usage_after.user_seconds - usage_before.user_seconds),
      .system_cpu_seconds = std::max(0.0, usage_after.system_seconds - usage_before.system_seconds),
      .peak_resident_bytes = usage_after.peak_resident_bytes,
      .rrf_rank_constant = options.rrf_rank_constant,
      .sparse_weight = options.sparse_weight,
      .dense_weight = options.dense_weight,
      .diagnostics = std::move(diagnostics),
  };
}

}  // namespace reporecall
