#include "reporecall/search_service.hpp"

#include "reporecall/bm25.hpp"
#include "reporecall/corpus.hpp"
#include "reporecall/dense_index.hpp"
#include "reporecall/evaluator.hpp"
#include "reporecall/hnsw_index.hpp"
#include "reporecall/hybrid.hpp"
#include "reporecall/query_encoder.hpp"
#include "reporecall/snapshot.hpp"

#include <memory>
#include <cmath>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace reporecall {
namespace {

[[nodiscard]] std::shared_ptr<const SearchSnapshot> load_snapshot(
    const ServiceConfig& config, const std::uint64_t generation) {
  auto documents = std::make_shared<const std::vector<Document>>(
      load_documents(config.documents_path));
  std::shared_ptr<const Bm25Index> sparse;
  if (!config.sparse_index_path.empty()) {
    auto loaded = Bm25Index::load(config.sparse_index_path);
    if (!loaded.matches_documents(*documents)) {
      throw std::invalid_argument("service BM25 index does not match the corpus");
    }
    sparse = std::make_shared<const Bm25Index>(std::move(loaded));
  } else {
    sparse = std::make_shared<const Bm25Index>(
        *documents, 1.2, 0.75, config.index_threads);
  }

  std::shared_ptr<const DenseSearchIndex> dense;
  if (!config.dense_index_path.empty()) {
    dense = std::make_shared<const MappedDenseIndex>(config.dense_index_path, *documents);
  } else if (!config.document_vectors_path.empty()) {
    const auto vectors = load_vectors(config.document_vectors_path);
    if (config.dense_backend == "hnsw") {
      dense = std::make_shared<const HnswIndex>(
          *documents,
          vectors,
          config.hnsw_connections,
          config.hnsw_construction_ef,
          config.hnsw_search_ef);
    } else if (config.dense_backend == "exact") {
      dense = std::make_shared<const DenseIndex>(*documents, vectors);
    } else {
      throw std::invalid_argument("service dense backend must be exact or hnsw");
    }
  }
  if (config.default_mode != RetrievalMode::bm25 && dense == nullptr) {
    throw std::invalid_argument("dense or hybrid service mode requires a dense index");
  }
  return std::make_shared<const SearchSnapshot>(
      generation, std::move(documents), std::move(sparse), std::move(dense));
}

[[nodiscard]] std::shared_ptr<const QueryEncoder> load_encoder(
    const ServiceConfig& config, const std::shared_ptr<const SearchSnapshot>& snapshot) {
  if (snapshot->dense() == nullptr) {
    return nullptr;
  }
  return std::shared_ptr<const QueryEncoder>(make_query_encoder(
      config.query_encoder, snapshot->dense()->dimensions(), config.model_manifest_path));
}

}  // namespace

struct SearchService::Impl {
  explicit Impl(ServiceConfig value)
      : config(std::move(value)),
        snapshots(load_snapshot(config, 1)),
        encoder(load_encoder(config, snapshots.load())) {
    if (!std::isfinite(config.rrf_rank_constant) ||
        !std::isfinite(config.sparse_weight) ||
        !std::isfinite(config.dense_weight) || config.rrf_rank_constant < 0.0 ||
        config.sparse_weight < 0.0 || config.dense_weight < 0.0 ||
        (config.sparse_weight == 0.0 && config.dense_weight == 0.0)) {
      throw std::invalid_argument(
          "service fusion parameters must be finite, non-negative, and not both zero");
    }
  }

  ServiceConfig config;
  SnapshotStore snapshots;
  std::shared_ptr<const QueryEncoder> encoder;
  std::mutex reload_mutex;
};

SearchService::SearchService(ServiceConfig config) : impl_(std::make_unique<Impl>(std::move(config))) {}
SearchService::~SearchService() = default;
SearchService::SearchService(SearchService&&) noexcept = default;
SearchService& SearchService::operator=(SearchService&&) noexcept = default;

SearchResponse SearchService::search(const SearchRequest& request) const {
  if (request.query.empty()) {
    throw std::invalid_argument("search query cannot be empty");
  }
  if (request.top_k == 0 || request.top_k > 100) {
    throw std::invalid_argument("top_k must be between 1 and 100");
  }
  const auto snapshot = impl_->snapshots.load();
  std::optional<std::vector<float>> query_vector;
  if (request.mode != RetrievalMode::bm25) {
    if (snapshot->dense() == nullptr || impl_->encoder == nullptr) {
      throw std::invalid_argument("requested mode is unavailable without a dense index");
    }
    query_vector = impl_->encoder->encode(request.query);
  }
  const auto ranked = retrieve(
      snapshot->bm25(),
      snapshot->dense(),
      request.mode,
      request.query,
      query_vector,
      request.top_k,
      snapshot->documents().size(),
      impl_->config.rrf_rank_constant,
      impl_->config.sparse_weight,
      impl_->config.dense_weight);

  SearchResponse response{
      .generation = snapshot->generation(),
      .mode = request.mode,
      .query = request.query,
  };
  response.hits.reserve(ranked.size());
  for (std::size_t index = 0; index < ranked.size(); ++index) {
    const auto& scored = ranked[index];
    const auto& document = snapshot->documents()[scored.document_index];
    response.hits.push_back({
        .rank = index + 1,
        .id = document.id,
        .score = scored.score,
        .repository = document.repository,
        .title = document.title,
        .url = document.url,
    });
  }
  return response;
}

std::uint64_t SearchService::reload() {
  std::lock_guard lock(impl_->reload_mutex);
  const std::uint64_t next_generation = impl_->snapshots.load()->generation() + 1;
  auto replacement = load_snapshot(impl_->config, next_generation);
  if (replacement->dense() != nullptr && impl_->encoder != nullptr &&
      replacement->dense()->dimensions() != impl_->encoder->dimensions()) {
    throw std::invalid_argument("reloaded dense index dimensions do not match the query encoder");
  }
  impl_->snapshots.publish(std::move(replacement));
  return next_generation;
}

std::uint64_t SearchService::generation() const noexcept {
  return impl_->snapshots.load()->generation();
}

std::size_t SearchService::document_count() const noexcept {
  return impl_->snapshots.load()->documents().size();
}

}  // namespace reporecall
