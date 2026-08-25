#include "reporecall/bm25.hpp"
#include "reporecall/corpus.hpp"
#include "reporecall/dense_index.hpp"
#include "reporecall/evaluator.hpp"
#include "reporecall/hybrid.hpp"
#include "reporecall/hnsw_index.hpp"
#include "reporecall/query_encoder.hpp"
#include "reporecall/search_service.hpp"
#include "reporecall/snapshot.hpp"
#include "reporecall/tokenizer.hpp"

#include <atomic>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

void require(const bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_near(const double actual, const double expected, const double tolerance, const std::string& message) {
  if (std::abs(actual - expected) > tolerance) {
    throw std::runtime_error(
        message + ": expected " + std::to_string(expected) + ", received " + std::to_string(actual));
  }
}

std::vector<reporecall::Document> sample_documents() {
  return {
      {.id = "fix-retry", .kind = "commit", .repository = "demo/service", .timestamp = "2026-01-01T00:00:00Z", .title = "Idempotent retry", .text = "persist request token to prevent duplicate retry charges", .files = {"retry.cpp"}, .url = ""},
      {.id = "fix-lock", .kind = "commit", .repository = "demo/service", .timestamp = "2026-01-02T00:00:00Z", .title = "Lock order", .text = "enforce mutex lock order to prevent worker deadlock", .files = {"worker.cpp"}, .url = ""},
      {.id = "fix-time", .kind = "commit", .repository = "demo/service", .timestamp = "2026-01-03T00:00:00Z", .title = "Calendar time", .text = "schedule recurring jobs using calendar timezone transitions", .files = {"time.cpp"}, .url = ""},
  };
}

reporecall::VectorTable sample_vectors() {
  reporecall::VectorTable vectors;
  vectors.dimensions = 3;
  vectors.ids = {"fix-retry", "fix-lock", "fix-time"};
  vectors.values = {
      1.0F, 0.0F, 0.0F,
      0.0F, 1.0F, 0.0F,
      0.0F, 0.0F, 1.0F,
  };
  vectors.row_by_id = {{"fix-retry", 0}, {"fix-lock", 1}, {"fix-time", 2}};
  return vectors;
}

void test_tokenizer() {
  const auto tokens = reporecall::tokenize("HTTP retryHandler src/payment_service.cpp");
  const std::vector<std::string> expected = {"http", "retry", "handler", "src", "payment", "service", "cpp"};
  require(tokens == expected, "tokenizer should split camel case and file paths");
}

void test_bm25() {
  const auto documents = sample_documents();
  const reporecall::Bm25Index index(documents);
  const auto results = index.search("duplicate payment retry", 2);
  require(!results.empty(), "BM25 should return a matching document");
  require(results.front().document_index == 0, "BM25 should rank the retry fix first");
  require(index.vocabulary_size() > 10, "BM25 should expose vocabulary statistics");
}

void test_dense() {
  const auto documents = sample_documents();
  const auto vectors = sample_vectors();
  const reporecall::DenseIndex index(documents, vectors);
  const auto results = index.search({0.1F, 0.9F, 0.0F}, 2);
  require(results.size() == 2, "dense search should respect top_k");
  require(results.front().document_index == 1, "dense search should rank the nearest vector first");
  require_near(results.front().score, 0.9938837, 1e-5, "dense cosine score should be normalized");
}

void test_feature_hash_encoder() {
  const reporecall::FeatureHashEncoder encoder(8);
  const auto first = encoder.encode("HTTP retryHandler src/payment_service.cpp");
  const auto second = encoder.encode("HTTP retryHandler src/payment_service.cpp");
  require(first == second, "feature hashing should be deterministic");
  require(first.size() == 8, "feature hashing should use the configured dimensions");
  double squared_norm = 0.0;
  for (const float value : first) {
    squared_norm += static_cast<double>(value) * static_cast<double>(value);
  }
  require_near(squared_norm, 1.0, 1e-6, "feature hashing should normalize vectors");
}

void test_projection_manifest_integrity() {
  const auto directory =
      std::filesystem::temp_directory_path() / "reporecall-projection-manifest-test";
  std::filesystem::create_directories(directory);
  const auto model_path = directory / "model.onnx";
  const auto manifest_path = directory / "manifest.json";
  try {
    {
      std::ofstream model(model_path, std::ios::binary);
      model << "abc";
    }
    {
      std::ofstream manifest(manifest_path);
      manifest << R"({
  "format_version": 1,
  "model_file": "model.onnx",
  "model_type": "supervised_linear_projection",
  "model_sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
  "input_name": "features",
  "input_algorithm": "fnv1a64-token-bigram-v1",
  "input_dimensions": 8,
  "output_name": "embedding",
  "output_dimensions": 4,
  "output_normalized": true
})";
    }
    const auto loaded = reporecall::load_projection_model_manifest(manifest_path);
    require(loaded.model_sha256 ==
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            "projection manifest should retain its verified model digest");

    {
      std::ofstream model(model_path, std::ios::binary | std::ios::app);
      model << "tampered";
    }
    bool rejected = false;
    try {
      static_cast<void>(reporecall::load_projection_model_manifest(manifest_path));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "projection manifest should reject a model whose digest changed");
  } catch (...) {
    std::filesystem::remove_all(directory);
    throw;
  }
  std::filesystem::remove_all(directory);
}

void test_transport_neutral_search_service() {
  const auto path =
      std::filesystem::temp_directory_path() / "reporecall-search-service-documents.tsv";
  {
    std::ofstream output(path);
    output << "# reporecall-documents-v1\n";
    output << "id\tkind\trepository\ttimestamp\ttitle\ttext\tfiles\turl\n";
    output << "fix-retry\tcommit\tdemo/service\t2026-01-01T00:00:00Z\tIdempotent retry\t"
              "persist request token to prevent duplicate retry charges\tretry.cpp\t\n";
    output << "fix-lock\tcommit\tdemo/service\t2026-01-02T00:00:00Z\tLock order\t"
              "enforce mutex lock order to prevent worker deadlock\tworker.cpp\t\n";
  }

  try {
    reporecall::ServiceConfig config;
    config.documents_path = path;
    config.default_mode = reporecall::RetrievalMode::bm25;
    config.default_top_k = 1;
    config.index_threads = 2;
    reporecall::SearchService service(config);
    require(service.generation() == 1, "search service should publish its initial generation");
    require(service.document_count() == 2, "search service should expose its document count");
    const auto response = service.search({
        .query = "worker mutex deadlock",
        .mode = reporecall::RetrievalMode::bm25,
        .top_k = 1,
    });
    require(response.generation == 1, "search response should identify its snapshot generation");
    require(response.hits.size() == 1, "search service should honor top_k");
    require(response.hits.front().id == "fix-lock", "search service should return the matching fix");
    require(service.reload() == 2, "search service should atomically publish the next generation");
    require(service.generation() == 2, "search service should expose the reloaded generation");

    bool rejected = false;
    try {
      static_cast<void>(service.search({
          .query = "worker mutex deadlock",
          .mode = reporecall::RetrievalMode::bm25,
          .top_k = 101,
      }));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "search service should reject top_k beyond its public limit");

    config.sparse_weight = 0.0;
    config.dense_weight = 0.0;
    bool rejected_fusion = false;
    try {
      static_cast<void>(reporecall::SearchService(config));
    } catch (const std::invalid_argument&) {
      rejected_fusion = true;
    }
    require(rejected_fusion, "search service should reject two zero fusion weights");
  } catch (...) {
    std::filesystem::remove(path);
    throw;
  }
  std::filesystem::remove(path);
}

void test_hybrid_fusion() {
  const std::vector<reporecall::ScoredDocument> sparse = {{0, 4.0}, {1, 2.0}};
  const std::vector<reporecall::ScoredDocument> dense = {{1, 0.9}, {2, 0.8}};
  const auto results = reporecall::reciprocal_rank_fusion(sparse, dense, 3);
  require(results.size() == 3, "fusion should retain the requested candidates");
  require(results.front().document_index == 1, "a document present in both rankings should lead fusion");
  const auto sparse_favored = reporecall::reciprocal_rank_fusion(sparse, dense, 3, 60.0, 1.0, 0.0);
  require(
      sparse_favored.front().document_index == sparse.front().document_index,
      "fusion weights should be able to favor the sparse ranking");
  bool rejected_zero_weights = false;
  try {
    static_cast<void>(reporecall::reciprocal_rank_fusion(sparse, dense, 3, 60.0, 0.0, 0.0));
  } catch (const std::invalid_argument&) {
    rejected_zero_weights = true;
  }
  require(rejected_zero_weights, "fusion should reject two zero weights");
}

void test_evaluation() {
  const auto documents = sample_documents();
  const auto document_vectors = sample_vectors();
  const reporecall::Bm25Index bm25(documents);
  const reporecall::DenseIndex dense(documents, document_vectors);
  reporecall::VectorTable query_vectors;
  query_vectors.dimensions = 3;
  query_vectors.ids = {"query-retry", "query-lock"};
  query_vectors.values = {1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F};
  query_vectors.row_by_id = {{"query-retry", 0}, {"query-lock", 1}};
  const std::vector<reporecall::Query> queries = {
      {.id = "query-retry", .split = "test", .repository = "demo/service", .timestamp = "2026-02-01T00:00:00Z", .text = "duplicate retry", .relevant_ids = {"fix-retry"}},
      {.id = "query-lock", .split = "test", .repository = "demo/service", .timestamp = "2026-02-02T00:00:00Z", .text = "worker deadlock", .relevant_ids = {"fix-lock"}},
  };
  const auto report = reporecall::evaluate(
      documents,
      queries,
      bm25,
      &dense,
      &query_vectors,
      {.mode = reporecall::RetrievalMode::hybrid, .top_k = 1, .repetitions = 2, .split = "test"});
  require(report.query_count == 2, "evaluation should select the requested split");
  require(report.timed_searches == 4, "evaluation repetitions should affect timing samples");
  require(report.diagnostics.size() == 2, "evaluation should retain one diagnostic per query");
  require(report.diagnostics.front().first_relevant_rank == 1, "diagnostics should record relevant rank");
  require_near(report.recall_at_k, 1.0, 1e-12, "hybrid Recall@1 should be exact on synthetic data");
  require_near(report.mean_reciprocal_rank, 1.0, 1e-12, "hybrid MRR should be exact on synthetic data");
}

void test_versioned_corpus_contract() {
  const auto path = std::filesystem::temp_directory_path() / "reporecall-invalid-documents.tsv";
  {
    std::ofstream output(path);
    output << "id\tkind\trepository\ttimestamp\ttitle\ttext\tfiles\turl\n";
    output << "doc\tcommit\tdemo/repo\t2026-01-01T00:00:00Z\tTitle\tText\t\t\n";
  }
  bool rejected = false;
  try {
    static_cast<void>(reporecall::load_documents(path));
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  std::filesystem::remove(path);
  require(rejected, "corpus loader should reject files without a version header");
}

void test_parallel_and_persisted_indexes() {
  const auto documents = sample_documents();
  const auto vectors = sample_vectors();
  const reporecall::Bm25Index sequential(documents, 1.2, 0.75, 1);
  const reporecall::Bm25Index parallel(documents, 1.2, 0.75, 4);
  require(sequential.matches_documents(documents), "BM25 should retain its corpus identity");
  const auto sequential_results = sequential.search("worker deadlock lock", 3);
  const auto parallel_results = parallel.search("worker deadlock lock", 3);
  require(sequential_results.size() == parallel_results.size(), "parallel BM25 should retain result count");
  for (std::size_t index = 0; index < sequential_results.size(); ++index) {
    require(
        sequential_results[index].document_index == parallel_results[index].document_index,
        "parallel BM25 should retain result ordering");
    require_near(
        sequential_results[index].score,
        parallel_results[index].score,
        1e-12,
        "parallel BM25 should retain scores");
  }

  const auto temporary = std::filesystem::temp_directory_path();
  const auto sparse_path = temporary / "reporecall-test.rrbm25";
  const auto dense_path = temporary / "reporecall-test.rrdense";
  sequential.save(sparse_path);
  reporecall::write_dense_index(dense_path, documents, vectors);
  const auto loaded = reporecall::Bm25Index::load(sparse_path);
  const reporecall::MappedDenseIndex mapped(dense_path, documents);

  const auto loaded_results = loaded.search("worker deadlock lock", 3);
  require(loaded.matches_documents(documents), "loaded BM25 should retain corpus identity");
  require(loaded_results.size() == sequential_results.size(), "loaded BM25 should retain result count");
  for (std::size_t index = 0; index < loaded_results.size(); ++index) {
    require(
        loaded_results[index].document_index == sequential_results[index].document_index,
        "loaded BM25 should retain ordering");
    require_near(
        loaded_results[index].score,
        sequential_results[index].score,
        1e-12,
        "loaded BM25 should retain scores");
  }
  const reporecall::DenseIndex in_memory(documents, vectors);
  const auto memory_results = in_memory.search({0.1F, 0.9F, 0.0F}, 3);
  const auto mapped_results = mapped.search({0.1F, 0.9F, 0.0F}, 3);
  require(memory_results.size() == mapped_results.size(), "mapped dense search should retain count");
  for (std::size_t index = 0; index < memory_results.size(); ++index) {
    require(
        memory_results[index].document_index == mapped_results[index].document_index,
        "mapped dense search should retain ordering");
    require_near(
        memory_results[index].score,
        mapped_results[index].score,
        1e-7,
        "mapped dense search should retain scores");
  }

  bool rejected_wrong_corpus = false;
  auto reordered_documents = documents;
  std::swap(reordered_documents[0], reordered_documents[1]);
  require(
      !loaded.matches_documents(reordered_documents),
      "loaded BM25 should reject a different corpus order");
  try {
    static_cast<void>(reporecall::MappedDenseIndex(dense_path, reordered_documents));
  } catch (const std::runtime_error&) {
    rejected_wrong_corpus = true;
  }
  require(rejected_wrong_corpus, "mapped dense index should reject a different corpus order");

  {
    std::fstream sparse_file(sparse_path, std::ios::binary | std::ios::in | std::ios::out);
    require(static_cast<bool>(sparse_file), "test should reopen the sparse index");
    sparse_file.put('X');
  }
  bool rejected_corrupt_sparse = false;
  try {
    static_cast<void>(reporecall::Bm25Index::load(sparse_path));
  } catch (const std::runtime_error&) {
    rejected_corrupt_sparse = true;
  }
  require(rejected_corrupt_sparse, "BM25 loader should reject a corrupt signature");
  std::filesystem::remove(sparse_path);
  std::filesystem::remove(dense_path);
}

void test_atomic_snapshot_reload() {
  const auto documents = std::make_shared<const std::vector<reporecall::Document>>(sample_documents());
  const auto vectors = sample_vectors();
  const auto bm25 = std::make_shared<const reporecall::Bm25Index>(*documents, 1.2, 0.75, 2);
  const auto dense = std::make_shared<const reporecall::DenseIndex>(*documents, vectors);
  reporecall::SnapshotStore store(std::make_shared<const reporecall::SearchSnapshot>(
      1, documents, bm25, dense));

  std::atomic<bool> start{false};
  std::atomic<std::size_t> failures{0};
  std::vector<std::thread> readers;
  for (std::size_t reader = 0; reader < 4; ++reader) {
    readers.emplace_back([&]() {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (std::size_t iteration = 0; iteration < 2'000; ++iteration) {
        const auto snapshot = store.load();
        const auto results = snapshot->bm25().search("duplicate retry", 1);
        if (snapshot->generation() == 0 || results.empty() ||
            results.front().document_index >= snapshot->documents().size()) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  start.store(true, std::memory_order_release);
  store.publish(std::make_shared<const reporecall::SearchSnapshot>(2, documents, bm25, dense));
  store.publish(std::make_shared<const reporecall::SearchSnapshot>(3, documents, bm25, dense));
  for (auto& reader : readers) {
    reader.join();
  }
  require(failures.load(std::memory_order_relaxed) == 0, "snapshot reload should be safe for readers");
  require(store.load()->generation() == 3, "snapshot store should publish the latest generation");

  std::atomic<std::size_t> rejected_publishers{0};
  std::thread generation_four([&]() {
    try {
      store.publish(std::make_shared<const reporecall::SearchSnapshot>(4, documents, bm25, dense));
    } catch (const std::invalid_argument&) {
      rejected_publishers.fetch_add(1, std::memory_order_relaxed);
    }
  });
  std::thread generation_five([&]() {
    try {
      store.publish(std::make_shared<const reporecall::SearchSnapshot>(5, documents, bm25, dense));
    } catch (const std::invalid_argument&) {
      rejected_publishers.fetch_add(1, std::memory_order_relaxed);
    }
  });
  generation_four.join();
  generation_five.join();
  require(store.load()->generation() == 5, "concurrent publishers should retain the newest generation");
  require(
      rejected_publishers.load(std::memory_order_relaxed) <= 1,
      "at most the stale concurrent publisher should be rejected");
}

#ifdef REPORECALL_WITH_HNSWLIB
void test_hnsw_retrieval() {
  const auto documents = sample_documents();
  const auto vectors = sample_vectors();
  const reporecall::HnswIndex hnsw(documents, vectors, 8, 40, 20);
  const auto results = hnsw.search({0.1F, 0.9F, 0.0F}, 2);
  require(reporecall::hnsw_backend_available(), "compiled HNSW backend should report availability");
  require(results.size() == 2, "HNSW should respect top_k");
  require(results.front().document_index == 1, "HNSW should find the nearest synthetic vector");
}
#endif

}  // namespace

int main() {
  const std::vector<std::pair<std::string, std::function<void()>>> tests = {
      {"tokenizer", test_tokenizer},
      {"bm25", test_bm25},
      {"dense", test_dense},
      {"feature_hash_encoder", test_feature_hash_encoder},
      {"projection_manifest_integrity", test_projection_manifest_integrity},
      {"transport_neutral_search_service", test_transport_neutral_search_service},
      {"hybrid_fusion", test_hybrid_fusion},
      {"evaluation", test_evaluation},
      {"versioned_corpus_contract", test_versioned_corpus_contract},
      {"parallel_and_persisted_indexes", test_parallel_and_persisted_indexes},
      {"atomic_snapshot_reload", test_atomic_snapshot_reload},
#ifdef REPORECALL_WITH_HNSWLIB
      {"hnsw_retrieval", test_hnsw_retrieval},
#endif
  };

  std::size_t failures = 0;
  for (const auto& [name, test] : tests) {
    try {
      test();
      std::cout << "PASS " << name << '\n';
    } catch (const std::exception& error) {
      ++failures;
      std::cerr << "FAIL " << name << ": " << error.what() << '\n';
    }
  }
  if (failures != 0) {
    std::cerr << failures << " test(s) failed\n";
    return 1;
  }
  std::cout << tests.size() << " test(s) passed\n";
  return 0;
}
