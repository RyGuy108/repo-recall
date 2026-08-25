#pragma once

#include "reporecall/types.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace reporecall {

struct ServiceConfig {
  std::filesystem::path documents_path;
  std::filesystem::path sparse_index_path;
  std::filesystem::path dense_index_path;
  std::filesystem::path document_vectors_path;
  std::string dense_backend{"exact"};
  std::string query_encoder{"hashing"};
  std::filesystem::path model_manifest_path;
  std::string host{"127.0.0.1"};
  std::uint16_t port{8080};
  std::size_t worker_count{4};
  std::size_t queue_capacity{128};
  std::size_t max_request_bytes{64 * 1024};
  std::size_t default_top_k{5};
  RetrievalMode default_mode{RetrievalMode::hybrid};
  double rrf_rank_constant{60.0};
  double sparse_weight{1.0};
  double dense_weight{1.0};
  bool allow_remote{};
  bool enable_reload{true};
  std::size_t index_threads{};
  std::size_t hnsw_connections{16};
  std::size_t hnsw_construction_ef{200};
  std::size_t hnsw_search_ef{50};
};

int run_http_service(const ServiceConfig& config);

}  // namespace reporecall
