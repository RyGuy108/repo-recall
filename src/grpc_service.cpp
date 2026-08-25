#include "reporecall/grpc_service.hpp"

#include "reporecall/search_service.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(REPORECALL_WITH_GRPC)
#include "reporecall.grpc.pb.h"

#include <grpcpp/grpcpp.h>
#endif

namespace reporecall {

bool grpc_transport_available() noexcept {
#if defined(REPORECALL_WITH_GRPC)
  return true;
#else
  return false;
#endif
}

#if defined(REPORECALL_WITH_GRPC)
namespace {

[[nodiscard]] RetrievalMode native_mode(
    const v1::RetrievalMode mode, const RetrievalMode fallback) {
  switch (mode) {
    case v1::RETRIEVAL_MODE_UNSPECIFIED:
      return fallback;
    case v1::RETRIEVAL_MODE_BM25:
      return RetrievalMode::bm25;
    case v1::RETRIEVAL_MODE_DENSE:
      return RetrievalMode::dense;
    case v1::RETRIEVAL_MODE_HYBRID:
      return RetrievalMode::hybrid;
    default:
      throw std::invalid_argument("unknown gRPC retrieval mode");
  }
}

[[nodiscard]] v1::RetrievalMode wire_mode(const RetrievalMode mode) noexcept {
  switch (mode) {
    case RetrievalMode::bm25:
      return v1::RETRIEVAL_MODE_BM25;
    case RetrievalMode::dense:
      return v1::RETRIEVAL_MODE_DENSE;
    case RetrievalMode::hybrid:
      return v1::RETRIEVAL_MODE_HYBRID;
  }
  return v1::RETRIEVAL_MODE_UNSPECIFIED;
}

class GrpcAdapter final : public v1::RepoRecall::Service {
 public:
  explicit GrpcAdapter(ServiceConfig config)
      : config_(std::move(config)), search_service_(config_) {}

  grpc::Status Search(
      grpc::ServerContext*, const v1::SearchRequest* request, v1::SearchResponse* response) override {
    try {
      if (request->query().size() > config_.max_request_bytes) {
        return {grpc::StatusCode::RESOURCE_EXHAUSTED, "query exceeds configured request limit"};
      }
      const std::size_t top_k =
          request->top_k() == 0 ? config_.default_top_k : request->top_k();
      const auto result = search_service_.search({
          .query = request->query(),
          .mode = native_mode(request->mode(), config_.default_mode),
          .top_k = top_k,
      });
      response->set_generation(result.generation);
      response->set_mode(wire_mode(result.mode));
      response->set_query(result.query);
      for (const auto& native_hit : result.hits) {
        auto* hit = response->add_hits();
        hit->set_rank(static_cast<std::uint32_t>(native_hit.rank));
        hit->set_id(native_hit.id);
        hit->set_score(native_hit.score);
        hit->set_repository(native_hit.repository);
        hit->set_title(native_hit.title);
        hit->set_url(native_hit.url);
      }
      return grpc::Status::OK;
    } catch (const std::invalid_argument& error) {
      return {grpc::StatusCode::INVALID_ARGUMENT, error.what()};
    } catch (const std::exception& error) {
      return {grpc::StatusCode::INTERNAL, error.what()};
    }
  }

  grpc::Status Health(
      grpc::ServerContext*, const v1::Empty*, v1::HealthResponse* response) override {
    response->set_status("ok");
    response->set_generation(search_service_.generation());
    response->set_documents(search_service_.document_count());
    return grpc::Status::OK;
  }

  grpc::Status Reload(
      grpc::ServerContext*, const v1::Empty*, v1::ReloadResponse* response) override {
    if (!config_.enable_reload) {
      return {grpc::StatusCode::PERMISSION_DENIED, "reload is disabled"};
    }
    try {
      response->set_generation(search_service_.reload());
      return grpc::Status::OK;
    } catch (const std::invalid_argument& error) {
      return {grpc::StatusCode::FAILED_PRECONDITION, error.what()};
    } catch (const std::exception& error) {
      return {grpc::StatusCode::INTERNAL, error.what()};
    }
  }

 private:
  ServiceConfig config_;
  SearchService search_service_;
};

}  // namespace
#endif

int run_grpc_service(const ServiceConfig& config) {
#if defined(REPORECALL_WITH_GRPC)
  const bool loopback =
      config.host == "127.0.0.1" || config.host == "::1" || config.host == "localhost";
  if (!loopback && !config.allow_remote) {
    throw std::invalid_argument("non-loopback gRPC binding requires --allow-remote true");
  }
  if (!loopback && config.enable_reload) {
    throw std::invalid_argument(
        "disable reload before binding gRPC remotely with --enable-reload false");
  }
  if (config.worker_count == 0 || config.port == 0) {
    throw std::invalid_argument("gRPC workers and port must be positive");
  }

  GrpcAdapter adapter(config);
  grpc::ServerBuilder builder;
  const std::string address = config.host + ":" + std::to_string(config.port);
  int selected_port = 0;
  builder.AddListeningPort(address, grpc::InsecureServerCredentials(), &selected_port);
  builder.RegisterService(&adapter);
  const int workers = static_cast<int>(std::min<std::size_t>(config.worker_count, 1024));
  builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::NUM_CQS, workers);
  builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MIN_POLLERS, workers);
  builder.SetSyncServerOption(grpc::ServerBuilder::SyncServerOption::MAX_POLLERS, workers);
  std::unique_ptr<grpc::Server> server = builder.BuildAndStart();
  if (server == nullptr || selected_port == 0) {
    throw std::runtime_error("could not start gRPC service on " + address);
  }
  std::cout << "{\"status\":\"ready\",\"transport\":\"grpc\",\"host\":\""
            << config.host << "\",\"port\":" << selected_port << ",\"workers\":"
            << config.worker_count << "}\n" << std::flush;
  server->Wait();
  return 0;
#else
  static_cast<void>(config);
  throw std::runtime_error(
      "gRPC support is not compiled; configure with REPORECALL_ENABLE_GRPC=ON");
#endif
}

SearchResponse grpc_search(const std::string& target, const SearchRequest& request) {
#if defined(REPORECALL_WITH_GRPC)
  if (target.empty()) {
    throw std::invalid_argument("gRPC target cannot be empty");
  }
  if (request.query.empty()) {
    throw std::invalid_argument("gRPC query cannot be empty");
  }
  if (request.top_k == 0 || request.top_k > 100) {
    throw std::invalid_argument("gRPC top_k must be between 1 and 100");
  }
  auto stub = v1::RepoRecall::NewStub(
      grpc::CreateChannel(target, grpc::InsecureChannelCredentials()));
  v1::SearchRequest wire_request;
  wire_request.set_query(request.query);
  wire_request.set_mode(wire_mode(request.mode));
  wire_request.set_top_k(static_cast<std::uint32_t>(request.top_k));
  v1::SearchResponse wire_response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
  const grpc::Status status = stub->Search(&context, wire_request, &wire_response);
  if (!status.ok()) {
    throw std::runtime_error(
        "gRPC search failed (" + std::to_string(status.error_code()) + "): " +
        status.error_message());
  }
  SearchResponse response{
      .generation = wire_response.generation(),
      .mode = native_mode(wire_response.mode(), request.mode),
      .query = wire_response.query(),
  };
  response.hits.reserve(static_cast<std::size_t>(wire_response.hits_size()));
  for (const auto& wire_hit : wire_response.hits()) {
    response.hits.push_back({
        .rank = wire_hit.rank(),
        .id = wire_hit.id(),
        .score = wire_hit.score(),
        .repository = wire_hit.repository(),
        .title = wire_hit.title(),
        .url = wire_hit.url(),
    });
  }
  return response;
#else
  static_cast<void>(target);
  static_cast<void>(request);
  throw std::runtime_error(
      "gRPC support is not compiled; configure with REPORECALL_ENABLE_GRPC=ON");
#endif
}

GrpcHealth grpc_health(const std::string& target) {
#if defined(REPORECALL_WITH_GRPC)
  if (target.empty()) {
    throw std::invalid_argument("gRPC target cannot be empty");
  }
  auto stub = v1::RepoRecall::NewStub(
      grpc::CreateChannel(target, grpc::InsecureChannelCredentials()));
  v1::Empty request;
  v1::HealthResponse wire_response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
  const grpc::Status status = stub->Health(&context, request, &wire_response);
  if (!status.ok()) {
    throw std::runtime_error(
        "gRPC health failed (" + std::to_string(status.error_code()) + "): " +
        status.error_message());
  }
  if (wire_response.documents() > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("gRPC health document count is too large for this client");
  }
  return {
      .status = wire_response.status(),
      .generation = wire_response.generation(),
      .documents = static_cast<std::size_t>(wire_response.documents()),
  };
#else
  static_cast<void>(target);
  throw std::runtime_error(
      "gRPC support is not compiled; configure with REPORECALL_ENABLE_GRPC=ON");
#endif
}

std::uint64_t grpc_reload(const std::string& target) {
#if defined(REPORECALL_WITH_GRPC)
  if (target.empty()) {
    throw std::invalid_argument("gRPC target cannot be empty");
  }
  auto stub = v1::RepoRecall::NewStub(
      grpc::CreateChannel(target, grpc::InsecureChannelCredentials()));
  v1::Empty request;
  v1::ReloadResponse wire_response;
  grpc::ClientContext context;
  context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
  const grpc::Status status = stub->Reload(&context, request, &wire_response);
  if (!status.ok()) {
    throw std::runtime_error(
        "gRPC reload failed (" + std::to_string(status.error_code()) + "): " +
        status.error_message());
  }
  return wire_response.generation();
#else
  static_cast<void>(target);
  throw std::runtime_error(
      "gRPC support is not compiled; configure with REPORECALL_ENABLE_GRPC=ON");
#endif
}

}  // namespace reporecall
