#pragma once

#include "reporecall/service.hpp"
#include "reporecall/search_service.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace reporecall {

struct GrpcHealth {
  std::string status;
  std::uint64_t generation{};
  std::size_t documents{};
};

[[nodiscard]] bool grpc_transport_available() noexcept;
int run_grpc_service(const ServiceConfig& config);
[[nodiscard]] SearchResponse grpc_search(
    const std::string& target, const SearchRequest& request);
[[nodiscard]] GrpcHealth grpc_health(const std::string& target);
[[nodiscard]] std::uint64_t grpc_reload(const std::string& target);

}  // namespace reporecall
