#include "reporecall/service.hpp"

#include "reporecall/search_service.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reporecall {
namespace {

volatile std::sig_atomic_t stop_requested = 0;

extern "C" void request_stop(const int) {
  stop_requested = 1;
}

[[nodiscard]] std::string json_escape(const std::string_view value) {
  std::ostringstream output;
  for (const char raw_character : value) {
    const auto character = static_cast<unsigned char>(raw_character);
    switch (character) {
      case '"':
        output << "\\\"";
        break;
      case '\\':
        output << "\\\\";
        break;
      case '\n':
        output << "\\n";
        break;
      case '\r':
        output << "\\r";
        break;
      case '\t':
        output << "\\t";
        break;
      default:
        if (character < 0x20U) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<int>(character) << std::dec;
        } else {
          output << static_cast<char>(character);
        }
    }
  }
  return output.str();
}

[[nodiscard]] int hexadecimal_digit(const char value) noexcept {
  if (value >= '0' && value <= '9') {
    return value - '0';
  }
  if (value >= 'a' && value <= 'f') {
    return value - 'a' + 10;
  }
  if (value >= 'A' && value <= 'F') {
    return value - 'A' + 10;
  }
  return -1;
}

[[nodiscard]] std::string url_decode(const std::string_view value) {
  std::string decoded;
  decoded.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    if (value[index] == '+') {
      decoded.push_back(' ');
    } else if (value[index] == '%') {
      if (index + 2 >= value.size()) {
        throw std::invalid_argument("truncated percent-encoding in request target");
      }
      const int high = hexadecimal_digit(value[index + 1]);
      const int low = hexadecimal_digit(value[index + 2]);
      if (high < 0 || low < 0) {
        throw std::invalid_argument("invalid percent-encoding in request target");
      }
      decoded.push_back(static_cast<char>((high << 4) | low));
      index += 2;
    } else {
      decoded.push_back(value[index]);
    }
  }
  return decoded;
}

[[nodiscard]] bool valid_utf8(const std::string_view value) noexcept {
  std::size_t index = 0;
  while (index < value.size()) {
    const auto first = static_cast<unsigned char>(value[index]);
    if (first <= 0x7FU) {
      ++index;
      continue;
    }
    std::size_t continuation_count = 0;
    unsigned char second_minimum = 0x80U;
    unsigned char second_maximum = 0xBFU;
    if (first >= 0xC2U && first <= 0xDFU) {
      continuation_count = 1;
    } else if (first >= 0xE0U && first <= 0xEFU) {
      continuation_count = 2;
      if (first == 0xE0U) {
        second_minimum = 0xA0U;
      } else if (first == 0xEDU) {
        second_maximum = 0x9FU;
      }
    } else if (first >= 0xF0U && first <= 0xF4U) {
      continuation_count = 3;
      if (first == 0xF0U) {
        second_minimum = 0x90U;
      } else if (first == 0xF4U) {
        second_maximum = 0x8FU;
      }
    } else {
      return false;
    }
    if (index + continuation_count >= value.size()) {
      return false;
    }
    const auto second = static_cast<unsigned char>(value[index + 1]);
    if (second < second_minimum || second > second_maximum) {
      return false;
    }
    for (std::size_t offset = 2; offset <= continuation_count; ++offset) {
      const auto continuation = static_cast<unsigned char>(value[index + offset]);
      if (continuation < 0x80U || continuation > 0xBFU) {
        return false;
      }
    }
    index += continuation_count + 1;
  }
  return true;
}

[[nodiscard]] std::unordered_map<std::string, std::string> parse_query(
    const std::string_view query) {
  std::unordered_map<std::string, std::string> parameters;
  std::size_t start = 0;
  while (start <= query.size()) {
    const std::size_t end = query.find('&', start);
    const std::string_view component = query.substr(start, end - start);
    const std::size_t separator = component.find('=');
    if (!component.empty()) {
      parameters[url_decode(component.substr(0, separator))] =
          separator == std::string_view::npos ? std::string{} :
                                                url_decode(component.substr(separator + 1));
    }
    if (end == std::string_view::npos) {
      break;
    }
    start = end + 1;
  }
  return parameters;
}

[[nodiscard]] std::size_t parse_positive_size(
    const std::string& value, const std::string_view field, const std::size_t maximum) {
  std::size_t consumed = 0;
  unsigned long long parsed = 0;
  try {
    parsed = std::stoull(value, &consumed);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string(field) + " must be a positive integer");
  }
  if (consumed != value.size() || parsed == 0 || parsed > maximum) {
    throw std::invalid_argument(std::string(field) + " must be between 1 and " +
                                std::to_string(maximum));
  }
  return static_cast<std::size_t>(parsed);
}

struct HttpRequest {
  std::string method;
  std::string path;
  std::unordered_map<std::string, std::string> query;
  std::string body;
};

struct HttpResponse {
  int status{200};
  std::string reason{"OK"};
  std::string content_type{"application/json"};
  std::string body;
};

[[nodiscard]] std::string lowercase_ascii(std::string value) {
  for (char& character : value) {
    if (character >= 'A' && character <= 'Z') {
      character = static_cast<char>(character + ('a' - 'A'));
    }
  }
  return value;
}

[[nodiscard]] HttpRequest read_request(const int socket, const std::size_t maximum_bytes) {
  constexpr std::size_t maximum_header_bytes = 16 * 1024;
  std::string input;
  input.reserve(4096);
  std::size_t header_end = std::string::npos;
  char buffer[4096];
  while (header_end == std::string::npos) {
    const ssize_t received = ::recv(socket, buffer, sizeof(buffer), 0);
    if (received == 0) {
      throw std::invalid_argument("connection closed before request headers");
    }
    if (received < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error(std::string("could not read request: ") + std::strerror(errno));
    }
    input.append(buffer, static_cast<std::size_t>(received));
    if (input.size() > maximum_header_bytes + maximum_bytes) {
      throw std::length_error("request exceeds configured size limit");
    }
    header_end = input.find("\r\n\r\n");
    if (header_end == std::string::npos && input.size() > maximum_header_bytes) {
      throw std::length_error("request headers exceed 16 KiB");
    }
  }

  std::istringstream headers(input.substr(0, header_end));
  std::string request_line;
  if (!std::getline(headers, request_line) ||
      (!request_line.empty() && request_line.back() == '\r')) {
    if (!request_line.empty()) {
      request_line.pop_back();
    }
  }
  std::istringstream request_line_stream(request_line);
  std::string target;
  std::string version;
  std::string unexpected;
  HttpRequest request;
  if (!(request_line_stream >> request.method >> target >> version) ||
      !version.starts_with("HTTP/1.") || (request_line_stream >> unexpected)) {
    throw std::invalid_argument("malformed HTTP request line");
  }

  std::size_t content_length = 0;
  bool has_content_length = false;
  std::string line;
  while (std::getline(headers, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const std::size_t separator = line.find(':');
    if (separator == std::string::npos) {
      throw std::invalid_argument("malformed HTTP header");
    }
    const std::string name = lowercase_ascii(line.substr(0, separator));
    std::string value = line.substr(separator + 1);
    const std::size_t first = value.find_first_not_of(" \t");
    value = first == std::string::npos ? std::string{} : value.substr(first);
    if (name == "content-length") {
      if (has_content_length) {
        throw std::invalid_argument("duplicate Content-Length header");
      }
      has_content_length = true;
      content_length = value == "0" ? 0 : parse_positive_size(
                                                  value,
                                                  "Content-Length",
                                                  std::numeric_limits<std::size_t>::max());
      if (content_length > maximum_bytes) {
        throw std::length_error("request body exceeds configured size limit");
      }
    } else if (name == "transfer-encoding") {
      throw std::invalid_argument("Transfer-Encoding is not supported");
    }
  }
  if (content_length > maximum_bytes) {
    throw std::length_error("request body exceeds configured size limit");
  }

  const std::size_t body_start = header_end + 4;
  while (input.size() - body_start < content_length) {
    const ssize_t received = ::recv(socket, buffer, sizeof(buffer), 0);
    if (received == 0) {
      throw std::invalid_argument("connection closed before request body");
    }
    if (received < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error(std::string("could not read request body: ") +
                               std::strerror(errno));
    }
    input.append(buffer, static_cast<std::size_t>(received));
    if (input.size() - body_start > maximum_bytes) {
      throw std::length_error("request body exceeds configured size limit");
    }
  }
  request.body = input.substr(body_start, content_length);

  const std::size_t query_start = target.find('?');
  request.path = url_decode(target.substr(0, query_start));
  if (query_start != std::string::npos) {
    request.query = parse_query(std::string_view(target).substr(query_start + 1));
  }
  return request;
}

void send_all(const int socket, const std::string_view data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t result = ::send(socket, data.data() + sent, data.size() - sent, 0);
    if (result < 0) {
      if (errno == EINTR) {
        continue;
      }
      return;
    }
    if (result == 0) {
      return;
    }
    sent += static_cast<std::size_t>(result);
  }
}

void send_response(const int socket, const HttpResponse& response) {
  std::ostringstream output;
  output << "HTTP/1.1 " << response.status << ' ' << response.reason << "\r\n"
         << "Content-Type: " << response.content_type << "\r\n"
         << "Content-Length: " << response.body.size() << "\r\n"
         << "Connection: close\r\n"
         << "X-Content-Type-Options: nosniff\r\n\r\n"
         << response.body;
  send_all(socket, output.str());
}

class SocketQueue {
 public:
  explicit SocketQueue(const std::size_t capacity) : capacity_(capacity) {}

  [[nodiscard]] bool try_push(const int socket) {
    std::lock_guard lock(mutex_);
    if (closed_ || sockets_.size() >= capacity_) {
      return false;
    }
    sockets_.push_back(socket);
    condition_.notify_one();
    return true;
  }

  [[nodiscard]] std::optional<int> pop() {
    std::unique_lock lock(mutex_);
    condition_.wait(lock, [this]() { return closed_ || !sockets_.empty(); });
    if (sockets_.empty()) {
      return std::nullopt;
    }
    const int socket = sockets_.front();
    sockets_.pop_front();
    return socket;
  }

  void close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    condition_.notify_all();
  }

 private:
  std::size_t capacity_{};
  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<int> sockets_;
  bool closed_{};
};

struct ServiceMetrics {
  std::atomic<std::uint64_t> requests{0};
  std::atomic<std::uint64_t> searches{0};
  std::atomic<std::uint64_t> errors{0};
  std::atomic<std::uint64_t> rejected{0};
  std::atomic<std::uint64_t> reloads{0};
  std::atomic<std::uint64_t> in_flight{0};
  std::atomic<std::uint64_t> total_latency_microseconds{0};
};

class ServiceRuntime {
 public:
  explicit ServiceRuntime(ServiceConfig config)
      : config_(std::move(config)), search_service_(config_) {}

  [[nodiscard]] HttpResponse handle(const HttpRequest& request) {
    if (request.method == "GET" && request.path == "/healthz") {
      return {.body = "{\"status\":\"ok\",\"generation\":" +
                      std::to_string(search_service_.generation()) + ",\"documents\":" +
                      std::to_string(search_service_.document_count()) + "}\n"};
    }
    if (request.method == "GET" && request.path == "/metrics") {
      return metrics_response();
    }
    if (request.method == "POST" && request.path == "/reload") {
      if (!config_.enable_reload) {
        return {.status = 403,
                .reason = "Forbidden",
                .body = "{\"error\":\"reload endpoint is disabled\"}\n"};
      }
      return reload();
    }
    if ((request.method == "POST" || request.method == "GET") &&
        request.path == "/search") {
      return search(request);
    }
    return {.status = 404,
            .reason = "Not Found",
            .body = "{\"error\":\"route not found\"}\n"};
  }

  ServiceMetrics& metrics() noexcept { return metrics_; }

 private:
  [[nodiscard]] HttpResponse search(const HttpRequest& request) {
    std::string query_text = request.body;
    if (query_text.empty()) {
      if (const auto found = request.query.find("q"); found != request.query.end()) {
        query_text = found->second;
      }
    }
    if (query_text.empty()) {
      throw std::invalid_argument("search query cannot be empty");
    }
    if (!valid_utf8(query_text)) {
      throw std::invalid_argument("search query must be valid UTF-8");
    }
    RetrievalMode mode = config_.default_mode;
    if (const auto found = request.query.find("mode"); found != request.query.end()) {
      mode = parse_retrieval_mode(found->second);
    }
    std::size_t top_k = config_.default_top_k;
    if (const auto found = request.query.find("top_k"); found != request.query.end()) {
      top_k = parse_positive_size(found->second, "top_k", 100);
    }

    const auto response = search_service_.search({
        .query = query_text,
        .mode = mode,
        .top_k = top_k,
    });
    metrics_.searches.fetch_add(1, std::memory_order_relaxed);

    std::ostringstream output;
    output << std::setprecision(10) << "{\"generation\":" << response.generation
           << ",\"mode\":\"" << to_string(mode) << "\",\"query\":\""
           << json_escape(query_text) << "\",\"results\":[";
    for (std::size_t index = 0; index < response.hits.size(); ++index) {
      if (index != 0) {
        output << ',';
      }
      const auto& hit = response.hits[index];
      output << "{\"rank\":" << hit.rank << ",\"id\":\"" << json_escape(hit.id)
             << "\",\"score\":" << hit.score << ",\"repository\":\""
             << json_escape(hit.repository) << "\",\"title\":\""
             << json_escape(hit.title) << "\",\"url\":\""
             << json_escape(hit.url) << "\"}";
    }
    output << "]}\n";
    return {.body = output.str()};
  }

  [[nodiscard]] HttpResponse reload() {
    std::lock_guard lock(reload_mutex_);
    const std::uint64_t generation = search_service_.reload();
    metrics_.reloads.fetch_add(1, std::memory_order_relaxed);
    return {.body = "{\"reloaded\":true,\"generation\":" +
                    std::to_string(generation) + "}\n"};
  }

  [[nodiscard]] HttpResponse metrics_response() const {
    std::ostringstream output;
    output << "# TYPE reporecall_requests_total counter\n"
           << "reporecall_requests_total "
           << metrics_.requests.load(std::memory_order_relaxed) << '\n'
           << "# TYPE reporecall_searches_total counter\n"
           << "reporecall_searches_total "
           << metrics_.searches.load(std::memory_order_relaxed) << '\n'
           << "# TYPE reporecall_errors_total counter\n"
           << "reporecall_errors_total " << metrics_.errors.load(std::memory_order_relaxed)
           << '\n'
           << "# TYPE reporecall_rejected_total counter\n"
           << "reporecall_rejected_total "
           << metrics_.rejected.load(std::memory_order_relaxed) << '\n'
           << "# TYPE reporecall_reloads_total counter\n"
           << "reporecall_reloads_total "
           << metrics_.reloads.load(std::memory_order_relaxed) << '\n'
           << "# TYPE reporecall_in_flight gauge\n"
           << "reporecall_in_flight " << metrics_.in_flight.load(std::memory_order_relaxed)
           << '\n'
           << "# TYPE reporecall_request_latency_microseconds_total counter\n"
           << "reporecall_request_latency_microseconds_total "
           << metrics_.total_latency_microseconds.load(std::memory_order_relaxed) << '\n';
    return {.content_type = "text/plain; version=0.0.4", .body = output.str()};
  }

  ServiceConfig config_;
  SearchService search_service_;
  ServiceMetrics metrics_;
  std::mutex reload_mutex_;
};

void configure_client_socket(const int socket) {
  timeval timeout{.tv_sec = 5, .tv_usec = 0};
  static_cast<void>(::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)));
  static_cast<void>(::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)));
}

void handle_connection(
    const int socket, ServiceRuntime& runtime, const std::size_t maximum_request_bytes) {
  const auto started = std::chrono::steady_clock::now();
  runtime.metrics().requests.fetch_add(1, std::memory_order_relaxed);
  runtime.metrics().in_flight.fetch_add(1, std::memory_order_relaxed);
  try {
    send_response(socket, runtime.handle(read_request(socket, maximum_request_bytes)));
  } catch (const std::length_error& error) {
    runtime.metrics().errors.fetch_add(1, std::memory_order_relaxed);
    send_response(
        socket,
        {.status = 413,
         .reason = "Payload Too Large",
         .body = "{\"error\":\"" + json_escape(error.what()) + "\"}\n"});
  } catch (const std::invalid_argument& error) {
    runtime.metrics().errors.fetch_add(1, std::memory_order_relaxed);
    send_response(
        socket,
        {.status = 400,
         .reason = "Bad Request",
         .body = "{\"error\":\"" + json_escape(error.what()) + "\"}\n"});
  } catch (const std::exception& error) {
    runtime.metrics().errors.fetch_add(1, std::memory_order_relaxed);
    send_response(
        socket,
        {.status = 500,
         .reason = "Internal Server Error",
         .body = "{\"error\":\"" + json_escape(error.what()) + "\"}\n"});
  }
  runtime.metrics().in_flight.fetch_sub(1, std::memory_order_relaxed);
  const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - started);
  runtime.metrics().total_latency_microseconds.fetch_add(
      static_cast<std::uint64_t>(elapsed.count()), std::memory_order_relaxed);
}

[[nodiscard]] int create_listener(
    const std::string& host, const std::uint16_t port, std::uint16_t& bound_port) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  addrinfo* addresses = nullptr;
  const std::string port_string = std::to_string(port);
  const int lookup = ::getaddrinfo(host.empty() ? nullptr : host.c_str(), port_string.c_str(),
                                   &hints, &addresses);
  if (lookup != 0) {
    throw std::runtime_error(std::string("could not resolve service address: ") +
                             ::gai_strerror(lookup));
  }

  int listener = -1;
  for (addrinfo* address = addresses; address != nullptr; address = address->ai_next) {
    listener = ::socket(address->ai_family, address->ai_socktype, address->ai_protocol);
    if (listener < 0) {
      continue;
    }
    const int enabled = 1;
    static_cast<void>(
        ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled)));
    if (::bind(listener, address->ai_addr, address->ai_addrlen) == 0 &&
        ::listen(listener, 128) == 0) {
      break;
    }
    ::close(listener);
    listener = -1;
  }
  ::freeaddrinfo(addresses);
  if (listener < 0) {
    throw std::runtime_error(std::string("could not bind service socket: ") +
                             std::strerror(errno));
  }

  sockaddr_storage address{};
  socklen_t address_length = sizeof(address);
  if (::getsockname(listener, reinterpret_cast<sockaddr*>(&address), &address_length) != 0) {
    ::close(listener);
    throw std::runtime_error("could not inspect bound service socket");
  }
  if (address.ss_family == AF_INET) {
    bound_port = ntohs(reinterpret_cast<sockaddr_in*>(&address)->sin_port);
  } else {
    bound_port = ntohs(reinterpret_cast<sockaddr_in6*>(&address)->sin6_port);
  }
  return listener;
}

}  // namespace

int run_http_service(const ServiceConfig& config) {
  if (config.documents_path.empty() || config.worker_count == 0 || config.queue_capacity == 0 ||
      config.max_request_bytes == 0 || config.default_top_k == 0) {
    throw std::invalid_argument("service paths, worker counts, limits, and top_k must be positive");
  }
  if (config.max_request_bytes > 16 * 1024 * 1024) {
    throw std::invalid_argument("service request limit cannot exceed 16 MiB");
  }
  if (!std::isfinite(config.rrf_rank_constant) || !std::isfinite(config.sparse_weight) ||
      !std::isfinite(config.dense_weight) || config.rrf_rank_constant < 0.0 ||
      config.sparse_weight < 0.0 || config.dense_weight < 0.0 ||
      (config.sparse_weight == 0.0 && config.dense_weight == 0.0)) {
    throw std::invalid_argument(
        "service fusion parameters must be finite, non-negative, and not both zero");
  }
  if (!config.dense_index_path.empty() && !config.document_vectors_path.empty()) {
    throw std::invalid_argument("choose either a mapped dense index or document vectors");
  }
  const bool loopback =
      config.host == "127.0.0.1" || config.host == "::1" || config.host == "localhost";
  if (!loopback && !config.allow_remote) {
    throw std::invalid_argument(
        "non-loopback service binding requires --allow-remote true");
  }
  if (!loopback && config.enable_reload) {
    throw std::invalid_argument(
        "disable reload before binding remotely with --enable-reload false");
  }
  stop_requested = 0;
  std::signal(SIGPIPE, SIG_IGN);
  std::signal(SIGINT, request_stop);
  std::signal(SIGTERM, request_stop);

  ServiceRuntime runtime(config);
  std::uint16_t bound_port = 0;
  const int listener = create_listener(config.host, config.port, bound_port);
  SocketQueue queue(config.queue_capacity);
  std::vector<std::thread> workers;
  workers.reserve(config.worker_count);
  for (std::size_t worker = 0; worker < config.worker_count; ++worker) {
    workers.emplace_back([&]() {
      while (const auto socket = queue.pop()) {
        handle_connection(*socket, runtime, config.max_request_bytes);
        ::close(*socket);
      }
    });
  }

  std::cout << "{\"status\":\"ready\",\"host\":\"" << json_escape(config.host)
            << "\",\"port\":" << bound_port << ",\"workers\":" << config.worker_count
            << ",\"queue_capacity\":" << config.queue_capacity << "}\n"
            << std::flush;

  pollfd descriptor{.fd = listener, .events = POLLIN, .revents = 0};
  while (stop_requested == 0) {
    const int ready = ::poll(&descriptor, 1, 250);
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (ready == 0 || (descriptor.revents & POLLIN) == 0) {
      continue;
    }
    const int client = ::accept(listener, nullptr, nullptr);
    if (client < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    configure_client_socket(client);
    if (!queue.try_push(client)) {
      runtime.metrics().rejected.fetch_add(1, std::memory_order_relaxed);
      send_response(
          client,
          {.status = 503,
           .reason = "Service Unavailable",
           .body = "{\"error\":\"request queue is full\"}\n"});
      ::close(client);
    }
  }

  ::close(listener);
  queue.close();
  for (auto& worker : workers) {
    worker.join();
  }
  return 0;
}

}  // namespace reporecall
