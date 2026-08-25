#include "reporecall/bm25.hpp"
#include "reporecall/corpus.hpp"
#include "reporecall/dense_index.hpp"
#include "reporecall/evaluator.hpp"
#include "reporecall/grpc_service.hpp"
#include "reporecall/hnsw_index.hpp"
#include "reporecall/query_encoder.hpp"
#include "reporecall/service.hpp"
#include "reporecall/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using Arguments = std::unordered_map<std::string, std::string>;

[[nodiscard]] Arguments parse_arguments(const int argc, char** argv, const int start) {
  Arguments arguments;
  for (int index = start; index < argc; ++index) {
    const std::string key = argv[index];
    if (!key.starts_with("--")) {
      throw std::invalid_argument("expected an option beginning with --, received " + key);
    }
    if (index + 1 >= argc || std::string(argv[index + 1]).starts_with("--")) {
      throw std::invalid_argument("missing value for " + key);
    }
    arguments[key.substr(2)] = argv[++index];
  }
  return arguments;
}

[[nodiscard]] const std::string& required(const Arguments& arguments, const std::string& name) {
  const auto found = arguments.find(name);
  if (found == arguments.end() || found->second.empty()) {
    throw std::invalid_argument("missing required option --" + name);
  }
  return found->second;
}

[[nodiscard]] std::string option(
    const Arguments& arguments, const std::string& name, const std::string& fallback) {
  const auto found = arguments.find(name);
  return found == arguments.end() ? fallback : found->second;
}

[[nodiscard]] std::size_t positive_integer(
    const Arguments& arguments, const std::string& name, const std::size_t fallback) {
  const auto found = arguments.find(name);
  if (found == arguments.end()) {
    return fallback;
  }
  std::size_t consumed = 0;
  unsigned long long value = 0;
  try {
    value = std::stoull(found->second, &consumed);
  } catch (const std::exception&) {
    throw std::invalid_argument("--" + name + " must be a positive integer");
  }
  if (consumed != found->second.size() || value == 0) {
    throw std::invalid_argument("--" + name + " must be a positive integer");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] double nonnegative_number(
    const Arguments& arguments, const std::string& name, const double fallback) {
  const auto found = arguments.find(name);
  if (found == arguments.end()) {
    return fallback;
  }
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(found->second, &consumed);
  } catch (const std::exception&) {
    throw std::invalid_argument("--" + name + " must be a non-negative finite number");
  }
  if (consumed != found->second.size() || !std::isfinite(value) || value < 0.0) {
    throw std::invalid_argument("--" + name + " must be a non-negative finite number");
  }
  return value;
}

[[nodiscard]] bool boolean_option(
    const Arguments& arguments, const std::string& name, const bool fallback) {
  const auto found = arguments.find(name);
  if (found == arguments.end()) {
    return fallback;
  }
  if (found->second == "true" || found->second == "1") {
    return true;
  }
  if (found->second == "false" || found->second == "0") {
    return false;
  }
  throw std::invalid_argument("--" + name + " must be true or false");
}

[[nodiscard]] std::string json_escape(const std::string& value) {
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
      case '\b':
        output << "\\b";
        break;
      case '\f':
        output << "\\f";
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
        if (character < 0x20) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<int>(character) << std::dec;
        } else {
          output << static_cast<char>(character);
        }
    }
  }
  return output.str();
}

[[nodiscard]] std::vector<float> parse_vector(const std::string& value) {
  std::vector<float> vector;
  std::stringstream stream(value);
  std::string component;
  while (std::getline(stream, component, ',')) {
    std::size_t consumed = 0;
    try {
      const float parsed = std::stof(component, &consumed);
      if (consumed != component.size()) {
        throw std::invalid_argument("trailing characters");
      }
      vector.push_back(parsed);
    } catch (const std::exception&) {
      throw std::invalid_argument("--query-vector must be comma-separated floating-point values");
    }
  }
  if (vector.empty()) {
    throw std::invalid_argument("--query-vector cannot be empty");
  }
  return vector;
}

void print_usage() {
  std::cerr
      << "RepoRecall\n"
      << "  reporecall build-index --documents PATH --document-vectors PATH "
         "--sparse-output PATH --dense-output PATH [--threads N]\n"
      << "  reporecall embed --query TEXT --dimensions N\n"
      << "  reporecall export-vectors --documents PATH --queries PATH "
         "--document-output PATH --query-output PATH --query-encoder onnx "
         "--model-manifest PATH [--batch-size 32]\n"
      << "  reporecall benchmark-encoder --queries PATH --query-encoder onnx "
         "--model-manifest PATH [--split all] [--batch-size 8] [--repeat 20] [--warmup 2] "
         "[--output PATH]\n"
      << "  reporecall stats --documents PATH [--sparse-index PATH]\n"
      << "  reporecall search --documents PATH --query TEXT [--mode bm25] [--top-k 5]\n"
      << "  reporecall search --documents PATH --queries PATH --query-id ID "
         "--document-vectors PATH --query-vectors PATH --mode hybrid\n"
      << "  reporecall evaluate --documents PATH --queries PATH [--mode bm25|dense|hybrid] "
         "[--document-vectors PATH --query-vectors PATH] [--split all] [--top-k 5] [--repeat 1] "
         "[--rrf-k 60] [--sparse-weight 1] [--dense-weight 1] "
         "[--details true] [--failures-only true]\n"
      << "  reporecall compare --documents PATH --queries PATH --document-vectors PATH "
         "--query-vectors PATH [--split all] [--top-k 5] [--details true]\n"
      << "  reporecall ann-compare --documents PATH --queries PATH --document-vectors PATH "
         "--query-vectors PATH [--top-k 10] [--hnsw-m 16] [--hnsw-ef-construction 200] "
         "[--hnsw-ef-search 50]\n"
      << "  reporecall serve --documents PATH [--sparse-index PATH] "
         "[--mapped-dense PATH|--document-vectors PATH] [--host 127.0.0.1] [--port 8080] "
         "[--workers N] [--queue-capacity N] [--mode bm25|dense|hybrid] "
         "[--rrf-k 60] [--sparse-weight 1] [--dense-weight 1] "
         "[--allow-remote false] [--enable-reload true]\n"
      << "  reporecall serve-grpc (same data, encoder, binding, and worker options as serve)\n"
      << "  reporecall grpc-search --target HOST:PORT --query TEXT "
         "[--mode hybrid] [--top-k 5]\n"
      << "  reporecall grpc-health --target HOST:PORT\n"
      << "  reporecall grpc-reload --target HOST:PORT\n"
      << "  reporecall benchmark (same options as evaluate; defaults to --repeat 100)\n";
}

[[nodiscard]] std::vector<float> encode_query(
    const Arguments& arguments, const std::string_view text, const std::size_t dimensions) {
  const std::string encoder = option(arguments, "query-encoder", "hashing");
  const auto model_manifest = option(arguments, "model-manifest", "");
  return reporecall::make_query_encoder(encoder, dimensions, model_manifest)->encode(text);
}

[[nodiscard]] std::unique_ptr<reporecall::Bm25Index> make_bm25(
    const Arguments& arguments, const std::vector<reporecall::Document>& documents) {
  std::unique_ptr<reporecall::Bm25Index> index;
  if (const auto found = arguments.find("sparse-index"); found != arguments.end()) {
    index = std::make_unique<reporecall::Bm25Index>(
        reporecall::Bm25Index::load(found->second));
  } else {
    index = std::make_unique<reporecall::Bm25Index>(
        documents, 1.2, 0.75, positive_integer(arguments, "threads", 0));
  }
  if (!index->matches_documents(documents)) {
    throw std::invalid_argument("BM25 index document ordering does not match the corpus");
  }
  return index;
}

struct DenseResources {
  std::unique_ptr<reporecall::VectorTable> vectors;
  std::unique_ptr<reporecall::DenseSearchIndex> index;
};

[[nodiscard]] DenseResources make_dense(
    const Arguments& arguments, const std::vector<reporecall::Document>& documents) {
  DenseResources resources;
  const std::string backend = option(arguments, "dense-backend", "exact");
  if (backend == "hnsw") {
    resources.vectors = std::make_unique<reporecall::VectorTable>(
        reporecall::load_vectors(required(arguments, "document-vectors")));
    resources.index = std::make_unique<reporecall::HnswIndex>(
        documents,
        *resources.vectors,
        positive_integer(arguments, "hnsw-m", 16),
        positive_integer(arguments, "hnsw-ef-construction", 200),
        positive_integer(arguments, "hnsw-ef-search", 50));
  } else if (backend != "exact") {
    throw std::invalid_argument("--dense-backend must be exact or hnsw");
  } else if (const auto found = arguments.find("mapped-dense"); found != arguments.end()) {
    resources.index =
        std::make_unique<reporecall::MappedDenseIndex>(found->second, documents);
  } else {
    resources.vectors = std::make_unique<reporecall::VectorTable>(
        reporecall::load_vectors(required(arguments, "document-vectors")));
    resources.index =
        std::make_unique<reporecall::DenseIndex>(documents, *resources.vectors);
  }
  return resources;
}

[[nodiscard]] double ann_recall_at_k(
    const std::vector<reporecall::Query>& queries,
    const reporecall::VectorTable& query_vectors,
    const reporecall::DenseSearchIndex& exact,
    const reporecall::DenseSearchIndex& approximate,
    const std::string& split,
    const std::size_t top_k) {
  double recall_sum = 0.0;
  std::size_t query_count = 0;
  for (const auto& query : queries) {
    if (split != "all" && query.split != split) {
      continue;
    }
    const auto vector = query_vectors.row_copy(query.id);
    const auto expected = exact.search(vector, top_k);
    const auto actual = approximate.search(vector, top_k);
    std::unordered_set<std::size_t> expected_documents;
    for (const auto& result : expected) {
      expected_documents.insert(result.document_index);
    }
    std::size_t overlap = 0;
    for (const auto& result : actual) {
      if (expected_documents.contains(result.document_index)) {
        ++overlap;
      }
    }
    if (!expected.empty()) {
      recall_sum += static_cast<double>(overlap) / static_cast<double>(expected.size());
    }
    ++query_count;
  }
  if (query_count == 0) {
    throw std::invalid_argument("no queries match split " + split);
  }
  return recall_sum / static_cast<double>(query_count);
}

void write_string_array(std::ostream& output, const std::vector<std::string>& values) {
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      output << ',';
    }
    output << '"' << json_escape(values[index]) << '"';
  }
  output << ']';
}

void write_evaluation_report(
    std::ostream& output,
    const reporecall::EvaluationReport& report,
    const bool include_details,
    const bool failures_only) {
  output << std::fixed << std::setprecision(6)
         << "{\"mode\":\"" << reporecall::to_string(report.mode) << "\",\"split\":\""
         << json_escape(report.split) << "\",\"queries\":" << report.query_count
         << ",\"timed_searches\":" << report.timed_searches << ",\"top_k\":" << report.top_k
         << ",\"recall_at_k\":" << report.recall_at_k
         << ",\"mrr\":" << report.mean_reciprocal_rank
         << ",\"p50_us\":" << report.p50_microseconds
         << ",\"p95_us\":" << report.p95_microseconds
         << ",\"p99_us\":" << report.p99_microseconds
         << ",\"queries_per_second\":" << report.queries_per_second
         << ",\"user_cpu_seconds\":" << report.user_cpu_seconds
         << ",\"system_cpu_seconds\":" << report.system_cpu_seconds
         << ",\"peak_resident_bytes\":" << report.peak_resident_bytes
         << ",\"rrf_k\":" << report.rrf_rank_constant
         << ",\"sparse_weight\":" << report.sparse_weight
         << ",\"dense_weight\":" << report.dense_weight;
  if (include_details) {
    output << ",\"diagnostics\":[";
    std::size_t written = 0;
    for (const auto& diagnostic : report.diagnostics) {
      if (failures_only && diagnostic.first_relevant_rank != 0) {
        continue;
      }
      if (written++ != 0) {
        output << ',';
      }
      output << "{\"query_id\":\"" << json_escape(diagnostic.query_id)
             << "\",\"split\":\"" << json_escape(diagnostic.split) << "\",\"relevant_ids\":";
      write_string_array(output, diagnostic.relevant_ids);
      output << ",\"retrieved_ids\":";
      write_string_array(output, diagnostic.retrieved_ids);
      output << ",\"relevant_retrieved\":" << diagnostic.relevant_retrieved
             << ",\"first_relevant_rank\":" << diagnostic.first_relevant_rank << '}';
    }
    output << ']';
  }
  output << '}';
}

void run_stats(const Arguments& arguments) {
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto bm25 = make_bm25(arguments, documents);
  std::cout << std::fixed << std::setprecision(3)
            << "{\"documents\":" << bm25->document_count()
            << ",\"vocabulary\":" << bm25->vocabulary_size()
            << ",\"postings\":" << bm25->posting_count()
            << ",\"average_document_length\":" << bm25->average_document_length() << "}\n";
}

void run_embed(const Arguments& arguments) {
  const std::string& query = required(arguments, "query");
  const std::string encoder_name = option(arguments, "query-encoder", "hashing");
  const std::size_t expected_dimensions =
      encoder_name == "hashing" ? positive_integer(arguments, "dimensions", 0) : 0;
  const auto encoder = reporecall::make_query_encoder(
      encoder_name, expected_dimensions, option(arguments, "model-manifest", ""));
  const auto vector = encoder->encode(query);
  std::cout << std::setprecision(9) << "{\"dimensions\":" << vector.size()
            << ",\"vector\":[";
  for (std::size_t index = 0; index < vector.size(); ++index) {
    if (index != 0) {
      std::cout << ',';
    }
    std::cout << vector[index];
  }
  std::cout << "]}\n";
}

template <typename Item>
void write_encoded_vectors(
    const std::filesystem::path& path,
    const std::vector<Item>& items,
    const reporecall::QueryEncoder& encoder,
    const std::size_t batch_size) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("could not open vector output: " + path.string());
  }
  output << "# reporecall-vectors-v1 dimensions=" << encoder.dimensions() << "\nid";
  for (std::size_t dimension = 0; dimension < encoder.dimensions(); ++dimension) {
    output << "\tv" << dimension;
  }
  output << '\n' << std::setprecision(9);

  for (std::size_t offset = 0; offset < items.size(); offset += batch_size) {
    const std::size_t count = std::min(batch_size, items.size() - offset);
    std::vector<std::string> texts;
    texts.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
      texts.push_back(items[offset + index].text);
    }
    const auto vectors = encoder.encode_batch(texts);
    if (vectors.size() != count) {
      throw std::runtime_error("query encoder returned the wrong batch size");
    }
    for (std::size_t index = 0; index < count; ++index) {
      if (vectors[index].size() != encoder.dimensions()) {
        throw std::runtime_error("query encoder returned the wrong vector dimensions");
      }
      output << items[offset + index].id;
      for (const float value : vectors[index]) {
        output << '\t' << value;
      }
      output << '\n';
    }
  }
  if (!output) {
    throw std::runtime_error("could not write vector output: " + path.string());
  }
}

void run_export_vectors(const Arguments& arguments) {
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto queries = reporecall::load_queries(required(arguments, "queries"));
  const std::string encoder_name = option(arguments, "query-encoder", "onnx");
  const std::size_t expected_dimensions =
      encoder_name == "hashing" ? positive_integer(arguments, "dimensions", 0) : 0;
  const auto encoder = reporecall::make_query_encoder(
      encoder_name, expected_dimensions, option(arguments, "model-manifest", ""));
  const std::size_t batch_size = positive_integer(arguments, "batch-size", 32);
  write_encoded_vectors(
      required(arguments, "document-output"), documents, *encoder, batch_size);
  write_encoded_vectors(required(arguments, "query-output"), queries, *encoder, batch_size);
  std::cout << "{\"documents\":" << documents.size() << ",\"queries\":" << queries.size()
            << ",\"dimensions\":" << encoder->dimensions() << ",\"batch_size\":"
            << batch_size << "}\n";
}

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

void run_encoder_benchmark(const Arguments& arguments) {
  const auto queries = reporecall::load_queries(required(arguments, "queries"));
  const std::string split = option(arguments, "split", "all");
  std::vector<std::string> texts;
  for (const auto& query : queries) {
    if (split == "all" || query.split == split) {
      texts.push_back(query.text);
    }
  }
  if (texts.empty()) {
    throw std::invalid_argument("no queries match split " + split);
  }
  const auto encoder = reporecall::make_query_encoder(
      option(arguments, "query-encoder", "onnx"),
      0,
      option(arguments, "model-manifest", ""));
  const std::size_t batch_size = positive_integer(arguments, "batch-size", 8);
  const std::size_t repetitions = positive_integer(arguments, "repeat", 20);
  const std::size_t warmups = positive_integer(arguments, "warmup", 2);

  const auto run_pass = [&](std::vector<double>* durations, double& checksum) {
    for (std::size_t offset = 0; offset < texts.size(); offset += batch_size) {
      const std::size_t count = std::min(batch_size, texts.size() - offset);
      const std::vector<std::string> batch(
          texts.begin() + static_cast<std::ptrdiff_t>(offset),
          texts.begin() + static_cast<std::ptrdiff_t>(offset + count));
      const auto start = std::chrono::steady_clock::now();
      const auto vectors = encoder->encode_batch(batch);
      const auto elapsed = std::chrono::steady_clock::now() - start;
      if (vectors.size() != count) {
        throw std::runtime_error("query encoder returned the wrong benchmark batch size");
      }
      if (durations != nullptr) {
        durations->push_back(std::chrono::duration<double, std::milli>(elapsed).count());
      }
      for (const auto& vector : vectors) {
        if (vector.size() != encoder->dimensions()) {
          throw std::runtime_error("query encoder returned the wrong benchmark dimensions");
        }
        checksum += vector.front();
      }
    }
  };

  double checksum = 0.0;
  for (std::size_t warmup = 0; warmup < warmups; ++warmup) {
    run_pass(nullptr, checksum);
  }
  std::vector<double> batch_durations_ms;
  batch_durations_ms.reserve(
      repetitions * ((texts.size() + batch_size - 1) / batch_size));
  const auto benchmark_start = std::chrono::steady_clock::now();
  for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
    run_pass(&batch_durations_ms, checksum);
  }
  const double total_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - benchmark_start).count();
  const std::size_t encoded_texts = texts.size() * repetitions;
  std::ostringstream output;
  output << std::fixed << std::setprecision(6)
         << "{\"split\":\"" << json_escape(split) << "\",\"queries\":" << texts.size()
         << ",\"dimensions\":" << encoder->dimensions() << ",\"batch_size\":" << batch_size
         << ",\"warmups\":" << warmups << ",\"repetitions\":" << repetitions
         << ",\"batches\":" << batch_durations_ms.size()
         << ",\"encoded_texts\":" << encoded_texts
         << ",\"p50_batch_ms\":" << percentile(batch_durations_ms, 0.50)
         << ",\"p95_batch_ms\":" << percentile(batch_durations_ms, 0.95)
         << ",\"p99_batch_ms\":" << percentile(batch_durations_ms, 0.99)
         << ",\"texts_per_second\":"
         << (total_seconds > 0.0 ? static_cast<double>(encoded_texts) / total_seconds : 0.0)
         << ",\"checksum\":" << checksum << "}\n";
  const std::string encoded = output.str();
  if (const auto found = arguments.find("output"); found != arguments.end()) {
    const std::filesystem::path path = found->second;
    if (!path.parent_path().empty()) {
      std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream file(path);
    if (!file || !(file << encoded)) {
      throw std::runtime_error("could not write encoder benchmark output: " + path.string());
    }
  }
  std::cout << encoded;
}

void run_build_index(const Arguments& arguments) {
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto vectors = reporecall::load_vectors(required(arguments, "document-vectors"));
  const std::filesystem::path sparse_output = required(arguments, "sparse-output");
  const std::filesystem::path dense_output = required(arguments, "dense-output");
  if (sparse_output == dense_output) {
    throw std::invalid_argument("sparse and dense outputs must be different files");
  }

  const auto sparse_start = std::chrono::steady_clock::now();
  const reporecall::Bm25Index bm25(
      documents, 1.2, 0.75, positive_integer(arguments, "threads", 0));
  bm25.save(sparse_output);
  const auto dense_start = std::chrono::steady_clock::now();
  reporecall::write_dense_index(dense_output, documents, vectors);
  const auto finished = std::chrono::steady_clock::now();

  std::cout << std::fixed << std::setprecision(3)
            << "{\"documents\":" << documents.size() << ",\"dimensions\":" << vectors.dimensions
            << ",\"sparse_bytes\":" << std::filesystem::file_size(sparse_output)
            << ",\"dense_bytes\":" << std::filesystem::file_size(dense_output)
            << ",\"sparse_build_ms\":"
            << std::chrono::duration<double, std::milli>(dense_start - sparse_start).count()
            << ",\"dense_build_ms\":"
            << std::chrono::duration<double, std::milli>(finished - dense_start).count() << "}\n";
}

void run_search(const Arguments& arguments) {
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto bm25 = make_bm25(arguments, documents);
  const auto mode = reporecall::parse_retrieval_mode(option(arguments, "mode", "bm25"));
  const std::size_t top_k = positive_integer(arguments, "top-k", 5);

  std::string query_text;
  std::string query_id;
  std::optional<std::vector<float>> query_vector;
  if (const auto found = arguments.find("query-id"); found != arguments.end()) {
    query_id = found->second;
    const auto queries = reporecall::load_queries(required(arguments, "queries"));
    const auto query = std::find_if(
        queries.begin(), queries.end(), [&query_id](const auto& candidate) { return candidate.id == query_id; });
    if (query == queries.end()) {
      throw std::invalid_argument("unknown query id: " + query_id);
    }
    query_text = query->text;
    if (mode != reporecall::RetrievalMode::bm25) {
      if (const auto vectors = arguments.find("query-vectors"); vectors != arguments.end()) {
        query_vector = reporecall::load_vectors(vectors->second).row_copy(query_id);
      }
    }
  } else {
    query_text = required(arguments, "query");
    if (mode != reporecall::RetrievalMode::bm25) {
      if (const auto vector = arguments.find("query-vector"); vector != arguments.end()) {
        query_vector = parse_vector(vector->second);
      }
    }
  }

  DenseResources dense;
  if (mode != reporecall::RetrievalMode::bm25) {
    dense = make_dense(arguments, documents);
    if (!query_vector.has_value()) {
      query_vector = encode_query(arguments, query_text, dense.index->dimensions());
    }
  }
  const auto results = reporecall::retrieve(
      *bm25,
      dense.index.get(),
      mode,
      query_text,
      query_vector,
      top_k,
      documents.size(),
      nonnegative_number(arguments, "rrf-k", 60.0),
      nonnegative_number(arguments, "sparse-weight", 1.0),
      nonnegative_number(arguments, "dense-weight", 1.0));

  std::cout << std::setprecision(10) << "{\"mode\":\"" << reporecall::to_string(mode)
            << "\",\"query_id\":\"" << json_escape(query_id) << "\",\"query\":\""
            << json_escape(query_text) << "\",\"results\":[";
  for (std::size_t rank = 0; rank < results.size(); ++rank) {
    if (rank != 0) {
      std::cout << ',';
    }
    const auto& result = results[rank];
    const auto& document = documents[result.document_index];
    std::cout << "{\"rank\":" << rank + 1 << ",\"id\":\"" << json_escape(document.id)
              << "\",\"score\":" << result.score << ",\"repository\":\""
              << json_escape(document.repository) << "\",\"title\":\""
              << json_escape(document.title) << "\",\"url\":\"" << json_escape(document.url)
              << "\"}";
  }
  std::cout << "]}\n";
}

void run_evaluate(const Arguments& arguments, const bool benchmark) {
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto queries = reporecall::load_queries(required(arguments, "queries"));
  const auto bm25 = make_bm25(arguments, documents);
  const auto mode = reporecall::parse_retrieval_mode(option(arguments, "mode", "bm25"));

  std::unique_ptr<reporecall::VectorTable> query_vectors;
  DenseResources dense;
  if (mode != reporecall::RetrievalMode::bm25) {
    query_vectors = std::make_unique<reporecall::VectorTable>(
        reporecall::load_vectors(required(arguments, "query-vectors")));
    dense = make_dense(arguments, documents);
  }

  const reporecall::EvaluationOptions options{
      .mode = mode,
      .top_k = positive_integer(arguments, "top-k", 5),
      .repetitions = positive_integer(arguments, "repeat", benchmark ? 100 : 1),
      .split = option(arguments, "split", "all"),
      .rrf_rank_constant = nonnegative_number(arguments, "rrf-k", 60.0),
      .sparse_weight = nonnegative_number(arguments, "sparse-weight", 1.0),
      .dense_weight = nonnegative_number(arguments, "dense-weight", 1.0),
  };
  const auto report = reporecall::evaluate(
      documents, queries, *bm25, dense.index.get(), query_vectors.get(), options);
  write_evaluation_report(
      std::cout,
      report,
      boolean_option(arguments, "details", false),
      boolean_option(arguments, "failures-only", false));
  std::cout << '\n';
}

void run_compare(const Arguments& arguments) {
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto queries = reporecall::load_queries(required(arguments, "queries"));
  const auto query_vectors = reporecall::load_vectors(required(arguments, "query-vectors"));
  const auto bm25 = make_bm25(arguments, documents);
  const auto dense = make_dense(arguments, documents);

  const std::size_t top_k = positive_integer(arguments, "top-k", 5);
  const std::size_t repetitions = positive_integer(arguments, "repeat", 1);
  const std::string split = option(arguments, "split", "all");
  const bool include_details = boolean_option(arguments, "details", false);
  const bool failures_only = boolean_option(arguments, "failures-only", false);
  const double rrf_rank_constant = nonnegative_number(arguments, "rrf-k", 60.0);
  const double sparse_weight = nonnegative_number(arguments, "sparse-weight", 1.0);
  const double dense_weight = nonnegative_number(arguments, "dense-weight", 1.0);
  const std::vector<reporecall::RetrievalMode> modes = {
      reporecall::RetrievalMode::bm25,
      reporecall::RetrievalMode::dense,
      reporecall::RetrievalMode::hybrid,
  };

  std::cout << "{\"split\":\"" << json_escape(split) << "\",\"top_k\":" << top_k
            << ",\"reports\":[";
  for (std::size_t index = 0; index < modes.size(); ++index) {
    if (index != 0) {
      std::cout << ',';
    }
    const auto report = reporecall::evaluate(
        documents,
        queries,
        *bm25,
        modes[index] == reporecall::RetrievalMode::bm25 ? nullptr : dense.index.get(),
        modes[index] == reporecall::RetrievalMode::bm25 ? nullptr : &query_vectors,
        {.mode = modes[index],
         .top_k = top_k,
         .repetitions = repetitions,
         .split = split,
         .rrf_rank_constant = rrf_rank_constant,
         .sparse_weight = sparse_weight,
         .dense_weight = dense_weight});
    write_evaluation_report(std::cout, report, include_details, failures_only);
  }
  std::cout << "]}\n";
}

void run_ann_compare(const Arguments& arguments) {
  if (!reporecall::hnsw_backend_available()) {
    throw std::runtime_error(
        "HNSW support is not compiled; run `make hnsw-build` or enable REPORECALL_ENABLE_HNSW");
  }
  const auto documents = reporecall::load_documents(required(arguments, "documents"));
  const auto queries = reporecall::load_queries(required(arguments, "queries"));
  const auto document_vectors =
      reporecall::load_vectors(required(arguments, "document-vectors"));
  const auto query_vectors = reporecall::load_vectors(required(arguments, "query-vectors"));
  const std::size_t top_k = positive_integer(arguments, "top-k", 10);
  const std::string split = option(arguments, "split", "all");

  const auto exact_start = std::chrono::steady_clock::now();
  const reporecall::DenseIndex exact(documents, document_vectors);
  const auto hnsw_start = std::chrono::steady_clock::now();
  const reporecall::HnswIndex approximate(
      documents,
      document_vectors,
      positive_integer(arguments, "hnsw-m", 16),
      positive_integer(arguments, "hnsw-ef-construction", 200),
      positive_integer(arguments, "hnsw-ef-search", 50));
  const auto build_finished = std::chrono::steady_clock::now();
  const reporecall::Bm25Index bm25(documents, 1.2, 0.75, 1);
  const reporecall::EvaluationOptions evaluation_options{
      .mode = reporecall::RetrievalMode::dense,
      .top_k = top_k,
      .repetitions = positive_integer(arguments, "repeat", 1),
      .split = split,
  };
  const auto exact_report = reporecall::evaluate(
      documents, queries, bm25, &exact, &query_vectors, evaluation_options);
  const auto approximate_report = reporecall::evaluate(
      documents, queries, bm25, &approximate, &query_vectors, evaluation_options);
  const double index_recall =
      ann_recall_at_k(queries, query_vectors, exact, approximate, split, top_k);

  std::cout << std::fixed << std::setprecision(6)
            << "{\"top_k\":" << top_k << ",\"split\":\"" << json_escape(split)
            << "\",\"ann_recall_at_k\":" << index_recall << ",\"exact_build_ms\":"
            << std::chrono::duration<double, std::milli>(hnsw_start - exact_start).count()
            << ",\"hnsw_build_ms\":"
            << std::chrono::duration<double, std::milli>(build_finished - hnsw_start).count()
            << ",\"exact\":";
  write_evaluation_report(std::cout, exact_report, false, false);
  std::cout << ",\"hnsw\":";
  write_evaluation_report(std::cout, approximate_report, false, false);
  std::cout << "}\n";
}

[[nodiscard]] reporecall::ServiceConfig service_config(const Arguments& arguments) {
  const std::size_t port = positive_integer(arguments, "port", 8080);
  if (port > 65535) {
    throw std::invalid_argument("--port must be between 1 and 65535");
  }
  const std::size_t hardware_threads = std::max(1U, std::thread::hardware_concurrency());
  return reporecall::ServiceConfig{
      .documents_path = required(arguments, "documents"),
      .sparse_index_path = option(arguments, "sparse-index", ""),
      .dense_index_path = option(arguments, "mapped-dense", ""),
      .document_vectors_path = option(arguments, "document-vectors", ""),
      .dense_backend = option(arguments, "dense-backend", "exact"),
      .query_encoder = option(arguments, "query-encoder", "hashing"),
      .model_manifest_path = option(arguments, "model-manifest", ""),
      .host = option(arguments, "host", "127.0.0.1"),
      .port = static_cast<std::uint16_t>(port),
      .worker_count = positive_integer(arguments, "workers", hardware_threads),
      .queue_capacity = positive_integer(arguments, "queue-capacity", 128),
      .max_request_bytes = positive_integer(arguments, "max-request-bytes", 64 * 1024),
      .default_top_k = positive_integer(arguments, "top-k", 5),
      .default_mode =
          reporecall::parse_retrieval_mode(option(arguments, "mode", "hybrid")),
      .rrf_rank_constant = nonnegative_number(arguments, "rrf-k", 60.0),
      .sparse_weight = nonnegative_number(arguments, "sparse-weight", 1.0),
      .dense_weight = nonnegative_number(arguments, "dense-weight", 1.0),
      .allow_remote = boolean_option(arguments, "allow-remote", false),
      .enable_reload = boolean_option(arguments, "enable-reload", true),
      .index_threads = positive_integer(arguments, "threads", 0),
      .hnsw_connections = positive_integer(arguments, "hnsw-m", 16),
      .hnsw_construction_ef =
          positive_integer(arguments, "hnsw-ef-construction", 200),
      .hnsw_search_ef = positive_integer(arguments, "hnsw-ef-search", 50),
  };
}

void run_serve(const Arguments& arguments) {
  static_cast<void>(reporecall::run_http_service(service_config(arguments)));
}

void run_serve_grpc(const Arguments& arguments) {
  static_cast<void>(reporecall::run_grpc_service(service_config(arguments)));
}

void run_grpc_search(const Arguments& arguments) {
  const auto response = reporecall::grpc_search(
      required(arguments, "target"),
      {
          .query = required(arguments, "query"),
          .mode = reporecall::parse_retrieval_mode(option(arguments, "mode", "hybrid")),
          .top_k = positive_integer(arguments, "top-k", 5),
      });
  std::cout << std::setprecision(10) << "{\"generation\":" << response.generation
            << ",\"mode\":\"" << reporecall::to_string(response.mode) << "\",\"query\":\""
            << json_escape(response.query) << "\",\"results\":[";
  for (std::size_t index = 0; index < response.hits.size(); ++index) {
    if (index != 0) {
      std::cout << ',';
    }
    const auto& hit = response.hits[index];
    std::cout << "{\"rank\":" << hit.rank << ",\"id\":\"" << json_escape(hit.id)
              << "\",\"score\":" << hit.score << ",\"repository\":\""
              << json_escape(hit.repository) << "\",\"title\":\""
              << json_escape(hit.title) << "\",\"url\":\"" << json_escape(hit.url)
              << "\"}";
  }
  std::cout << "]}\n";
}

void run_grpc_health(const Arguments& arguments) {
  const auto health = reporecall::grpc_health(required(arguments, "target"));
  std::cout << "{\"status\":\"" << json_escape(health.status) << "\",\"generation\":"
            << health.generation << ",\"documents\":" << health.documents << "}\n";
}

void run_grpc_reload(const Arguments& arguments) {
  const std::uint64_t generation = reporecall::grpc_reload(required(arguments, "target"));
  std::cout << "{\"generation\":" << generation << "}\n";
}

}  // namespace

int main(const int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 2;
  }
  try {
    const std::string command = argv[1];
    const Arguments arguments = parse_arguments(argc, argv, 2);
    if (command == "build-index") {
      run_build_index(arguments);
    } else if (command == "embed") {
      run_embed(arguments);
    } else if (command == "export-vectors") {
      run_export_vectors(arguments);
    } else if (command == "benchmark-encoder") {
      run_encoder_benchmark(arguments);
    } else if (command == "stats") {
      run_stats(arguments);
    } else if (command == "search") {
      run_search(arguments);
    } else if (command == "evaluate") {
      run_evaluate(arguments, false);
    } else if (command == "benchmark") {
      run_evaluate(arguments, true);
    } else if (command == "compare") {
      run_compare(arguments);
    } else if (command == "ann-compare") {
      run_ann_compare(arguments);
    } else if (command == "serve") {
      run_serve(arguments);
    } else if (command == "serve-grpc") {
      run_serve_grpc(arguments);
    } else if (command == "grpc-search") {
      run_grpc_search(arguments);
    } else if (command == "grpc-health") {
      run_grpc_health(arguments);
    } else if (command == "grpc-reload") {
      run_grpc_reload(arguments);
    } else {
      print_usage();
      throw std::invalid_argument("unknown command: " + command);
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
  return 0;
}
