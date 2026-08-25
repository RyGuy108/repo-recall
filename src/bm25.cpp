#include "reporecall/bm25.hpp"

#include "reporecall/binary_io.hpp"
#include "reporecall/tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace reporecall {
namespace {

void keep_top_k(std::vector<ScoredDocument>& results, const std::size_t top_k) {
  const auto better = [](const ScoredDocument& left, const ScoredDocument& right) {
    if (left.score != right.score) {
      return left.score > right.score;
    }
    return left.document_index < right.document_index;
  };
  const std::size_t retained = std::min(top_k, results.size());
  std::partial_sort(results.begin(), results.begin() + static_cast<std::ptrdiff_t>(retained), results.end(), better);
  results.resize(retained);
}

}  // namespace

Bm25Index::Bm25Index(
    const std::vector<Document>& documents,
    const double k1,
    const double b,
    const std::size_t requested_thread_count)
    : k1_(k1), b_(b) {
  if (documents.empty()) {
    throw std::invalid_argument("BM25 requires at least one document");
  }
  if (k1 <= 0.0 || b < 0.0 || b > 1.0) {
    throw std::invalid_argument("invalid BM25 parameters");
  }

  using Frequencies = std::unordered_map<std::string, std::size_t>;
  document_ids_.reserve(documents.size());
  for (const auto& document : documents) {
    document_ids_.push_back(document.id);
  }
  std::vector<Frequencies> frequencies_by_document(documents.size());
  document_lengths_.resize(documents.size());
  const std::size_t hardware_threads = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t thread_count = std::min(
      documents.size(), requested_thread_count == 0 ? hardware_threads : requested_thread_count);
  std::atomic<std::size_t> next_document{0};
  std::atomic<bool> failed{false};
  std::exception_ptr failure;
  std::mutex failure_mutex;
  const auto tokenize_documents = [&]() {
    try {
      while (!failed.load(std::memory_order_relaxed)) {
        const std::size_t document_index =
            next_document.fetch_add(1, std::memory_order_relaxed);
        if (document_index >= documents.size()) {
          return;
        }
        const auto tokens = tokenize(documents[document_index].text);
        document_lengths_[document_index] = tokens.size();
        auto& frequencies = frequencies_by_document[document_index];
        for (const auto& token : tokens) {
          ++frequencies[token];
        }
      }
    } catch (...) {
      failed.store(true, std::memory_order_relaxed);
      std::lock_guard lock(failure_mutex);
      if (failure == nullptr) {
        failure = std::current_exception();
      }
    }
  };

  std::vector<std::thread> workers;
  workers.reserve(thread_count);
  for (std::size_t index = 0; index < thread_count; ++index) {
    workers.emplace_back(tokenize_documents);
  }
  for (auto& worker : workers) {
    worker.join();
  }
  if (failure != nullptr) {
    std::rethrow_exception(failure);
  }

  for (std::size_t document_index = 0; document_index < documents.size(); ++document_index) {
    auto& frequencies = frequencies_by_document[document_index];
    for (auto& [term, frequency] : frequencies) {
      postings_[std::move(term)].push_back(Posting{document_index, frequency});
      ++posting_count_;
    }
  }

  const auto total_length = std::accumulate(
      document_lengths_.begin(), document_lengths_.end(), std::size_t{0});
  average_document_length_ = static_cast<double>(total_length) / static_cast<double>(documents.size());
  if (average_document_length_ == 0.0) {
    throw std::invalid_argument("BM25 documents contain no searchable tokens");
  }
}

void Bm25Index::save(const std::filesystem::path& path) const {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    throw std::runtime_error("could not create " + path.string());
  }
  constexpr std::string_view magic{"RRBM251\0", 8};
  binary_io::write_bytes(output, magic.data(), magic.size());
  binary_io::write_u32(output, 1);
  binary_io::write_u32(output, 0);
  binary_io::write_double(output, k1_);
  binary_io::write_double(output, b_);
  binary_io::write_double(output, average_document_length_);
  binary_io::write_u64(output, document_lengths_.size());
  binary_io::write_u64(output, postings_.size());
  binary_io::write_u64(output, posting_count_);
  for (const std::size_t length : document_lengths_) {
    binary_io::write_u64(output, length);
  }
  for (const std::string& identifier : document_ids_) {
    binary_io::write_string(output, identifier);
  }

  std::vector<std::string_view> terms;
  terms.reserve(postings_.size());
  for (const auto& [term, postings] : postings_) {
    static_cast<void>(postings);
    terms.push_back(term);
  }
  std::sort(terms.begin(), terms.end());
  for (const std::string_view term : terms) {
    binary_io::write_string(output, term);
    const auto& postings = postings_.at(std::string(term));
    binary_io::write_u64(output, postings.size());
    for (const Posting& posting : postings) {
      binary_io::write_u64(output, posting.document_index);
      binary_io::write_u64(output, posting.term_frequency);
    }
  }
  output.flush();
  if (!output) {
    throw std::runtime_error("failed to finish " + path.string());
  }
}

Bm25Index Bm25Index::load(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("could not open " + path.string());
  }
  constexpr std::string_view magic{"RRBM251\0", 8};
  binary_io::require_magic(input, magic);
  const std::uint32_t version = binary_io::read_u32(input);
  static_cast<void>(binary_io::read_u32(input));
  if (version != 1) {
    throw std::runtime_error("unsupported BM25 index version " + std::to_string(version));
  }

  Bm25Index index;
  index.k1_ = binary_io::read_double(input);
  index.b_ = binary_io::read_double(input);
  index.average_document_length_ = binary_io::read_double(input);
  const std::size_t document_count = binary_io::checked_size(
      binary_io::read_u64(input), "BM25 document count");
  const std::size_t vocabulary_size = binary_io::checked_size(
      binary_io::read_u64(input), "BM25 vocabulary size");
  const std::size_t expected_posting_count = binary_io::checked_size(
      binary_io::read_u64(input), "BM25 posting count");
  if (!std::isfinite(index.k1_) || !std::isfinite(index.b_) ||
      !std::isfinite(index.average_document_length_) || index.k1_ <= 0.0 || index.b_ < 0.0 ||
      index.b_ > 1.0 || index.average_document_length_ <= 0.0) {
    throw std::runtime_error("invalid BM25 parameters in " + path.string());
  }
  if (document_count == 0 || vocabulary_size == 0) {
    throw std::runtime_error("empty BM25 index in " + path.string());
  }
  index.document_lengths_.reserve(document_count);
  for (std::size_t document = 0; document < document_count; ++document) {
    index.document_lengths_.push_back(binary_io::checked_size(
        binary_io::read_u64(input), "BM25 document length"));
  }
  index.document_ids_.reserve(document_count);
  std::unordered_set<std::string> unique_identifiers;
  unique_identifiers.reserve(document_count);
  for (std::size_t document = 0; document < document_count; ++document) {
    std::string identifier = binary_io::read_string(input, 1024 * 1024);
    if (identifier.empty() || !unique_identifiers.emplace(identifier).second) {
      throw std::runtime_error("invalid document identifier in " + path.string());
    }
    index.document_ids_.push_back(std::move(identifier));
  }

  index.postings_.reserve(vocabulary_size);
  std::size_t actual_posting_count = 0;
  for (std::size_t term_index = 0; term_index < vocabulary_size; ++term_index) {
    std::string term = binary_io::read_string(input, 1024 * 1024);
    if (term.empty()) {
      throw std::runtime_error("empty term in " + path.string());
    }
    const std::size_t count = binary_io::checked_size(
        binary_io::read_u64(input), "term posting count");
    if (count == 0 || count > document_count) {
      throw std::runtime_error("invalid posting list size in " + path.string());
    }
    std::vector<Posting> postings;
    postings.reserve(count);
    std::size_t previous_document = 0;
    for (std::size_t posting_index = 0; posting_index < count; ++posting_index) {
      const std::size_t document_index = binary_io::checked_size(
          binary_io::read_u64(input), "posting document index");
      const std::size_t term_frequency = binary_io::checked_size(
          binary_io::read_u64(input), "posting term frequency");
      if (document_index >= document_count || term_frequency == 0 ||
          (posting_index != 0 && document_index <= previous_document)) {
        throw std::runtime_error("invalid posting in " + path.string());
      }
      postings.push_back(Posting{document_index, term_frequency});
      previous_document = document_index;
    }
    if (count > expected_posting_count - actual_posting_count) {
      throw std::runtime_error("BM25 posting count exceeds header in " + path.string());
    }
    actual_posting_count += count;
    if (!index.postings_.emplace(std::move(term), std::move(postings)).second) {
      throw std::runtime_error("duplicate term in " + path.string());
    }
  }
  if (actual_posting_count != expected_posting_count) {
    throw std::runtime_error("BM25 posting count mismatch in " + path.string());
  }
  index.posting_count_ = actual_posting_count;
  binary_io::require_end(input, path);
  return index;
}

bool Bm25Index::matches_documents(const std::vector<Document>& documents) const noexcept {
  if (documents.size() != document_ids_.size()) {
    return false;
  }
  for (std::size_t index = 0; index < documents.size(); ++index) {
    if (documents[index].id != document_ids_[index]) {
      return false;
    }
  }
  return true;
}

std::vector<ScoredDocument> Bm25Index::search(
    const std::string_view query, const std::size_t top_k) const {
  if (top_k == 0) {
    return {};
  }
  std::unordered_map<std::string, std::size_t> query_frequencies;
  for (auto& token : tokenize(query)) {
    ++query_frequencies[token];
  }

  std::vector<double> scores(document_lengths_.size(), 0.0);
  const double document_count = static_cast<double>(document_lengths_.size());
  for (const auto& [term, query_frequency] : query_frequencies) {
    const auto found = postings_.find(term);
    if (found == postings_.end()) {
      continue;
    }
    const double document_frequency = static_cast<double>(found->second.size());
    const double inverse_document_frequency =
        std::log1p((document_count - document_frequency + 0.5) / (document_frequency + 0.5));
    for (const Posting& posting : found->second) {
      const double term_frequency = static_cast<double>(posting.term_frequency);
      const double length = static_cast<double>(document_lengths_[posting.document_index]);
      const double normalization = 1.0 - b_ + b_ * (length / average_document_length_);
      const double term_score = inverse_document_frequency *
                                (term_frequency * (k1_ + 1.0)) /
                                (term_frequency + k1_ * normalization);
      scores[posting.document_index] += term_score * static_cast<double>(query_frequency);
    }
  }

  std::vector<ScoredDocument> results;
  for (std::size_t index = 0; index < scores.size(); ++index) {
    if (scores[index] > 0.0) {
      results.push_back(ScoredDocument{index, scores[index]});
    }
  }
  keep_top_k(results, top_k);
  return results;
}

}  // namespace reporecall
