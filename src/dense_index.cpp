#include "reporecall/dense_index.hpp"

#include "reporecall/binary_io.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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

[[nodiscard]] std::vector<ScoredDocument> search_contiguous_vectors(
    const float* vectors,
    const std::size_t document_count,
    const std::size_t dimensions,
    const std::vector<float>& query_vector,
    const std::size_t top_k) {
  if (query_vector.size() != dimensions) {
    throw std::invalid_argument(
        "query vector has " + std::to_string(query_vector.size()) + " dimensions; expected " +
        std::to_string(dimensions));
  }
  if (top_k == 0) {
    return {};
  }
  const auto query = normalized_copy(query_vector);
  std::vector<ScoredDocument> results;
  results.reserve(document_count);
  for (std::size_t document_index = 0; document_index < document_count; ++document_index) {
    const std::size_t offset = document_index * dimensions;
    double score = 0.0;
    for (std::size_t dimension = 0; dimension < dimensions; ++dimension) {
      score += static_cast<double>(vectors[offset + dimension]) *
               static_cast<double>(query[dimension]);
    }
    results.push_back(ScoredDocument{document_index, score});
  }
  keep_top_k(results, top_k);
  return results;
}

[[nodiscard]] std::size_t checked_product(
    const std::size_t left, const std::size_t right, const std::string_view field) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::overflow_error(std::string(field) + " size overflow");
  }
  return left * right;
}

[[nodiscard]] std::uint32_t mapped_u32(
    const unsigned char* bytes, const std::size_t size, const std::size_t offset) {
  if (offset > size || size - offset < sizeof(std::uint32_t)) {
    throw std::runtime_error("truncated dense index header");
  }
  std::uint32_t value = 0;
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    value |= static_cast<std::uint32_t>(bytes[offset + index]) << (index * 8U);
  }
  return value;
}

[[nodiscard]] std::uint64_t mapped_u64(
    const unsigned char* bytes, const std::size_t size, const std::size_t offset) {
  if (offset > size || size - offset < sizeof(std::uint64_t)) {
    throw std::runtime_error("truncated dense index header");
  }
  std::uint64_t value = 0;
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    value |= static_cast<std::uint64_t>(bytes[offset + index]) << (index * 8U);
  }
  return value;
}

}  // namespace

std::vector<float> normalized_copy(const std::vector<float>& values) {
  double squared_norm = 0.0;
  for (const float value : values) {
    squared_norm += static_cast<double>(value) * static_cast<double>(value);
  }
  if (squared_norm == 0.0) {
    throw std::invalid_argument("cannot normalize a zero vector");
  }
  const double inverse_norm = 1.0 / std::sqrt(squared_norm);
  std::vector<float> normalized;
  normalized.reserve(values.size());
  for (const float value : values) {
    normalized.push_back(static_cast<float>(static_cast<double>(value) * inverse_norm));
  }
  return normalized;
}

DenseIndex::DenseIndex(const std::vector<Document>& documents, const VectorTable& vectors)
    : document_count_(documents.size()), dimensions_(vectors.dimensions) {
  if (documents.empty() || vectors.dimensions == 0) {
    throw std::invalid_argument("dense index requires documents and non-empty vectors");
  }
  normalized_vectors_.reserve(document_count_ * dimensions_);
  for (const Document& document : documents) {
    auto normalized = normalized_copy(vectors.row_copy(document.id));
    normalized_vectors_.insert(normalized_vectors_.end(), normalized.begin(), normalized.end());
  }
}

std::vector<ScoredDocument> DenseIndex::search(
    const std::vector<float>& query_vector, const std::size_t top_k) const {
  return search_contiguous_vectors(
      normalized_vectors_.data(), document_count_, dimensions_, query_vector, top_k);
}

void write_dense_index(
    const std::filesystem::path& path,
    const std::vector<Document>& documents,
    const VectorTable& vectors) {
  if (documents.empty() || vectors.dimensions == 0) {
    throw std::invalid_argument("dense index requires documents and vectors");
  }
  constexpr std::size_t header_size = 64;
  constexpr std::size_t alignment = 64;
  std::size_t identifier_bytes = 0;
  for (const Document& document : documents) {
    if (document.id.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("document identifier is too large");
    }
    const std::size_t added = sizeof(std::uint32_t) + document.id.size();
    if (identifier_bytes > std::numeric_limits<std::size_t>::max() - added) {
      throw std::overflow_error("identifier table size overflow");
    }
    identifier_bytes += added;
  }
  const std::size_t vector_offset =
      binary_io::aligned_size(header_size + identifier_bytes, alignment);
  const std::size_t vector_values =
      checked_product(documents.size(), vectors.dimensions, "dense vector");
  const std::size_t vector_bytes =
      checked_product(vector_values, sizeof(float), "dense vector bytes");

  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    throw std::runtime_error("could not create " + path.string());
  }
  constexpr std::string_view magic{"RRDENS1\0", 8};
  binary_io::write_bytes(output, magic.data(), magic.size());
  binary_io::write_u32(output, 1);
  binary_io::write_u32(output, 0x01020304U);
  binary_io::write_u64(output, documents.size());
  binary_io::write_u64(output, vectors.dimensions);
  binary_io::write_u64(output, identifier_bytes);
  binary_io::write_u64(output, vector_offset);
  binary_io::write_u64(output, vector_bytes);
  binary_io::write_u64(output, 0);
  for (const Document& document : documents) {
    binary_io::write_string(output, document.id);
  }
  const auto position = output.tellp();
  if (position < 0 || static_cast<std::size_t>(position) > vector_offset) {
    throw std::runtime_error("dense index header size mismatch");
  }
  const std::size_t padding = vector_offset - static_cast<std::size_t>(position);
  if (padding != 0) {
    const std::vector<char> zeros(padding, '\0');
    binary_io::write_bytes(output, zeros.data(), zeros.size());
  }
  for (const Document& document : documents) {
    for (const float value : normalized_copy(vectors.row_copy(document.id))) {
      binary_io::write_float(output, value);
    }
  }
  output.flush();
  if (!output) {
    throw std::runtime_error("failed to finish " + path.string());
  }
}

MappedDenseIndex::MappedDenseIndex(
    const std::filesystem::path& path, const std::vector<Document>& documents) {
  if constexpr (std::endian::native != std::endian::little) {
    throw std::runtime_error("memory-mapped dense indexes currently require a little-endian host");
  }
  file_descriptor_ = ::open(path.c_str(), O_RDONLY);
  if (file_descriptor_ < 0) {
    throw std::runtime_error("could not open " + path.string() + ": " + std::strerror(errno));
  }
  try {
    struct stat status {};
    if (::fstat(file_descriptor_, &status) != 0 || status.st_size < 0) {
      throw std::runtime_error("could not stat " + path.string());
    }
    mapping_size_ = binary_io::checked_size(
        static_cast<std::uint64_t>(status.st_size), "dense index file size");
    if (mapping_size_ < 64) {
      throw std::runtime_error("dense index is shorter than its header");
    }
    mapping_ = ::mmap(nullptr, mapping_size_, PROT_READ, MAP_PRIVATE, file_descriptor_, 0);
    if (mapping_ == MAP_FAILED) {
      mapping_ = nullptr;
      throw std::runtime_error("could not map " + path.string() + ": " + std::strerror(errno));
    }

    const auto* bytes = static_cast<const unsigned char*>(mapping_);
    constexpr std::string_view magic{"RRDENS1\0", 8};
    if (std::memcmp(bytes, magic.data(), magic.size()) != 0) {
      throw std::runtime_error("dense index magic does not match expected format");
    }
    const std::uint32_t version = mapped_u32(bytes, mapping_size_, 8);
    const std::uint32_t endian_marker = mapped_u32(bytes, mapping_size_, 12);
    if (version != 1 || endian_marker != 0x01020304U) {
      throw std::runtime_error("unsupported dense index version or byte order");
    }
    document_count_ = binary_io::checked_size(
        mapped_u64(bytes, mapping_size_, 16), "dense document count");
    dimensions_ = binary_io::checked_size(
        mapped_u64(bytes, mapping_size_, 24), "dense dimensions");
    const std::size_t identifier_bytes = binary_io::checked_size(
        mapped_u64(bytes, mapping_size_, 32), "dense identifier bytes");
    const std::size_t vector_offset = binary_io::checked_size(
        mapped_u64(bytes, mapping_size_, 40), "dense vector offset");
    const std::size_t vector_bytes = binary_io::checked_size(
        mapped_u64(bytes, mapping_size_, 48), "dense vector bytes");
    if (document_count_ != documents.size() || dimensions_ == 0 || vector_offset % 64 != 0) {
      throw std::runtime_error("dense index metadata does not match the corpus");
    }
    const std::size_t expected_values =
        checked_product(document_count_, dimensions_, "mapped dense vector");
    const std::size_t expected_bytes =
        checked_product(expected_values, sizeof(float), "mapped dense bytes");
    if (vector_offset < 64 || vector_bytes != expected_bytes ||
        identifier_bytes > vector_offset - 64 ||
        vector_offset > mapping_size_ || vector_bytes != mapping_size_ - vector_offset) {
      throw std::runtime_error("dense index sections are inconsistent");
    }

    const std::size_t identifier_end = 64 + identifier_bytes;
    std::size_t cursor = 64;
    for (const Document& document : documents) {
      const std::size_t length = binary_io::checked_size(
          mapped_u32(bytes, identifier_end, cursor), "dense identifier length");
      cursor += sizeof(std::uint32_t);
      if (length > identifier_end - cursor) {
        throw std::runtime_error("truncated document identifier in dense index");
      }
      const std::string_view identifier(
          reinterpret_cast<const char*>(bytes + cursor), length);
      if (identifier != document.id) {
        throw std::runtime_error("dense index document ordering does not match corpus");
      }
      cursor += length;
    }
    if (cursor != identifier_end) {
      throw std::runtime_error("dense index identifier table size mismatch");
    }
    vectors_ = reinterpret_cast<const float*>(bytes + vector_offset);
  } catch (...) {
    release();
    throw;
  }
}

MappedDenseIndex::~MappedDenseIndex() {
  release();
}

MappedDenseIndex::MappedDenseIndex(MappedDenseIndex&& other) noexcept
    : file_descriptor_(other.file_descriptor_),
      mapping_(other.mapping_),
      mapping_size_(other.mapping_size_),
      document_count_(other.document_count_),
      dimensions_(other.dimensions_),
      vectors_(other.vectors_) {
  other.file_descriptor_ = -1;
  other.mapping_ = nullptr;
  other.mapping_size_ = 0;
  other.document_count_ = 0;
  other.dimensions_ = 0;
  other.vectors_ = nullptr;
}

MappedDenseIndex& MappedDenseIndex::operator=(MappedDenseIndex&& other) noexcept {
  if (this != &other) {
    release();
    file_descriptor_ = other.file_descriptor_;
    mapping_ = other.mapping_;
    mapping_size_ = other.mapping_size_;
    document_count_ = other.document_count_;
    dimensions_ = other.dimensions_;
    vectors_ = other.vectors_;
    other.file_descriptor_ = -1;
    other.mapping_ = nullptr;
    other.mapping_size_ = 0;
    other.document_count_ = 0;
    other.dimensions_ = 0;
    other.vectors_ = nullptr;
  }
  return *this;
}

std::vector<ScoredDocument> MappedDenseIndex::search(
    const std::vector<float>& query_vector, const std::size_t top_k) const {
  return search_contiguous_vectors(
      vectors_, document_count_, dimensions_, query_vector, top_k);
}

void MappedDenseIndex::release() noexcept {
  if (mapping_ != nullptr) {
    ::munmap(mapping_, mapping_size_);
    mapping_ = nullptr;
  }
  if (file_descriptor_ >= 0) {
    ::close(file_descriptor_);
    file_descriptor_ = -1;
  }
  mapping_size_ = 0;
  document_count_ = 0;
  dimensions_ = 0;
  vectors_ = nullptr;
}

}  // namespace reporecall
