#include "reporecall/binary_io.hpp"

#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace reporecall::binary_io {
namespace {

template <typename Unsigned>
void write_unsigned(std::ostream& output, const Unsigned value) {
  static_assert(std::is_unsigned_v<Unsigned>);
  std::array<unsigned char, sizeof(Unsigned)> bytes{};
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    bytes[index] = static_cast<unsigned char>((value >> (index * 8U)) & 0xFFU);
  }
  write_bytes(output, bytes.data(), bytes.size());
}

template <typename Unsigned>
Unsigned read_unsigned(std::istream& input) {
  static_assert(std::is_unsigned_v<Unsigned>);
  std::array<unsigned char, sizeof(Unsigned)> bytes{};
  input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!input) {
    throw std::runtime_error("unexpected end of binary index");
  }
  Unsigned value = 0;
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    value |= static_cast<Unsigned>(bytes[index]) << (index * 8U);
  }
  return value;
}

}  // namespace

void write_bytes(std::ostream& output, const void* data, const std::size_t size) {
  output.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  if (!output) {
    throw std::runtime_error("failed to write binary index");
  }
}

void write_u32(std::ostream& output, const std::uint32_t value) {
  write_unsigned(output, value);
}

void write_u64(std::ostream& output, const std::uint64_t value) {
  write_unsigned(output, value);
}

void write_float(std::ostream& output, const float value) {
  write_u32(output, std::bit_cast<std::uint32_t>(value));
}

void write_double(std::ostream& output, const double value) {
  write_u64(output, std::bit_cast<std::uint64_t>(value));
}

void write_string(std::ostream& output, const std::string_view value) {
  if (value.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("binary string exceeds uint32 length");
  }
  write_u32(output, static_cast<std::uint32_t>(value.size()));
  write_bytes(output, value.data(), value.size());
}

void require_magic(std::istream& input, const std::string_view expected) {
  std::string actual(expected.size(), '\0');
  input.read(actual.data(), static_cast<std::streamsize>(actual.size()));
  if (!input || actual != expected) {
    throw std::runtime_error("binary index magic does not match expected format");
  }
}

std::uint32_t read_u32(std::istream& input) {
  return read_unsigned<std::uint32_t>(input);
}

std::uint64_t read_u64(std::istream& input) {
  return read_unsigned<std::uint64_t>(input);
}

float read_float(std::istream& input) {
  return std::bit_cast<float>(read_u32(input));
}

double read_double(std::istream& input) {
  return std::bit_cast<double>(read_u64(input));
}

std::string read_string(std::istream& input, const std::size_t maximum_size) {
  const std::size_t size = checked_size(read_u32(input), "string length");
  if (size > maximum_size) {
    throw std::runtime_error("binary string exceeds allowed size");
  }
  std::string value(size, '\0');
  input.read(value.data(), static_cast<std::streamsize>(value.size()));
  if (!input) {
    throw std::runtime_error("unexpected end of binary string");
  }
  return value;
}

void require_end(std::istream& input, const std::filesystem::path& path) {
  char extra = 0;
  input.read(&extra, 1);
  if (input.gcount() != 0) {
    throw std::runtime_error("trailing bytes in " + path.string());
  }
  if (!input.eof()) {
    throw std::runtime_error("failed while validating " + path.string());
  }
}

std::size_t checked_size(const std::uint64_t value, const std::string_view field) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error(std::string(field) + " does not fit in size_t");
  }
  return static_cast<std::size_t>(value);
}

std::size_t aligned_size(const std::size_t value, const std::size_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw std::invalid_argument("alignment must be a non-zero power of two");
  }
  const std::size_t remainder = value & (alignment - 1);
  if (remainder == 0) {
    return value;
  }
  const std::size_t padding = alignment - remainder;
  if (value > std::numeric_limits<std::size_t>::max() - padding) {
    throw std::overflow_error("aligned size overflow");
  }
  return value + padding;
}

}  // namespace reporecall::binary_io
