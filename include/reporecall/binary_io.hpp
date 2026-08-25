#pragma once

#include <cstdint>
#include <filesystem>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>

namespace reporecall::binary_io {

void write_bytes(std::ostream& output, const void* data, std::size_t size);
void write_u32(std::ostream& output, std::uint32_t value);
void write_u64(std::ostream& output, std::uint64_t value);
void write_float(std::ostream& output, float value);
void write_double(std::ostream& output, double value);
void write_string(std::ostream& output, std::string_view value);

void require_magic(std::istream& input, std::string_view expected);
[[nodiscard]] std::uint32_t read_u32(std::istream& input);
[[nodiscard]] std::uint64_t read_u64(std::istream& input);
[[nodiscard]] float read_float(std::istream& input);
[[nodiscard]] double read_double(std::istream& input);
[[nodiscard]] std::string read_string(std::istream& input, std::size_t maximum_size);
void require_end(std::istream& input, const std::filesystem::path& path);

[[nodiscard]] std::size_t checked_size(std::uint64_t value, std::string_view field);
[[nodiscard]] std::size_t aligned_size(std::size_t value, std::size_t alignment);

}  // namespace reporecall::binary_io

