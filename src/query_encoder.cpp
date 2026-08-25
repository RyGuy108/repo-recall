#include "reporecall/query_encoder.hpp"

#include "reporecall/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#if defined(REPORECALL_WITH_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>
#endif

namespace reporecall {
namespace {

constexpr std::array<std::uint32_t, 64> sha256_round_constants = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
    0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
    0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
    0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

[[nodiscard]] constexpr std::uint32_t rotate_right(
    const std::uint32_t value, const unsigned int count) noexcept {
  return (value >> count) | (value << (32U - count));
}

class Sha256 final {
 public:
  void update(const char* data, std::size_t size) {
    if (size > std::numeric_limits<std::uint64_t>::max() - byte_count_) {
      throw std::overflow_error("file is too large to hash");
    }
    byte_count_ += static_cast<std::uint64_t>(size);
    while (size != 0) {
      const std::size_t copied = std::min(size, block_.size() - block_size_);
      std::copy_n(reinterpret_cast<const unsigned char*>(data), copied,
                  block_.begin() + static_cast<std::ptrdiff_t>(block_size_));
      block_size_ += copied;
      data += copied;
      size -= copied;
      if (block_size_ == block_.size()) {
        transform(block_);
        block_size_ = 0;
      }
    }
  }

  [[nodiscard]] std::string finish() {
    const std::uint64_t bit_count = byte_count_ * 8U;
    block_[block_size_++] = 0x80U;
    if (block_size_ > 56) {
      std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_size_), block_.end(), 0U);
      transform(block_);
      block_size_ = 0;
    }
    std::fill(block_.begin() + static_cast<std::ptrdiff_t>(block_size_), block_.begin() + 56, 0U);
    for (std::size_t index = 0; index < 8; ++index) {
      block_[63 - index] = static_cast<unsigned char>(bit_count >> (index * 8U));
    }
    transform(block_);

    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint32_t value : state_) {
      output << std::setw(8) << value;
    }
    return output.str();
  }

 private:
  void transform(const std::array<unsigned char, 64>& block) {
    std::array<std::uint32_t, 64> words{};
    for (std::size_t index = 0; index < 16; ++index) {
      const std::size_t offset = index * 4;
      words[index] = (static_cast<std::uint32_t>(block[offset]) << 24U) |
                     (static_cast<std::uint32_t>(block[offset + 1]) << 16U) |
                     (static_cast<std::uint32_t>(block[offset + 2]) << 8U) |
                     static_cast<std::uint32_t>(block[offset + 3]);
    }
    for (std::size_t index = 16; index < words.size(); ++index) {
      const std::uint32_t before_15 = words[index - 15];
      const std::uint32_t before_2 = words[index - 2];
      const std::uint32_t small_0 =
          rotate_right(before_15, 7U) ^ rotate_right(before_15, 18U) ^ (before_15 >> 3U);
      const std::uint32_t small_1 =
          rotate_right(before_2, 17U) ^ rotate_right(before_2, 19U) ^ (before_2 >> 10U);
      words[index] = words[index - 16] + small_0 + words[index - 7] + small_1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
      const std::uint32_t big_1 = rotate_right(e, 6U) ^ rotate_right(e, 11U) ^ rotate_right(e, 25U);
      const std::uint32_t choice = (e & f) ^ (~e & g);
      const std::uint32_t temporary_1 =
          h + big_1 + choice + sha256_round_constants[index] + words[index];
      const std::uint32_t big_0 = rotate_right(a, 2U) ^ rotate_right(a, 13U) ^ rotate_right(a, 22U);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temporary_2 = big_0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temporary_1;
      d = c;
      c = b;
      b = a;
      a = temporary_1 + temporary_2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_ = {
      0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
      0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
  };
  std::array<unsigned char, 64> block_{};
  std::size_t block_size_{};
  std::uint64_t byte_count_{};
};

[[nodiscard]] std::string sha256_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("could not open model artifact for hashing: " + path.string());
  }
  Sha256 digest;
  std::array<char, 64 * 1024> buffer{};
  while (input) {
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize count = input.gcount();
    if (count > 0) {
      digest.update(buffer.data(), static_cast<std::size_t>(count));
    }
  }
  if (!input.eof()) {
    throw std::runtime_error("could not read model artifact for hashing: " + path.string());
  }
  return digest.finish();
}

[[nodiscard]] std::uint64_t fnv1a_64(const std::string_view value) noexcept {
  std::uint64_t hash = 14695981039346656037ULL;
  for (const char raw_character : value) {
    hash ^= static_cast<unsigned char>(raw_character);
    hash *= 1099511628211ULL;
  }
  return hash;
}

void add_feature(std::vector<float>& vector, const std::string_view feature) {
  const std::uint64_t hash = fnv1a_64(feature);
  const std::size_t bucket = static_cast<std::size_t>(hash % vector.size());
  vector[bucket] += (hash & (1ULL << 63U)) != 0 ? 1.0F : -1.0F;
}

[[nodiscard]] std::string read_manifest(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("could not open model manifest: " + path.string());
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size < 0 || size > 1024 * 1024) {
    throw std::invalid_argument("model manifest must be smaller than 1 MiB");
  }
  input.seekg(0, std::ios::beg);
  std::string contents(static_cast<std::size_t>(size), '\0');
  input.read(contents.data(), size);
  if (!input) {
    throw std::runtime_error("could not read model manifest: " + path.string());
  }
  return contents;
}

[[nodiscard]] std::string json_string(
    const std::string& json, const std::string& key, const bool required = true) {
  const std::regex expression("\\\"" + key +
                              "\\\"[[:space:]]*:[[:space:]]*\\\"([^\\\"]*)\\\"");
  std::smatch match;
  if (!std::regex_search(json, match, expression)) {
    if (!required) {
      return {};
    }
    throw std::invalid_argument("model manifest is missing string field " + key);
  }
  return match[1].str();
}

[[nodiscard]] std::size_t json_size(const std::string& json, const std::string& key) {
  const std::regex expression("\\\"" + key +
                              "\\\"[[:space:]]*:[[:space:]]*([0-9]+)");
  std::smatch match;
  if (!std::regex_search(json, match, expression)) {
    throw std::invalid_argument("model manifest is missing integer field " + key);
  }
  unsigned long long value = 0;
  try {
    value = std::stoull(match[1].str());
  } catch (const std::exception&) {
    throw std::invalid_argument("model manifest contains an invalid " + key);
  }
  if (value == 0 || value > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument("model manifest field " + key + " must be positive");
  }
  return static_cast<std::size_t>(value);
}

[[nodiscard]] std::int64_t json_nonnegative_integer(
    const std::string& json, const std::string& key) {
  const std::regex expression("\\\"" + key +
                              "\\\"[[:space:]]*:[[:space:]]*([0-9]+)");
  std::smatch match;
  if (!std::regex_search(json, match, expression)) {
    throw std::invalid_argument("model manifest is missing integer field " + key);
  }
  unsigned long long value = 0;
  try {
    value = std::stoull(match[1].str());
  } catch (const std::exception&) {
    throw std::invalid_argument("model manifest contains an invalid " + key);
  }
  if (value > static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument("model manifest field " + key + " is too large");
  }
  return static_cast<std::int64_t>(value);
}

[[nodiscard]] bool json_bool(const std::string& json, const std::string& key) {
  const std::regex expression("\\\"" + key +
                              "\\\"[[:space:]]*:[[:space:]]*(true|false)");
  std::smatch match;
  if (!std::regex_search(json, match, expression)) {
    throw std::invalid_argument("model manifest is missing boolean field " + key);
  }
  return match[1].str() == "true";
}

[[nodiscard]] std::vector<float> json_float_array(
    const std::string& json, const std::string& key) {
  const std::regex expression("\\\"" + key +
                              "\\\"[[:space:]]*:[[:space:]]*\\[([^\\]]*)\\]");
  std::smatch match;
  if (!std::regex_search(json, match, expression)) {
    return {};
  }
  std::vector<float> values;
  std::stringstream stream(match[1].str());
  std::string component;
  while (std::getline(stream, component, ',')) {
    const auto first = std::find_if_not(component.begin(), component.end(), [](const char value) {
      return std::isspace(static_cast<unsigned char>(value)) != 0;
    });
    const auto last = std::find_if_not(component.rbegin(), component.rend(), [](const char value) {
      return std::isspace(static_cast<unsigned char>(value)) != 0;
    }).base();
    if (first >= last) {
      continue;
    }
    std::size_t consumed = 0;
    const std::string value(first, last);
    try {
      values.push_back(std::stof(value, &consumed));
    } catch (const std::exception&) {
      throw std::invalid_argument("model manifest contains an invalid " + key + " vector");
    }
    if (consumed != value.size()) {
      throw std::invalid_argument("model manifest contains an invalid " + key + " vector");
    }
  }
  return values;
}

[[nodiscard]] std::vector<std::int64_t> json_integer_array(
    const std::string& json, const std::string& key) {
  const std::regex expression("\\\"" + key +
                              "\\\"[[:space:]]*:[[:space:]]*\\[([^\\]]*)\\]");
  std::smatch match;
  if (!std::regex_search(json, match, expression)) {
    return {};
  }
  std::vector<std::int64_t> values;
  std::stringstream stream(match[1].str());
  std::string component;
  while (std::getline(stream, component, ',')) {
    const auto first = std::find_if_not(component.begin(), component.end(), [](const char value) {
      return std::isspace(static_cast<unsigned char>(value)) != 0;
    });
    const auto last = std::find_if_not(component.rbegin(), component.rend(), [](const char value) {
      return std::isspace(static_cast<unsigned char>(value)) != 0;
    }).base();
    if (first >= last) {
      continue;
    }
    const std::string value(first, last);
    std::size_t consumed = 0;
    long long parsed = 0;
    try {
      parsed = std::stoll(value, &consumed);
    } catch (const std::exception&) {
      throw std::invalid_argument("model manifest contains an invalid " + key + " vector");
    }
    if (consumed != value.size()) {
      throw std::invalid_argument("model manifest contains an invalid " + key + " vector");
    }
    values.push_back(static_cast<std::int64_t>(parsed));
  }
  return values;
}

void validate_sha256(
    std::string& expected, const std::filesystem::path& path, const std::string_view label) {
  if (expected.size() != 64 ||
      !std::all_of(expected.begin(), expected.end(), [](const char value) {
        return std::isxdigit(static_cast<unsigned char>(value)) != 0;
      })) {
    throw std::invalid_argument(
        std::string(label) + " SHA-256 must contain exactly 64 hexadecimal characters");
  }
  std::transform(expected.begin(), expected.end(), expected.begin(), [](const char value) {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
  });
  const std::string actual = sha256_file(path);
  if (actual != expected) {
    throw std::invalid_argument(
        std::string(label) + " SHA-256 mismatch: expected " + expected + ", received " + actual);
  }
}

[[nodiscard]] bool is_whitespace(const std::uint32_t codepoint) noexcept {
  return codepoint == 0x20U || (codepoint >= 0x09U && codepoint <= 0x0DU) ||
         codepoint == 0x85U || codepoint == 0xA0U || codepoint == 0x1680U ||
         (codepoint >= 0x2000U && codepoint <= 0x200AU) || codepoint == 0x2028U ||
         codepoint == 0x2029U || codepoint == 0x202FU || codepoint == 0x205FU ||
         codepoint == 0x3000U;
}

[[nodiscard]] bool is_control(const std::uint32_t codepoint) noexcept {
  return (codepoint < 0x20U && !is_whitespace(codepoint)) ||
         (codepoint >= 0x7FU && codepoint <= 0x9FU) || codepoint == 0xADU;
}

[[nodiscard]] bool is_combining_mark(const std::uint32_t codepoint) noexcept {
  return (codepoint >= 0x0300U && codepoint <= 0x036FU) ||
         (codepoint >= 0x1AB0U && codepoint <= 0x1AFFU) ||
         (codepoint >= 0x1DC0U && codepoint <= 0x1DFFU) ||
         (codepoint >= 0x20D0U && codepoint <= 0x20FFU) ||
         (codepoint >= 0xFE20U && codepoint <= 0xFE2FU);
}

[[nodiscard]] bool is_chinese_character(const std::uint32_t codepoint) noexcept {
  return (codepoint >= 0x4E00U && codepoint <= 0x9FFFU) ||
         (codepoint >= 0x3400U && codepoint <= 0x4DBFU) ||
         (codepoint >= 0x20000U && codepoint <= 0x2A6DFU) ||
         (codepoint >= 0x2A700U && codepoint <= 0x2B73FU) ||
         (codepoint >= 0x2B740U && codepoint <= 0x2B81FU) ||
         (codepoint >= 0x2B820U && codepoint <= 0x2CEAFU) ||
         (codepoint >= 0xF900U && codepoint <= 0xFAFFU) ||
         (codepoint >= 0x2F800U && codepoint <= 0x2FA1FU);
}

[[nodiscard]] bool is_punctuation(const std::uint32_t codepoint) noexcept {
  return (codepoint >= 33U && codepoint <= 47U) ||
         (codepoint >= 58U && codepoint <= 64U) ||
         (codepoint >= 91U && codepoint <= 96U) ||
         (codepoint >= 123U && codepoint <= 126U) || codepoint == 0xA1U ||
         codepoint == 0xA7U || codepoint == 0xABU || codepoint == 0xB6U ||
         codepoint == 0xB7U || codepoint == 0xBBU || codepoint == 0xBFU ||
         (codepoint >= 0x2010U && codepoint <= 0x206FU) ||
         (codepoint >= 0x2E00U && codepoint <= 0x2E7FU) ||
         (codepoint >= 0x3001U && codepoint <= 0x303FU);
}

[[nodiscard]] std::uint32_t lowercase_and_strip_accent(std::uint32_t codepoint) noexcept {
  if (codepoint >= 'A' && codepoint <= 'Z') {
    return codepoint + ('a' - 'A');
  }
  if (codepoint >= 0xC0U && codepoint <= 0xD6U) {
    codepoint += 0x20U;
  } else if (codepoint >= 0xD8U && codepoint <= 0xDEU) {
    codepoint += 0x20U;
  }
  switch (codepoint) {
    case 0xE0U: case 0xE1U: case 0xE2U: case 0xE3U: case 0xE4U: case 0xE5U:
      return 'a';
    case 0xE7U:
      return 'c';
    case 0xE8U: case 0xE9U: case 0xEAU: case 0xEBU:
      return 'e';
    case 0xECU: case 0xEDU: case 0xEEU: case 0xEFU:
      return 'i';
    case 0xF1U:
      return 'n';
    case 0xF2U: case 0xF3U: case 0xF4U: case 0xF5U: case 0xF6U: case 0xF8U:
      return 'o';
    case 0xF9U: case 0xFAU: case 0xFBU: case 0xFCU:
      return 'u';
    case 0xFDU: case 0xFFU:
      return 'y';
    // Unicode NFD decomposes Japanese voiced kana into a base kana plus a
    // combining dakuten/handakuten. BertNormalizer then removes that mark.
    // Keep the native tokenizer aligned without linking a platform-specific
    // Unicode runtime.
    case 0x304CU: return 0x304BU;
    case 0x304EU: return 0x304DU;
    case 0x3050U: return 0x304FU;
    case 0x3052U: return 0x3051U;
    case 0x3054U: return 0x3053U;
    case 0x3056U: return 0x3055U;
    case 0x3058U: return 0x3057U;
    case 0x305AU: return 0x3059U;
    case 0x305CU: return 0x305BU;
    case 0x305EU: return 0x305DU;
    case 0x3060U: return 0x305FU;
    case 0x3062U: return 0x3061U;
    case 0x3065U: return 0x3064U;
    case 0x3067U: return 0x3066U;
    case 0x3069U: return 0x3068U;
    case 0x3070U: case 0x3071U: return 0x306FU;
    case 0x3073U: case 0x3074U: return 0x3072U;
    case 0x3076U: case 0x3077U: return 0x3075U;
    case 0x3079U: case 0x307AU: return 0x3078U;
    case 0x307CU: case 0x307DU: return 0x307BU;
    case 0x3094U: return 0x3046U;
    case 0x309EU: return 0x309DU;
    case 0x30ACU: return 0x30ABU;
    case 0x30AEU: return 0x30ADU;
    case 0x30B0U: return 0x30AFU;
    case 0x30B2U: return 0x30B1U;
    case 0x30B4U: return 0x30B3U;
    case 0x30B6U: return 0x30B5U;
    case 0x30B8U: return 0x30B7U;
    case 0x30BAU: return 0x30B9U;
    case 0x30BCU: return 0x30BBU;
    case 0x30BEU: return 0x30BDU;
    case 0x30C0U: return 0x30BFU;
    case 0x30C2U: return 0x30C1U;
    case 0x30C5U: return 0x30C4U;
    case 0x30C7U: return 0x30C6U;
    case 0x30C9U: return 0x30C8U;
    case 0x30D0U: case 0x30D1U: return 0x30CFU;
    case 0x30D3U: case 0x30D4U: return 0x30D2U;
    case 0x30D6U: case 0x30D7U: return 0x30D5U;
    case 0x30D9U: case 0x30DAU: return 0x30D8U;
    case 0x30DCU: case 0x30DDU: return 0x30DBU;
    case 0x30F4U: return 0x30A6U;
    case 0x30F7U: return 0x30EFU;
    case 0x30F8U: return 0x30F0U;
    case 0x30F9U: return 0x30F1U;
    case 0x30FAU: return 0x30F2U;
    default:
      return codepoint;
  }
}

void append_utf8(std::string& output, const std::uint32_t codepoint) {
  if (codepoint <= 0x7FU) {
    output.push_back(static_cast<char>(codepoint));
  } else if (codepoint <= 0x7FFU) {
    output.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  } else if (codepoint <= 0xFFFFU) {
    output.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
    output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  } else {
    output.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
    output.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
    output.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
    output.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
  }
}

[[nodiscard]] std::uint32_t next_utf8_codepoint(
    const std::string_view text, std::size_t& offset) noexcept {
  const auto first = static_cast<unsigned char>(text[offset++]);
  if (first < 0x80U) {
    return first;
  }
  unsigned int continuation_count = 0;
  std::uint32_t codepoint = 0;
  if ((first & 0xE0U) == 0xC0U) {
    continuation_count = 1;
    codepoint = first & 0x1FU;
  } else if ((first & 0xF0U) == 0xE0U) {
    continuation_count = 2;
    codepoint = first & 0x0FU;
  } else if ((first & 0xF8U) == 0xF0U) {
    continuation_count = 3;
    codepoint = first & 0x07U;
  } else {
    return 0xFFFDU;
  }
  if (offset + continuation_count > text.size()) {
    offset = text.size();
    return 0xFFFDU;
  }
  for (unsigned int index = 0; index < continuation_count; ++index) {
    const auto continuation = static_cast<unsigned char>(text[offset]);
    if ((continuation & 0xC0U) != 0x80U) {
      return 0xFFFDU;
    }
    ++offset;
    codepoint = (codepoint << 6U) | (continuation & 0x3FU);
  }
  return codepoint;
}

[[nodiscard]] std::vector<std::size_t> utf8_boundaries(const std::string& text) {
  std::vector<std::size_t> boundaries{0};
  std::size_t offset = 0;
  while (offset < text.size()) {
    static_cast<void>(next_utf8_codepoint(text, offset));
    boundaries.push_back(offset);
  }
  return boundaries;
}

class BertWordPieceTokenizer final {
 public:
  explicit BertWordPieceTokenizer(const TransformerModelManifest& manifest)
      : maximum_sequence_length_(manifest.maximum_sequence_length),
        pad_token_id_(manifest.pad_token_id),
        unknown_token_id_(manifest.unknown_token_id),
        classification_token_id_(manifest.classification_token_id),
        separator_token_id_(manifest.separator_token_id) {
    std::ifstream input(manifest.vocabulary_path);
    if (!input) {
      throw std::runtime_error("could not open WordPiece vocabulary: " +
                               manifest.vocabulary_path.string());
    }
    std::string token;
    std::int64_t identifier = 0;
    while (std::getline(input, token)) {
      if (!token.empty() && token.back() == '\r') {
        token.pop_back();
      }
      if (!vocabulary_.emplace(token, identifier++).second) {
        throw std::invalid_argument("WordPiece vocabulary contains a duplicate token: " + token);
      }
    }
    if (!input.eof() || vocabulary_.empty()) {
      throw std::runtime_error("could not read WordPiece vocabulary");
    }
    validate_special_token("[PAD]", pad_token_id_);
    validate_special_token("[UNK]", unknown_token_id_);
    validate_special_token("[CLS]", classification_token_id_);
    validate_special_token("[SEP]", separator_token_id_);
  }

  [[nodiscard]] std::vector<std::int64_t> encode(const std::string_view text) const {
    std::vector<std::int64_t> identifiers;
    identifiers.reserve(std::min<std::size_t>(maximum_sequence_length_, 64));
    identifiers.push_back(classification_token_id_);
    for (const std::string& token : basic_tokenize(text)) {
      const auto pieces = wordpiece(token);
      for (const std::int64_t identifier : pieces) {
        if (identifiers.size() + 1 >= maximum_sequence_length_) {
          identifiers.push_back(separator_token_id_);
          return identifiers;
        }
        identifiers.push_back(identifier);
      }
    }
    identifiers.push_back(separator_token_id_);
    return identifiers;
  }

  [[nodiscard]] std::int64_t pad_token_id() const noexcept { return pad_token_id_; }

 private:
  void validate_special_token(const std::string& token, const std::int64_t expected) const {
    const auto found = vocabulary_.find(token);
    if (found == vocabulary_.end() || found->second != expected) {
      throw std::invalid_argument("WordPiece special-token IDs do not match the manifest");
    }
  }

  [[nodiscard]] static std::vector<std::string> basic_tokenize(const std::string_view text) {
    std::vector<std::string> tokens;
    std::string current;
    const auto flush = [&tokens, &current]() {
      if (!current.empty()) {
        tokens.push_back(std::move(current));
        current.clear();
      }
    };
    std::size_t offset = 0;
    while (offset < text.size()) {
      std::uint32_t codepoint = next_utf8_codepoint(text, offset);
      if (is_control(codepoint)) {
        continue;
      }
      if (is_whitespace(codepoint)) {
        flush();
        continue;
      }
      codepoint = lowercase_and_strip_accent(codepoint);
      if (is_combining_mark(codepoint)) {
        continue;
      }
      if (is_chinese_character(codepoint) || is_punctuation(codepoint)) {
        flush();
        std::string punctuation;
        append_utf8(punctuation, codepoint);
        tokens.push_back(std::move(punctuation));
        continue;
      }
      append_utf8(current, codepoint);
    }
    flush();
    return tokens;
  }

  [[nodiscard]] std::vector<std::int64_t> wordpiece(const std::string& token) const {
    const auto boundaries = utf8_boundaries(token);
    const std::size_t characters = boundaries.size() - 1;
    if (characters > 100) {
      return {unknown_token_id_};
    }
    std::vector<std::int64_t> identifiers;
    std::size_t start = 0;
    while (start < characters) {
      std::size_t end = characters;
      bool found_piece = false;
      while (start < end) {
        std::string piece = token.substr(boundaries[start], boundaries[end] - boundaries[start]);
        if (start != 0) {
          piece.insert(0, "##");
        }
        const auto found = vocabulary_.find(piece);
        if (found != vocabulary_.end()) {
          identifiers.push_back(found->second);
          start = end;
          found_piece = true;
          break;
        }
        --end;
      }
      if (!found_piece) {
        return {unknown_token_id_};
      }
    }
    return identifiers;
  }

  std::unordered_map<std::string, std::int64_t> vocabulary_;
  std::size_t maximum_sequence_length_{};
  std::int64_t pad_token_id_{};
  std::int64_t unknown_token_id_{};
  std::int64_t classification_token_id_{};
  std::int64_t separator_token_id_{};
};

}  // namespace

std::vector<std::vector<float>> QueryEncoder::encode_batch(
    const std::vector<std::string>& texts) const {
  std::vector<std::vector<float>> vectors;
  vectors.reserve(texts.size());
  for (const std::string& text : texts) {
    vectors.push_back(encode(text));
  }
  return vectors;
}

FeatureHashEncoder::FeatureHashEncoder(const std::size_t dimensions) : dimensions_(dimensions) {
  if (dimensions_ == 0) {
    throw std::invalid_argument("feature hashing dimensions must be positive");
  }
}

std::vector<float> FeatureHashEncoder::encode(const std::string_view text) const {
  std::vector<float> vector(dimensions_, 0.0F);
  const auto tokens = tokenize(text);
  for (const std::string& token : tokens) {
    add_feature(vector, token);
  }
  for (std::size_t index = 1; index < tokens.size(); ++index) {
    add_feature(vector, tokens[index - 1] + "::" + tokens[index]);
  }

  double squared_norm = 0.0;
  for (const float value : vector) {
    squared_norm += static_cast<double>(value) * static_cast<double>(value);
  }
  if (squared_norm != 0.0) {
    const float inverse_norm = static_cast<float>(1.0 / std::sqrt(squared_norm));
    for (float& value : vector) {
      value *= inverse_norm;
    }
  } else if (!text.empty()) {
    vector[static_cast<std::size_t>(fnv1a_64(text) % dimensions_)] = 1.0F;
  }
  return vector;
}

ProjectionModelManifest load_projection_model_manifest(const std::filesystem::path& path) {
  const std::string json = read_manifest(path);
  const std::size_t format_version = json_size(json, "format_version");
  if (format_version != 1) {
    throw std::invalid_argument("unsupported projection model manifest version: " +
                                std::to_string(format_version));
  }
  ProjectionModelManifest manifest{
      .manifest_path = std::filesystem::absolute(path),
      .model_path = path.parent_path() / json_string(json, "model_file"),
      .model_type = json_string(json, "model_type"),
      .model_sha256 = json_string(json, "model_sha256"),
      .input_name = json_string(json, "input_name"),
      .input_algorithm = json_string(json, "input_algorithm"),
      .input_dimensions = json_size(json, "input_dimensions"),
      .output_name = json_string(json, "output_name"),
      .output_dimensions = json_size(json, "output_dimensions"),
      .output_normalized = json_bool(json, "output_normalized"),
      .parity_text = json_string(json, "parity_text", false),
      .parity_vector = json_float_array(json, "parity_vector"),
  };
  if (manifest.model_type != "supervised_linear_projection") {
    throw std::invalid_argument("unsupported projection model type: " + manifest.model_type);
  }
  if (manifest.input_algorithm != "fnv1a64-token-bigram-v1") {
    throw std::invalid_argument("unsupported projection input algorithm: " +
                                manifest.input_algorithm);
  }
  if (!manifest.output_normalized) {
    throw std::invalid_argument("projection model outputs must be normalized");
  }
  if (!manifest.parity_vector.empty() &&
      manifest.parity_vector.size() != manifest.output_dimensions) {
    throw std::invalid_argument("model parity vector dimensions do not match its output");
  }
  if (!std::filesystem::is_regular_file(manifest.model_path)) {
    throw std::invalid_argument("projection model file does not exist: " +
                                manifest.model_path.string());
  }
  manifest.model_path = std::filesystem::absolute(manifest.model_path);
  validate_sha256(manifest.model_sha256, manifest.model_path, "projection model");
  return manifest;
}

TransformerModelManifest load_transformer_model_manifest(const std::filesystem::path& path) {
  const std::string json = read_manifest(path);
  const std::size_t format_version = json_size(json, "format_version");
  if (format_version != 2) {
    throw std::invalid_argument("unsupported transformer model manifest version: " +
                                std::to_string(format_version));
  }
  TransformerModelManifest manifest{
      .manifest_path = std::filesystem::absolute(path),
      .model_path = path.parent_path() / json_string(json, "model_file"),
      .vocabulary_path = path.parent_path() / json_string(json, "vocabulary_file"),
      .model_type = json_string(json, "model_type"),
      .model_sha256 = json_string(json, "model_sha256"),
      .vocabulary_sha256 = json_string(json, "vocabulary_sha256"),
      .tokenizer_algorithm = json_string(json, "tokenizer_algorithm"),
      .input_ids_name = json_string(json, "input_ids_name"),
      .attention_mask_name = json_string(json, "attention_mask_name"),
      .output_name = json_string(json, "output_name"),
      .maximum_sequence_length = json_size(json, "maximum_sequence_length"),
      .output_dimensions = json_size(json, "output_dimensions"),
      .pad_token_id = json_nonnegative_integer(json, "pad_token_id"),
      .unknown_token_id = json_nonnegative_integer(json, "unknown_token_id"),
      .classification_token_id = json_nonnegative_integer(json, "classification_token_id"),
      .separator_token_id = json_nonnegative_integer(json, "separator_token_id"),
      .output_normalized = json_bool(json, "output_normalized"),
      .parity_text = json_string(json, "parity_text", false),
      .parity_token_ids = json_integer_array(json, "parity_token_ids"),
      .parity_vector = json_float_array(json, "parity_vector"),
  };
  if (manifest.model_type != "pretrained_bert_mean_pooling") {
    throw std::invalid_argument("unsupported transformer model type: " + manifest.model_type);
  }
  if (manifest.tokenizer_algorithm != "bert-wordpiece-uncased-v1") {
    throw std::invalid_argument("unsupported transformer tokenizer: " +
                                manifest.tokenizer_algorithm);
  }
  if (!manifest.output_normalized) {
    throw std::invalid_argument("transformer model outputs must be normalized");
  }
  if (manifest.maximum_sequence_length < 2 || manifest.maximum_sequence_length > 512) {
    throw std::invalid_argument("transformer maximum sequence length must be between 2 and 512");
  }
  if (!manifest.parity_vector.empty() &&
      manifest.parity_vector.size() != manifest.output_dimensions) {
    throw std::invalid_argument("transformer parity vector dimensions do not match its output");
  }
  if (!manifest.parity_text.empty() && manifest.parity_token_ids.empty()) {
    throw std::invalid_argument("transformer parity text requires token IDs");
  }
  if (!std::filesystem::is_regular_file(manifest.model_path)) {
    throw std::invalid_argument("transformer model file does not exist: " +
                                manifest.model_path.string());
  }
  if (!std::filesystem::is_regular_file(manifest.vocabulary_path)) {
    throw std::invalid_argument("transformer vocabulary file does not exist: " +
                                manifest.vocabulary_path.string());
  }
  manifest.model_path = std::filesystem::absolute(manifest.model_path);
  manifest.vocabulary_path = std::filesystem::absolute(manifest.vocabulary_path);
  validate_sha256(manifest.model_sha256, manifest.model_path, "transformer model");
  validate_sha256(
      manifest.vocabulary_sha256, manifest.vocabulary_path, "transformer vocabulary");
  return manifest;
}

bool onnx_runtime_available() noexcept {
#if defined(REPORECALL_WITH_ONNXRUNTIME)
  return true;
#else
  return false;
#endif
}

struct OnnxProjectionEncoder::Impl {
  explicit Impl(const std::filesystem::path& path)
      : manifest(load_projection_model_manifest(path)), source(manifest.input_dimensions)
#if defined(REPORECALL_WITH_ONNXRUNTIME)
        ,
        environment(ORT_LOGGING_LEVEL_ERROR, "reporecall"),
        session_options(),
        session(make_session(environment, session_options, manifest.model_path))
#endif
  {
#if defined(REPORECALL_WITH_ONNXRUNTIME)
    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
      throw std::invalid_argument("projection model must expose exactly one input and one output");
    }
    const auto input_name = session.GetInputNameAllocated(0, allocator);
    const auto output_name = session.GetOutputNameAllocated(0, allocator);
    if (manifest.input_name != input_name.get() || manifest.output_name != output_name.get()) {
      throw std::invalid_argument("projection model tensor names do not match the manifest");
    }
    validate_shape(session.GetInputTypeInfo(0), manifest.input_dimensions, "input");
    validate_shape(session.GetOutputTypeInfo(0), manifest.output_dimensions, "output");
#else
    throw std::runtime_error(
        "ONNX Runtime support is not compiled; configure with REPORECALL_ENABLE_ONNX=ON");
#endif
  }

#if defined(REPORECALL_WITH_ONNXRUNTIME)
  static Ort::Session make_session(
      Ort::Env& environment,
      Ort::SessionOptions& options,
      const std::filesystem::path& model_path) {
    environment.DisableTelemetryEvents();
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetIntraOpNumThreads(1);
    return Ort::Session(environment, model_path.c_str(), options);
  }

  static void validate_shape(
      const Ort::TypeInfo& type_info, const std::size_t dimensions, const std::string_view label) {
    const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::invalid_argument("projection model " + std::string(label) + " must be float32");
    }
    const auto shape = tensor_info.GetShape();
    if (shape.size() != 2 || shape[1] != static_cast<std::int64_t>(dimensions)) {
      throw std::invalid_argument("projection model " + std::string(label) +
                                  " dimensions do not match the manifest");
    }
  }

  [[nodiscard]] std::vector<std::vector<float>> run(
      const std::vector<std::string>& texts) const {
    if (texts.empty()) {
      return {};
    }
    std::vector<float> features;
    features.reserve(texts.size() * manifest.input_dimensions);
    for (const std::string& text : texts) {
      const auto vector = source.encode(text);
      features.insert(features.end(), vector.begin(), vector.end());
    }
    const std::array<std::int64_t, 2> input_shape{
        static_cast<std::int64_t>(texts.size()),
        static_cast<std::int64_t>(manifest.input_dimensions),
    };
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(
        memory, features.data(), features.size(), input_shape.data(), input_shape.size());
    const std::array<const char*, 1> input_names{manifest.input_name.c_str()};
    const std::array<const char*, 1> output_names{manifest.output_name.c_str()};
    auto outputs = session.Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        &input,
        1,
        output_names.data(),
        1);
    if (outputs.size() != 1 || !outputs[0].IsTensor()) {
      throw std::runtime_error("projection model returned an invalid output");
    }
    const auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 2 || shape[0] != static_cast<std::int64_t>(texts.size()) ||
        shape[1] != static_cast<std::int64_t>(manifest.output_dimensions)) {
      throw std::runtime_error("projection model returned an unexpected output shape");
    }
    const float* output = outputs[0].GetTensorData<float>();
    std::vector<std::vector<float>> vectors(
        texts.size(), std::vector<float>(manifest.output_dimensions));
    for (std::size_t row = 0; row < texts.size(); ++row) {
      std::copy_n(
          output + row * manifest.output_dimensions,
          manifest.output_dimensions,
          vectors[row].begin());
    }
    return vectors;
  }
#endif

  ProjectionModelManifest manifest;
  FeatureHashEncoder source;
#if defined(REPORECALL_WITH_ONNXRUNTIME)
  Ort::Env environment;
  Ort::SessionOptions session_options;
  mutable Ort::Session session;
#endif
};

OnnxProjectionEncoder::OnnxProjectionEncoder(const std::filesystem::path& manifest_path)
    : impl_(std::make_unique<Impl>(manifest_path)) {}

OnnxProjectionEncoder::~OnnxProjectionEncoder() = default;
OnnxProjectionEncoder::OnnxProjectionEncoder(OnnxProjectionEncoder&&) noexcept = default;
OnnxProjectionEncoder& OnnxProjectionEncoder::operator=(OnnxProjectionEncoder&&) noexcept = default;

std::vector<float> OnnxProjectionEncoder::encode(const std::string_view text) const {
  const std::vector<std::string> texts{std::string(text)};
  return encode_batch(texts).front();
}

std::vector<std::vector<float>> OnnxProjectionEncoder::encode_batch(
    const std::vector<std::string>& texts) const {
#if defined(REPORECALL_WITH_ONNXRUNTIME)
  return impl_->run(texts);
#else
  static_cast<void>(texts);
  throw std::runtime_error("ONNX Runtime support is not compiled");
#endif
}

std::size_t OnnxProjectionEncoder::dimensions() const noexcept {
  return impl_->manifest.output_dimensions;
}

const ProjectionModelManifest& OnnxProjectionEncoder::manifest() const noexcept {
  return impl_->manifest;
}

struct OnnxTransformerEncoder::Impl {
  explicit Impl(const std::filesystem::path& path)
      : manifest(load_transformer_model_manifest(path)), tokenizer(manifest)
#if defined(REPORECALL_WITH_ONNXRUNTIME)
        ,
        environment(ORT_LOGGING_LEVEL_ERROR, "reporecall-transformer"),
        session_options(),
        session(make_session(environment, session_options, manifest.model_path))
#endif
  {
    if (!manifest.parity_text.empty()) {
      const auto actual_token_ids = tokenizer.encode(manifest.parity_text);
      if (actual_token_ids != manifest.parity_token_ids) {
        std::ostringstream detail;
        detail << "native WordPiece tokenization does not match the manifest parity fixture; "
               << "expected=";
        for (const auto identifier : manifest.parity_token_ids) {
          detail << identifier << ',';
        }
        detail << " actual=";
        for (const auto identifier : actual_token_ids) {
          detail << identifier << ',';
        }
        throw std::invalid_argument(detail.str());
      }
    }
#if defined(REPORECALL_WITH_ONNXRUNTIME)
    Ort::AllocatorWithDefaultOptions allocator;
    if (session.GetInputCount() != 2) {
      throw std::invalid_argument("transformer model must expose exactly two inputs");
    }
    bool found_input_ids = false;
    bool found_attention_mask = false;
    for (std::size_t index = 0; index < session.GetInputCount(); ++index) {
      const auto name = session.GetInputNameAllocated(index, allocator);
      if (manifest.input_ids_name == name.get()) {
        found_input_ids = true;
      } else if (manifest.attention_mask_name == name.get()) {
        found_attention_mask = true;
      } else {
        throw std::invalid_argument("transformer model exposes an unexpected input tensor");
      }
      validate_integer_matrix(session.GetInputTypeInfo(index), "input");
    }
    if (!found_input_ids || !found_attention_mask) {
      throw std::invalid_argument("transformer model input names do not match the manifest");
    }

    bool found_output = false;
    for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
      const auto name = session.GetOutputNameAllocated(index, allocator);
      if (manifest.output_name == name.get()) {
        validate_token_output(session.GetOutputTypeInfo(index), manifest.output_dimensions);
        found_output = true;
        break;
      }
    }
    if (!found_output) {
      throw std::invalid_argument("transformer model output name does not match the manifest");
    }
#else
    throw std::runtime_error(
        "ONNX Runtime support is not compiled; configure with REPORECALL_ENABLE_ONNX=ON");
#endif
  }

#if defined(REPORECALL_WITH_ONNXRUNTIME)
  static Ort::Session make_session(
      Ort::Env& environment,
      Ort::SessionOptions& options,
      const std::filesystem::path& model_path) {
    environment.DisableTelemetryEvents();
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options.SetIntraOpNumThreads(1);
    return Ort::Session(environment, model_path.c_str(), options);
  }

  static void validate_integer_matrix(
      const Ort::TypeInfo& type_info, const std::string_view label) {
    const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
      throw std::invalid_argument("transformer model " + std::string(label) + " must be int64");
    }
    if (tensor_info.GetShape().size() != 2) {
      throw std::invalid_argument("transformer model " + std::string(label) +
                                  " must have shape [batch, sequence]");
    }
  }

  static void validate_token_output(
      const Ort::TypeInfo& type_info, const std::size_t dimensions) {
    const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::invalid_argument("transformer token output must be float32");
    }
    const auto shape = tensor_info.GetShape();
    if (shape.size() != 3 || shape[2] != static_cast<std::int64_t>(dimensions)) {
      throw std::invalid_argument(
          "transformer token output must have shape [batch, sequence, dimensions]");
    }
  }

  [[nodiscard]] std::vector<std::vector<float>> run(
      const std::vector<std::string>& texts) const {
    if (texts.empty()) {
      return {};
    }
    std::vector<std::vector<std::int64_t>> encoded;
    encoded.reserve(texts.size());
    std::size_t sequence_length = 0;
    for (const std::string& text : texts) {
      encoded.push_back(tokenizer.encode(text));
      sequence_length = std::max(sequence_length, encoded.back().size());
    }

    std::vector<std::int64_t> input_ids(
        texts.size() * sequence_length, tokenizer.pad_token_id());
    std::vector<std::int64_t> attention_mask(texts.size() * sequence_length, 0);
    for (std::size_t row = 0; row < encoded.size(); ++row) {
      const std::size_t offset = row * sequence_length;
      std::copy(encoded[row].begin(), encoded[row].end(), input_ids.begin() +
                    static_cast<std::ptrdiff_t>(offset));
      std::fill_n(
          attention_mask.begin() + static_cast<std::ptrdiff_t>(offset), encoded[row].size(), 1);
    }

    const std::array<std::int64_t, 2> shape{
        static_cast<std::int64_t>(texts.size()),
        static_cast<std::int64_t>(sequence_length),
    };
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto identifiers = Ort::Value::CreateTensor<std::int64_t>(
        memory, input_ids.data(), input_ids.size(), shape.data(), shape.size());
    auto mask = Ort::Value::CreateTensor<std::int64_t>(
        memory, attention_mask.data(), attention_mask.size(), shape.data(), shape.size());
    std::array<Ort::Value, 2> inputs{std::move(identifiers), std::move(mask)};
    const std::array<const char*, 2> input_names{
        manifest.input_ids_name.c_str(), manifest.attention_mask_name.c_str()};
    const std::array<const char*, 1> output_names{manifest.output_name.c_str()};
    auto outputs = session.Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        inputs.data(),
        inputs.size(),
        output_names.data(),
        output_names.size());
    if (outputs.size() != 1 || !outputs[0].IsTensor()) {
      throw std::runtime_error("transformer model returned an invalid token output");
    }
    const auto output_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    if (output_shape.size() != 3 ||
        output_shape[0] != static_cast<std::int64_t>(texts.size()) ||
        output_shape[1] != static_cast<std::int64_t>(sequence_length) ||
        output_shape[2] != static_cast<std::int64_t>(manifest.output_dimensions)) {
      throw std::runtime_error("transformer model returned an unexpected token-output shape");
    }

    const float* tokens = outputs[0].GetTensorData<float>();
    std::vector<std::vector<float>> vectors(
        texts.size(), std::vector<float>(manifest.output_dimensions, 0.0F));
    for (std::size_t row = 0; row < texts.size(); ++row) {
      double token_count = 0.0;
      for (std::size_t column = 0; column < sequence_length; ++column) {
        if (attention_mask[row * sequence_length + column] == 0) {
          continue;
        }
        token_count += 1.0;
        const float* token = tokens +
            (row * sequence_length + column) * manifest.output_dimensions;
        for (std::size_t dimension = 0; dimension < manifest.output_dimensions; ++dimension) {
          vectors[row][dimension] += token[dimension];
        }
      }
      double squared_norm = 0.0;
      for (float& value : vectors[row]) {
        value = static_cast<float>(static_cast<double>(value) / token_count);
        squared_norm += static_cast<double>(value) * static_cast<double>(value);
      }
      if (squared_norm == 0.0) {
        throw std::runtime_error("transformer model returned a zero sentence embedding");
      }
      const float inverse_norm = static_cast<float>(1.0 / std::sqrt(squared_norm));
      for (float& value : vectors[row]) {
        value *= inverse_norm;
      }
    }
    return vectors;
  }
#endif

  TransformerModelManifest manifest;
  BertWordPieceTokenizer tokenizer;
#if defined(REPORECALL_WITH_ONNXRUNTIME)
  Ort::Env environment;
  Ort::SessionOptions session_options;
  mutable Ort::Session session;
#endif
};

OnnxTransformerEncoder::OnnxTransformerEncoder(const std::filesystem::path& manifest_path)
    : impl_(std::make_unique<Impl>(manifest_path)) {}

OnnxTransformerEncoder::~OnnxTransformerEncoder() = default;
OnnxTransformerEncoder::OnnxTransformerEncoder(OnnxTransformerEncoder&&) noexcept = default;
OnnxTransformerEncoder& OnnxTransformerEncoder::operator=(OnnxTransformerEncoder&&) noexcept =
    default;

std::vector<float> OnnxTransformerEncoder::encode(const std::string_view text) const {
  return encode_batch({std::string(text)}).front();
}

std::vector<std::vector<float>> OnnxTransformerEncoder::encode_batch(
    const std::vector<std::string>& texts) const {
#if defined(REPORECALL_WITH_ONNXRUNTIME)
  return impl_->run(texts);
#else
  static_cast<void>(texts);
  throw std::runtime_error("ONNX Runtime support is not compiled");
#endif
}

std::size_t OnnxTransformerEncoder::dimensions() const noexcept {
  return impl_->manifest.output_dimensions;
}

const TransformerModelManifest& OnnxTransformerEncoder::manifest() const noexcept {
  return impl_->manifest;
}

std::unique_ptr<QueryEncoder> make_query_encoder(
    const std::string_view name,
    const std::size_t expected_dimensions,
    const std::filesystem::path& model_manifest) {
  std::unique_ptr<QueryEncoder> encoder;
  if (name == "hashing") {
    encoder = std::make_unique<FeatureHashEncoder>(expected_dimensions);
  } else if (name == "onnx") {
    if (model_manifest.empty()) {
      throw std::invalid_argument("ONNX query encoding requires --model-manifest PATH");
    }
    const std::string json = read_manifest(model_manifest);
    const std::string model_type = json_string(json, "model_type");
    if (model_type == "supervised_linear_projection") {
      encoder = std::make_unique<OnnxProjectionEncoder>(model_manifest);
    } else if (model_type == "pretrained_bert_mean_pooling") {
      encoder = std::make_unique<OnnxTransformerEncoder>(model_manifest);
    } else {
      throw std::invalid_argument("unsupported ONNX model type: " + model_type);
    }
  } else {
    throw std::invalid_argument("query encoder must be hashing or onnx");
  }
  if (expected_dimensions != 0 && encoder->dimensions() != expected_dimensions) {
    throw std::invalid_argument("query encoder dimensions do not match the dense index");
  }
  return encoder;
}

}  // namespace reporecall
