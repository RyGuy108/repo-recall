#include "reporecall/tokenizer.hpp"

namespace reporecall {
namespace {

[[nodiscard]] bool ascii_lower(const unsigned char character) noexcept {
  return character >= static_cast<unsigned char>('a') &&
         character <= static_cast<unsigned char>('z');
}

[[nodiscard]] bool ascii_upper(const unsigned char character) noexcept {
  return character >= static_cast<unsigned char>('A') &&
         character <= static_cast<unsigned char>('Z');
}

[[nodiscard]] bool ascii_digit(const unsigned char character) noexcept {
  return character >= static_cast<unsigned char>('0') &&
         character <= static_cast<unsigned char>('9');
}

}  // namespace

std::vector<std::string> tokenize(const std::string_view text) {
  std::vector<std::string> tokens;
  std::string token;
  token.reserve(24);

  const auto flush = [&tokens, &token]() {
    if (!token.empty()) {
      tokens.push_back(std::move(token));
      token.clear();
    }
  };

  unsigned char previous = 0;
  for (const char raw_character : text) {
    const auto character = static_cast<unsigned char>(raw_character);
    if (!ascii_lower(character) && !ascii_upper(character) && !ascii_digit(character)) {
      flush();
      previous = 0;
      continue;
    }
    if (ascii_upper(character) && previous != 0 && ascii_lower(previous)) {
      flush();
    }
    token.push_back(static_cast<char>(
        ascii_upper(character) ? character + static_cast<unsigned char>('a' - 'A') : character));
    previous = character;
  }
  flush();
  return tokens;
}

}  // namespace reporecall
