#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace reporecall {

[[nodiscard]] std::vector<std::string> tokenize(std::string_view text);

}  // namespace reporecall

