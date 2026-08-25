#pragma once

#include "reporecall/types.hpp"

#include <cstddef>
#include <vector>

namespace reporecall {

[[nodiscard]] std::vector<ScoredDocument> reciprocal_rank_fusion(
    const std::vector<ScoredDocument>& sparse,
    const std::vector<ScoredDocument>& dense,
    std::size_t top_k,
    double rank_constant = 60.0,
    double sparse_weight = 1.0,
    double dense_weight = 1.0);

}  // namespace reporecall

