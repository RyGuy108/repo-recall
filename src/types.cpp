#include "reporecall/types.hpp"

#include <stdexcept>

namespace reporecall {

std::string to_string(const RetrievalMode mode) {
  switch (mode) {
    case RetrievalMode::bm25:
      return "bm25";
    case RetrievalMode::dense:
      return "dense";
    case RetrievalMode::hybrid:
      return "hybrid";
  }
  throw std::logic_error("unhandled retrieval mode");
}

RetrievalMode parse_retrieval_mode(const std::string& value) {
  if (value == "bm25") {
    return RetrievalMode::bm25;
  }
  if (value == "dense") {
    return RetrievalMode::dense;
  }
  if (value == "hybrid") {
    return RetrievalMode::hybrid;
  }
  throw std::invalid_argument("unknown retrieval mode: " + value);
}

}  // namespace reporecall

