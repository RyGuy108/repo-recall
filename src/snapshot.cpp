#include "reporecall/snapshot.hpp"

#include <stdexcept>
#include <utility>

namespace reporecall {

SearchSnapshot::SearchSnapshot(
    const std::uint64_t generation,
    std::shared_ptr<const std::vector<Document>> documents,
    std::shared_ptr<const Bm25Index> bm25,
    std::shared_ptr<const DenseSearchIndex> dense)
    : generation_(generation),
      documents_(std::move(documents)),
      bm25_(std::move(bm25)),
      dense_(std::move(dense)) {
  if (generation_ == 0 || documents_ == nullptr || documents_->empty() || bm25_ == nullptr) {
    throw std::invalid_argument("snapshot requires a generation, documents, and BM25 index");
  }
  if (bm25_->document_count() != documents_->size()) {
    throw std::invalid_argument("snapshot BM25 index does not match document count");
  }
  if (dense_ != nullptr && dense_->document_count() != documents_->size()) {
    throw std::invalid_argument("snapshot dense index does not match document count");
  }
}

SnapshotStore::SnapshotStore(std::shared_ptr<const SearchSnapshot> initial)
    : current_(std::move(initial)) {
  if (std::atomic_load_explicit(&current_, std::memory_order_relaxed) == nullptr) {
    throw std::invalid_argument("snapshot store requires an initial snapshot");
  }
}

std::shared_ptr<const SearchSnapshot> SnapshotStore::load() const noexcept {
  return std::atomic_load_explicit(&current_, std::memory_order_acquire);
}

void SnapshotStore::publish(std::shared_ptr<const SearchSnapshot> replacement) {
  if (replacement == nullptr) {
    throw std::invalid_argument("cannot publish a null snapshot");
  }
  auto previous = std::atomic_load_explicit(&current_, std::memory_order_acquire);
  while (true) {
    if (previous != nullptr && replacement->generation() <= previous->generation()) {
      throw std::invalid_argument("snapshot generation must increase");
    }
    if (std::atomic_compare_exchange_weak_explicit(
            &current_,
            &previous,
            replacement,
            std::memory_order_release,
            std::memory_order_acquire)) {
      return;
    }
  }
}

}  // namespace reporecall
