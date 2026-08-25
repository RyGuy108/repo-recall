#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace reporecall {

class QueryEncoder {
 public:
  virtual ~QueryEncoder() = default;
  [[nodiscard]] virtual std::vector<float> encode(std::string_view text) const = 0;
  [[nodiscard]] virtual std::vector<std::vector<float>> encode_batch(
      const std::vector<std::string>& texts) const;
  [[nodiscard]] virtual std::size_t dimensions() const noexcept = 0;
};

class FeatureHashEncoder final : public QueryEncoder {
 public:
  explicit FeatureHashEncoder(std::size_t dimensions);

  [[nodiscard]] std::vector<float> encode(std::string_view text) const override;
  [[nodiscard]] std::size_t dimensions() const noexcept override { return dimensions_; }

 private:
  std::size_t dimensions_{};
};

struct ProjectionModelManifest {
  std::filesystem::path manifest_path;
  std::filesystem::path model_path;
  std::string model_type;
  std::string model_sha256;
  std::string input_name;
  std::string input_algorithm;
  std::size_t input_dimensions{};
  std::string output_name;
  std::size_t output_dimensions{};
  bool output_normalized{};
  std::string parity_text;
  std::vector<float> parity_vector;
};

struct TransformerModelManifest {
  std::filesystem::path manifest_path;
  std::filesystem::path model_path;
  std::filesystem::path vocabulary_path;
  std::string model_type;
  std::string model_sha256;
  std::string vocabulary_sha256;
  std::string tokenizer_algorithm;
  std::string input_ids_name;
  std::string attention_mask_name;
  std::string output_name;
  std::size_t maximum_sequence_length{};
  std::size_t output_dimensions{};
  std::int64_t pad_token_id{};
  std::int64_t unknown_token_id{};
  std::int64_t classification_token_id{};
  std::int64_t separator_token_id{};
  bool output_normalized{};
  std::string parity_text;
  std::vector<std::int64_t> parity_token_ids;
  std::vector<float> parity_vector;
};

[[nodiscard]] ProjectionModelManifest load_projection_model_manifest(
    const std::filesystem::path& path);
[[nodiscard]] TransformerModelManifest load_transformer_model_manifest(
    const std::filesystem::path& path);
[[nodiscard]] bool onnx_runtime_available() noexcept;

class OnnxProjectionEncoder final : public QueryEncoder {
 public:
  explicit OnnxProjectionEncoder(const std::filesystem::path& manifest_path);
  ~OnnxProjectionEncoder() override;
  OnnxProjectionEncoder(OnnxProjectionEncoder&&) noexcept;
  OnnxProjectionEncoder& operator=(OnnxProjectionEncoder&&) noexcept;
  OnnxProjectionEncoder(const OnnxProjectionEncoder&) = delete;
  OnnxProjectionEncoder& operator=(const OnnxProjectionEncoder&) = delete;

  [[nodiscard]] std::vector<float> encode(std::string_view text) const override;
  [[nodiscard]] std::vector<std::vector<float>> encode_batch(
      const std::vector<std::string>& texts) const override;
  [[nodiscard]] std::size_t dimensions() const noexcept override;
  [[nodiscard]] const ProjectionModelManifest& manifest() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class OnnxTransformerEncoder final : public QueryEncoder {
 public:
  explicit OnnxTransformerEncoder(const std::filesystem::path& manifest_path);
  ~OnnxTransformerEncoder() override;
  OnnxTransformerEncoder(OnnxTransformerEncoder&&) noexcept;
  OnnxTransformerEncoder& operator=(OnnxTransformerEncoder&&) noexcept;
  OnnxTransformerEncoder(const OnnxTransformerEncoder&) = delete;
  OnnxTransformerEncoder& operator=(const OnnxTransformerEncoder&) = delete;

  [[nodiscard]] std::vector<float> encode(std::string_view text) const override;
  [[nodiscard]] std::vector<std::vector<float>> encode_batch(
      const std::vector<std::string>& texts) const override;
  [[nodiscard]] std::size_t dimensions() const noexcept override;
  [[nodiscard]] const TransformerModelManifest& manifest() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::unique_ptr<QueryEncoder> make_query_encoder(
    std::string_view name,
    std::size_t expected_dimensions,
    const std::filesystem::path& model_manifest = {});

}  // namespace reporecall
