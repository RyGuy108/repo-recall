#include "reporecall/corpus.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace reporecall {
namespace {

[[nodiscard]] std::vector<std::string> parse_tsv_line(const std::string& line) {
  std::vector<std::string> fields;
  std::string field;
  bool quoted = false;
  bool at_field_start = true;

  for (std::size_t index = 0; index < line.size(); ++index) {
    const char character = line[index];
    if (quoted) {
      if (character == '"') {
        if (index + 1 < line.size() && line[index + 1] == '"') {
          field.push_back('"');
          ++index;
        } else {
          quoted = false;
        }
      } else {
        field.push_back(character);
      }
      continue;
    }

    if (character == '\t') {
      fields.push_back(std::move(field));
      field.clear();
      at_field_start = true;
    } else if (character == '"' && at_field_start) {
      quoted = true;
      at_field_start = false;
    } else {
      field.push_back(character);
      at_field_start = false;
    }
  }
  if (quoted) {
    throw std::runtime_error("unterminated quoted TSV field");
  }
  fields.push_back(std::move(field));
  return fields;
}

[[nodiscard]] std::vector<std::vector<std::string>> load_tsv_rows(
    const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("could not open " + path.string());
  }

  std::vector<std::vector<std::string>> rows;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty() || line.front() == '#') {
      continue;
    }
    try {
      rows.push_back(parse_tsv_line(line));
    } catch (const std::exception& error) {
      throw std::runtime_error(
          path.string() + ':' + std::to_string(line_number) + ": " + error.what());
    }
  }
  if (rows.empty()) {
    throw std::runtime_error("no tabular rows in " + path.string());
  }
  return rows;
}

void require_version_header(
    const std::filesystem::path& path, const std::string& expected_prefix) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("could not open " + path.string());
  }
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    if (!line.starts_with(expected_prefix)) {
      throw std::runtime_error(
          "unsupported or missing format version in " + path.string() + "; expected " +
          expected_prefix);
    }
    return;
  }
  throw std::runtime_error("empty corpus file " + path.string());
}

void require_header(
    const std::filesystem::path& path,
    const std::vector<std::string>& actual,
    const std::vector<std::string>& expected) {
  if (actual != expected) {
    throw std::runtime_error("unexpected header in " + path.string());
  }
}

[[nodiscard]] float parse_float(
    const std::string& value, const std::filesystem::path& path, std::size_t row) {
  std::size_t consumed = 0;
  float parsed = 0.0F;
  try {
    parsed = std::stof(value, &consumed);
  } catch (const std::exception&) {
    throw std::runtime_error(
        path.string() + ": invalid float at data row " + std::to_string(row));
  }
  if (consumed != value.size() || !std::isfinite(parsed)) {
    throw std::runtime_error(
        path.string() + ": invalid float at data row " + std::to_string(row));
  }
  return parsed;
}

}  // namespace

std::vector<std::string> parse_delimited_list(const std::string& value, const char delimiter) {
  std::vector<std::string> items;
  std::stringstream stream(value);
  std::string item;
  while (std::getline(stream, item, delimiter)) {
    if (!item.empty()) {
      items.push_back(std::move(item));
    }
  }
  return items;
}

std::vector<Document> load_documents(const std::filesystem::path& path) {
  require_version_header(path, "# reporecall-documents-v1");
  auto rows = load_tsv_rows(path);
  require_header(
      path,
      rows.front(),
      {"id", "kind", "repository", "timestamp", "title", "text", "files", "url"});

  std::vector<Document> documents;
  std::unordered_set<std::string> identifiers;
  documents.reserve(rows.size() - 1);
  for (std::size_t row = 1; row < rows.size(); ++row) {
    if (rows[row].size() != 8) {
      throw std::runtime_error(path.string() + ": expected 8 columns at data row " + std::to_string(row));
    }
    if (rows[row][0].empty() || rows[row][5].empty()) {
      throw std::runtime_error(path.string() + ": document id and text must be non-empty");
    }
    if (!identifiers.insert(rows[row][0]).second) {
      throw std::runtime_error(path.string() + ": duplicate document id " + rows[row][0]);
    }
    documents.push_back(Document{
        .id = std::move(rows[row][0]),
        .kind = std::move(rows[row][1]),
        .repository = std::move(rows[row][2]),
        .timestamp = std::move(rows[row][3]),
        .title = std::move(rows[row][4]),
        .text = std::move(rows[row][5]),
        .files = parse_delimited_list(rows[row][6], ','),
        .url = std::move(rows[row][7]),
    });
  }
  if (documents.empty()) {
    throw std::runtime_error(path.string() + ": no documents");
  }
  return documents;
}

std::vector<Query> load_queries(const std::filesystem::path& path) {
  require_version_header(path, "# reporecall-queries-v1");
  auto rows = load_tsv_rows(path);
  require_header(path, rows.front(), {"id", "split", "repository", "timestamp", "text", "relevant_ids"});

  std::vector<Query> queries;
  std::unordered_set<std::string> identifiers;
  queries.reserve(rows.size() - 1);
  for (std::size_t row = 1; row < rows.size(); ++row) {
    if (rows[row].size() != 6) {
      throw std::runtime_error(path.string() + ": expected 6 columns at data row " + std::to_string(row));
    }
    if (rows[row][0].empty() || rows[row][4].empty()) {
      throw std::runtime_error(path.string() + ": query id and text must be non-empty");
    }
    if (!identifiers.insert(rows[row][0]).second) {
      throw std::runtime_error(path.string() + ": duplicate query id " + rows[row][0]);
    }
    auto relevant_ids = parse_delimited_list(rows[row][5], ',');
    if (relevant_ids.empty()) {
      throw std::runtime_error(path.string() + ": query has no relevance label: " + rows[row][0]);
    }
    queries.push_back(Query{
        .id = std::move(rows[row][0]),
        .split = std::move(rows[row][1]),
        .repository = std::move(rows[row][2]),
        .timestamp = std::move(rows[row][3]),
        .text = std::move(rows[row][4]),
        .relevant_ids = std::move(relevant_ids),
    });
  }
  if (queries.empty()) {
    throw std::runtime_error(path.string() + ": no queries");
  }
  return queries;
}

VectorTable load_vectors(const std::filesystem::path& path) {
  require_version_header(path, "# reporecall-vectors-v1");
  auto rows = load_tsv_rows(path);
  if (rows.front().size() < 2 || rows.front().front() != "id") {
    throw std::runtime_error(path.string() + ": vector header must start with id and at least one dimension");
  }

  VectorTable table;
  table.dimensions = rows.front().size() - 1;
  table.ids.reserve(rows.size() - 1);
  table.values.reserve((rows.size() - 1) * table.dimensions);
  for (std::size_t row = 1; row < rows.size(); ++row) {
    if (rows[row].size() != table.dimensions + 1) {
      throw std::runtime_error(path.string() + ": inconsistent vector dimensions at data row " + std::to_string(row));
    }
    const std::string& identifier = rows[row][0];
    if (identifier.empty()) {
      throw std::runtime_error(path.string() + ": empty vector identifier");
    }
    const std::size_t table_row = table.ids.size();
    if (!table.row_by_id.emplace(identifier, table_row).second) {
      throw std::runtime_error(path.string() + ": duplicate vector identifier " + identifier);
    }
    table.ids.push_back(identifier);
    for (std::size_t column = 1; column < rows[row].size(); ++column) {
      table.values.push_back(parse_float(rows[row][column], path, row));
    }
  }
  if (table.ids.empty()) {
    throw std::runtime_error(path.string() + ": no vectors");
  }
  return table;
}

std::vector<float> VectorTable::row_copy(const std::size_t row) const {
  if (row >= rows()) {
    throw std::out_of_range("vector row out of range");
  }
  const auto begin = values.begin() + static_cast<std::ptrdiff_t>(row * dimensions);
  return {begin, begin + static_cast<std::ptrdiff_t>(dimensions)};
}

std::vector<float> VectorTable::row_copy(const std::string& id) const {
  const auto found = row_by_id.find(id);
  if (found == row_by_id.end()) {
    throw std::out_of_range("missing vector for " + id);
  }
  return row_copy(found->second);
}

}  // namespace reporecall
