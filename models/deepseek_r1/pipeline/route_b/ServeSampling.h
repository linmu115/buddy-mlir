// Request-local selection state. The bundle's byte pieces are shared by slots.
#pragma once
#include "buddy/runtime/llm/JsonGrammar.h"
#include "buddy/runtime/llm/Sampler.h"
#include <codecvt>
#include <filesystem>
#include <fstream>
#include <locale>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>

namespace buddy::runtime::pipeline {

inline std::string decodeBpePiece(const std::string &line) {
  // Invert the GPT-2/Qwen byte alphabet, preserving split UTF-8 sequences.
  static const auto missing = [] {
    std::string bytes;
    for (int i = 0; i < 256; ++i)
      if (i < 33 || (i >= 127 && i < 161) || i == 173)
        bytes.push_back(char(i));
    return bytes;
  }();
  std::wstring_convert<std::codecvt_utf8<char32_t>, char32_t> utf8;
  std::string result;
  for (auto c : utf8.from_bytes(line)) {
    if (c < 256 && missing.find(char(c)) == std::string::npos)
      result.push_back(char(c));
    else if (c >= 256 && c - 256 < missing.size())
      result.push_back(missing[c - 256]);
    else
      result += utf8.to_bytes(c);
  }
  return result;
}

inline std::vector<std::string> loadServePieces(const std::string &path,
                                                size_t size) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("cannot read bundle vocabulary");
  std::vector<std::string> pieces(size);
  std::string line;
  for (size_t i = 0; i < size && std::getline(file, line); ++i)
    if (!(line.size() >= 4 && line.compare(0, 2, "<|") == 0 &&
          line.compare(line.size() - 2, 2, "|>") == 0))
      pieces[i] = decodeBpePiece(line);
  auto dir = std::filesystem::path(path).parent_path();
  // The real 27B bundle has a small added-token index in tokenizer_config.
  // Avoid parsing the entire merge table on memory-constrained endpoints.
  std::ifstream config(dir / "tokenizer_config.json");
  if (config) {
    auto data = nlohmann::json::parse(config);
    if (data.contains("added_tokens_decoder")) {
      for (const auto &item : data.at("added_tokens_decoder").items()) {
        size_t id = std::stoul(item.key());
        if (id < size)
          pieces[id].clear();
      }
      return pieces;
    }
  }
  std::ifstream tokenizer(dir / "tokenizer.json");
  if (tokenizer) {
    auto data = nlohmann::json::parse(tokenizer);
    for (const auto &item : data.at("added_tokens")) {
      auto id = item.at("id").get<size_t>();
      // Qwen also registers control markers such as <think> with special=false.
      if (id < size)
        pieces[id].clear();
    }
  }
  return pieces;
}

inline nlohmann::json samplingFields(const nlohmann::json &request) {
  using Json = nlohmann::json;
  auto fields = Json::object();
  for (auto key : {"temperature", "top_k", "top_p", "min_p", "seed",
                   "json_object", "json_allowed_keys"})
    if (request.contains(key))
      fields[key] = request[key];
  for (auto key : {"temperature", "top_p", "min_p"})
    if (fields.contains(key) &&
        (!fields[key].is_number() || !std::isfinite(fields[key].get<float>())))
      throw std::invalid_argument(std::string("invalid ") + key);
  if ((fields.contains("seed") && !fields["seed"].is_number_unsigned()) ||
      (fields.contains("top_k") &&
       (!fields["top_k"].is_number_integer() || fields["top_k"] < 0 ||
        fields["top_k"] > INT32_MAX)) ||
      fields.value("top_p", 1.f) <= 0 || fields.value("top_p", 1.f) > 1 ||
      fields.value("min_p", 0.f) < 0 || fields.value("min_p", 0.f) > 1)
    throw std::invalid_argument("invalid sampling parameters");
  if (fields.contains("json_allowed_keys"))
    fields.at("json_allowed_keys").get<std::vector<std::string>>();
  if (!fields.value("json_object", false) &&
      fields.value("temperature", 0.f) <= 0)
    return nullptr;
  return fields;
}

class ServeSampling {
  buddy::Sampler sampler;
  std::optional<buddy::JsonGrammar> grammar;
  const std::vector<std::string> *pieces;
  std::vector<int> stops;

public:
  ServeSampling(const nlohmann::json &fields,
                const std::vector<std::string> *vocab, int eos,
                std::vector<int> extraStops)
      : sampler(
            [&] {
              buddy::SamplerConfig cfg;
              cfg.temperature = std::max(0.f, fields.value("temperature", 0.f));
              cfg.topK = fields.value("top_k", 0);
              cfg.topP = fields.value("top_p", 1.f);
              cfg.minP = fields.value("min_p", 0.f);
              return cfg;
            }(),
            fields.value("seed", uint64_t(0))),
        pieces(vocab), stops(std::move(extraStops)) {
    stops.push_back(eos);
    if (pieces) {
      grammar.emplace();
      grammar->setRequireRootObject(true);
      if (fields.contains("json_allowed_keys"))
        grammar->restrictTopLevelKeys(fields.at("json_allowed_keys"));
    }
  }
  int select(const float *row, int size) {
    if (!grammar)
      return sampler.sample(row, size, {});
    bool complete = grammar->isComplete();
    std::vector<uint8_t> mask(size);
    if (!complete)
      for (int i = 0; i < size; ++i)
        mask[i] = grammar->canAccept((*pieces)[i]);
    for (int id : stops)
      if (id >= 0 && id < size)
        mask[id] = complete;
    if (std::none_of(mask.begin(), mask.end(), [](auto b) { return b; }))
      return -1;
    int id = sampler.sample(row, size, {}, mask);
    if (!mask[id] || (!complete && !grammar->advance((*pieces)[id])))
      return -1;
    return id;
  }
};
} // namespace buddy::runtime::pipeline
