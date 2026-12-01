// Score a held-out continuation and then greedily continue from the same
// prefix on all KV variants. Only the first rank needs access to the case file.
#pragma once
#include "../DistributedGenerate.h"
#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>

namespace buddy::runtime::pipeline {
class KvEvaluation {
  using Clock = std::chrono::steady_clock;
  std::vector<int> targets;
  double nll = 0.;
  int scored = 0, greedy = 0;
  Clock::time_point firstGreedy, lastGreedy;

public:
  std::vector<int64_t> prefix;
  KvEvaluation(const std::string &file, const DistributedGenerateOptions &opts,
               const StageConfig &config, int rank, MPI_Comm comm) {
    int count = 0;
    if (rank == 0) {
      std::ifstream input(file);
      if (!input)
        throw std::invalid_argument("cannot open KV evaluation file");
      auto data = nlohmann::json::parse(input);
      auto read = [&](const char *key, auto &ids) {
        const auto &list = data.at(key);
        if (!list.is_array() || list.empty() ||
            list.size() > size_t(config.context))
          throw std::invalid_argument(std::string("invalid KV evaluation ") +
                                      key);
        for (const auto &item : list) {
          if (!item.is_number_integer() || item < 0 || item >= config.vocabSize)
            throw std::invalid_argument("KV evaluation id outside vocabulary");
          ids.push_back(item.get<int>());
        }
      };
      read("prefix", prefix);
      read("targets", targets);
      for (int id : targets)
        if (isStopToken(id, config.eosId, opts.stopTokenIds))
          throw std::invalid_argument(
              "KV evaluation target includes stop token");
      if (opts.maxTokens <= 0 || opts.maxTokens > config.context ||
          prefix.size() + targets.size() > size_t(opts.maxTokens))
        throw std::invalid_argument(
            "KV evaluation needs room for targets and greedy output");
      count = int(targets.size());
    }
    mpiCheck(MPI_Bcast(&count, 1, MPI_INT, 0, comm));
    if (rank != 0)
      targets.resize(count);
    mpiCheck(MPI_Bcast(targets.data(), count, MPI_INT, 0, comm));
  }

  int select(const float *logits, int vocab, int step) {
    const int top = int(std::max_element(logits, logits + vocab) - logits);
    if (step < int(targets.size())) {
      const int target = targets[step];
      double sum = 0.;
      for (int i = 0; i < vocab; ++i)
        sum += std::exp(double(logits[i]) - logits[top]);
      const double loss =
          std::log(sum) + (double(logits[top]) - logits[target]);
      if (!std::isfinite(loss))
        throw std::runtime_error("non-finite evaluation loss");
      nll += loss;
      ++scored;
      return target;
    }
    lastGreedy = Clock::now();
    if (greedy++ == 0)
      firstGreedy = lastGreedy;
    return top;
  }

  void report() const {
    if (!greedy || scored != int(targets.size()))
      throw std::runtime_error("incomplete KV evaluation");
    std::cout << nlohmann::json{{"kv_eval", true},
                                {"target_tokens", scored},
                                {"target_nll", nll},
                                {"perplexity", std::exp(nll / scored)},
                                {"greedy_tokens", greedy},
                                {"greedy_decode_seconds",
                                 std::chrono::duration<double>(lastGreedy -
                                                               firstGreedy)
                                     .count()}}
                     .dump()
              << '\n'
              << std::flush;
  }
};
} // namespace buddy::runtime::pipeline
