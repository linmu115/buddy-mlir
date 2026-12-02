// Speculative generation. All ranks commit the same verified prefix per slot.
// Only the last stage owns normalized hidden rows, predictor KV and logits.
#pragma once
#include "../ResidentGenerate.h"
#include "../TemplateBundle.h"
#include "MtpOverlap.h"
#include <array>
#include <cmath>

namespace buddy::runtime::pipeline {
namespace mtp {
using detail::BatchClock;
using Json = nlohmann::json;
enum class Mode { Mtp, Ngram, DSpark };
struct Options {
  Mode mode = Mode::DSpark;
  int maxDraft = 3;
  double tau = .55, minP = .35;
};

// Longest suffix first, newest completed occurrence first. Only copy
// observed continuation tokens, including when the occurrences overlap.
inline Draft lookup(const std::vector<int64_t> &history, int minN, int limit) {
  Draft draft;
  for (int n = 5; n >= minN; --n) {
    int suffix = static_cast<int>(history.size()) - n;
    for (int i = suffix - 1; i >= 0; --i) {
      if (std::equal(history.begin() + i, history.begin() + i + n,
                     history.begin() + suffix)) {
        draft.count = std::min(limit, suffix - i);
        std::copy_n(history.begin() + i + n, draft.count, draft.tokens.begin());
        return draft;
      }
    }
  }
  return draft;
}

struct Stream {
  Json sampling;
  std::unique_ptr<ServeSampling> selection;
  int prompt = 0, position = 0, limit = 0;
  int prefillPosition = 0, systemEnd = 0;
  Draft draft;
  std::vector<int64_t> history;
  std::array<int, 3> chosen{}, offered{}, matched{};
  std::array<int, 4> prefixes{};
  int lookupSteps = 0;
  // DSpark lookup hits need no predictor. Buffer only its committed inputs
  // until the first miss, with embeddings still represented by token IDs.
  int deferredPos = 0, deferredRows = 0;
  std::vector<float> deferredHidden;
  std::vector<int64_t> deferredIds;
  std::array<int, 3> predictorWidths{};

  size_t ordinal = 0;
  int proposed = 0, accepted = 0, steps = 0;
  std::string request;
  std::vector<int> generated;
  BatchClock::time_point arrival, first, sent;
  int64_t ttft = 0;
  Json stats() const {
    std::array<double, 3> rates{};
    for (int i = 0; i < 3; ++i)
      rates[i] = offered[i] ? double(matched[i]) / offered[i] : 0.;
    return {{"draft_k_histogram", chosen},
            {"draft_depth_proposed", offered},
            {"draft_depth_accepted", matched},
            {"draft_depth_accept_rate", rates},
            {"accepted_prefix_histogram", prefixes},
            {"ngram_steps", lookupSteps},
            {"mtp_k_histogram", predictorWidths},
            {"avg_drafted_k", steps ? double(proposed) / steps : 0.},
            {"avg_accepted_per_step", steps ? double(accepted) / steps : 0.},
            {"mtp_proposed", proposed},
            {"mtp_accepted", accepted},
            {"mtp_accept_rate", proposed ? double(accepted) / proposed : 0.0},
            {"avg_tokens_per_step",
             steps ? double(generated.size() - 1) / steps : 0.0}};
  }
};

class Link {
  MtpStage &stage;
  MPI_Comm comm;
  int rank, last, width, vocab;
  bool halfEmbed, halfWire;
  std::vector<float> received;
  std::vector<uint16_t> wire;
  std::vector<uint16_t> halfEmbeddings;
  std::vector<float> floatEmbeddings;

public:
  Link(MtpStage &stage, MPI_Comm comm, int rank, int last, bool halfEmbed,
       bool halfWire)
      : stage(stage), comm(comm), rank(rank), last(last),
        width(stage.configuration().activationWidth),
        vocab(stage.configuration().vocabSize), halfEmbed(halfEmbed),
        halfWire(halfWire) {
    size_t capacity = size_t(width) * stage.configuration().prefillChunk;
    if (capacity > std::numeric_limits<int>::max() / sizeof(float))
      throw std::length_error("MTP frame size");
    if (rank)
      received.resize(capacity);
    if (last && halfWire)
      wire.resize(capacity);
    if (!rank || rank == last) {
      if (halfEmbed)
        halfEmbeddings.resize(capacity);
      else
        floatEmbeddings.resize(capacity);
    }
  }
  const float *backbone(const int64_t *ids, int pos, int rows, int valid) {
    const int n = rows * width;
    if (rank) {
      void *buf = halfWire ? static_cast<void *>(wire.data()) : received.data();
      mpiCheck(MPI_Recv(buf, n, halfWire ? MPI_UINT16_T : MPI_FLOAT, rank - 1,
                        410, comm, MPI_STATUS_IGNORE));
      if (halfWire)
        decodeInto(wire.data(), n, received.data(), n);
    }
    auto hidden = stage.backbone(rank ? static_cast<void *>(received.data())
                                      : const_cast<int64_t *>(ids),
                                 pos, rows, valid);
    if (rank < last) {
      if (halfWire)
        encodeInto(hidden, n, wire.data(), n);
      mpiCheck(MPI_Send(
          halfWire ? static_cast<const void *>(wire.data()) : hidden, n,
          halfWire ? MPI_UINT16_T : MPI_FLOAT, rank + 1, 410, comm));
    }
    return hidden;
  }
  void greedy(const float *hidden, int rows, int *tokens) {
    if (rank == last) {
      auto logits = stage.linear(hidden, rows);
      for (int i = 0; i < rows; ++i) {
        auto row = logits + size_t(i) * vocab;
        tokens[i] = int(std::max_element(row, row + vocab) - row);
      }
    }
    if (last)
      mpiCheck(MPI_Bcast(tokens, rows, MPI_INT, last, comm));
  }
  // All accepted IDs are already present on every rank. A prefix length and
  // one correction/bonus token suffice even for a four-row verify.
  std::array<int, 2> verify(const float *hidden, const Draft &draft,
                            bool local = false) {
    std::array<int, 2> reply{};
    if (rank == last) {
      auto logits = stage.linear(hidden, draft.count + 1);
      for (int i = 0; i <= draft.count; ++i) {
        const float *row = logits + size_t(i) * vocab;
        int token = int(std::max_element(row, row + vocab) - row);
        if (i == draft.count || token != draft.tokens[i]) {
          reply = {i, token};
          break;
        }
      }
    }
    if (last && !local)
      mpiCheck(MPI_Bcast(reply.data(), 2, MPI_INT, last, comm));
    return reply;
  }
  const float *advance(const int64_t *shifted, const float *hidden, int pos,
                       int rows, int valid, bool local = false) {
    const int bytes = valid * width * (halfEmbed ? 2 : 4);
    void *packed = halfEmbed ? static_cast<void *>(halfEmbeddings.data())
                             : floatEmbeddings.data();
    if (!rank || local) {
      stage.gatherShifted(shifted, valid, packed);
      if (last && !local)
        mpiCheck(MPI_Send(packed, bytes, MPI_BYTE, last, 411, comm));
    }
    const float *result = nullptr;
    if (rank == last) {
      if (last && !local)
        mpiCheck(
            MPI_Recv(packed, bytes, MPI_BYTE, 0, 411, comm, MPI_STATUS_IGNORE));
      result = stage.draftHidden(packed, halfEmbed, hidden, pos, rows, valid) +
               (valid - 1) * width;
    }
    return result;
  }

  Draft propose(const Options &opt, const float *hidden, int nextPos, int limit,
                bool local = false) {
    Draft draft;
    double cumulative = 1.;
    // Drafts beyond the first choice feed tentative embeddings into the
    // predictor. Rewind their KV and scores before replaying target hiddens.
    if (rank == last && limit > 1)
      stage.beginPredictorDraft();
    const int start = nextPos;
    while (draft.count < limit) {
      int decision[2] = {}; // top token and confidence gate, one reply
      if (rank == last) {
        const float *logits = stage.linear(hidden, 1);
        auto top = std::max_element(logits, logits + vocab);
        decision[0] = int(top - logits);
        decision[1] = 1;
        if (opt.mode == Mode::DSpark) {
          double sum = 0.;
          for (int i = 0; i < vocab; ++i)
            sum += std::exp(double(logits[i]) - *top);
          const double probability = 1. / sum;
          cumulative *= probability;
          decision[1] = probability >= opt.minP && cumulative >= opt.tau;
        }
      }
      if (last && !local)
        mpiCheck(MPI_Bcast(decision, 2, MPI_INT, last, comm));
      // Always verify one candidate. Discard a failed deeper candidate.
      if (decision[1] || !draft.count)
        draft.tokens[draft.count++] = decision[0];
      if (!decision[1] || draft.count == limit)
        break;
      int64_t shifted = decision[0];
      hidden = advance(&shifted, hidden, nextPos++, 1, 1, local);
    }
    if (rank == last && limit > 1)
      stage.rewindPredictorDraft(start);
    return draft;
  }
};

inline void generate(const DistributedGenerateOptions &opts, MtpStage &stage,
                     MPI_Comm comm, int rank, int ranks, bool halfEmbed,
                     bool serve, const std::vector<std::string> &prompts,
                     const std::string &ranges, const Options &opt,
                     bool overlap = false) {
  const auto &cfg = stage.configuration();
  const int slots = stage.maxSlots(), chunk = cfg.prefillChunk;
  if (opts.prefillChunk &&
      (opts.prefillChunk < chunk || opts.prefillChunk % chunk))
    throw std::invalid_argument(
        "prefill quantum must align to the native chunk");
  Link link(stage, comm, rank, ranks - 1, halfEmbed,
            opts.wireDtype == WireDtype::F16);
  if (overlap && (ranks != 2 || slots < 2 || slots > int(kMaxBatchStreams)))
    throw std::invalid_argument("MTP overlap requires PP=2 with 2..8 slots");
  std::optional<OverlapLink> wire;
  std::deque<int> pending;
  // Predictor row N-1 uses both backbone row N-1 and the embedding of
  // token N. A matched key of N+1 IDs therefore restores N committed rows.
  std::optional<detail::ResidentPrefix> prefix;
  if (opts.prefixCacheBytes)
    prefix.emplace(opts, stage, comm, rank, true);
  if (overlap)
    wire.emplace(comm, slots, cfg.activationWidth, opt.maxDraft,
                 opts.wireDtype == WireDtype::F16);
  std::optional<std::vector<std::string>> pieces;
  std::vector<Stream> streams(slots);
  std::deque<int> free, ready;
  for (int i = 0; i < slots; ++i)
    free.push_back(i);
  detail::ServeInbox inbox;
  std::thread reader;
  if (serve) {
    std::vector<int> pids(ranks);
    int pid = getpid();
    mpiCheck(MPI_Gather(&pid, 1, MPI_INT, pids.data(), 1, MPI_INT, 0, comm));
    if (!rank) {
      detail::emitServe(
          {{"event", "ready"},
           {"slots", slots},
           {"context", cfg.context},
           {"vocab", opts.vocabPath},
           {"wire", opts.wireDtype == WireDtype::F16 ? "f16" : "f32"},
           {"ranges", ranges},
           {"pids", opts.servePids.empty() ? pids : opts.servePids}});
      reader = std::thread([&] { inbox.read(opts.readServeLine); });
    }
  }
  size_t next = 0, decodesBeforeResume = 0;
  int prefilling = -1;
  std::vector<Json> results(prompts.size());
  std::vector<int64_t> shifted(chunk), ids(chunk), promptIds;
  for (;;) {
    // Slot, prompt rows (0 = verify, -1 = publish turn, -2 = resume), limit.
    int cmd[3] = {-1, 0, 0};
    bool completion = false;
    detail::ResidentPrefix::Match match;
    Json admission;
    int systemEnd = 0;
    if (!rank) {
      while (prefilling < 0 && !free.empty()) {
        if (!serve && next >= prompts.size())
          break;
        std::string request;
        try {
          int value = opts.maxTokens;
          auto mode = opts.tokenLimitMode;
          bool structured = false;
          Json sampling;
          std::string prompt;
          auto arrival = BatchClock::now();
          if (serve) {
            bool finished;
            auto input = inbox.next(ready.empty() && pending.empty(), finished);
            if (!input)
              break;
            const auto &j = input->command;
            arrival = input->arrival;
            request = j.value("req_id", std::string{});
            if (request.empty() || j.at("cmd") != "submit")
              throw std::invalid_argument("invalid submit");
            for (auto &s : streams)
              if (s.request == request)
                throw std::invalid_argument("duplicate active req_id");
            bool newTokens = j.contains("max_new_tokens");
            if (newTokens && j.contains("total_tokens"))
              throw std::invalid_argument("choose one token limit");
            auto number =
                j.value(newTokens ? "max_new_tokens" : "total_tokens", Json(0));
            if (!number.is_number_integer() || number < 0 ||
                number > cfg.context)
              throw std::invalid_argument("invalid token limit");
            value = number.get<int>();
            mode = newTokens ? TokenLimitMode::NewTokens
                             : TokenLimitMode::TotalSequenceLength;
            sampling = samplingFields(j);
            structured = j.contains("chat");
            prompt = structured ? j.at("chat").dump()
                                : j.at("prompt").get<std::string>();
          } else
            prompt = prompts[next++];
          int n =
              encodePrompt(opts, cfg, prompt, promptIds, nullptr, structured);
          int limit =
              resolveGeneratedTokenLimit(value, mode, true, n, cfg.context);
          Json accepted{{"event", "accepted"},
                        {"req_id", request},
                        {"slot", free.front()},
                        {"prompt_tokens", n}};
          if (prefix) {
            promptIds.resize(n);
            match = prefix->find(promptIds);
            if (structured && opts.systemPrefixLength)
              systemEnd = opts.systemPrefixLength(prompt, promptIds, n);
          }
          // Tokenization and prefix-boundary validation can reject a request.
          // Claim its slot only after those operations have succeeded.
          cmd[0] = free.front();
          free.pop_front();
          cmd[1] = n;
          // A negative prefill limit announces a sampling-options broadcast.
          cmd[2] = sampling.is_null() ? limit : -limit;
          auto &s = streams[cmd[0]];
          s = Stream{};
          s.sampling = std::move(sampling);
          s.request = request;
          s.arrival = arrival;
          s.ordinal = serve ? 0 : next - 1;
          if (serve)
            admission = std::move(accepted);
          break;
        } catch (const std::bad_alloc &) {
          throw;
        } catch (const std::exception &e) {
          if (!serve)
            throw;
          detail::emitServe(
              {{"event", "error"}, {"req_id", request}, {"message", e.what()}});
        }
      }
      if (prefilling >= 0 && !decodesBeforeResume && pending.empty()) {
        cmd[0] = prefilling;
        cmd[1] = -2;
      } else if (cmd[0] < 0 && !ready.empty() &&
                 (prefilling < 0 || decodesBeforeResume)) {
        if (prefilling >= 0)
          --decodesBeforeResume;
        cmd[0] = ready.front();
        ready.pop_front();
      } else if (cmd[0] < 0 && !pending.empty()) {
        // Replies follow submission order on rank 1. Every ready slot was
        // launched before this wait, including the other slot's backbone.
        cmd[0] = pending.front();
        pending.pop_front();
        completion = true;
      }
    }
    if (overlap) {
      if (rank)
        wire->receiveControl(cmd);
      else if (!completion)
        wire->sendControl(cmd);
    } else if (ranks > 1)
      mpiCheck(MPI_Bcast(cmd, 3, MPI_INT, 0, comm));
    int slot = cmd[0];
    if (slot < 0)
      break;
    auto &s = streams[slot];
    stage.setActiveSlot(slot);
    // Rank 1 has already replied and may have processed another slot.
    // Rank 0 issues this command only after applying this slot's reply.
    if (cmd[1] == -1) {
      if (!prefix || !rank || !overlap || cmd[2] != s.position)
        throw std::runtime_error("unexpected MTP turn checkpoint");
      prefix->save(slot, s.position, {}, [] {});
      continue;
    }
    bool done = false;
    auto start = completion ? s.sent : BatchClock::now();
    auto emit = [&](int token) {
      bool first = s.generated.empty();
      s.generated.push_back(token);
      if (opt.mode != Mode::Mtp || (prefix && !rank))
        s.history.push_back(token);
      if (first) {
        s.first = BatchClock::now();
        if (!rank)
          s.ttft = detail::batchElapsedUs(s.arrival);
      }
      if (!rank && serve && token >= 0)
        detail::emitServe({{"event", "token"},
                           {"req_id", s.request},
                           {"slot", slot},
                           {"step", s.generated.size() - 1},
                           {"token_id", token},
                           {"is_prefill", first},
                           {"ttft_us", s.ttft},
                           {"step_us", detail::batchElapsedUs(start)}});
      done = token < 0 || int(s.generated.size()) == s.limit ||
             isStopToken(token, cfg.eosId, opts.stopTokenIds) ||
             int(s.generated.size()) == opts.testEosAtStep;
    };
    // Replay the committed rows with target hidden states. Tentative predictor
    // KV at nextPos and beyond is overwritten before any later causal read.
    auto prepareDraft = [&](const float *h, int pos, int rows, int valid,
                            bool final) {
      const bool local = overlap && cmd[1] == 0;
      const int nextPos = pos + valid;
      int limit = final && s.sampling.is_null()
                      ? std::min({opt.maxDraft, cfg.context - nextPos - 1,
                                  s.limit - int(s.generated.size()) - 1})
                      : 0;
      s.draft = {};
      if (limit > 0 && opt.mode != Mode::Mtp) {
        s.draft = lookup(s.history, opt.mode == Mode::DSpark ? 3 : 2, limit);
        if (s.draft.count)
          ++s.lookupSteps;
      }
      if (opt.mode == Mode::Ngram || (!prefix && final && limit <= 0))
        return;
      // Cacheable slots keep predictor state current even on lookup hits or
      // terminal output. A snapshot then needs no deferred hidden rows.
      if (s.draft.count && !prefix) {
        if (!s.deferredRows)
          s.deferredPos = pos;
        s.deferredRows += valid;
        if (!rank || overlap)
          s.deferredIds.insert(s.deferredIds.end(), shifted.begin(),
                               shifted.begin() + valid);
        if (rank == ranks - 1)
          s.deferredHidden.insert(s.deferredHidden.end(), h,
                                  h + size_t(valid) * cfg.activationWidth);
        return;
      }
      for (int offset = 0; offset < s.deferredRows; offset += chunk) {
        int n = std::min(chunk, s.deferredRows - offset);
        link.advance(!rank || local ? s.deferredIds.data() + offset : nullptr,
                     rank == ranks - 1
                         ? s.deferredHidden.data() +
                               size_t(offset) * cfg.activationWidth
                         : nullptr,
                     s.deferredPos + offset, n <= 4 ? n : chunk, n, local);
      }
      s.deferredIds.clear();
      s.deferredHidden.clear();
      s.deferredRows = 0;
      const float *lastHidden =
          link.advance(shifted.data(), h, pos, rows, valid, local);
      if (final && limit > 0 && !s.draft.count) {
        s.draft = link.propose(opt, lastHidden, nextPos, limit, local);
        ++s.predictorWidths[s.draft.count - 1];
      }
    };
    if (cmd[1]) {
      if (cmd[1] > 0) {
        if (rank)
          s = Stream{};
        if (cmd[2] < 0)
          s.selection = detail::startSelection(opts, cfg, comm, rank, ranks - 1,
                                               s.sampling, pieces);
        s.prompt = s.position = cmd[1];
        s.limit = std::abs(cmd[2]);
        s.systemEnd = systemEnd;
        if (prefix)
          s.prefillPosition =
              prefix->restore(slot, s.prompt, match, s.systemEnd);
        else
          stage.clearSlot(slot);
        if (!admission.is_null()) {
          if (prefix)
            admission["cached_tokens"] = s.prefillPosition;
          detail::emitServe(std::move(admission));
        }
        if (opt.mode != Mode::Mtp || (prefix && !rank)) {
          s.history.resize(s.prompt);
          if (!rank)
            std::copy_n(promptIds.begin(), s.prompt, s.history.begin());
          if (ranks > 1 && opt.mode != Mode::Mtp)
            mpiCheck(
                MPI_Bcast(s.history.data(), s.prompt, MPI_INT64_T, 0, comm));
        }
      } else if (cmd[1] != -2 || s.prefillPosition >= s.prompt) {
        throw std::runtime_error("unexpected MTP prefill continuation");
      }
      const int begin = s.prefillPosition;
      const int stop = begin + (opts.prefillChunk ? std::min(opts.prefillChunk,
                                                             s.prompt - begin)
                                                  : s.prompt - begin);
      const int frameRows =
          prefix && !opts.prefixCacheNativePrefill ? 1 : chunk;
      for (int pos = begin; pos < stop; pos = s.prefillPosition) {
        int valid = std::min(frameRows, s.prompt - pos);
        s.prefillPosition = pos + valid;
        bool final = s.prefillPosition == s.prompt;
        if (!rank)
          for (int i = 0; i < frameRows; ++i)
            ids[i] = promptIds[pos + std::min(i, valid - 1)];
        auto h = link.backbone(ids.data(), pos, frameRows, valid);
        int token = 0;
        if (final) {
          if (!s.sampling.is_null()) {
            if (rank == ranks - 1)
              token = s.selection->select(
                  stage.linear(h + (valid - 1) * cfg.activationWidth, 1),
                  cfg.vocabSize);
            if (ranks > 1)
              mpiCheck(MPI_Bcast(&token, 1, MPI_INT, ranks - 1, comm));
          } else
            link.greedy(rank == ranks - 1
                            ? h + (valid - 1) * cfg.activationWidth
                            : nullptr,
                        1, &token);
          emit(token);
        }
        if ((done && token < 0) || (!prefix && (done || s.limit == 1)))
          continue;
        if (!rank || (overlap && opt.mode != Mode::Mtp)) {
          const auto &prompt = !rank ? promptIds : s.history;
          for (int i = 0; i < valid; ++i)
            shifted[i] =
                (final && i == valid - 1) ? token : prompt[pos + i + 1];
        }
        prepareDraft(h, pos, frameRows, valid, final && !done);
        const int end = pos + valid;
        if (prefix &&
            (opts.prefixCacheNativePrefill
                 ? valid == chunk
                 : end == s.systemEnd || end == s.prompt - 1 || final))
          prefix->save(slot, end, s.history, [] {});
      }
      if (!rank && serve && opts.prefillChunk && opts.traceScheduler)
        detail::tracePrefill(s.request, slot, begin, s.prefillPosition,
                             s.prompt);
      if (s.prefillPosition < s.prompt) {
        if (!rank) {
          prefilling = slot;
          decodesBeforeResume = ready.size();
        }
        continue;
      }
      if (!rank)
        prefilling = -1;
    } else {
      const int k = s.draft.count, rows = k + 1;
      const float *h = nullptr;
      VerifyReply reply{};
      if (completion) {
        reply = wire->complete(slot);
        if (reply.slot != slot || reply.position != s.position ||
            reply.committed < 1 || reply.committed > rows ||
            reply.accepted < 0 || reply.accepted > k ||
            (reply.accepted != reply.committed - 1 &&
             reply.accepted != reply.committed) ||
            reply.draft.count < 0 || reply.draft.count > opt.maxDraft)
          throw std::runtime_error("unexpected MTP verification reply");
      } else {
        if (!rank) {
          ids[0] = s.generated.back();
          std::copy_n(s.draft.tokens.begin(), k, ids.begin() + 1);
        }
        if (overlap) {
          if (!rank) {
            s.sent = start;
            h = stage.backbone(ids.data(), s.position, rows, rows);
            wire->sendActivation(slot, h, rows);
            pending.push_back(slot);
            continue;
          }
          h = stage.backbone(wire->receiveActivation(slot, rows), s.position,
                             rows, rows);
        } else
          h = link.backbone(ids.data(), s.position, rows, rows);
        std::array<int, 2> decision{};
        if (s.sampling.is_null())
          decision = link.verify(h, s.draft, overlap);
        else {
          if (rank == ranks - 1)
            decision[1] =
                s.selection->select(stage.linear(h, 1), cfg.vocabSize);
          if (!overlap && ranks > 1)
            mpiCheck(MPI_Bcast(&decision[1], 1, MPI_INT, ranks - 1, comm));
        }
        const auto [prefix, correction] = decision;
        reply.slot = slot;
        reply.position = s.position;
        reply.accepted = prefix;
        reply.committed = prefix + 1;
        std::copy_n(s.draft.tokens.begin(), prefix, reply.emitted.begin());
        reply.emitted[prefix] = correction;
      }

      ++s.steps;
      s.proposed += k;
      if (k)
        ++s.chosen[k - 1];
      for (int i = 0; i < k; ++i)
        ++s.offered[i];
      for (int i = 0; i < reply.committed; ++i) {
        shifted[i] = reply.emitted[i];
        emit(reply.emitted[i]);
        if (done) {
          reply.committed = i + 1;
          reply.accepted = std::min(reply.accepted, reply.committed);
          break;
        }
      }
      s.accepted += reply.accepted;
      for (int i = 0; i < reply.accepted; ++i)
        ++s.matched[i];
      if (k)
        ++s.prefixes[reply.accepted];
      stage.commitPrefix(s.position, reply.committed, rows);
      if (!done && completion) {
        s.draft = reply.draft;
        s.lookupSteps += reply.usedLookup;
        if (s.draft.count && !reply.usedLookup)
          ++s.predictorWidths[s.draft.count - 1];
      } else if (!completion && s.generated.back() >= 0 && (!done || prefix)) {
        const int lookups = s.lookupSteps;
        prepareDraft(h, s.position, reply.committed, reply.committed, !done);
        reply.draft = s.draft;
        reply.usedLookup = s.lookupSteps - lookups;
      }
      s.position += reply.committed;
      if (overlap && rank)
        wire->sendReply(reply);
    }
    if (done && s.generated.back() >= 0 && prefix &&
        !opts.prefixCacheNativePrefill && !cmd[1] && (!overlap || completion)) {
      if (overlap) {
        const int checkpoint[3] = {slot, -1, s.position};
        wire->sendControl(checkpoint);
      }
      prefix->save(slot, s.position, s.history, [] {});
    }
    if (overlap && rank && !done)
      wire->expectActivation(slot, s.draft.count + 1);
    if (!rank && done) {
      auto j = s.stats();
      if (serve && s.generated.back() < 0)
        detail::emitServe(
            {{"event", "error"},
             {"req_id", s.request},
             {"message", "no valid JSON continuation in the vocabulary"}});
      else if (serve) {
        int tokens = int(s.generated.size()) - 1;
        auto us = detail::batchElapsedUs(s.first);
        bool eos =
            isStopToken(s.generated.back(), cfg.eosId, opts.stopTokenIds) ||
            int(s.generated.size()) == opts.testEosAtStep;
        j.update(Json{{"event", "done"},
                      {"req_id", s.request},
                      {"slot", slot},
                      {"reason", eos ? "eos" : "length"},
                      {"decode_steps", tokens},
                      {"decode_us", us},
                      {"decode_tok_s", us ? tokens * 1e6 / us : 0}});
        detail::emitServe(j);
      } else {
        j["token_ids"] = s.generated;
        j["prompt_tokens"] = s.prompt;
        results[s.ordinal] = j;
      }
      s.request.clear();
      free.push_front(slot);
    } else if (!rank)
      ready.push_back(slot);
  }
  if (wire)
    wire->drain();
  if (reader.joinable())
    reader.join();
  if (!rank && !serve)
    std::cout << (results.size() == 1 ? results.front()
                                      : Json{{"streams", results}})
                     .dump()
              << std::endl;
}
} // namespace mtp
} // namespace buddy::runtime::pipeline
