#pragma once

#include "ResidentPrefix.h"
#include "route_b/ServeSampling.h"

#include <condition_variable>
#include <mutex>
#include <nlohmann/json.hpp>
#include <thread>
#include <unistd.h>

namespace buddy::runtime::pipeline {
namespace detail {
using ServeJson = nlohmann::json;

struct ServeInput {
  ServeJson command;
  BatchClock::time_point arrival;
};

class ServeInbox {
  std::mutex mutex;
  std::condition_variable changed;
  std::deque<ServeInput> pending;
  std::exception_ptr failure;
  bool closed = false;

public:
  void read(const std::function<bool(std::string &)> &receive) {
    try {
      for (std::string line;
           receive ? receive(line) : bool(std::getline(std::cin, line));) {
        auto arrival = BatchClock::now();
        auto command = ServeJson::parse(line, nullptr, false);
        if (command.is_object() && command.contains("cmd") &&
            command["cmd"] == "shutdown")
          break;
        {
          std::lock_guard<std::mutex> guard(mutex);
          pending.push_back({std::move(command), arrival});
        }
        changed.notify_one();
      }
    } catch (...) {
      std::lock_guard<std::mutex> guard(mutex);
      failure = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> guard(mutex);
      closed = true;
    }
    changed.notify_one();
  }

  std::optional<ServeInput> next(bool wait, bool &finished) {
    std::unique_lock<std::mutex> guard(mutex);
    if (wait)
      changed.wait(guard, [&] { return closed || !pending.empty(); });
    if (failure)
      std::rethrow_exception(failure);
    finished = closed && pending.empty();
    if (pending.empty())
      return std::nullopt;
    auto input = std::move(pending.front());
    pending.pop_front();
    return input;
  }
};

// Rank zero retains the input IDs while all ranks advance the same frame
// cursor. Only one prompt occupies the prefill lane at a time.
struct ResidentPrefill {
  std::vector<int64_t> tokens, padded;
  int frame = 0, next = 0, systemEnd = 0;
};

// Admission runs on rank zero. Synchronize only sampling fields after the
// prefill control frame has reached each rank, before any logits are used.
inline std::unique_ptr<ServeSampling>
startSelection(const DistributedGenerateOptions &opts, const StageConfig &cfg,
               MPI_Comm comm, int rank, int last, ServeJson &fields,
               std::optional<std::vector<std::string>> &pieces) {
  if (last) {
    std::string data;
    if (!rank)
      data = fields.dump();
    int length = data.size();
    mpiCheck(MPI_Bcast(&length, 1, MPI_INT, 0, comm));
    data.resize(length);
    mpiCheck(MPI_Bcast(data.data(), length, MPI_CHAR, 0, comm));
    if (rank)
      fields = ServeJson::parse(data);
  }
  if (rank != last)
    return nullptr;
  bool json = fields.value("json_object", false);
  if (json && !pieces)
    pieces = loadServePieces(opts.vocabPath, cfg.vocabSize);
  return std::make_unique<ServeSampling>(fields, json ? &*pieces : nullptr,
                                         cfg.eosId, opts.stopTokenIds);
}

struct ResidentStream {
  ServeJson sampling;
  std::unique_ptr<ServeSampling> selection;
  std::optional<ResidentPrefill> prefill;
  BatchStream batch;
  std::string request;
  std::vector<int64_t>
      history; // consumed prompt plus emitted IDs, on rank zero
  int step = 0;
  BatchClock::time_point arrival, firstToken, sent;
  int64_t ttft = 0;
};

inline void emitServe(ServeJson event) {
  event["ts_us"] = std::chrono::duration_cast<std::chrono::microseconds>(
                       BatchClock::now().time_since_epoch())
                       .count();
  std::cout << event.dump() << '\n' << std::flush;
  if (!std::cout)
    throw std::runtime_error("cannot write serve event");
}

inline void validateReply(const StageConfig &config,
                          const BatchCtrlReply &reply, size_t slots) {
  if (reply.slot < 0 || size_t(reply.slot) >= slots ||
      (reply.token < 0 && !(reply.token == -1 && reply.stop)) ||
      reply.token >= config.vocabSize || (reply.stop != 0 && reply.stop != 1) ||
      reply.reserved)
    throw std::runtime_error("unexpected resident control reply");
}

inline void tracePrefill(const std::string &request, int slot, int begin,
                         int end, int prompt) {
  emitServe({{"event", "prefill_chunk"},
             {"req_id", request},
             {"slot", slot},
             {"begin", begin},
             {"end", end},
             {"prompt_tokens", prompt}});
}

// A quantum ends only between complete native frames. A prefix cache in
// canonical row mode deliberately keeps its one-row recurrence on both cold
// and warm paths. Resume never clears or re-restores a partially filled slot.
template <typename WireElement>
std::optional<BatchCtrlReply> residentPrefillSlice(
    const DistributedGenerateOptions &opts, Stage &stage,
    BatchLink<WireElement> &link, ResidentStream &owner, int slot, int rank,
    int last, int slots, ResidentPrefix *prefix, bool starting,
    ResidentPrefix::Match match, int announcedFrames, ServeJson *accepted,
    MPI_Comm comm, std::optional<std::vector<std::string>> &pieces) {
  const auto &config = stage.configuration();
  auto &stream = owner.batch;
  auto &cursor = *owner.prefill;
  const bool canonical = prefix && !opts.prefixCacheNativePrefill;
  const PromptFramePlan plan(
      stream.promptRows, config.prefillChunk, config.context,
      resolveWireSpec(config.dtype, opts.wireDtype).version,
      opts.appendOnlyPrefill);
  if (starting) {
    const int frames = canonical ? 1 : plan.size();
    if (rank && announcedFrames != frames)
      throw std::runtime_error("unexpected resident prefill chunk count");
    link.drain();
    bool sampled = !owner.sampling.is_null();
    link.sendControl(sampled ? BatchActKind::SampledPrefillStart
                             : BatchActKind::PrefillStart,
                     slot, stream.promptRows, stream.limit, frames);
    owner.selection = sampled ? startSelection(opts, config, comm, rank, last,
                                               owner.sampling, pieces)
                              : nullptr;
    if (owner.selection)
      stream.selection = [selector = owner.selection.get()](const float *row,
                                                            int size) {
        return selector->select(row, size);
      };
    if (prefix) {
      cursor.next =
          prefix->restore(slot, stream.promptRows, match, cursor.systemEnd);
      if (!canonical && cursor.next % config.prefillChunk)
        throw std::logic_error("native prefill requires an aligned checkpoint");
      cursor.frame = cursor.next / config.prefillChunk;
    } else {
      stage.clearSlot(slot);
    }
    if (accepted) {
      if (prefix)
        (*accepted)["cached_tokens"] = cursor.next;
      emitServe(std::move(*accepted));
    }
    if (!rank && !canonical)
      cursor.padded.resize(config.prefillChunk);
    if (rank == last) {
      if (!opts.logitsDumpPath.empty() && opts.logitsDumpPath != "-") {
        stream.prefill.raw.open(opts.logitsDumpPath + ".slot" +
                                    std::to_string(slot),
                                std::ios::binary | std::ios::app);
        if (!stream.prefill.raw)
          throw std::runtime_error("cannot append resident logits");
      }
      stream.prefill.sampler.emplace(opts.samplerConfig);
      stream.generated.reserve(std::min(stream.limit, 4096));
    }
  } else {
    link.sendControl(BatchActKind::PrefillResume, slot, cursor.next, 0, 0);
  }

  stage.setActiveSlot(slot);
  const int begin = cursor.next;
  const void *sampledRow = nullptr;
  bool final = false;
  do {
    if (canonical) {
      const int pos = cursor.next++;
      final = cursor.next == stream.promptRows;
      sampledRow = residentPrefixRow(stage, link, slot, pos, rank, last, slots,
                                     rank ? 0 : cursor.tokens[pos], final);
      if (final || cursor.next == cursor.systemEnd)
        prefix->save(slot, cursor.next, cursor.tokens, [] {});
    } else {
      const auto frame = plan[cursor.frame++];
      void *input;
      if (!rank) {
        for (int row = 0; row < frame.header.rows; ++row) {
          const int pos = frame.prefill ? std::min(frame.header.pos + row,
                                                   plan.prefillTokens() - 1)
                                        : frame.header.pos;
          cursor.padded[row] = cursor.tokens[pos];
        }
        input = cursor.padded.data();
      } else {
        const auto incoming = link.receiveActivation(slots);
        if (incoming.kind != BatchActKind::PrefillChunk ||
            incoming.slot != slot || incoming.pos != frame.header.pos ||
            incoming.rows != frame.header.rows)
          throw std::runtime_error("unexpected resident prefill frame");
        input = link.activationData(incoming.rows);
      }
      const auto *output =
          runPromptFrame(stage, input, frame, opts.appendOnlyPrefill);
      if (rank < last)
        link.sendActivation(slot, frame.header.pos, output, frame.header.rows,
                            BatchActKind::PrefillChunk);
      else if (frame.needLogits)
        sampledRow = output;
      const int end = frame.header.pos + frame.validRows;
      if (prefix && frame.validRows == config.prefillChunk)
        prefix->save(slot, end, cursor.tokens, [] {});
      cursor.next = std::min(end, stream.promptRows);
      final = frame.needLogits;
    }
  } while (!final &&
           (!opts.prefillChunk || cursor.next - begin < opts.prefillChunk));

  if (!rank && opts.prefillChunk && opts.traceScheduler)
    tracePrefill(owner.request, slot, begin, cursor.next, stream.promptRows);
  if (!final)
    return std::nullopt;

  owner.prefill.reset();
  if (rank == last) {
    const auto reply = sampleBatchToken(opts, config, slot, stream, sampledRow);
    stream.done = reply.stop;
    if (rank)
      link.sendReply(reply);
    return reply;
  }
  if (!rank)
    return link.receiveReply();
  return std::nullopt;
}

// Pack one activation per independent sequence. Each rank owns the position
// for each slot, so only the ordered slot IDs need to travel with the group.
template <typename WireElement>
std::array<BatchCtrlReply, 4>
residentDecodeGroup(const DistributedGenerateOptions &opts, Stage &stage,
                    MPI_Comm comm, BatchLink<WireElement> &link,
                    std::vector<ResidentStream> &streams, int rank, int last,
                    int firstSlot, int rows, std::array<int, 4> slotIds) {
  if (rows < 2 || rows > opts.decodeBatch || rows > 4)
    throw std::runtime_error("invalid resident decode group width");
  link.sendControl(BatchActKind::DecodeGroup, firstSlot, 0, 0, rows);
  mpiCheck(MPI_Bcast(slotIds.data(), rows, MPI_INT, 0, comm));
  std::array<int, 4> positions{};
  std::array<int64_t, 4> tokens{};
  for (int i = 0; i < rows; ++i) {
    const int slot = slotIds[i];
    if (slot < 0 || size_t(slot) >= streams.size() ||
        (i == 0 && slot != firstSlot) ||
        std::find(slotIds.begin(), slotIds.begin() + i, slot) !=
            slotIds.begin() + i)
      throw std::runtime_error("invalid resident decode group slot");
    auto &owner = streams[slot];
    auto &stream = owner.batch;
    if (!stream.promptRows || owner.prefill || stream.done ||
        stream.pos >= stage.configuration().context)
      throw std::runtime_error("unexpected resident decode group position");
    positions[i] = stream.pos;
    tokens[i] = stream.token;
  }
  void *input = tokens.data();
  if (rank) {
    const auto frame = link.receiveActivation(streams.size());
    if (frame.kind != BatchActKind::DecodeRows || frame.slot != firstSlot ||
        frame.pos != positions[0] || frame.rows != rows)
      throw std::runtime_error("unexpected packed decode activation");
    input = link.activationData(rows);
  }
  if (!rank && opts.traceScheduler)
    emitServe(
        {{"event", "decode_batch"},
         {"slots", std::vector<int>(slotIds.begin(), slotIds.begin() + rows)},
         {"positions",
          std::vector<int>(positions.begin(), positions.begin() + rows)}});
  const auto &cfg = stage.configuration();
  const auto *output = static_cast<const float *>(
      stage.decodeBatch(input, slotIds.data(), positions.data(), rows));
  std::array<BatchCtrlReply, 4> replies{};
  if (rank != last)
    link.sendActivation(firstSlot, positions[0], output, rows,
                        BatchActKind::DecodeRows);
  for (int i = 0; i < rows; ++i) {
    auto &stream = streams[slotIds[i]].batch;
    if (rank == last) {
      replies[i] = sampleBatchToken(opts, cfg, slotIds[i], stream,
                                    output + size_t(i) * cfg.vocabSize);
      stream.done = replies[i].stop;
      if (rank)
        link.sendReply(replies[i]);
    }
    if (rank)
      ++stream.pos;
  }
  return replies;
}

template <typename WireElement>
void runResident(const DistributedGenerateOptions &opts, Stage &stage,
                 MPI_Comm comm, int rank, int ranks, int slots,
                 const std::string &ranges) {
  const auto &config = stage.configuration();
  const int last = ranks - 1;
  if (rank == last && !opts.logitsDumpPath.empty() &&
      opts.logitsDumpPath != "-")
    for (int slot = 0; slot < slots; ++slot)
      if (!std::ofstream(opts.logitsDumpPath + ".slot" + std::to_string(slot),
                         std::ios::binary))
        throw std::runtime_error("cannot initialize resident logits dump");
  std::optional<std::vector<std::string>> pieces;
  std::vector<ResidentStream> streams(slots);
  BatchLink<WireElement> link(config.activationWidth, slots, comm, rank, last,
                              std::max(config.prefillChunk, opts.decodeBatch));
  std::optional<ResidentPrefix> prefix;
  if (opts.prefixCacheBytes)
    prefix.emplace(opts, stage, comm, rank);
  ServeInbox inbox;
  std::thread reader;
  try {
    std::optional<buddy::Text<size_t, 2>> tokenizer;
    if (rank == 0 && !opts.chatEncode) {
      tokenizer.emplace("");
      tokenizer->loadVocab(opts.vocabPath);
    }
    // The ready event follows all model, KV and wire-buffer allocations.
    std::vector<int> pids(rank == 0 ? ranks : 0);
    const int pid = getpid();
    mpiCheck(MPI_Gather(&pid, 1, MPI_INT, pids.data(), 1, MPI_INT, 0, comm));
    if (rank != 0) {
      for (;;) {
        const auto frame = link.receiveActivation(slots);
        if (frame.kind == BatchActKind::Shutdown)
          break;
        auto &owner = streams[frame.slot];
        auto &stream = owner.batch;
        if (frame.kind == BatchActKind::PrefillStart ||
            frame.kind == BatchActKind::SampledPrefillStart) {
          owner.sampling = frame.kind == BatchActKind::SampledPrefillStart
                               ? ServeJson::object()
                               : ServeJson(nullptr);
          if (frame.pos < 1 || frame.pos > config.context || frame.limit < 1 ||
              frame.limit > config.context - frame.pos + 1 || frame.rows < 1)
            throw std::runtime_error("invalid resident prefill start");
          if (owner.prefill)
            throw std::runtime_error("resident slot already prefilling");
          owner.prefill.emplace();
          stream = BatchStream{};
          stream.pos = stream.promptRows = frame.pos;
          stream.limit = frame.limit;
          residentPrefillSlice(opts, stage, link, owner, frame.slot, rank, last,
                               slots, prefix ? &*prefix : nullptr, true, {},
                               frame.rows, nullptr, comm, pieces);
          continue;
        }
        if (frame.kind == BatchActKind::PrefillResume) {
          if (!owner.prefill || frame.pos != owner.prefill->next ||
              frame.rows || frame.limit)
            throw std::runtime_error("unexpected resident prefill resume");
          residentPrefillSlice(opts, stage, link, owner, frame.slot, rank, last,
                               slots, prefix ? &*prefix : nullptr, false, {}, 0,
                               nullptr, comm, pieces);
          continue;
        }
        if (frame.kind == BatchActKind::DecodeGroup) {
          if (frame.pos || frame.limit)
            throw std::runtime_error("invalid resident decode group header");
          residentDecodeGroup(opts, stage, comm, link, streams, rank, last,
                              frame.slot, frame.rows, {});
          continue;
        }

        if (frame.kind == BatchActKind::CheckpointTurn) {
          if (!prefix || frame.pos < 1 || frame.pos > config.context ||
              (frame.rows != 0 && frame.rows != 1) || frame.limit)
            throw std::runtime_error("invalid turn checkpoint frame");
          checkpointTurn(*prefix, stage, link, frame.slot, frame.pos,
                         frame.rows, {}, rank, last, slots);
          continue;
        }
        if (frame.kind != BatchActKind::Decode || owner.prefill ||
            stream.promptRows == 0 || stream.done || frame.pos != stream.pos ||
            stream.pos >= config.context)
          throw std::runtime_error("unexpected resident decode position");
        const auto *output = decodeBatchSlot(opts, stage, rank, frame.slot,
                                             stream, link.activationData());
        if (rank == last) {
          const auto reply =
              sampleBatchToken(opts, config, frame.slot, stream, output);
          stream.done = reply.stop;
          link.sendReply(reply);
        } else {
          link.sendActivation(frame.slot, stream.pos, output);
        }
        ++stream.pos;
      }
      link.drainAndShutdown();
      return;
    }

    emitServe({{"event", "ready"},
               {"slots", slots},
               {"context", config.context},
               {"vocab", opts.vocabPath},
               {"wire", opts.wireDtype == WireDtype::F16 ? "f16" : "f32"},
               {"ranges", ranges},
               {"pids", opts.servePids.empty() ? pids : opts.servePids}});
    reader = std::thread([&] { inbox.read(opts.readServeLine); });

    std::deque<int> free, ready;
    for (int slot = 0; slot < slots; ++slot)
      free.push_back(slot);
    int inFlight = 0;
    auto complete = [&](const BatchCtrlReply &reply, bool prefill) {
      validateReply(config, reply, streams.size());
      auto &stream = streams[reply.slot];
      if (stream.request.empty() || stream.batch.inFlight == prefill)
        throw std::runtime_error("unexpected resident reply slot");
      if (prefill) {
        stream.firstToken = BatchClock::now();
        stream.ttft = batchElapsedUs(stream.arrival);
      } else {
        --inFlight;
        ++stream.batch.pos;
        stream.batch.inFlight = false;
      }
      if (reply.token < 0) {
        emitServe(
            {{"event", "error"},
             {"req_id", stream.request},
             {"message", "no valid JSON continuation in the vocabulary"}});
        stream = ResidentStream{};
        free.push_front(reply.slot);
        return;
      }
      stream.batch.token = reply.token;
      if (prefix && !opts.prefixCacheNativePrefill)
        stream.history.push_back(reply.token);
      const int step = stream.step++;
      emitServe({{"event", "token"},
                 {"req_id", stream.request},
                 {"slot", reply.slot},
                 {"token_id", reply.token},
                 {"step", step},
                 {"is_prefill", prefill},
                 {"ttft_us", stream.ttft},
                 {"step_us", batchElapsedUs(stream.sent)}});
      if (reply.stop) {
        const auto time = step ? batchElapsedUs(stream.firstToken) : 0;
        const bool eos =
            isStopToken(reply.token, config.eosId, opts.stopTokenIds) ||
            (opts.testEosAtStep > 0 && step + 1 == opts.testEosAtStep);
        if (prefix && !opts.prefixCacheNativePrefill) {
          // Sampling emits one token ahead of the live KV/GDN cursor.
          const bool consumeLast = stream.batch.pos < config.context;
          const int position = stream.batch.pos + int(consumeLast);
          if (position > stream.batch.promptRows)
            checkpointTurn(*prefix, stage, link, reply.slot, position,
                           consumeLast, stream.history, rank, last, slots);
        }
        emitServe({{"event", "done"},
                   {"req_id", stream.request},
                   {"slot", reply.slot},
                   {"reason", eos ? "eos" : "length"},
                   {"decode_steps", step},
                   {"decode_us", time},
                   {"decode_tok_s", time ? 1e6 * step / time : 0.0}});
        stream = ResidentStream{};
        free.push_front(reply.slot);
      } else {
        ready.push_back(reply.slot);
      }
    };
    auto receive = [&] { complete(link.receiveReply(), false); };

    int prefillSlot = -1;
    size_t decodesBeforeResume = 0;
    auto advancePrefill = [&](int slot, bool starting,
                              ResidentPrefix::Match match = {},
                              ServeJson *accepted = nullptr) {
      auto &owner = streams[slot];
      const auto reply =
          residentPrefillSlice(opts, stage, link, owner, slot, rank, last,
                               slots, prefix ? &*prefix : nullptr, starting,
                               match, 0, accepted, comm, pieces);
      if (reply) {
        if (reply->slot != slot)
          throw std::runtime_error("unexpected resident prefill reply slot");
        prefillSlot = -1;
        complete(*reply, true);
      } else {
        prefillSlot = slot;
        decodesBeforeResume = ready.size();
      }
    };
    auto admit = [&](const ServeInput &input) {
      const auto &command = input.command;
      std::string request;
      ServeJson sampling;
      std::vector<int64_t> tokens;
      int rows, limit, systemEnd = 0;
      try {
        if (!command.is_object())
          throw std::invalid_argument("expected a JSON command object");
        request = command.value("req_id", std::string{});
        if (command.value("cmd", std::string{}) != "submit" || request.empty())
          throw std::invalid_argument(
              "expected submit with a non-empty req_id");
        for (const auto &stream : streams)
          if (stream.request == request)
            throw std::invalid_argument("duplicate active req_id");
        const bool newTokens = command.contains("max_new_tokens");
        if (newTokens && command.contains("total_tokens"))
          throw std::invalid_argument("choose one token limit");
        const auto field = newTokens ? "max_new_tokens" : "total_tokens";
        const auto value = command.value(field, ServeJson(0));
        if (!value.is_number_integer() || value < 0 || value > config.context)
          throw std::invalid_argument("invalid token limit");
        sampling = samplingFields(command);
        const bool structured = command.contains("chat");
        if (structured && !opts.chatEncode)
          throw std::invalid_argument("bundle does not support chat");
        const auto prompt = structured
                                ? command.at("chat").dump()
                                : command.at("prompt").get<std::string>();
        rows = encodePrompt(opts, config, prompt, tokens,
                            tokenizer ? &*tokenizer : nullptr, structured);
        if (prefix) {
          tokens.resize(rows);
          if (structured && opts.hybridPrefixCache && opts.systemPrefixLength)
            systemEnd = opts.systemPrefixLength(prompt, tokens, rows);
        }
        limit = resolveGeneratedTokenLimit(
            value.get<int>(),
            newTokens ? TokenLimitMode::NewTokens
                      : TokenLimitMode::TotalSequenceLength,
            true, rows, config.context);
      } catch (const std::bad_alloc &) {
        throw;
      } catch (const std::exception &e) {
        emitServe(
            {{"event", "error"}, {"req_id", request}, {"message", e.what()}});
        return;
      }
      const int slot = free.front();
      free.pop_front();
      auto &stream = streams[slot];
      stream.sampling = std::move(sampling);
      stream.request = std::move(request);
      stream.batch.promptRows = stream.batch.pos = rows;
      stream.batch.limit = limit;
      stream.arrival = input.arrival;
      ServeJson accepted{{"event", "accepted"},
                         {"req_id", stream.request},
                         {"slot", slot},
                         {"prompt_tokens", rows}};
      ResidentPrefix::Match match;
      if (prefix) {
        match = prefix->find(tokens);
        if (!opts.prefixCacheNativePrefill)
          stream.history = tokens;
      }
      stream.sent = BatchClock::now();
      auto &cursor = stream.prefill.emplace();
      cursor.tokens = std::move(tokens);
      cursor.systemEnd = systemEnd;
      advancePrefill(slot, true, match, &accepted);
    };

    for (;;) {
      while (inFlight && link.replyAvailable())
        receive();
      if (prefillSlot >= 0 && !decodesBeforeResume) {
        // The token events for this quantum must reach the client before
        // launching the next prompt slice, including across a PP boundary.
        while (inFlight)
          receive();
        advancePrefill(prefillSlot, false);
        continue;
      }
      if (prefillSlot < 0 && !free.empty()) {
        const bool idle = ready.empty() && inFlight == 0;
        bool finished;
        if (auto input = inbox.next(idle, finished)) {
          // Stop issuing Decode frames at admission. All existing replies
          // are consumed before any rank enters the new prefill sequence.
          while (inFlight)
            receive();
          admit(*input);
          continue;
        }
        if (idle && finished)
          break;
      }

      if (ready.empty()) {
        if (!inFlight)
          throw std::logic_error("resident slots have no work");
        receive();
        continue;
      }
      if (opts.decodeBatch > 1 && inFlight &&
          ready.size() < size_t(opts.decodeBatch)) {
        receive();
        continue;
      }
      size_t width = std::min(ready.size(), size_t(opts.decodeBatch));
      if (prefillSlot >= 0) {
        width = std::min(width, decodesBeforeResume);
        decodesBeforeResume -= width;
      }
      std::array<int, 4> slotIds{};
      for (size_t row = 0; row < width; ++row) {
        slotIds[row] = ready.front();
        ready.pop_front();
        auto &owner = streams[slotIds[row]];
        owner.sent = BatchClock::now();
        owner.batch.inFlight = true;
        ++inFlight;
      }
      const int slot = slotIds[0];
      if (width > 1) {
        auto replies =
            residentDecodeGroup(opts, stage, comm, link, streams, rank, last,
                                slot, int(width), slotIds);
        if (ranks == 1)
          for (size_t row = 0; row < width; ++row)
            complete(replies[row], false);
      } else {
        auto &stream = streams[slot].batch;
        const auto *output =
            decodeBatchSlot(opts, stage, rank, slot, stream, &stream.token);
        if (ranks == 1)
          complete(sampleBatchToken(opts, config, slot, stream, output), false);
        else
          link.sendActivation(slot, stream.pos, output);
      }
    }
    reader.join();
    link.drainAndShutdown();
  } catch (const std::exception &e) {
    abortBatch(comm, rank, "resident serve", e.what());
  } catch (...) {
    abortBatch(comm, rank, "resident serve", "unknown exception");
  }
}
} // namespace detail

inline void generateResident(const DistributedGenerateOptions &opts,
                             Stage &stage, MPI_Comm comm, int rank, int ranks,
                             int slots, const std::string &ranges) {
  const auto &config = stage.configuration();
  if (slots < 1 || slots > stage.maxSlots() ||
      config.dtype != ActivationType::F32 || config.prefillChunk < 1)
    throw std::invalid_argument(
        "serve requires a chunked f32 stage with KV slots");
  if (opts.decodeBatch != 1 && opts.decodeBatch != 2 && opts.decodeBatch != 4)
    throw std::invalid_argument("invalid resident decode batch");
  if (opts.prefillChunk && (opts.prefillChunk < config.prefillChunk ||
                            opts.prefillChunk % config.prefillChunk))
    throw std::invalid_argument(
        "prefill quantum must align to the native chunk");
  if (ranks > 1 && opts.wireDtype == WireDtype::F16)
    detail::runResident<uint16_t>(opts, stage, comm, rank, ranks, slots,
                                  ranges);
  else
    detail::runResident<float>(opts, stage, comm, rank, ranks, slots, ranges);
}
} // namespace buddy::runtime::pipeline
