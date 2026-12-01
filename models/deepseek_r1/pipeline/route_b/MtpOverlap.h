// Asynchronous verify transport for two PP ranks. Prefill continues to use the
// synchronous path. Each slot owns its buffers until the corresponding request
// completes; the backbone itself reuses its output storage across calls.
#pragma once

#include "../DistributedGenerate.h"
#include <algorithm>
#include <array>
#include <vector>

namespace buddy::runtime::pipeline::mtp {

struct Draft {
  std::array<int, 3> tokens{};
  int count = 0;
};

struct VerifyReply {
  int slot = -1, position = 0, accepted = 0, committed = 0;
  std::array<int, 4> emitted{};
  Draft draft{};
  int usedLookup = 0;
};

class OverlapLink {
  static constexpr int commandTag = 412, replyTag = 413, activationTag = 414;
  struct Lane {
    std::array<int, 3> command{};
    VerifyReply reply;
    MPI_Request commandRequest = MPI_REQUEST_NULL;
    MPI_Request activationRequest = MPI_REQUEST_NULL;
    MPI_Request replyRequest = MPI_REQUEST_NULL;
    std::vector<float> activation;
    std::vector<uint16_t> half;
  };
  MPI_Comm comm;
  const bool halfWire;
  const int width;
  std::vector<Lane> lanes;

  static void wait(MPI_Request &request) {
    mpiCheck(MPI_Wait(&request, MPI_STATUS_IGNORE));
  }

  void *data(Lane &lane) {
    return halfWire ? static_cast<void *>(lane.half.data())
                    : lane.activation.data();
  }
  MPI_Datatype datatype() const { return halfWire ? MPI_UINT16_T : MPI_FLOAT; }

public:
  OverlapLink(MPI_Comm comm, int slots, int width, int maxDraft, bool halfWire)
      : comm(comm), halfWire(halfWire), width(width), lanes(slots) {
    for (auto &lane : lanes) {
      lane.activation.resize(size_t(width) * (maxDraft + 1));
      if (halfWire)
        lane.half.resize(lane.activation.size());
    }
  }

  void sendControl(const int *command) {
    // Admission and shutdown join the two ranks. A verify command, however,
    // must be able to queue while rank 1 is still computing another slot.
    if (command[0] < 0 || command[1] != 0) {
      mpiCheck(MPI_Send(command, 3, MPI_INT, 1, commandTag, comm));
      return;
    }
    auto &lane = lanes.at(command[0]);
    std::copy_n(command, 3, lane.command.begin());
    mpiCheck(MPI_Isend(lane.command.data(), 3, MPI_INT, 1, commandTag, comm,
                       &lane.commandRequest));
    mpiCheck(MPI_Irecv(&lane.reply, sizeof(lane.reply), MPI_BYTE, 1, replyTag,
                       comm, &lane.replyRequest));
  }

  void receiveControl(int *command) {
    mpiCheck(
        MPI_Recv(command, 3, MPI_INT, 0, commandTag, comm, MPI_STATUS_IGNORE));
  }

  void sendActivation(int slot, const float *hidden, int rows) {
    auto &lane = lanes.at(slot);
    const int count = rows * width;
    if (halfWire)
      encodeInto(hidden, count, lane.half.data(), count);
    else
      std::copy_n(hidden, count, lane.activation.begin());
    mpiCheck(MPI_Isend(data(lane), count, datatype(), 1, activationTag + slot,
                       comm, &lane.activationRequest));
  }

  // Post as soon as the next draft is known, including immediately after
  // prefill. The receive can progress during rank 1's other-slot compute.
  void expectActivation(int slot, int rows) {
    auto &lane = lanes.at(slot);
    mpiCheck(MPI_Irecv(data(lane), rows * width, datatype(), 0,
                       activationTag + slot, comm, &lane.activationRequest));
  }

  float *receiveActivation(int slot, int rows) {
    auto &lane = lanes.at(slot);
    wait(lane.activationRequest);
    if (halfWire)
      decodeInto(lane.half.data(), rows * width, lane.activation.data(),
                 rows * width);
    return lane.activation.data();
  }

  void sendReply(const VerifyReply &reply) {
    auto &lane = lanes.at(reply.slot);
    wait(lane.replyRequest);
    lane.reply = reply;
    mpiCheck(MPI_Isend(&lane.reply, sizeof(lane.reply), MPI_BYTE, 0, replyTag,
                       comm, &lane.replyRequest));
  }

  VerifyReply complete(int slot) {
    auto &lane = lanes.at(slot);
    wait(lane.replyRequest);
    wait(lane.commandRequest);
    wait(lane.activationRequest);
    return lane.reply;
  }

  void drain() {
    for (auto &lane : lanes) {
      wait(lane.commandRequest);
      wait(lane.activationRequest);
      wait(lane.replyRequest);
    }
  }
};

} // namespace buddy::runtime::pipeline::mtp
