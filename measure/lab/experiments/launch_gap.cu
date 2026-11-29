// measure/lab/experiments/launch_gap.cu -- QUESTION: what gap does the device leave between two dependent kernels -- a
// planning launch (one CTA searching, every other CTA writing its range's words) and a carry-shaped kernel that reads
// the plan -- launched one after the other on a stream, captured in a CUDA graph, and with programmatic dependent
// launch (the consumer launched early, its prologue overlapping the producer, `griddepcontrol.wait` holding its first
// read of the plan until the producer's grid has ended), eager and in a graph? METHOD: a chain of eight pairs on one
// stream, as a model's layers call the carry. THE PRODUCER, a CTA an SM: every CTA first lets its dependents launch
// (`griddepcontrol.launch_dependents`, which a launch that is not programmatic ignores); CTA 0 searches -- rounds of 64
// dependent steps a thread, each round ended by a CTA-wide vote folded into every thread's value, the carve search's
// shape -- and writes the plan word; every other CTA writes its range's 4 KB of words. THE CONSUMER, a CTA an SM: a
// prologue of 64 or 512 dependent steps that reads nothing the producer writes (the carry's set-up),
// `griddepcontrol.wait`, its reads of the plan word and of one range's words, a body of dependent steps. Both kernels
// read `%globaltimer` at a CTA's entry and exit, the consumer also once its wait returns. Rows: the prologue at 64 and
// 512 steps, the search at 0, 16 and 128 rounds, each launched four ways (the consumer by `cudaLaunchKernelEx` in all
// four, its programmatic attribute off or on; the chain eager or as one graph). Read: the consumer's first CTA entry
// after the producer's last CTA exit (the launch gap; below zero where the consumer was resident first), its first and
// last plan read after that exit (the gap the plan's reader sees), the next producer's first entry after the consumer's
// last exit and a pair's device span, each the median of the chain's last seven pairs, and a pair's time launch to
// finish, a timed row (the timing session's call of the chain, its buffers cleared before it, untimed). Checked: every
// consumer thread read the plan word the host's copy of the search computes and its range's words, on buffers cleared
// before each chain, so a read before the producer's writes fails the row.
// TIMELINE: each kernel one warpgroup a CTA, no roles. The producer: its entry's timer read, the trigger, then CTA 0's
// rounds (a step's value the next step's input, the vote a CTA barrier) or a writer's trips (a store a thread a trip,
// no load), its exit's timer read after a CTA barrier. The consumer: its entry's timer read, the prologue's steps, the
// wait, its two loads of the producer's words (read at once, no stage ahead: their wait is the gap measured), the
// body's steps, its exit's timer read after a CTA barrier. No load is in a loop. Live: a thread's value and its three
// timer reads.
// see docs/internals/tools/lab.md#launch-gap
#include "lab.cuh"

#include <algorithm>
#include <string>
#include <vector>

namespace launch_gap {

constexpr int kThreads = 128;
//: a writer CTA's range words: 4 KB, written a word a thread a trip
constexpr int kWords = 1024, kWordTrips = kWords / kThreads;
//: the search's dependent steps between two of its CTA-wide votes
constexpr int kVoteSteps = 64;
//: the pairs a chain launches back to back
constexpr int kPairs = 8;
//: a CTA's stamps: the producer's entry and exit; the consumer's entry, its wait's return and its exit
constexpr int kStamps = 4;
//: the consumer's body, in dependent steps a thread
constexpr int kBody = 4096;

__host__ __device__ constexpr uint32_t step(uint32_t x) { return x * 1664525u + 1013904223u; }
//: a range word: never zero, so a read of a cleared buffer differs from it
__host__ __device__ constexpr uint32_t word_of(uint32_t tag, int cta, int i) {
  return ((tag * 2654435761u) ^ (static_cast<uint32_t>(cta * kWords + i) * 40503u)) | 1u;
}

__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

//: THE PLANNING LAUNCH: CTA 0's search and its plan word, every other CTA its range's words
__global__ void __launch_bounds__(kThreads, 1) plan(uint32_t* words, uint32_t* plan_word, unsigned long long* marks,
                                                    uint32_t tag, int rounds) {
  const unsigned long long entry = now_ns();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x;
  if (blockIdx.x == 0) {
    uint32_t x = lab::held(static_cast<uint32_t>(tid) * 2654435761u + tag);
#pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
#pragma unroll
      for (int s = 0; s < kVoteSteps; ++s) x = step(x);
      x += static_cast<uint32_t>(__syncthreads_count(x & 1u));
    }
    if (tid == 0) *plan_word = x;
  } else {
    uint32_t* const range = words + static_cast<long long>(blockIdx.x) * kWords;
#pragma unroll 1
    for (int k = 0; k < kWordTrips; ++k) range[k * kThreads + tid] = word_of(tag, blockIdx.x, k * kThreads + tid);
  }
  __syncthreads();
  if (tid == 0) {
    marks[kStamps * blockIdx.x] = entry;
    marks[kStamps * blockIdx.x + 1] = now_ns();
  }
}

//: THE CARRY-SHAPED CONSUMER: its prologue, the wait, its reads of the plan, its body
__global__ void __launch_bounds__(kThreads, 1) carry(const uint32_t* words, const uint32_t* plan_word,
                                                     unsigned long long* marks, int* bad, int* sinks, uint32_t tag,
                                                     uint32_t want, int writers, int prologue) {
  const unsigned long long entry = now_ns();
  const int tid = threadIdx.x;
  uint32_t x = lab::held(static_cast<uint32_t>(tid) * 2654435761u + blockIdx.x);
#pragma unroll 1
  for (int i = 0; i < prologue; ++i) x = step(x);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned long long ready = now_ns();
  const int writer = 1 + static_cast<int>(blockIdx.x) % writers;
  const uint32_t got_plan = __ldcg(plan_word);
  const uint32_t got = __ldcg(words + static_cast<long long>(writer) * kWords + tid);
  if (got_plan != want || got != word_of(tag, writer, tid)) atomicAdd(bad, 1);
  x ^= got_plan ^ got;
#pragma unroll 1
  for (int i = 0; i < kBody; ++i) x = step(x);
  __syncthreads();
  if (tid == 0) {
    marks[kStamps * blockIdx.x] = entry;
    marks[kStamps * blockIdx.x + 1] = ready;
    marks[kStamps * blockIdx.x + 2] = now_ns();
  }
  lab::sink(sinks, x);
}

//: the median of a chain's pairs, as the lab's samples take it
double median(std::vector<double> v) { return lab::Samples{std::move(v)}.median(); }

//: the host's copy of the search: CTA 0's thread 0's value
uint32_t search(uint32_t tag, int rounds) {
  std::vector<uint32_t> x(kThreads);
  for (int t = 0; t < kThreads; ++t) x[t] = static_cast<uint32_t>(t) * 2654435761u + tag;
  for (int r = 0; r < rounds; ++r) {
    uint32_t votes = 0;
    for (int t = 0; t < kThreads; ++t) {
      for (int s = 0; s < kVoteSteps; ++s) x[t] = step(x[t]);
      votes += x[t] & 1u;
    }
    for (int t = 0; t < kThreads; ++t) x[t] += votes;
  }
  return x[0];
}

}  // namespace launch_gap

int main(int argc, char** argv) {
  using namespace launch_gap;
  lab::Bench b(argc, argv);
  const std::string producer = "launch_gap::plan\\(", consumer = "launch_gap::carry\\(";
  //: the producer lets its dependents launch once, the consumer waits once, each a single instruction
  b.expect(producer, "PREEXIT", "==", 1);
  b.expect(consumer, "ACQBULK", "==", 1);
  b.expect(producer, "HGMMA", "==", 0);
  b.expect(consumer, "HGMMA", "==", 0);
  b.exempt(producer, "a probe of the launch: no kernel's step");
  b.exempt(consumer, "a probe of the launch: no kernel's step");
  if (b.expect_only) return 0;
  //: a planning launch has a searching CTA and at least one writer, whatever grid `--blocks` holds the run to
  const int grid = std::max(b.sms, 2), writers = grid - 1;
  uint32_t *words = nullptr, *plans = nullptr;
  unsigned long long* marks = nullptr;
  int* bad = nullptr;
  const size_t pair_words = static_cast<size_t>(grid) * kWords, pair_marks = 2 * static_cast<size_t>(grid) * kStamps;
  LAB_CHECK(cudaMalloc(&words, sizeof(uint32_t) * pair_words * kPairs));
  LAB_CHECK(cudaMalloc(&plans, sizeof(uint32_t) * kPairs));
  LAB_CHECK(cudaMalloc(&marks, sizeof(unsigned long long) * pair_marks * kPairs));
  LAB_CHECK(cudaMalloc(&bad, sizeof(int)));
  cudaStream_t stream;
  LAB_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::vector<unsigned long long> got(pair_marks * kPairs);

  for (const int prologue : {64, 512}) {
    for (const int rounds : {0, 16, 128}) {
      uint32_t tags[kPairs], wants[kPairs];
      for (int k = 0; k < kPairs; ++k) {
        tags[k] = 0x5a17u + 7919u * static_cast<uint32_t>(k) + 104729u * static_cast<uint32_t>(rounds);
        wants[k] = search(tags[k], rounds);
      }
      for (const bool graphed : {false, true}) {
        for (const bool programmatic : {false, true}) {
          //: the chain, every value it reads held by the lambda (the timing session's server calls it past this loop)
          const auto chain = [=, &b] {
            for (int k = 0; k < kPairs; ++k) {
              unsigned long long* const at = marks + pair_marks * k;
              plan<<<grid, kThreads, 0, stream>>>(words + pair_words * k, plans + k, at, tags[k], rounds);
              cudaLaunchAttribute attribute{};
              attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
              attribute.val.programmaticStreamSerializationAllowed = programmatic ? 1 : 0;
              cudaLaunchConfig_t config{};
              config.gridDim = dim3(b.sms);
              config.blockDim = dim3(kThreads);
              config.stream = stream;
              config.attrs = &attribute;
              config.numAttrs = 1;
              LAB_CHECK(cudaLaunchKernelEx(&config, carry, static_cast<const uint32_t*>(words + pair_words * k),
                                           static_cast<const uint32_t*>(plans + k),
                                           at + static_cast<size_t>(grid) * kStamps,
                                           bad, b.sinks, tags[k], wants[k], writers, prologue));
            }
          };
          cudaGraphExec_t exec = nullptr;
          if (graphed) {
            cudaGraph_t graph;
            LAB_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            chain();
            LAB_CHECK(cudaStreamEndCapture(stream, &graph));
            LAB_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            LAB_CHECK(cudaGraphDestroy(graph));
          }
          const auto launch = [graphed, exec, chain, stream] {
            if (graphed) LAB_CHECK(cudaGraphLaunch(exec, stream));
            else chain();
          };
          //: before a chain, untimed: its buffers cleared, so a read before the producer's writes fails the row
          const auto reset = [=] {
            LAB_CHECK(cudaMemsetAsync(words, 0, sizeof(uint32_t) * pair_words * kPairs, stream));
            LAB_CHECK(cudaMemsetAsync(plans, 0, sizeof(uint32_t) * kPairs, stream));
            LAB_CHECK(cudaMemsetAsync(marks, 0, sizeof(unsigned long long) * pair_marks * kPairs, stream));
            LAB_CHECK(cudaMemsetAsync(bad, 0, sizeof(int), stream));
            LAB_CHECK(cudaStreamSynchronize(stream));
          };
          lab::Samples entry_gap, first_read, last_read, next_entry, span, produced, consumed;
          long long failed = 0;
          for (int r = -1; r < b.reps; ++r) {
            reset();
            launch();
            LAB_CHECK(cudaStreamSynchronize(stream));
            int seen = 0;
            LAB_CHECK(cudaMemcpy(&seen, bad, sizeof(int), cudaMemcpyDeviceToHost));
            LAB_CHECK(cudaMemcpy(got.data(), marks, got.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            failed += seen;
            //: a pair's edges: the producer's first entry and last exit, the consumer's first entry, first and last
            //: wait return, last exit (a stamp of zero is a CTA that never stamped: the row fails)
            std::vector<double> p_in(kPairs), p_out(kPairs), c_in(kPairs);
            std::vector<double> c_first(kPairs), c_last(kPairs), c_out(kPairs);
            for (int k = 0; k < kPairs; ++k) {
              const unsigned long long* const p = got.data() + pair_marks * k;
              const unsigned long long* const c = p + static_cast<size_t>(grid) * kStamps;
              unsigned long long pi = ~0ull, po = 0, ci = ~0ull, cf = ~0ull, cl = 0, co = 0;
              for (int i = 0; i < grid; ++i) {
                failed += p[kStamps * i] == 0 || p[kStamps * i + 1] == 0;
                pi = std::min(pi, p[kStamps * i]);
                po = std::max(po, p[kStamps * i + 1]);
              }
              for (int i = 0; i < b.sms; ++i) {
                failed += c[kStamps * i] == 0 || c[kStamps * i + 1] == 0 || c[kStamps * i + 2] == 0;
                ci = std::min(ci, c[kStamps * i]);
                cf = std::min(cf, c[kStamps * i + 1]);
                cl = std::max(cl, c[kStamps * i + 1]);
                co = std::max(co, c[kStamps * i + 2]);
              }
              p_in[k] = static_cast<double>(pi);
              p_out[k] = static_cast<double>(po);
              c_in[k] = static_cast<double>(ci);
              c_first[k] = static_cast<double>(cf);
              c_last[k] = static_cast<double>(cl);
              c_out[k] = static_cast<double>(co);
            }
            if (r < 0) continue;
            //: the chain's last seven pairs: the first holds the chain's own start
            std::vector<double> e, f, l, n, pd, cd;
            for (int k = 1; k < kPairs; ++k) {
              e.push_back(c_in[k] - p_out[k]);
              f.push_back(c_first[k] - p_out[k]);
              l.push_back(c_last[k] - p_out[k]);
              pd.push_back(p_out[k] - p_in[k]);
              cd.push_back(c_out[k] - c_in[k]);
              if (k + 1 < kPairs) n.push_back(p_in[k + 1] - c_out[k]);
            }
            entry_gap.v.push_back(median(e));
            first_read.v.push_back(median(f));
            last_read.v.push_back(median(l));
            next_entry.v.push_back(median(n));
            produced.v.push_back(median(pd));
            consumed.v.push_back(median(cd));
            span.v.push_back((c_out[kPairs - 1] - p_in[1]) / (kPairs - 1));
          }
          const std::string name = std::string(graphed ? "a graph" : "eager") + ", " +
                                   (programmatic ? "programmatic" : "plain") + " launch, the search " +
                                   std::to_string(rounds) + " rounds, the prologue " +
                                   std::to_string(prologue) + " steps";
          b.check(name, failed == 0,
                  std::to_string(failed) + " reads by a consumer thread of a plan word or a range word the "
                  "producer had not written, or stamps a CTA left unwritten, over the chains");
          b.record(name + ": the consumer's first entry after the producer's last exit", "nanoseconds", entry_gap);
          b.record(name + ": the consumer's first plan read after the producer's last exit", "nanoseconds", first_read);
          b.record(name + ": the consumer's last plan read after the producer's last exit", "nanoseconds", last_read);
          b.record(name + ": the next producer's first entry after the consumer's last exit", "nanoseconds",
                   next_entry);
          b.record(name + ": the producer's span", "nanoseconds", produced);
          b.record(name + ": the consumer's span", "nanoseconds", consumed);
          b.record(name + ": a pair's device span", "nanoseconds", span);
          b.timed(name + ": a pair's time, launch to finish", "microseconds", launch, reset,
                  lab::Timing{.per = kPairs, .stream = stream});
        }
      }
    }
  }
  return b.serve();
}
