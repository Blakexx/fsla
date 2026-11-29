// measure/lab/experiments/write_pattern.cu -- QUESTION: at what rate does the H100 write the producer's outputs at its
// cell, and which part of their address pattern prices it? The producer's floor prices its 323.0 MB at HBM's write rate
// as `stream_rate` measured it (3,170 GB/s, each CTA one contiguous slice), and the library's stores alone at the cell
// (`produce_skeleton`) wrote them at ~2.0 TB/s. METHOD: one kernel, one store form, three address maps of the same
// bytes. The producer's grid (2,048 CTAs: a sequence's 128-token tile and a write head, tiles fastest) at its stores
// alone's occupancy (three CTAs an SM, held by reserved shared memory), two warpgroups a CTA, each its 64-token share,
// 16 bytes a store and 8 in flight a thread. A share's 78,848 bytes at the cell (`layer-alt-entmax1.5-256x256-T65536-h4`:
// B 1, T 65,536, H_w 4, G 1, d_v 64): four level-sides' 16 KB row tiles, two masked rows' 2 KB of words, four
// level-sides' 64 scales of 4 bytes, and 64 tokens' 128 bytes of values. ROWS: THE SLICE, a share's bytes one
// contiguous run (the floor's form at the producer's grid); WHOLE SECTORS, the producer's regions with each scale plane
// head-major (a share's 64 scales one 256-byte run, every 32-byte sector whole: the form the producer writes,
// `docs/api.md#head-major-scales`); THE TOKEN-MAJOR SCALES, its rows as `docs/api.md#tile-major` lays them out and its
// scales token-major over the heads (a share's scale a 4-byte word every 16 bytes, each 32-byte sector shared by the four
// heads' CTAs; the producer's form when these rows ran, their names' "as the producer lays them out"). THE SIDE WORK,
// two rows more of the token-major map: the library's stores alone (`produce_skeleton`) took 17 us more than its address
// pattern, so these add what that CTA does beside its stores -- each share's growth part (d_v atomic adds into its write
// head's sums) and the CTA's tickets (the masked rows' counts, its write head's sequence ticket, the launch's ticket and
// the density) -- once SERIAL (thread 0 alone: the sequence's last CTA copies the d_v sums one dependent atomic exchange
// after another, the library's form when these rows ran, their names' "in the library's form"), once SPREAD (the last
// CTA's warpgroup a thread a channel: the library's form now). THE CHECK: every byte of every output and a guard past each
// filled with a sentinel, then the launch: every output byte zero, every guard byte the sentinel; where the side work
// runs, the growth zero, the density its masked rows' 0 and the others' 255, and the sums and tickets back to zero.
// TIMELINE: a warpgroup's runs back to back (a level-side's row tile, its scales, its mask where masked; then the
// values, then its growth part), no barrier between; a CTA's end its last store, or its barrier and tickets. Live: a
// share's addresses.
// see docs/internals/tools/lab.md#write-pattern
#include <cstdint>
#include <string>
#include <vector>

#include "lab.cuh"

namespace write_pattern {

//: FIXED by the producer's CTA: two warpgroups, each a 64-token share of the CTA's 128-token tile
constexpr int kGroup = 128, kThreads = 2 * kGroup, kShareTokens = 64;
//: FIXED by the producer's store component: the 16-byte stores a thread keeps in flight
constexpr int kInFlight = 8;
//: FIXED by the cell: T, H_w, the level-sides, the masked rows, a row tile's bytes, a mask share's, a token's values
constexpr int kTokens = 65536, kHeads = 4, kSides = 4, kMasks = 2, kTile = 16384, kMask = 2048, kValue = 128;
constexpr int kShares = kTokens / kShareTokens, kTiles = kShares / 2, kItems = kTiles * kHeads;
//: a share's bytes: its four row tiles, its two masks, its four level-sides' scales, its values
constexpr int kShareBytes = kSides * kTile + kMasks * kMask + kSides * kShareTokens * 4 + kShareTokens * kValue;
//: FIXED by the stores alone's occupancy: the shared memory a CTA reserves, so three CTAs hold an SM and four do not
constexpr int kReserved = 72 * 1024;
enum Way : int { kSlice = 0, kWhole, kOwn };
//: FIXED by the cell: a write head's channels (the growth's), the masked rows' (row, level) entries of the density's
//: `[G + 1, levels]` (the read head's second level, the write side's first), a level's width
constexpr int kDv = 64, kEntries = 4, kWidth = 256;
//: the side work: none, the library's form (thread 0 alone), or spread (a thread a channel)
enum SideWork : int { kNone = 0, kSerial, kSpread };

//: THE OUTPUTS: the slice's one table; the producer's regions (each level-side's rows and scales, each masked row's
//: words, the values)
struct Planes {
  uint8_t* slice;
  uint8_t* rows[kSides];
  uint8_t* masks[kMasks];
  uint8_t* scales[kSides];
  uint8_t* values;
  //: the side work's: the growth and the density (outputs), the sums, the tickets and the counts (zero between launches)
  float* growth;
  uint8_t* density;
  float* sums;
  uint32_t* sequence;
  uint32_t* ticket;
  unsigned long long* counts;
};

//: a density entry masked: the cell's two masked rows
__host__ __device__ constexpr bool masked(int entry) { return entry == 1 || entry == 2; }

//: THE LAUNCH'S TICKET by thread 0, as the library's: the last CTA writes the density and clears the ticket
__device__ __forceinline__ void density_ticket(const Planes& p) {
  if (atomicAdd(p.ticket, 1u) != gridDim.x - 1) return;
  __threadfence();
  constexpr unsigned long long kTotal = static_cast<unsigned long long>(kTokens) * kHeads * kWidth;
#pragma unroll 1
  for (int e = 0; e < kEntries; ++e) {
    const unsigned long long n = atomicExch(p.counts + e, 0ull);
    p.density[e] = masked(e) ? static_cast<uint8_t>((2ull * 255ull * n + kTotal) / (2ull * kTotal)) : uint8_t{255};
  }
  *p.ticket = 0u;
}

//: THE CTA'S TICKETS after its stores: the masked rows' counts, write head `w`'s sequence ticket (its last CTA copies
//: the growth's sums), then the launch's -- by thread 0 alone (`kSerial`, the library's) or with the growth's copy a
//: thread a channel (`kSpread`)
template <int SIDE>
__device__ __forceinline__ void tickets(const Planes& p, int w, int tid) {
  __syncthreads();
  if constexpr (SIDE == kSerial) {
    if (tid != 0) return;
#pragma unroll 1
    for (int e = 0; e < kEntries; ++e)
      if (masked(e)) atomicAdd(p.counts + e, 0ull);
    __threadfence();
    if (atomicAdd(p.sequence + w, 1u) == static_cast<unsigned>(kTiles - 1)) {
      __threadfence();
#pragma unroll 1
      for (int ch = 0; ch < kDv; ++ch) p.growth[w * kDv + ch] = atomicExch(p.sums + w * kDv + ch, 0.0f);
      p.sequence[w] = 0u;
    }
    density_ticket(p);
  } else {
    __shared__ int last;
    if (tid == 0) {
#pragma unroll 1
      for (int e = 0; e < kEntries; ++e)
        if (masked(e)) atomicAdd(p.counts + e, 0ull);
      __threadfence();
      last = atomicAdd(p.sequence + w, 1u) == static_cast<unsigned>(kTiles - 1);
    }
    __syncthreads();
    if (last) {
      __threadfence();
      if (tid < kDv) p.growth[w * kDv + tid] = atomicExch(p.sums + w * kDv + tid, 0.0f);
      __syncthreads();
      if (tid == 0) p.sequence[w] = 0u;
    }
    if (tid == 0) density_ticket(p);
  }
}

//: A CONTIGUOUS RUN'S ZEROS by a warpgroup (`m` its thread): `BYTES` a multiple of 16, 16 bytes a store, `kInFlight` a
//: trip
template <int BYTES>
__device__ __forceinline__ void zero_run(uint8_t* at, int m) {
  constexpr int kChunks = BYTES / 16;
  uint4* const body = reinterpret_cast<uint4*>(at);
#pragma unroll 1
  for (int c = m; c < kChunks; c += kGroup * kInFlight) {
#pragma unroll
    for (int u = 0; u < kInFlight; ++u)
      if (c + u * kGroup < kChunks) body[c + u * kGroup] = make_uint4(0u, 0u, 0u, 0u);
  }
}

//: A SHARE'S VALUES by a warpgroup: 64 tokens' 128 bytes, `kHeads * kValue` apart, 8 threads a token, every token in
//: flight at once
__device__ __forceinline__ void zero_values(uint8_t* at, int m) {
  constexpr int kLanes = kValue / 16, kPer = kGroup / kLanes;
  const int lane = m % kLanes, token = m / kLanes;
#pragma unroll
  for (int u = 0; u < kShareTokens / kPer; ++u)
    reinterpret_cast<uint4*>(at + static_cast<long long>(token + u * kPer) * kHeads * kValue)[lane] =
        make_uint4(0u, 0u, 0u, 0u);
}

//: THE KERNEL: CTA `blockIdx.x`'s item (tile fastest, then write head), each warpgroup its share, in `WAY`'s map, with
//: `SIDE`'s side work
template <int WAY, int SIDE>
__global__ void __launch_bounds__(kThreads) stores(const __grid_constant__ Planes p) {
  const int tid = static_cast<int>(threadIdx.x), m = tid % kGroup;
  const int tile = static_cast<int>(blockIdx.x) % kTiles, w = static_cast<int>(blockIdx.x) / kTiles;
  const int share = 2 * tile + tid / kGroup, t0 = share * kShareTokens;
  if constexpr (WAY == kSlice) {
    zero_run<kShareBytes>(p.slice + (static_cast<long long>(w) * kShares + share) * kShareBytes, m);
  } else {
    const long long stream = static_cast<long long>(w) * kShares + share;
#pragma unroll
    for (int q = 0; q < kSides; ++q) {
      zero_run<kTile>(p.rows[q] + stream * kTile, m);
      if constexpr (WAY == kWhole) {
        zero_run<kShareTokens * 4>(p.scales[q] + (static_cast<long long>(w) * kTokens + t0) * 4, m);
      } else {
        if (m < kShareTokens)
          reinterpret_cast<uint32_t*>(p.scales[q] + (static_cast<long long>(t0 + m) * kHeads + w) * 4)[0] = 0u;
      }
      //: the cell's masked rows: the write side's first level and the read side's second (level-sides 0 and 3)
      if (q == 0 || q == kSides - 1) zero_run<kMask>(p.masks[q == 0 ? 0 : 1] + stream * kMask, m);
    }
    zero_values(p.values + (static_cast<long long>(t0) * kHeads + w) * kValue, m);
    if constexpr (SIDE != kNone)
      if (m < kDv) atomicAdd(p.sums + w * kDv + m, 0.0f);
  }
  if constexpr (SIDE != kNone) tickets<SIDE>(p, w, tid);
}

constexpr uint8_t kSentinel = 0xA5;
constexpr size_t kGuard = 256;

//: ONE BUFFER: its device bytes (and a guard past them)
struct Buffer {
  uint8_t* at = nullptr;
  size_t bytes = 0;
};

//: THE BUFFERS of the rows: the slice's table and the producer's regions, each with its guard; the side work's outputs
//: (the growth, the density) and its workspace (the sums, the tickets, the counts)
struct Buffers {
  std::vector<Buffer> all, side, workspace;
  Planes planes{};

  static Buffer alloc(size_t bytes) {
    Buffer b;
    b.bytes = bytes;
    LAB_CHECK(cudaMalloc(&b.at, bytes + kGuard));
    return b;
  }

  uint8_t* make(size_t bytes) {
    all.push_back(alloc(bytes));
    return all.back().at;
  }

  uint8_t* make_side(size_t bytes) {
    side.push_back(alloc(bytes));
    return side.back().at;
  }

  uint8_t* make_zeroed(size_t bytes) {
    workspace.push_back(alloc(bytes));
    LAB_CHECK(cudaMemset(workspace.back().at, 0, bytes));
    return workspace.back().at;
  }

  Buffers() {
    planes.slice = make(static_cast<size_t>(kItems) * 2 * kShareBytes);
    for (int q = 0; q < kSides; ++q) planes.rows[q] = make(static_cast<size_t>(kHeads) * kShares * kTile);
    for (int r = 0; r < kMasks; ++r) planes.masks[r] = make(static_cast<size_t>(kHeads) * kShares * kMask);
    for (int q = 0; q < kSides; ++q) planes.scales[q] = make(static_cast<size_t>(kHeads) * kTokens * 4);
    planes.values = make(static_cast<size_t>(kHeads) * kTokens * kValue);
    planes.growth = reinterpret_cast<float*>(make_side(static_cast<size_t>(kHeads) * kDv * 4));
    planes.density = make_side(kEntries);
    planes.sums = reinterpret_cast<float*>(make_zeroed(static_cast<size_t>(kHeads) * kDv * 4));
    planes.sequence = reinterpret_cast<uint32_t*>(make_zeroed(static_cast<size_t>(kHeads) * 4));
    planes.ticket = reinterpret_cast<uint32_t*>(make_zeroed(4));
    planes.counts = reinterpret_cast<unsigned long long*>(make_zeroed(kEntries * 8));
  }

  //: the side work's wrong bytes after a launch from the sentinels: a growth byte not zero, a density byte not its
  //: entry's (0 masked, 255 not), a guard byte not the sentinel, a workspace byte not zero
  long long side_wrong() const {
    long long n = 0;
    std::vector<uint8_t> h;
    for (size_t k = 0; k < side.size(); ++k) {
      h.resize(side[k].bytes + kGuard);
      LAB_CHECK(cudaMemcpy(h.data(), side[k].at, h.size(), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < h.size(); ++i) {
        const uint8_t want = i >= side[k].bytes ? kSentinel : k == 0 ? 0 : masked(static_cast<int>(i)) ? 0 : 255;
        n += h[i] != want;
      }
    }
    for (const Buffer& buf : workspace) {
      h.resize(buf.bytes);
      LAB_CHECK(cudaMemcpy(h.data(), buf.at, h.size(), cudaMemcpyDeviceToHost));
      for (uint8_t v : h) n += v != 0;
    }
    return n;
  }

  //: the buffers a way writes: the slice's table, or every region
  std::vector<Buffer> of(int way) const {
    return way == kSlice ? std::vector<Buffer>{all.front()} : std::vector<Buffer>(all.begin() + 1, all.end());
  }

  ~Buffers() {
    for (const auto* set : {&all, &side, &workspace})
      for (const Buffer& b : *set) cudaFree(b.at);
  }
};

}  // namespace write_pattern

//: A ROW: its way's check (every byte it owns zero, every guard the sentinel; the side work's outputs and workspace
//: where it runs) and its launch timed
template <int WAY, int SIDE>
void run(lab::Bench& b, write_pattern::Buffers& o, const std::string& name) {
  using namespace write_pattern;
  LAB_CHECK(cudaFuncSetAttribute(stores<WAY, SIDE>, cudaFuncAttributeMaxDynamicSharedMemorySize, kReserved));
  const auto go = [&] { stores<WAY, SIDE><<<kItems, kThreads, kReserved>>>(o.planes); };
  long long wrong = 0, bytes = 0;
  for (const Buffer& buf : o.of(WAY)) LAB_CHECK(cudaMemset(buf.at, kSentinel, buf.bytes + kGuard));
  for (const Buffer& buf : o.side) LAB_CHECK(cudaMemset(buf.at, kSentinel, buf.bytes + kGuard));
  go();
  LAB_CHECK(cudaDeviceSynchronize());
  if constexpr (SIDE != kNone) wrong += o.side_wrong();
  std::vector<uint8_t> h;
  for (const Buffer& buf : o.of(WAY)) {
    h.resize(buf.bytes + kGuard);
    LAB_CHECK(cudaMemcpy(h.data(), buf.at, h.size(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h.size(); ++i) wrong += h[i] != (i < buf.bytes ? 0 : kSentinel);
    bytes += static_cast<long long>(buf.bytes);
  }
  b.check(name, wrong == 0 && bytes == static_cast<long long>(kItems) * 2 * kShareBytes,
          std::to_string(wrong) + " wrong bytes over " + std::to_string(bytes) + " written");
  cudaEvent_t e0, e1;
  LAB_CHECK(cudaEventCreate(&e0));
  LAB_CHECK(cudaEventCreate(&e1));
  b.record(name, "microseconds a launch", b.variant(go, [&] {
             LAB_CHECK(cudaEventRecord(e0));
             go();
             LAB_CHECK(cudaEventRecord(e1));
             LAB_CHECK(cudaEventSynchronize(e1));
             float ms = 0;
             LAB_CHECK(cudaEventElapsedTime(&ms, e0, e1));
             return 1000.0 * ms;
           }));
  LAB_CHECK(cudaEventDestroy(e0));
  LAB_CHECK(cudaEventDestroy(e1));
}

int main(int argc, char** argv) {
  using namespace write_pattern;
  lab::Bench b(argc, argv);
  for (const auto& v : std::vector<std::vector<long long>>{{kSlice, kNone}, {kWhole, kNone}, {kOwn, kNone},
                                                           {kOwn, kSerial}, {kOwn, kSpread}})
    b.expect(lab::kernel("stores", {v[0], v[1]}), "STG", ">=", kInFlight);
  if (b.expect_only) return 0;
  Buffers o;
  const std::string cell = "the producer's 323.0 MB at the cell, three CTAs an SM";
  const std::string own = cell + ": its regions as the producer lays them out";
  run<kSlice, kNone>(b, o, cell + ": a share's bytes one contiguous run");
  run<kWhole, kNone>(b, o, cell + ": its regions, every sector whole");
  run<kOwn, kNone>(b, o, own);
  run<kOwn, kSerial>(b, o, own + ", with the growth and the tickets in the library's form");
  run<kOwn, kSpread>(b, o, own + ", with the growth and the tickets spread");
  return 0;
}
