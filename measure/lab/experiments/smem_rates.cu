// measure/lab/experiments/smem_rates.cu -- QUESTION: what does an SM's shared-memory pipe sustain a wavefront (128
// bytes a cycle is the documented bank rate) for loads -- `ld.shared.v4` and `ldmatrix.x4`, 4 wavefronts a warp each --
// for atomic adds -- `red.shared.add.u32` with a lane a bank (1 wavefront a warp), two lanes a bank (2), four (4) --
// and for stores of 4, 8 and 16 bytes a lane (1, 2, 4 wavefronts a warp); what `ldmatrix.x4.trans` pays for ROWS
// SCATTERED by lane -- a token's line wherever the view holds it -- rows consecutive, at random lines, at random lines
// a matrix's 8 on 8 bank groups, and a matrix's 8 on one bank group (a token-major line's same brick, unswizzled), its
// cycles a wavefront of the 4 a conflict-free warp's instruction is; and which global traffic takes its cycles:
// data a load returns to registers from L1 or from L2, allocated in L1 or not, and a `cp.async` copy's write into
// shared memory, allocated in L1 or not, and the carry supply's narrow `cp.async.ca` copies of 4 and 8 bytes a lane?
// METHOD: one CTA an SM, 8 or 16 warps (2 or 4 a scheduler), each issuing independent operations at addresses that
// change every iteration (volatile asm, so none is hoisted or merged); the block's span over the wavefronts the SM
// issued. The sharing: 8 warps issue `ldmatrix.x4` as above while 8 stream global data in one form, then each alone;
// the ldmatrix warps' cycles a wavefront and the stream's bytes a cycle, the pipe cycles the stream took from them:
// `1 - alone / beside` of the ldmatrix warps' cycles over the stream's 128-byte units a cycle, a sample per repetition,
// and what a 128 bytes from L2 adds to a load over an L1 hit -- the rates `measure/rates.json`'s rows
// cite. TIMELINE: a warp's trip is 8 independent operations at its own region's addresses -- a form's loads folded
// into one register, its atomics and stores fire and forget; a scattered form's 8 lines are set in registers before
// the clock, so its trip issues 8 loads and their folds alone. Nothing waits on another warp. Live: a load's 4 words,
// the fold, and a scattered form's 8 lines. A STREAMING warp's trip is a batch of 8 loads of 512 bytes a warp (the narrow copies 128 or 256), folded
// at the batch's end (its loads into registers read in the trip that issued them: their 8 in flight are what it
// measures), or 8 copies into shared memory committed together. see docs/internals/tools/lab.md#smem-rates
#include "lab.cuh"

namespace smem_rates {

constexpr int kIters = 2000, kUnroll = 8, kRowWords = 1024;

__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a));
  return v;
}

__device__ __forceinline__ void red_add(uint32_t a, uint32_t v) {
  asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}

//: FORM 0 `ld.shared.v4` (a warp's 512 contiguous bytes); 1 `ldmatrix.x4` (four 8 x 16-byte matrices, rows 16 bytes
//: apart); 2 `red.shared.add` a lane a bank; 3 `red.shared.add` two lanes a bank (lanes l and l + 16 on one bank, words
//: 32 apart); 4 four lanes a bank; 5-7 `st.shared` of 4, 8 and 16 bytes a lane (a warp's contiguous 128, 256, 512);
//: 8-11 `ldmatrix.x4.trans` with a lane's row its own 16-byte line of the warp's: 8 consecutive; 9 a random line;
//: 10 a random line on bank group `lane % 8`; 11 line `8 (lane % 8) + lane / 8`, a matrix's 8 rows on one bank group
constexpr int kScattered = 8;
//: a lane's row for trip `u` of a scattered form, a 16-byte line of the first 1 KB of its region: fixed before the
//: clock, so the trips issue loads alone
template <int FORM>
__device__ __forceinline__ uint32_t scattered_line(int lane, int warp, int u) {
  const uint32_t h = (static_cast<uint32_t>(lane * 131 + warp * 977 + u * 7919 + 1) * 2654435761u) >> 20;
  //: (the forms whose line is the lane's alone move by trip, a matrix's bank groups kept, so no two trips' loads are one)
  const uint32_t half = static_cast<uint32_t>(u >> 2) & 1u;
  if constexpr (FORM == kScattered) return static_cast<uint32_t>(lane) + 32u * half;
  else if constexpr (FORM == kScattered + 1) return h & 63u;
  else if constexpr (FORM == kScattered + 2) return 8u * (h & 7u) + static_cast<uint32_t>(lane & 7);
  else return (8u * static_cast<uint32_t>(lane & 7) + static_cast<uint32_t>(lane >> 3)) ^ (4u * half);
}
template <int FORM>
__global__ void __launch_bounds__(512, 1) pipe(int iters, long long* t, int* out) {
  extern __shared__ __align__(128) uint32_t words[];
  const int lane = lab::lane_id(), warp = lab::warp_id();
  for (int i = static_cast<int>(threadIdx.x); i < kRowWords * 16; i += static_cast<int>(blockDim.x))
    words[i] = static_cast<uint32_t>(i);
  __syncthreads();
  const uint32_t row = lab::smem(words + kRowWords * warp);
  uint32_t fold = 0;
  uint32_t lines[kUnroll];
#pragma unroll
  for (int u = 0; u < kUnroll; ++u) lines[u] = lab::held(row + 16u * scattered_line<FORM>(lane, warp, u));
  lab::WarpSpan clock;
  clock.start();
#pragma unroll 1
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const uint32_t at = row + 512u * static_cast<uint32_t>((it + u) & 7);
      if constexpr (FORM >= kScattered) {
        //: a scattered form's trip: its lane's line in one of the region's four kilobytes, the bank groups the same
        uint32_t r[4];
        lab::ldsm_t(r, lines[u] + 1024u * static_cast<uint32_t>((it + u) & 3));
        fold ^= r[0] ^ r[1] ^ r[2] ^ r[3];
      } else if constexpr (FORM == 0) {
        const uint4 v = lds128(at + 16u * lane);
        fold ^= v.x ^ v.y ^ v.z ^ v.w;
      } else if constexpr (FORM == 1) {
        uint32_t r[4];
        lab::ldsm(r, at + 16u * lane);
        fold ^= r[0] ^ r[1] ^ r[2] ^ r[3];
      } else if constexpr (FORM == 2) {
        red_add(at + 4u * lane, static_cast<uint32_t>(it));
      } else if constexpr (FORM == 3) {
        red_add(at + 4u * (lane & 15) + 128u * (lane >> 4), static_cast<uint32_t>(it));
      } else if constexpr (FORM == 4) {
        red_add(at + 4u * (lane & 7) + 128u * (lane >> 3), static_cast<uint32_t>(it));
      } else if constexpr (FORM == 5) {
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(at + 4u * lane), "r"(static_cast<uint32_t>(it)) : "memory");
      } else if constexpr (FORM == 6) {
        asm volatile("st.shared.v2.u32 [%0], {%1, %1};" ::"r"(at + 8u * lane), "r"(static_cast<uint32_t>(it))
                     : "memory");
      } else {
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(at + 16u * lane),
                     "r"(static_cast<uint32_t>(it))
                     : "memory");
      }
    }
  }
  clock.stop(t);
  __syncthreads();
  lab::sink(out, fold ^ words[threadIdx.x]);
}

const char* kFormName[12] = {"ld.shared.v4, 4 wavefronts a warp", "ldmatrix.x4, 4 wavefronts a warp",
                            "red.shared.add, a lane a bank, 1 wavefront a warp",
                            "red.shared.add, two lanes a bank, 2 wavefronts a warp",
                            "red.shared.add, four lanes a bank, 4 wavefronts a warp",
                            "st.shared.u32, 1 wavefront a warp", "st.shared.v2, 2 wavefronts a warp",
                            "st.shared.v4, 4 wavefronts a warp",
                            "ldmatrix.x4.trans, rows consecutive",
                            "ldmatrix.x4.trans, rows scattered, each a random line",
                            "ldmatrix.x4.trans, rows scattered, a matrix's 8 on 8 bank groups",
                            "ldmatrix.x4.trans, rows scattered, a matrix's 8 on one bank group"};
//: a form's wavefronts a warp's instruction, conflict-free: the scattered forms' cycles a wavefront are then its
//: conflicts' factor times the pipe's own
constexpr int kWavefronts[12] = {4, 4, 1, 2, 4, 1, 2, 4, 4, 4, 4, 4};

template <int FORM>
void form(const lab::Bench& b, int warps) {
  const std::string name = lab::kernel("pipe", {FORM});
  if (FORM == 0) b.expect(name, "LDS.128", ">=", kUnroll);
  if (FORM == 1) b.expect(name, "LDSM.16.M88.4", ">=", kUnroll);
  if (FORM >= 2 && FORM <= 4) b.expect(name, "ATOMS.ADD", ">=", kUnroll);
  if (FORM >= 5 && FORM < kScattered) b.expect(name, "STS", ">=", kUnroll);
  if (FORM >= kScattered) b.expect(name, "LDSM.16.MT88.4", ">=", kUnroll);
  //: the trips' lines are registers set before the clock: no line is recomputed in the loop or held in local memory
  if (FORM >= kScattered) b.expect(name, "LDL", "==", 0);
  if (b.expect_only) return;
  //: a rate probe: its loads fold into a sink, its atomics and stores into words no row reads
  b.unchecked(std::string(kFormName[FORM]) + " / " + std::to_string(warps) + " warps",
              "a rate probe: its loads fold into a sink, its atomics and stores into words no row reads");
  const int bytes = kRowWords * 16 * 4;
  LAB_CHECK(cudaFuncSetAttribute(pipe<FORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  const lab::Samples s = b.variant(
      [&] { pipe<FORM><<<b.sms, 32 * warps, bytes>>>(kIters, b.times, b.sinks); },
      [&] { return b.span(warps) / (double(warps) * kIters * kUnroll * kWavefronts[FORM]); });
  b.record(std::string(kFormName[FORM]) + " / " + std::to_string(warps) + " warps",
           "cycles a wavefront", s);
}

//: THE SHARING: 16 warps, 0-7 issuing `ldmatrix.x4` as form 1 does over their 4 KB, 8-15 streaming global data in
//: form `GF` (below), a batch 8 instructions of 512 bytes a warp (the narrow copies 32 lanes of `lane_bytes`); `ROLE` 1 the ldmatrix warps alone, 2 the stream alone
//: (`kBatches` a warp), 3 both, the stream running until every ldmatrix warp is done
constexpr int kShareWarps = 16, kHalf = 8, kBatch = 8, kRing = 8192, kBatches = 4000;
constexpr uint32_t kLarge = 4u << 20, kSmall = 16u << 10;
//: the shared layout: the ldmatrix warps' rows, each stream warp's two-batch copy ring, the count of finished warps
constexpr int kRingsAt = kHalf * kRowWords * 4, kDoneAt = kRingsAt + kHalf * kRing, kShareBytes = kDoneAt + 16;

//: FORM `GF`: 0 `ld.global.nc.v4` (`__ldg`) over a 16 KB table (L1 hits); 1 the same over a 4 MB table (L2 hits,
//: allocated in L1); 2 `ld.global.cg.v4` over it (not allocated); 3 `cp.async.cg` from it into the warp's ring; 4
//: `cp.async.ca`; THE CARRY SUPPLY'S NARROW COPIES, `cp.async.ca` of fewer bytes a lane: 5 4 bytes a lane, lanes adjacent
//: (a slot's scales, head-major: a warp's tokens one line); 6 4 bytes a lane at 16-byte places and 7 8 bytes (a narrow
//: level's word or two at each token's 16-byte line of its tile-major rows: a warp's tokens four lines)
constexpr int kGlobalForms = 8;
const char* kGlobalName[kGlobalForms] = {
    "ld.global.nc.v4, L1 hits", "ld.global.nc.v4, L2 hits", "ld.global.cg.v4, L2 hits",
    "cp.async.cg into shared memory, L2 hits", "cp.async.ca into shared memory, L2 hits",
    "cp.async.ca 4 bytes a lane, lanes adjacent, L2 hits", "cp.async.ca 4 bytes a lane at 16-byte places, L2 hits",
    "cp.async.ca 8 bytes a lane at 16-byte places, L2 hits"};
//: a form's bytes a lane and the lanes' distance, in global memory and in the ring alike
__host__ __device__ constexpr uint32_t lane_bytes(int gf) { return gf == 5 || gf == 6 ? 4u : gf == 7 ? 8u : 16u; }
__host__ __device__ constexpr uint32_t lane_stride(int gf) { return gf == 5 ? 4u : 16u; }

template <int GF>
__device__ __forceinline__ uint32_t global16(const uint8_t* src, uint32_t dst) {
  uint4 v{};
  if constexpr (GF <= 1) {
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src));
  } else if constexpr (GF == 2) {
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(src));
  } else if constexpr (GF == 3) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
  } else if constexpr (GF == 4) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::"r"(dst), "l"(src), "n"(lane_bytes(GF)) : "memory");
  }
  return v.x ^ v.y ^ v.z ^ v.w;
}

template <int GF, int ROLE>
__global__ void __launch_bounds__(512, 1) share(int iters, const uint8_t* table, long long* t, int* out, int* done_n) {
  extern __shared__ __align__(128) uint32_t words[];
  const int lane = lab::lane_id(), warp = lab::warp_id();
  for (int i = static_cast<int>(threadIdx.x); i < kHalf * kRowWords; i += static_cast<int>(blockDim.x))
    words[i] = static_cast<uint32_t>(i);
  volatile int* const done = reinterpret_cast<volatile int*>(reinterpret_cast<uint8_t*>(words) + kDoneAt);
  if (threadIdx.x == 0) *done = 0;
  __syncthreads();
  uint32_t fold = 0;
  lab::WarpSpan clock;
  clock.start();
  if (warp < kHalf) {
    if constexpr ((ROLE & 1) != 0) {
      const uint32_t row = lab::smem(words + kRowWords * warp);
#pragma unroll 1
      for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          uint32_t r[4];
          lab::ldsm(r, row + 512u * static_cast<uint32_t>((it + u) & 7) + 16u * lane);
          fold ^= r[0] ^ r[1] ^ r[2] ^ r[3];
        }
      }
      if (lane == 0) atomicAdd(const_cast<int*>(done), 1);
    }
  } else if constexpr ((ROLE & 2) != 0) {
    const uint32_t g = static_cast<uint32_t>(warp - kHalf), span = GF == 0 ? kSmall : kLarge;
    const uint32_t ring = lab::smem(words) + kRingsAt + g * kRing;
    uint32_t at = ((blockIdx.x * kHalf + g) * 64u * 512u) & (span - 1);
    int n = 0;
#pragma unroll 1
    while (ROLE == 3 ? *done < kHalf : n < kBatches) {
#pragma unroll
      for (int u = 0; u < kBatch; ++u)
        fold ^= global16<GF>(table + ((at + 512u * u) & (span - 1)) + lane_stride(GF) * lane,
                             ring + 4096u * (n & 1) + 512u * u + lane_stride(GF) * lane);
      if constexpr (GF >= 3) asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;" ::: "memory");
      at = (at + 512u * kBatch) & (span - 1);
      ++n;
    }
    if constexpr (GF >= 3) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if (lane == 0) done_n[blockIdx.x * kShareWarps + warp] = n;
  }
  clock.stop(t);
  lab::sink(out, fold);
}

//: one sharing variant: the ldmatrix warps' cycles a wavefront (roles 1, 3) and the stream's bytes a cycle (2, 3), each
//: over its own warps' span, the mean over SMs; role 3 also the stream's pipe cycles a 128 bytes against `alone`, the
//: ldmatrix warps' cycles a wavefront alone. Returns the ldmatrix warps' median (role 1) or the pipe cycles' (3).
template <int GF, int ROLE>
double share_form(const lab::Bench& b, const uint8_t* table, int* done_n, double alone = 0.0) {
  const std::string name = lab::kernel("share", {GF, ROLE});
  if (ROLE & 1) b.expect(name, "LDSM.16.M88.4", ">=", kUnroll);
  if (ROLE & 2) b.expect(name, GF >= 3 ? "LDGSTS" : "LDG.E", ">=", kBatch);
  //: a stream into registers folds its batch's loads at the batch's end: its 8 in flight are the rate it measures
  if ((ROLE & 2) && GF < 3) b.expect(name, "LOAD_IN_TRIP", "<=", kBatch);
  if (b.expect_only) return 0.0;
  LAB_CHECK(cudaFuncSetAttribute(share<GF, ROLE>, cudaFuncAttributeMaxDynamicSharedMemorySize, kShareBytes));
  lab::Samples bytes;
  const lab::Samples ldsm = b.variant(
      [&] { share<GF, ROLE><<<b.sms, 32 * kShareWarps, kShareBytes>>>(kIters, table, b.times, b.sinks, done_n); },
      [&] {
        std::vector<long long> h(static_cast<size_t>(b.sms) * kShareWarps * 2);
        std::vector<int> n(static_cast<size_t>(b.sms) * kShareWarps);
        LAB_CHECK(cudaMemcpy(h.data(), b.times, h.size() * sizeof(long long), cudaMemcpyDeviceToHost));
        LAB_CHECK(cudaMemcpy(n.data(), done_n, n.size() * sizeof(int), cudaMemcpyDeviceToHost));
        const auto span = [&](int sm, int first) {
          long long lo = h[2 * (sm * kShareWarps + first)], hi = h[2 * (sm * kShareWarps + first) + 1];
          for (int w = first + 1; w < first + kHalf; ++w) {
            lo = std::min(lo, h[2 * (sm * kShareWarps + w)]);
            hi = std::max(hi, h[2 * (sm * kShareWarps + w) + 1]);
          }
          return double(hi - lo);
        };
        double cyc = 0, rate = 0;
        for (int sm = 0; sm < b.sms; ++sm) {
          cyc += span(sm, 0) / (double(kHalf) * kIters * kUnroll * 4);
          double moved = 0;
          for (int w = kHalf; w < kShareWarps; ++w) moved += double(n[sm * kShareWarps + w]) * kBatch * 32 * lane_bytes(GF);
          rate += moved / span(sm, kHalf);
        }
        bytes.v.push_back(rate / b.sms);
        return cyc / b.sms;
      });
  const std::string beside = ROLE == 1 ? "ldmatrix.x4 alone, 8 of 16 warps" : "ldmatrix.x4 beside " +
                                                                                    std::string(kGlobalName[GF]);
  const std::string stream = std::string(kGlobalName[GF]) + (ROLE == 3 ? ", beside ldmatrix.x4" : ", alone");
  if (ROLE & 1) {
    b.unchecked(beside, "a rate probe: its loads fold into a sink");
    b.record(beside, "cycles a wavefront", ldsm);
  }
  if (ROLE & 2) {
    b.unchecked(stream, "a rate probe: its loads fold into a sink");
    b.record(stream, "bytes a cycle", bytes);
  }
  if (ROLE == 2 && GF == 3) {
    //: the global path's price of a line from L2 with every SM streaming
    lab::Samples line;
    for (const double v : bytes.v) line.v.push_back(128.0 / v);
    const std::string row = "cycles a 128 B from L2: cp.async.cg alone, every SM streaming";
    b.unchecked(row, "a rate probe: its copies fold into a sink");
    b.record(row, "cycles a 128 B", line);
  }
  if (ROLE != 3) return ldsm.median();
  lab::Samples pipe;
  for (size_t i = 0; i < ldsm.v.size(); ++i) pipe.v.push_back((1.0 - alone / ldsm.v[i]) / (bytes.v[i] / 128.0));
  const std::string row = "pipe cycles a 128 B: " + std::string(kGlobalName[GF]);
  b.unchecked(row, "a rate probe: its loads fold into a sink");
  b.record(row, "cycles a 128 B", pipe);
  return pipe.median();
}

template <int GF>
double shared_by(const lab::Bench& b, const uint8_t* table, int* done_n, double alone) {
  share_form<GF, 2>(b, table, done_n);
  return share_form<GF, 3>(b, table, done_n, alone);
}

}  // namespace smem_rates

int main(int argc, char** argv) {
  using namespace smem_rates;
  lab::Bench b(argc, argv);
  for (int warps : {8, 16}) {
    form<0>(b, warps);
    form<1>(b, warps);
    form<2>(b, warps);
    form<3>(b, warps);
    form<4>(b, warps);
    form<5>(b, warps);
    form<6>(b, warps);
    form<7>(b, warps);
    form<8>(b, warps);
    form<9>(b, warps);
    form<10>(b, warps);
    form<11>(b, warps);
    if (b.expect_only) break;
  }
  uint8_t* table = nullptr;
  int* done_n = nullptr;
  if (!b.expect_only) {
    LAB_CHECK(cudaMalloc(&table, kLarge));
    LAB_CHECK(cudaMemset(table, 0x5a, kLarge));
    LAB_CHECK(cudaMalloc(&done_n, sizeof(int) * b.sms * kShareWarps));
  }
  const double alone = share_form<0, 1>(b, table, done_n);
  const double hit = shared_by<0>(b, table, done_n, alone);
  shared_by<1>(b, table, done_n, alone);
  const double from_l2 = shared_by<2>(b, table, done_n, alone);
  shared_by<3>(b, table, done_n, alone);
  shared_by<4>(b, table, done_n, alone);
  shared_by<5>(b, table, done_n, alone);
  shared_by<6>(b, table, done_n, alone);
  shared_by<7>(b, table, done_n, alone);
  if (b.expect_only) return 0;
  const std::string fill = "pipe cycles a 128 B a load from L2 adds over an L1 hit (ld.global.cg less ld.global.nc)";
  b.unchecked(fill, "the difference of two rate probes' medians");
  b.record(fill, "cycles a 128 B", lab::Samples{{from_l2 - hit}});
}
