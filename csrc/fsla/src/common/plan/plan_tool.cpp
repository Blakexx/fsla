// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PLANNER ON A SYNTHETIC ENVIRONMENT (docs/specs/interface/descriptors.md)
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "plan/arm_family.h"
#include "plan/carry_work.h"
#include "plan/decode/contract.h"
#include "plan/decode_launch.h"
#include "plan/planner.h"
#include "plan/prefill/contract.h"
#include "plan/carry_plan.h"
#include "plan/prefill_launch.h"
#include "plan/segments.h"

namespace {

using fsla::plan::Named;
using Decode = fsla::plan::decode::Kernel;
using Prefill = fsla::plan::prefill::Kernel;

[[noreturn]] void refuse(const std::string& why) {
  std::fprintf(stderr, "plan_tool: %s\n", why.c_str());
  std::exit(1);
}

Named parse(const std::string& text, std::vector<std::string>& keep) {
  Named out;
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find(',', at);
    if (end == std::string::npos) end = text.size();
    std::string cell = text.substr(at, end - at);
    std::size_t eq = cell.find('=');
    if (eq == std::string::npos) refuse("'" + cell + "' is no name=value");
    keep.push_back(cell.substr(0, eq));
    out.emplace_back(std::string_view(keep.back()), std::stoll(cell.substr(eq + 1)));
    at = end + 1;
  }
  return out;
}

//: the numbers `values[0 .. levels)` as a comma list
template <typename T>
std::string list_of(const T* values, int levels) {
  std::string out;
  for (int l = 0; l < levels; ++l) out += (l ? "," : "") + std::to_string(values[l]);
  return out;
}

//: `values[0 .. levels)` as a JSON list
template <typename T>
std::string json_list(const T* values, int levels) {
  return "[" + list_of(values, levels) + "]";
}

//: the launch's host half of a prefill call as JSON members, `separator` between them (`window` and `windows` follow, the descriptor's)
void print_launch_fields(const fsla::plan::PrefillLaunch& p, const char* separator) {
  const auto n = [](std::int64_t v) { return std::to_string(v); };
  std::printf("\"levels\": %s%s", n(p.levels).c_str(), separator);
  std::printf("\"width_bits\": %s%s", json_list(p.width_bits, p.levels).c_str(), separator);
  std::printf("\"leaves\": %s%s", n(p.leaves).c_str(), separator);
  std::printf("\"dv\": %s%s", n(p.dv).c_str(), separator);
  std::printf("\"slices\": %s%s", n(p.slices).c_str(), separator);
  std::printf("\"leaf_budget\": %s%s", n(p.leaf_budget).c_str(), separator);
  std::printf("\"cta_leaves\": %s%s", n(p.cta_leaves).c_str(), separator);
  std::printf("\"ctas_per_head\": %s", n(p.ctas_per_head).c_str());
}

//: the launch of a prefill call as JSON, from the facts given: the planner's verdict on the call (held,
//: owed with its kernels, or outside) is printed beside it, never a gate on it
void print_launch(const fsla::plan::PrefillDescriptor& device, const Named& call,
                  const std::string& model) {
  using namespace fsla::plan;
  PrefillDescriptor d = device;
  for (const auto& [name, value] : call) {
    if (!Prefill::is_call(name) || Prefill::is_set(name)
        || !d.assign(name, Interval{value, value})) {
      refuse("the call names '" + std::string(name) + "', which is no fact a call supplies");
    }
  }
  for (std::string_view name : Prefill::fact_names) {
    bool supplied = false;
    for (const auto& cell : call) supplied |= cell.first == name;
    if (Prefill::is_call(name) && !supplied) {
      refuse("the call states no value for '" + std::string(name) + "'");
    }
  }
  const Planned<Prefill> verdict = describe<Prefill>(device, call, model);
  std::string kernels;
  for (const std::string& k : verdict.owed) {
    kernels += (kernels.empty() ? "\"" : ", \"") + k + "\"";
  }
  std::string held = "owed";
  if (verdict.ok()) held = "built";
  if (!verdict.ok() && verdict.owed.empty()) held = "outside the contract";
  const PrefillLaunch p = prefill_launch(d);
  std::printf("{\"kernels\": \"%s\",\n \"owed\": [%s],\n ", held.c_str(), kernels.c_str());
  print_launch_fields(p, ",\n ");
  std::printf(",\n \"inner\": %d,\n \"window\": %d,\n \"windows\": %lld}\n", p.inner, p.window,
              static_cast<long long>(p.windows));
}

//: THE DECODE KERNEL ON A DEVICE AND A CALL: the descriptor, the arm, the launch's arguments and its layout
void print_decode(const Named& device_facts, const Named& call_facts, const std::string& model) {
  const auto device = fsla::plan::device_descriptor<Decode>(device_facts, model);
  if (!device.ok()) refuse(device.refusal);
  const auto call = fsla::plan::describe<Decode>(device.descriptor, call_facts, model);
  if (!call.ok()) refuse(call.refusal);
  const auto launch = fsla::plan::decode_launch(call.descriptor);
  const auto& arm = launch.arm;
  const auto& args = launch.args;

  std::printf("descriptor: %s\n", fsla::plan::spell<Decode>(call.descriptor).c_str());
  std::printf("arm: d_v=%d levels=%d group=%d\n", arm.d_v, arm.levels, arm.group);
  std::printf("args: cc=%d threads=%d pad=%d sms=%d\n", args.cc, args.threads, args.pad, args.sms);
  std::printf(
      "levels: widths=%s row_offsets=%s stored=%s\n", list_of(args.widths, arm.levels).c_str(),
      list_of(args.row_offsets, arm.levels).c_str(), list_of(args.stored, arm.levels).c_str());
  std::printf("layout: leaves=%lld atoms=%lld total_rows=%d\n",
              static_cast<long long>(launch.layout.leaves),
              static_cast<long long>(launch.layout.atoms), launch.layout.total_rows);
}

//: THE WIDTHS OF A LAUNCH'S LEVELS, a comma list
std::vector<std::int64_t> parse_widths(const std::string& text) {
  std::vector<std::int64_t> out;
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find(',', at);
    if (end == std::string::npos) end = text.size();
    out.push_back(std::stoll(text.substr(at, end - at)));
    at = end + 1;
  }
  return out;
}

//: THE SEGMENT PLANS of calls (`length,max_tokens,max_heads,batch,heads,window`, `;` between them; a maximum 0 is no limit): a line of JSON each, `steps` 0 where the call has no plan
void print_segments(const std::string& text) {
  std::size_t at = 0;
  while (at <= text.size()) {
    std::size_t end = text.find(';', at);
    if (end == std::string::npos) end = text.size();
    const std::vector<std::int64_t> v = parse_widths(text.substr(at, end - at));
    if (v.size() != 6 || v[0] < 1 || v[1] < fsla::plan::kNoMaximum || v[2] < fsla::plan::kNoMaximum
        || v[3] < 1 || v[4] < 1 || v[5] < 1) {
      refuse(
          "--segments takes length,max_tokens,max_heads,batch,heads,window (a maximum 0: no limit)");
    }
    const auto plan =
        fsla::plan::segment_plan(v[0], v[1], v[2], v[3], v[4], static_cast<int>(v[5]));
    std::printf("{\"steps\":%lld,\"tokens\":%lld,\"sequences\":%lld,\"heads\":%lld}\n",
                static_cast<long long>(plan.steps), static_cast<long long>(plan.tokens),
                static_cast<long long>(plan.sequences), static_cast<long long>(plan.heads));
    at = end + 1;
  }
}

//: a step's shape and the two numbers that follow it on the command line
struct StepText {
  fsla::plan::StepShape shape;
  std::int64_t first;
  std::int64_t second;
};

//: A STEP'S SHAPE and its two last numbers from `widths/masked/heads/value_width/n/window` (comma lists, the read side first), refused by `flag` naming `form`
StepText parse_step(const std::string& text, const char* flag, const char* form) {
  using namespace fsla::plan;
  std::vector<std::vector<std::int64_t>> part;
  std::size_t at = 0;
  while (at <= text.size()) {
    std::size_t end = text.find('/', at);
    if (end == std::string::npos) end = text.size();
    part.push_back(parse_widths(text.substr(at, end - at)));
    at = end + 1;
  }
  const bool sized = part.size() == 6 && part[1].size() == kPlanSides
                     && part[2].size() == kPlanSides && part[3].size() == 1 && part[4].size() == 1
                     && part[5].size() == 1;
  if (!sized) refuse(std::string(flag) + " takes " + form);
  const StepShape s = step_shape(part[0].data(), static_cast<std::int64_t>(part[0].size()),
                                 part[1].data(), part[2].data(), part[3][0]);
  if (s.levels < 1) refuse(std::string(flag) + ": a part of the shape is outside the op's");
  return {s, part[4][0], part[5][0]};
}

//: A STEP'S BYTES (`widths/masked/heads/value_width/windows/window`): its workspace and its operands, one JSON line
void print_step(const std::string& text) {
  using namespace fsla::plan;
  const StepText t = parse_step(text, "--step", "widths/masked/heads/value_width/windows/window");
  const int window = static_cast<int>(t.second);
  std::printf("{\"workspace\":%lld,\"operands\":%lld}\n",
              static_cast<long long>(workspace_bytes(t.shape, t.first, window)),
              static_cast<long long>(operand_bytes(t.shape, t.first, window)));
}

//: A STEP'S POLICY under a byte limit (`widths/masked/heads/value_width/limit/window`): the most tokens and write heads a step (0: no limit), one JSON line, `tokens` 0 where no step fits
void print_policy(const std::string& text) {
  using namespace fsla::plan;
  const StepText t = parse_step(text, "--policy", "widths/masked/heads/value_width/limit/window");
  const StepPolicy p = step_policy_within(t.shape, t.first, static_cast<int>(t.second));
  std::printf("{\"tokens\":%lld,\"heads\":%lld}\n", static_cast<long long>(p.tokens),
              static_cast<long long>(p.heads));
}

//: THE PLAN'S WORKSPACE of one call (`widths/masked/heads/tokens/window`: the levels' digits, each side's masked levels as a bit a level and its batch-heads,
//: the read side first, comma lists; the tokens a head; the card's window), as one line of JSON: the regions' byte offsets a level-side (`side * 4 + level`,
//: -1 where none), the token words a range, the writers' items, the bytes -- see docs/specs/kernels/planning-launch.md
void print_carry_plan(const std::string& text) {
  using namespace fsla::plan;
  std::vector<std::vector<std::int64_t>> part;
  for (std::size_t at = 0; at <= text.size();) {
    std::size_t end = text.find('/', at);
    if (end == std::string::npos) end = text.size();
    std::vector<std::int64_t> values;
    for (std::size_t v = at; v <= end;) {
      std::size_t comma = text.find(',', v);
      if (comma == std::string::npos || comma > end) comma = end;
      if (comma == v) refuse("--carry-plan: an empty number in '" + text + "'");
      values.push_back(std::stoll(text.substr(v, comma - v)));
      v = comma + 1;
    }
    part.push_back(values);
    at = end + 1;
  }
  if (part.size() != 5 || part[0].empty() || part[0].size() > kCarryMaxLevels
      || part[1].size() != kPlanSides || part[2].size() != kPlanSides || part[3].size() != 1
      || part[4].size() != 1) {
    refuse(
        "--carry-plan takes widths/masked/heads/tokens/window: 1 to 4 widths, two masked bit sets and two batch-head counts (the read side first)");
  }

  const int levels = static_cast<int>(part[0].size());
  int bits[kCarryMaxLevels] = {};
  for (int l = 0; l < levels; ++l) {
    bits[l] = carry_width_bits(part[0][static_cast<std::size_t>(l)]);
    if (bits[l] <= 0) refuse("--carry-plan: a level's width is a power of two from 2 to 256");
  }
  const int masked[kPlanSides] = {static_cast<int>(part[1][0]), static_cast<int>(part[1][1])};
  const std::int64_t heads[kPlanSides] = {part[2][0], part[2][1]};
  if (heads[0] < 1 || heads[1] < 1 || part[3][0] < 1 || part[4][0] < 32 || part[4][0] % 32 != 0) {
    refuse("--carry-plan: batch-heads and tokens are 1 or more, the window a multiple of 32");
  }
  const CarryPlanLayout p =
      carry_plan_layout(levels, bits, masked, heads, part[3][0], static_cast<int>(part[4][0]));
  std::string regions = "[";
  for (int s = 0; s < kPlanLevelSides; ++s)
    regions += (s ? ", " : "") + std::to_string(p.region[s]);
  std::printf("{\"regions\": %s], \"words\": %lld, \"items\": %lld, \"bytes\": %lld}\n",
              regions.c_str(), static_cast<long long>(p.words), static_cast<long long>(p.items),
              static_cast<long long>(p.bytes));
}

//: a work's numbers as a JSON object: its streams' cycles by name and the quantities they are priced from (`CarryCounts`)
std::string work_json(const fsla::plan::CarryWork& w) {
  const fsla::plan::CarryCounts& n = w.n;
  char text[1024];
  std::snprintf(
      text, sizeof text,
      "{\"tensor\": %.17g, \"smem\": %.17g, \"issue\": %.17g, \"drain\": %.17g, \"l2\": %.17g, "
      "\"counts\": {\"steps\": %.17g, \"b_bytes\": %.17g, \"staged_reads\": %.17g, \"cg_bytes\": %.17g, "
      "\"ca_bytes\": %.17g, \"slot_bytes\": %.17g, \"image_bytes\": %.17g, \"range_lines\": %.17g, "
      "\"issue\": %.17g, \"supply_issue\": %.17g, \"l2_bytes\": %.17g, \"add_bytes\": %.17g, "
      "\"lists\": %.17g, \"list_tokens\": %.17g}}",
      w.cost[0], w.cost[1], w.cost[2], w.cost[3], w.cost[4], n.steps, n.b_bytes, n.staged_reads,
      n.cg_bytes, n.ca_bytes, n.slot_bytes, n.image_bytes, n.range_lines, n.issue, n.supply_issue,
      n.l2_bytes, n.add_bytes, n.lists, n.list_tokens);
  return text;
}

constexpr const char* kCarryStreamNames[] = {"tensor", "smem", "issue", "drain", "l2", "hbm"};

//: THE CARRY'S CARVE of one call (`widths/write/read/heads,tokens,dv,budget,head_dv,write_heads,inner/mapping,fold_cap[/box[/fold_tile/read_tile]]`): the
//: search's box, or the given box solved, or the given tiles priced, by the work function and again over the device's tile tables, as one line of JSON; with
//: the call's CTAs, windows, HBM bytes and the L2's table, and the card's SMs, clock and window, the work the floor gates declare (measure/floors/carry_work.py,
//: carry_plan_work.py)
void print_carry_carve(const std::string& text) {
  using namespace fsla::plan;
  std::vector<std::vector<std::int64_t>> part;
  for (std::size_t at = 0; at <= text.size();) {
    std::size_t end = text.find('/', at);
    if (end == std::string::npos) end = text.size();
    part.push_back(parse_widths(text.substr(at, end - at)));
    at = end + 1;
  }
  const std::size_t levels = part.empty() ? 0 : part[0].size();
  const bool sized = (part.size() == 5 || part.size() == 6 || part.size() == 8) && levels >= 1
                     && levels <= kCarryMaxLevels && part[1].size() == levels
                     && part[2].size() == levels && part[3].size() == 7 && part[4].size() == 2
                     && (part.size() < 6 || part[5].size() == levels)
                     && (part.size() < 8 || (part[6].size() == levels && part[7].size() == levels));
  if (!sized) {
    refuse(
        "--carry-carve takes widths/write/read/heads,tokens,dv,budget,head_dv,write_heads,inner/"
        "mapping,fold_cap[/box[/fold_tile/read_tile]], densities in 256ths");
  }
  CarryCell c{};
  c.levels = static_cast<int>(levels);
  for (std::size_t l = 0; l < levels; ++l) {
    c.width[l] = static_cast<int>(part[0][l]);
    c.write_p[l] = static_cast<double>(part[1][l]) / 256;
    c.read_p[l] = static_cast<double>(part[2][l]) / 256;
  }
  c.heads = static_cast<int>(part[3][0]);
  c.tokens = part[3][1];
  c.dv = static_cast<int>(part[3][2]);
  c.budget = static_cast<int>(part[3][3]);
  c.inner = static_cast<int>(part[3][6]);
  if (carry_step_index(c.dv) < 0) refuse("--carry-carve: a channel share is 8, 16, 32 or 64");
  if (c.heads < 1 || c.heads > kCarryMaxReadHeads)
    refuse("--carry-carve: a write head has 1 to 8 read heads (the interface's)");
  if (c.inner < 0 || c.inner >= c.levels)
    refuse("--carry-carve: the innermost level is one of the levels");
  if (part[4][0] != 0 && part[4][0] != 1)
    refuse("--carry-carve: the fold's mapping is 0 (square) or 1 (along the inner level)");
  const CarryForm f{static_cast<CarryMapping>(part[4][0]), static_cast<int>(part[4][1])};
  const CarryRates r = carry_card_rates();
  const CarryDirect direct{&c, &r, &f};

  //: the device's table, built as its threads build it: each side's factor table, its keys' shares (from it) and binomials (their chunks counted), then every
  //: priced code's entry at its key's
  const CarryCodes k = carry_codes_of(c);
  const int codes = k.count;
  double factors[2][kCarryMaxLevels * kCarryFactors];
  for (int side = kCarryFold; side <= kCarryRead; ++side) {
    for (int b = 0; b < kCarryFactors; ++b) carry_side_factors(c, side, b, factors[side]);
  }
  std::vector<double> cells(static_cast<std::size_t>(2) * kCarryEntry * codes, 0.0);
  const auto row = [&](int side, int which, int code) -> double& {
    return cells[static_cast<std::size_t>(carry_table_at(codes, side, code, which))];
  };
  std::int64_t entries = 0, keys = 0, sums = 0, chunks = 0, most_chunks = 0;
  for (int side = kCarryFold; side <= kCarryRead; ++side) {
    const std::int64_t n = carry_side_n(c, r, side);
    for (int code = 0; code < codes; ++code) {
      const CarryItem it = carry_item(c, f, k, factors[side], side, code);
      if (!it.priced || it.key != code) continue;
      const double P = it.p;
      const CarryKeySum sum = carry_key_sum(n, P);
      row(side, kCarryRowP, code) = P;
      row(side, kCarryRowE, code) = carry_e_ceil(n, P, carry_side_k(side));
      ++keys;
      sums += sum.chunks > 0 ? 1 : 0;
      chunks += sum.chunks;
      most_chunks = sum.chunks > most_chunks ? sum.chunks : most_chunks;
    }
    for (int code = 0; code < codes; ++code) {
      const CarryItem it = carry_item(c, f, k, factors[side], side, code);
      if (!it.priced) continue;
      const double P = row(side, kCarryRowP, it.key), E = row(side, kCarryRowE, it.key);
      const CarryWork w = carry_entry(c, r, f, side, it.t, P, E);
      for (int s = 0; s < kCarryStreams; ++s) row(side, s, code) = w.cost[s];
      row(side, kCarryRowP, code) = P;
      ++entries;
    }
  }
  const CarryTable table{cells.data(), codes};

  CarrySolve s{};
  int boxes = 1, most_grows = 0, most_nodes = 0;
  std::int64_t grows = 0;
  bool agree = true;
  const auto same = [](const CarrySolve& a, const CarrySolve& b) {
    bool out = a.cycles == b.cycles && a.stream == b.stream;
    for (int l = 0; l < kCarryMaxLevels; ++l) {
      out = out && a.box[l] == b.box[l] && a.fold_tile[l] == b.fold_tile[l]
            && a.read_tile[l] == b.read_tile[l];
    }
    return out;
  };
  if (part.size() == 8) {
    for (std::size_t l = 0; l < levels; ++l) {
      s.box[l] = static_cast<int>(part[5][l]);
      s.fold_tile[l] = static_cast<int>(part[6][l]);
      s.read_tile[l] = static_cast<int>(part[7][l]);
    }
    for (std::size_t l = levels; l < kCarryMaxLevels; ++l)
      s.box[l] = s.fold_tile[l] = s.read_tile[l] = 1;
    s.fold = carry_fold(c, r, f, s.fold_tile);
    s.read = carry_read(c, r, s.read_tile);
    s.publish = carry_publish(c, r);
    s.total = carry_add(carry_add(s.fold, s.read), s.publish);
    s.cycles = carry_binding(s.total.cost, carry_scales(c, r), &s.stream);
  } else if (part.size() == 6) {
    int box[kCarryMaxLevels] = {1, 1, 1, 1};
    for (std::size_t l = 0; l < levels; ++l) box[l] = static_cast<int>(part[5][l]);
    s = carry_solve(c, r, f, k, direct, box);
    const CarrySolve t = carry_solve(c, r, f, k, table, box);
    grows = most_grows = t.grows;
    most_nodes = t.nodes;
    agree = same(s, t);
  } else {
    s = carry_search(c, r, f, direct, &boxes, nullptr, nullptr);
    const CarrySolve t = carry_search(c, r, f, table, nullptr, &most_grows, &most_nodes);
    for (int code = 0; code < codes; ++code) {
      int box[kCarryMaxLevels];
      if (carry_box_at(c, k, code, box)) grows += carry_solve(c, r, f, k, table, box).grows;
    }
    agree = same(s, t);
  }
  const CarryFloor fl = carry_call_floor(c, r, s.total, static_cast<int>(part[3][4]), part[3][5]);
  std::string rows;
  for (int i = 0; i < kCarryStreams + 1; ++i) {
    char one[64];
    std::snprintf(one, sizeof one, "%s\"%s\": %.17g", i ? ", " : "", kCarryStreamNames[i],
                  fl.rows[i]);
    rows += one;
  }
  const int L = c.levels;
  std::printf(
      "{\"box\": %s, \"fold_box\": %s, \"fold_tile\": %s, \"read_tile\": %s, \"binding\": \"%s\", "
      "\"cycles\": %.17g, \"fold\": %s, \"read\": %s, \"publish\": %s, \"total\": %s, "
      "\"call\": {\"us\": %.17g, \"binding\": \"%s\", \"rows\": {%s}, \"ctas\": %lld, \"waves\": %lld, "
      "\"windows\": %lld, \"hbm_read_bytes\": %.17g, \"l2_footprint\": %.17g, \"sms\": %d, \"clock_ghz\": %.17g, \"window\": %d}, "
      "\"search\": {\"boxes\": %d, \"codes\": %d, \"entries\": %lld, \"keys\": %lld, "
      "\"sums\": %lld, \"chunks\": %lld, \"most_chunks\": %lld, \"grows\": %lld, \"most_grows\": %d, "
      "\"most_nodes\": %d, "
      "\"tables_agree\": %s}}\n",
      json_list(s.box, L).c_str(), json_list(s.fold_box, L).c_str(),
      json_list(s.fold_tile, L).c_str(), json_list(s.read_tile, L).c_str(),
      kCarryStreamNames[s.stream], s.cycles, work_json(s.fold).c_str(), work_json(s.read).c_str(),
      work_json(s.publish).c_str(), work_json(s.total).c_str(), fl.us, kCarryStreamNames[fl.row],
      rows.c_str(), static_cast<long long>(fl.ctas), static_cast<long long>(fl.waves),
      static_cast<long long>(fl.windows),
      carry_hbm_read_bytes(c, static_cast<int>(part[3][4]), part[3][5]), carry_l2_footprint(c),
      r.sms, r.clock_ghz, r.window, boxes, codes, static_cast<long long>(entries),
      static_cast<long long>(keys), static_cast<long long>(sums), static_cast<long long>(chunks),
      static_cast<long long>(most_chunks), static_cast<long long>(grows), most_grows, most_nodes,
      agree ? "true" : "false");
}

//: ONE ENTMAX KERNEL ON A DEVICE AND A CALL: the descriptor, the arm and the launch; `widths` (the levels' widths of the launch) are held to the launch's one width class
template <typename K>
void print_entmax(const Named& device_facts, const Named& call_facts, const std::string& model,
                  const std::string& widths_text) {
  using Family = fsla::plan::ArmFamily<K>;
  const auto device = fsla::plan::device_descriptor<K>(device_facts, model);
  if (!device.ok()) refuse(device.refusal);
  const auto call = fsla::plan::describe<K>(device.descriptor, call_facts, model);
  if (!call.ok()) refuse(call.refusal);
  const auto launch = fsla::plan::entmax_launch<K>(call.descriptor);
  const auto key = Family::key(launch.arm);

  std::printf("descriptor: %s\n", fsla::plan::spell<K>(call.descriptor).c_str());
  std::string arm;
  for (std::size_t i = 0; i < key.size(); ++i) {
    arm += (i ? " " : "") + std::string(Family::fields[i]) + "=" + std::to_string(key[i]);
  }
  std::printf("arm: %s\n", arm.c_str());
  std::printf("launch: klass=%d levels=%d\n", launch.klass, launch.levels);
  if (!widths_text.empty()) {
    const std::string refusal =
        fsla::plan::entmax_class_refusal(parse_widths(widths_text), launch.klass);
    if (!refusal.empty()) refuse(refusal);
    std::printf("class: one\n");
  }
}

//: THE FOUR ENTMAX KERNELS: `run` is called with the definition of the one named `kernel`, if it is one of them
template <typename Run>
bool with_entmax_kernel(const std::string& kernel, Run run) {
  using namespace fsla::plan;
  const auto each = [&](auto k) {
    if (kernel != decltype(k)::name) return false;
    run(k);
    return true;
  };
  return each(factor_forward::Kernel{}) || each(factor_backward::Kernel{})
         || each(softmax_forward::Kernel{}) || each(softmax_backward::Kernel{});
}

bool kernel_is_entmax(const std::string& kernel) {
  return with_entmax_kernel(kernel, [](auto) {});
}

void print_entmax_kernel(const std::string& kernel, const Named& device_facts,
                         const Named& call_facts, const std::string& model,
                         const std::string& widths_text) {
  with_entmax_kernel(kernel, [&](auto k) {
    print_entmax<decltype(k)>(device_facts, call_facts, model, widths_text);
  });
}

}  // namespace

int main(int argc, char** argv) {
  std::string kernel, device_text, call_text, model, launch_text, widths_text, segments_text,
      step_text, policy_text, carry_text, carry_plan_text;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string flag = argv[i];
    if (flag == "--carry-carve") {
      carry_text = argv[i + 1];
    } else if (flag == "--carry-plan") {
      carry_plan_text = argv[i + 1];
    } else if (flag == "--segments") {
      segments_text = argv[i + 1];
    } else if (flag == "--step") {
      step_text = argv[i + 1];
    } else if (flag == "--policy") {
      policy_text = argv[i + 1];
    } else if (flag == "--kernel") {
      kernel = argv[i + 1];
    } else if (flag == "--device") {
      device_text = argv[i + 1];
    } else if (flag == "--call") {
      call_text = argv[i + 1];
    } else if (flag == "--model") {
      model = argv[i + 1];
    } else if (flag == "--launch") {
      launch_text = argv[i + 1];
    } else if (flag == "--widths") {
      widths_text = argv[i + 1];
    } else {
      refuse("unknown argument " + flag);
    }
  }

  const bool launch_given = !kernel.empty() && !device_text.empty() && !call_text.empty();
  const bool planned = !segments_text.empty() || !step_text.empty() || !policy_text.empty()
                       || !carry_text.empty() || !carry_plan_text.empty();
  const bool alone = planned;
  if (argc % 2 == 0 || (!alone && !launch_given)) {
    refuse(
        "usage: plan_tool --kernel decode|prefill|<entmax kernel> --device name=v,... --call name=v,... [--model text] "
        "[--launch json] (prefill: the descriptor, or the launch's host half) | [--widths w,...] (an entmax kernel: the launch's "
        "levels' widths; --call takes several calls, `;` between them) | "
        "plan_tool --carry-carve widths/write/read/heads,tokens,dv,budget,head_dv,write_heads,inner/mapping,fold_cap[/box[/fold_tile/read_tile]];... "
        "(the carry's carve of a call by its work function, no device) | "
        "plan_tool --carry-plan widths/masked/heads/tokens/window;... (the planning launch's workspace of a call, no device) | "
        "plan_tool --segments length,max_tokens,max_heads,batch,heads,window;... (the segment plan of a call, no device) | "
        "plan_tool --step widths/masked/heads/value_width/windows/window (a step's bytes, no device) | "
        "plan_tool --policy widths/masked/heads/value_width/limit/window (a step's policy under a byte limit, no device)");
  }

  if (!step_text.empty()) {
    if (argc != 3) refuse("--step stands alone");
    print_step(step_text);
    return 0;
  }

  if (!policy_text.empty()) {
    if (argc != 3) refuse("--policy stands alone");
    print_policy(policy_text);
    return 0;
  }

  if (!carry_plan_text.empty()) {
    if (argc != 3) refuse("--carry-plan stands alone");
    std::size_t at = 0;
    while (at <= carry_plan_text.size()) {
      std::size_t end = carry_plan_text.find(';', at);
      if (end == std::string::npos) end = carry_plan_text.size();
      print_carry_plan(carry_plan_text.substr(at, end - at));
      at = end + 1;
    }
    return 0;
  }

  if (!carry_text.empty()) {
    if (argc != 3) refuse("--carry-carve stands alone");
    std::size_t at = 0;
    while (at <= carry_text.size()) {
      std::size_t end = carry_text.find(';', at);
      if (end == std::string::npos) end = carry_text.size();
      print_carry_carve(carry_text.substr(at, end - at));
      at = end + 1;
    }
    return 0;
  }

  if (!segments_text.empty()) {
    if (argc != 3) refuse("--segments stands alone");
    print_segments(segments_text);
    return 0;
  }

  std::vector<std::string> keep;
  keep.reserve(64);
  const Named device_facts = parse(device_text, keep);
  const std::size_t device_names = keep.size();
  if (kernel_is_entmax(kernel)) {
    //: an entmax kernel's calls, `;` between them: each printed in turn, the first refused ends the run
    std::size_t at = 0;
    while (at <= call_text.size()) {
      std::size_t end = call_text.find(';', at);
      if (end == std::string::npos) end = call_text.size();
      keep.resize(device_names);
      print_entmax_kernel(kernel, device_facts, parse(call_text.substr(at, end - at), keep), model,
                          widths_text);
      at = end + 1;
    }
    return 0;
  }

  const Named call_facts = parse(call_text, keep);
  if (kernel == "decode") {
    if (!launch_text.empty()) refuse("--launch is the prefill's");
    print_decode(device_facts, call_facts, model);
  } else if (kernel == "prefill") {
    const auto device = fsla::plan::device_descriptor<Prefill>(device_facts, model);
    if (!device.ok()) refuse(device.refusal);
    if (!launch_text.empty()) {
      if (launch_text != "json") refuse("--launch takes json");
      print_launch(device.descriptor, call_facts, model);
      return 0;
    }
    const auto call = fsla::plan::describe<Prefill>(device.descriptor, call_facts, model);
    if (!call.ok()) refuse(call.refusal);
    std::printf("descriptor: %s\n", fsla::plan::spell<Prefill>(call.descriptor).c_str());
  } else {
    refuse("no kernel '" + kernel + "': the kernels are decode, prefill and the entmax kernels");
  }
  return 0;
}
