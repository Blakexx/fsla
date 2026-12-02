// The stamped variant's host half of a launch's binding, `common/stamp_rows.cuh`'s `reach`, `hold`, `play` and `done`, driven a
// line at a time with no device (tests/unit/test_stamp_passes.py): each launch site's answer is what it issues on its stream.

#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "common/stamp_rows.cuh"

int main() {
  namespace rows = fsla::stamp_rows;
  //: the bound buffer's stand-in and a unit's row base's: a launch's unit is its index here
  static std::vector<warpline::Entry> entries;
  static char units[16];
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string op;
    in >> op;
    try {
      if (op == "bind") {
        long long capacity = 0;
        in >> capacity;
        entries.assign(static_cast<std::size_t>(capacity), warpline::Entry{});
        rows::bind_rows(entries.data(), capacity);
        std::printf("bound\n");
      } else if (op == "hold") {
        std::printf("hold %d\n", rows::hold() ? 1 : 0);
      } else if (op == "play") {
        rows::play();
        std::printf("play\n");
      } else if (op == "done") {
        rows::done();
        std::printf("done\n");
      } else if (op == "site") {
        //: `site KERNEL BLOCKS WARPS CAP UNIT`: whether the site copies its rows' base onto its stream, launches, and its first row
        std::string kernel;
        long long blocks = 0, warps = 0;
        unsigned cap = 0, unit = 0;
        in >> kernel >> blocks >> warps >> cap >> unit;
        const rows::Site site = rows::reach(kernel.c_str(), blocks, warps, cap, &units[unit % 16]);
        std::printf("site %d %d %lld\n", site.copy ? 1 : 0, site.launch ? 1 : 0,
                    static_cast<long long>(site.base - entries.data()));
      } else {
        std::printf("refused unknown op %s\n", op.c_str());
      }
    } catch (const std::exception& e) {
      std::printf("refused %s\n", e.what());
    }
    std::fflush(stdout);
  }
  return 0;
}
