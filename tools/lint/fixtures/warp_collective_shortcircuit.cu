// Fixture for tools/lint/rules/warp_collective_shortcircuit.yml -- must fire.
__device__ void bad(bool part, unsigned mask, int x) {
  bool r = part && lane_broadcast(x, 0);
  int t = (r ? lane_ballot(x != 0) : 0);
}
