// Fixture for the host clang-tidy profile (//tools/lint:clang_tidy_host_fixtures) -- must fire (readability-identifier-naming).
struct bad_type_name {
  int field;
};
constexpr int bad_constant_name = 1;

// Must NOT fire: PascalCase types, kConstants, snake_case functions
struct GoodTypeName {
  int field;
};
constexpr int kGoodConstant = 1;

int good_function(int value) {
  return value + kGoodConstant + bad_constant_name;
}
