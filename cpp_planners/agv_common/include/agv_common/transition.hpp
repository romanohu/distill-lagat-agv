#pragma once

#include <optional>

#include "agv_common/types.hpp"

namespace agv_common {

bool in_bounds(const Problem& problem, const Cell& cell);
bool is_free(const Problem& problem, const Cell& cell);
std::optional<State> apply_action(const Problem& problem, const State& state, Action action);
int manhattan(const Cell& lhs, const Cell& rhs);
Cell state_cell(const State& state);

}  // namespace agv_common
