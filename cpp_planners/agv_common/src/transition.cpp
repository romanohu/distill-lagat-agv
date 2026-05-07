#include "agv_common/transition.hpp"

#include <cstdlib>

namespace agv_common {

namespace {

bool is_valid_heading(int heading)
{
  return 0 <= heading && heading < 4;
}

}  // namespace

bool in_bounds(const Problem& problem, const Cell& cell)
{
  return 0 <= cell.row && cell.row < problem.height && 0 <= cell.col && cell.col < problem.width;
}

bool is_free(const Problem& problem, const Cell& cell)
{
  return in_bounds(problem, cell) && problem.obstacles.find(cell) == problem.obstacles.end();
}

std::optional<State> apply_action(const Problem& problem, const State& state, Action action)
{
  if (!is_valid_heading(state.heading)) {
    return std::nullopt;
  }
  if (!is_free(problem, state_cell(state))) {
    return std::nullopt;
  }

  State next{state.row, state.col, state.heading};
  const Cell current = state_cell(next);

  if (action == Action::kForward) {
    static constexpr int kDr[4] = {-1, 0, 1, 0};
    static constexpr int kDc[4] = {0, 1, 0, -1};
    const Cell target{next.row + kDr[next.heading], next.col + kDc[next.heading]};
    if (is_free(problem, target)) {
      next.row = target.row;
      next.col = target.col;
    }
    return next;
  }
  if (action == Action::kTurnLeft) {
    next.heading = (next.heading + 3) % 4;
    return next;
  }
  if (action == Action::kTurnRight) {
    next.heading = (next.heading + 1) % 4;
    return next;
  }
  if (action == Action::kWait) return next;
  return std::nullopt;
}

int manhattan(const Cell& lhs, const Cell& rhs)
{
  return std::abs(lhs.row - rhs.row) + std::abs(lhs.col - rhs.col);
}

Cell state_cell(const State& state)
{
  return Cell{state.row, state.col};
}

}  // namespace agv_common
