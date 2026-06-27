#include "agv_common/validation.hpp"

#include "agv_common/transition.hpp"

namespace agv_common {

namespace {

bool is_valid_heading(int heading)
{
  return 0 <= heading && heading < 4;
}

bool has_duplicate_cells(const Config& config)
{
  for (std::size_t i = 0; i < config.size(); ++i) {
    const Cell cell_i = state_cell(config[i]);
    for (std::size_t j = i + 1; j < config.size(); ++j) {
      if (cell_i == state_cell(config[j])) {
        return true;
      }
    }
  }
  return false;
}

bool moved_into_vacated_cell(
    const Cell& from,
    const Cell& to,
    const Cell& other_from,
    const Cell& other_to)
{
  return !(from == to) && !(other_from == other_to) && to == other_from;
}

}  // namespace

bool is_valid_transition(const Problem& problem, const State& from, const State& to)
{
  if (!is_valid_heading(from.heading) || !is_valid_heading(to.heading)) {
    return false;
  }
  return apply_action(problem, from, Action::kForward) == to ||
         apply_action(problem, from, Action::kTurnLeft) == to ||
         apply_action(problem, from, Action::kTurnRight) == to ||
         apply_action(problem, from, Action::kWait) == to;
}

bool is_conflict_free_step(const Config& from, const Config& to, std::string* error)
{
  if (from.size() != to.size()) {
    if (error != nullptr) {
      *error = "step_size_mismatch";
    }
    return false;
  }
  if (has_duplicate_cells(from)) {
    if (error != nullptr) {
      *error = "prev_vertex_conflict";
    }
    return false;
  }
  if (has_duplicate_cells(to)) {
    if (error != nullptr) {
      *error = "next_vertex_conflict";
    }
    return false;
  }
  for (std::size_t i = 0; i < to.size(); ++i) {
    const Cell from_i = state_cell(from[i]);
    const Cell to_i = state_cell(to[i]);
    for (std::size_t j = i + 1; j < to.size(); ++j) {
      const Cell from_j = state_cell(from[j]);
      const Cell to_j = state_cell(to[j]);
      if (to_i == from_j && to_j == from_i) {
        if (error != nullptr) {
          *error = "swap_conflict";
        }
        return false;
      }
      if (moved_into_vacated_cell(from_i, to_i, from_j, to_j) ||
          moved_into_vacated_cell(from_j, to_j, from_i, to_i)) {
        if (error != nullptr) {
          *error = "follower_conflict";
        }
        return false;
      }
    }
  }
  return true;
}

bool is_valid_solution_prefix(const Problem& problem, const Solution& solution)
{
  if (solution.empty() || solution.front() != problem.starts) {
    return false;
  }
  if (has_duplicate_cells(solution.front())) {
    return false;
  }
  for (const auto& config : solution) {
    if (config.size() != problem.starts.size()) {
      return false;
    }
    for (const auto& state : config) {
      if (!is_valid_heading(state.heading) || !is_free(problem, state_cell(state))) {
        return false;
      }
    }
  }
  for (std::size_t step = 1; step < solution.size(); ++step) {
    const auto& prev = solution[step - 1];
    const auto& next = solution[step];
    for (std::size_t agent = 0; agent < next.size(); ++agent) {
      if (!is_valid_transition(problem, prev[agent], next[agent])) {
        return false;
      }
    }
    if (!is_conflict_free_step(prev, next)) {
      return false;
    }
  }
  return true;
}

bool is_solved_solution(const Problem& problem, const Solution& solution)
{
  if (!is_valid_solution_prefix(problem, solution)) {
    return false;
  }
  const auto& final_config = solution.back();
  if (final_config.size() != problem.goals.size()) {
    return false;
  }
  for (std::size_t agent = 0; agent < final_config.size(); ++agent) {
    if (!(state_cell(final_config[agent]) == problem.goals[agent])) {
      return false;
    }
  }
  return true;
}

}  // namespace agv_common
