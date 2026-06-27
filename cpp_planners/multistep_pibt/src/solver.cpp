#include "solver.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "agv_common/transition.hpp"
#include "agv_common/validation.hpp"

namespace multistep_pibt {

namespace {

using agv_common::Action;
using agv_common::Cell;
using agv_common::Config;
using agv_common::PlanResult;
using agv_common::Problem;
using agv_common::ResultStatus;
using agv_common::Solution;
using agv_common::State;

using Clock = std::chrono::steady_clock;
using DistanceTable = std::vector<std::vector<int>>;

constexpr int kInfDistance = 1'000'000;
constexpr int kNoAgent = -1;

struct Budget
{
  Clock::time_point deadline;
  bool limited = false;
};

struct Candidate
{
  State state;
  Action action = Action::kWait;
  int score = 0;
};

using MacroPath = std::vector<State>;
using ForcedNextStates = std::vector<std::optional<State>>;

struct MacroCandidate
{
  MacroPath states;
  std::vector<Action> actions;
  int score = 0;
};

struct BuildResult
{
  std::vector<Config> configs;
  std::vector<MacroPath> paths;
  bool timed_out = false;
};

bool expired(const Budget& budget)
{
  return budget.limited && Clock::now() >= budget.deadline;
}

bool same_cell(const Cell& lhs, const Cell& rhs)
{
  return lhs.row == rhs.row && lhs.col == rhs.col;
}

bool same_state(const State& lhs, const State& rhs)
{
  return lhs.row == rhs.row && lhs.col == rhs.col && lhs.heading == rhs.heading;
}

int cell_index(const Problem& problem, const Cell& cell)
{
  return cell.row * problem.width + cell.col;
}

int state_index(const Problem& problem, const State& state)
{
  return (state.row * problem.width + state.col) * 4 + state.heading;
}

bool all_at_goals(const Problem& problem, const Config& config)
{
  for (std::size_t agent = 0; agent < config.size(); ++agent) {
    if (!same_cell(agv_common::state_cell(config[agent]), problem.goals[agent])) {
      return false;
    }
  }
  return true;
}

bool has_duplicate_start_cells(const Problem& problem)
{
  std::unordered_set<int> seen;
  for (const State& state : problem.starts) {
    const int cell = cell_index(problem, agv_common::state_cell(state));
    if (!seen.insert(cell).second) return true;
  }
  return false;
}

DistanceTable compute_reverse_distances(const Problem& problem)
{
  const int state_count = problem.height * problem.width * 4;
  DistanceTable distances(
      problem.goals.size(),
      std::vector<int>(static_cast<std::size_t>(state_count), kInfDistance));
  static constexpr int kDr[4] = {-1, 0, 1, 0};
  static constexpr int kDc[4] = {0, 1, 0, -1};

  for (std::size_t agent = 0; agent < problem.goals.size(); ++agent) {
    const Cell goal = problem.goals[agent];
    if (!agv_common::is_free(problem, goal)) continue;
    std::deque<State> queue;
    for (int heading = 0; heading < 4; ++heading) {
      const State state{goal.row, goal.col, heading};
      distances[agent][static_cast<std::size_t>(state_index(problem, state))] = 0;
      queue.push_back(state);
    }

    while (!queue.empty()) {
      const State state = queue.front();
      queue.pop_front();
      const int next_distance =
          distances[agent][static_cast<std::size_t>(state_index(problem, state))] + 1;

      const State left_prev{state.row, state.col, (state.heading + 1) % 4};
      int& left_distance =
          distances[agent][static_cast<std::size_t>(state_index(problem, left_prev))];
      if (left_distance > next_distance) {
        left_distance = next_distance;
        queue.push_back(left_prev);
      }

      const State right_prev{state.row, state.col, (state.heading + 3) % 4};
      int& right_distance =
          distances[agent][static_cast<std::size_t>(state_index(problem, right_prev))];
      if (right_distance > next_distance) {
        right_distance = next_distance;
        queue.push_back(right_prev);
      }

      const Cell prev_cell{state.row - kDr[state.heading], state.col - kDc[state.heading]};
      if (agv_common::is_free(problem, prev_cell)) {
        const State forward_prev{prev_cell.row, prev_cell.col, state.heading};
        int& forward_distance =
            distances[agent][static_cast<std::size_t>(state_index(problem, forward_prev))];
        if (forward_distance > next_distance) {
          forward_distance = next_distance;
          queue.push_back(forward_prev);
        }
      }
    }
  }
  return distances;
}

int distance_to_goal(
    const Problem& problem,
    const DistanceTable& distances,
    int agent,
    const State& state)
{
  return distances[static_cast<std::size_t>(agent)]
                  [static_cast<std::size_t>(state_index(problem, state))];
}

bool starts_can_reach_goals(
    const Problem& problem,
    const DistanceTable& distances,
    int horizon)
{
  for (std::size_t agent = 0; agent < problem.starts.size(); ++agent) {
    const int distance =
        distance_to_goal(problem, distances, static_cast<int>(agent), problem.starts[agent]);
    if (distance >= kInfDistance || distance > horizon) return false;
  }
  return true;
}

int escape_distance_from_cell(
    const Problem& problem,
    const State& state,
    const Cell& blocked_cell)
{
  if (!same_cell(agv_common::state_cell(state), blocked_cell)) return 0;
  std::deque<State> queue;
  std::vector<int> distances(static_cast<std::size_t>(problem.height * problem.width * 4), -1);
  distances[static_cast<std::size_t>(state_index(problem, state))] = 0;
  queue.push_back(state);
  static constexpr Action kActions[3] = {Action::kForward, Action::kTurnLeft, Action::kTurnRight};
  while (!queue.empty()) {
    const State current = queue.front();
    queue.pop_front();
    const int current_distance = distances[static_cast<std::size_t>(state_index(problem, current))];
    if (!same_cell(agv_common::state_cell(current), blocked_cell)) {
      return current_distance;
    }
    for (const Action action : kActions) {
      const auto maybe_next = agv_common::apply_action(problem, current, action);
      if (!maybe_next.has_value()) continue;
      const State next = *maybe_next;
      const int index = state_index(problem, next);
      if (distances[static_cast<std::size_t>(index)] >= 0) continue;
      distances[static_cast<std::size_t>(index)] = current_distance + 1;
      queue.push_back(next);
    }
  }
  return 8;
}

int action_cost(const SolverConfig& config, Action action)
{
  if (action == Action::kForward) return config.move_cost;
  if (action == Action::kTurnLeft || action == Action::kTurnRight) return config.turn_cost;
  return config.wait_cost;
}

std::vector<Candidate> build_candidates(
    const Problem& problem,
    const SolverConfig& config,
    const DistanceTable& distances,
    const Config& current,
    const std::vector<int>& pressure,
    const std::vector<int>& priority_age,
    int agent)
{
  static constexpr Action kActions[4] = {
      Action::kForward, Action::kTurnLeft, Action::kTurnRight, Action::kWait};
  const State from = current[static_cast<std::size_t>(agent)];
  const Cell from_cell = agv_common::state_cell(from);
  const bool at_goal = same_cell(from_cell, problem.goals[agent]);
  std::vector<Candidate> candidates;
  std::unordered_set<int> seen_states;
  for (const Action action : kActions) {
    const auto maybe_next = agv_common::apply_action(problem, from, action);
    if (!maybe_next.has_value()) continue;
    const State next = *maybe_next;
    const int next_state_index = state_index(problem, next);
    if (!seen_states.insert(next_state_index).second) continue;
    const Cell next_cell = agv_common::state_cell(next);
    const int distance = distance_to_goal(problem, distances, agent, next);
    if (distance >= kInfDistance) continue;

    int score = distance * config.distance_weight + action_cost(config, action);
    if (pressure[static_cast<std::size_t>(agent)] > 0) {
      const int escape = escape_distance_from_cell(problem, next, from_cell);
      score += escape * config.escape_weight;
      if (!same_cell(next_cell, from_cell)) score -= config.pressure_bonus;
      if (action == Action::kWait) score += config.pressure_bonus;
    } else if (at_goal && action == Action::kWait) {
      score -= config.goal_wait_bonus;
    }
    if (action == Action::kForward && same_cell(next_cell, from_cell)) {
      score += config.wait_cost * 2;
    }
    candidates.push_back(Candidate{next, action, score});
  }
  std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& lhs,
                                                            const Candidate& rhs) {
    return lhs.score < rhs.score;
  });
  return candidates;
}

std::vector<int> build_occupants(const Problem& problem, const Config& current)
{
  std::vector<int> occupants(static_cast<std::size_t>(problem.height * problem.width), kNoAgent);
  for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
    occupants[static_cast<std::size_t>(
        cell_index(problem, agv_common::state_cell(current[agent])))] = agent;
  }
  return occupants;
}

MacroPath build_distance_macro_path(
    const Problem& problem,
    const SolverConfig& config,
    const DistanceTable& distances,
    const Config& current,
    int agent,
    int depth)
{
  static constexpr Action kActions[4] = {
      Action::kForward, Action::kTurnLeft, Action::kTurnRight, Action::kWait};
  MacroPath path;
  path.reserve(static_cast<std::size_t>(depth + 1));
  State state = current[static_cast<std::size_t>(agent)];
  path.push_back(state);
  for (int step = 0; step < depth; ++step) {
    State best_state = state;
    int best_score = kInfDistance;
    for (const Action action : kActions) {
      const auto maybe_next = agv_common::apply_action(problem, state, action);
      if (!maybe_next.has_value()) continue;
      const State next = *maybe_next;
      const int distance = distance_to_goal(problem, distances, agent, next);
      if (distance >= kInfDistance) continue;
      int score = distance * config.distance_weight + action_cost(config, action);
      if (same_cell(
              agv_common::state_cell(state),
              problem.goals[static_cast<std::size_t>(agent)]) &&
          action == Action::kWait) {
        score -= config.goal_wait_bonus;
      }
      if (score < best_score) {
        best_score = score;
        best_state = next;
      }
    }
    state = best_state;
    path.push_back(state);
  }
  return path;
}

std::vector<int> compute_pressure(
    const Problem& problem,
    const SolverConfig& config,
    const DistanceTable& distances,
    const Config& current,
    const std::vector<int>& priority_age)
{
  const auto occupants = build_occupants(problem, current);
  std::vector<int> pressure(current.size(), 0);
  static constexpr int kDr[4] = {-1, 0, 1, 0};
  static constexpr int kDc[4] = {0, 1, 0, -1};
  for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
    const Cell current_cell = agv_common::state_cell(current[agent]);
    if (same_cell(current_cell, problem.goals[agent])) continue;
    const int current_manhattan = agv_common::manhattan(current_cell, problem.goals[agent]);
    for (int direction = 0; direction < 4; ++direction) {
      const Cell neighbor{current_cell.row + kDr[direction], current_cell.col + kDc[direction]};
      if (!agv_common::is_free(problem, neighbor)) continue;
      if (agv_common::manhattan(neighbor, problem.goals[agent]) >= current_manhattan) {
        continue;
      }
      const int occupant =
          occupants[static_cast<std::size_t>(cell_index(problem, neighbor))];
      if (occupant >= 0 && occupant != agent) {
        pressure[static_cast<std::size_t>(occupant)] +=
            config.inherited_priority_bonus + priority_age[static_cast<std::size_t>(agent)];
      }
    }
    const auto candidates =
        build_candidates(problem, config, distances, current, pressure, priority_age, agent);
    for (const Candidate& candidate : candidates) {
      const Cell from_cell = agv_common::state_cell(current[agent]);
      const Cell next_cell = agv_common::state_cell(candidate.state);
      if (same_cell(from_cell, next_cell)) continue;
      const int occupant =
          occupants[static_cast<std::size_t>(cell_index(problem, next_cell))];
      if (occupant >= 0 && occupant != agent) {
        pressure[static_cast<std::size_t>(occupant)] +=
            config.inherited_priority_bonus + priority_age[static_cast<std::size_t>(agent)];
      }
      break;
    }
  }
  if (config.flow_pressure_bonus > 0) {
    const int depth = std::clamp(config.macro_depth, 1, 8);
    for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
      const MacroPath path =
          build_distance_macro_path(problem, config, distances, current, agent, depth);
      for (int step = 1; step < static_cast<int>(path.size()); ++step) {
        const Cell cell = agv_common::state_cell(path[static_cast<std::size_t>(step)]);
        const int occupant =
            occupants[static_cast<std::size_t>(cell_index(problem, cell))];
        if (occupant < 0 || occupant == agent) continue;
        pressure[static_cast<std::size_t>(occupant)] +=
            config.flow_pressure_bonus * (depth - step + 1) +
            priority_age[static_cast<std::size_t>(agent)];
      }
    }
  }
  return pressure;
}

int normalized_macro_depth(const SolverConfig& config)
{
  return std::clamp(config.macro_depth, 1, 8);
}

int normalized_macro_candidate_limit(const SolverConfig& config)
{
  return std::max(1, config.macro_candidate_limit);
}

int normalized_macro_commit_steps(const SolverConfig& config, int depth)
{
  return std::clamp(config.macro_commit_steps, 1, depth);
}

int normalized_macro_beam_width(const SolverConfig& config)
{
  return std::max(1, config.macro_beam_width);
}

bool use_beam_assignment(const SolverConfig& config)
{
  return config.macro_beam_width > 0;
}

std::string path_key(const MacroPath& path)
{
  std::string key;
  key.reserve(path.size() * 8);
  for (const State& state : path) {
    key += std::to_string(state.row);
    key.push_back(',');
    key += std::to_string(state.col);
    key.push_back(',');
    key += std::to_string(state.heading);
    key.push_back('|');
  }
  return key;
}

int intention_score_delta(
    const SolverConfig& config,
    const Problem& problem,
    const std::vector<MacroPath>& intentions,
    int agent,
    const MacroPath& path)
{
  if (config.intention_bonus <= 0 ||
      agent >= static_cast<int>(intentions.size()) ||
      path.size() <= 1) {
    return 0;
  }
  if (same_cell(agv_common::state_cell(path.front()),
                problem.goals[static_cast<std::size_t>(agent)])) {
    return 0;
  }
  const MacroPath& intention = intentions[static_cast<std::size_t>(agent)];
  if (intention.size() <= 1) return 0;

  int remaining = 0;
  int matched = 0;
  for (std::size_t offset = 0; offset < intention.size(); ++offset) {
    if (!same_state(intention[offset], path.front())) continue;
    const int candidate_remaining =
        static_cast<int>(intention.size() - offset - 1);
    int candidate_matched = 0;
    const int max_steps =
        std::min(static_cast<int>(path.size() - 1), candidate_remaining);
    for (int step = 1; step <= max_steps; ++step) {
      if (!same_state(path[static_cast<std::size_t>(step)],
                      intention[offset + static_cast<std::size_t>(step)])) {
        break;
      }
      ++candidate_matched;
    }
    if (candidate_matched > matched) matched = candidate_matched;
    if (candidate_remaining > remaining) remaining = candidate_remaining;
  }

  if (remaining <= 0) return 0;
  return -matched * config.intention_bonus;
}

int history_score_penalty(
    const Problem& problem,
    const SolverConfig& config,
    const DistanceTable& distances,
    const Solution& solution,
    int agent,
    const MacroPath& path)
{
  if (config.oscillation_penalty <= 0 || config.history_window <= 0 ||
      solution.size() <= 1 || path.size() <= 1) {
    return 0;
  }
  bool holds_goal_state = same_cell(
      agv_common::state_cell(path.front()),
      problem.goals[static_cast<std::size_t>(agent)]);
  for (std::size_t step = 1; holds_goal_state && step < path.size(); ++step) {
    if (!same_state(path[step], path.front())) {
      holds_goal_state = false;
    }
  }
  if (holds_goal_state) return 0;

  const int start_distance = distance_to_goal(problem, distances, agent, path.front());
  const int final_distance = distance_to_goal(problem, distances, agent, path.back());
  if (final_distance < start_distance) return 0;

  const int window =
      std::min(config.history_window, static_cast<int>(solution.size()) - 1);
  long long penalty = 0;
  for (std::size_t step = 1; step < path.size(); ++step) {
    const State candidate_from = path[step - 1];
    const State candidate_to = path[step];
    const int from_distance = distance_to_goal(problem, distances, agent, candidate_from);
    const int to_distance = distance_to_goal(problem, distances, agent, candidate_to);
    if (to_distance < from_distance) continue;
    const Cell candidate_from_cell = agv_common::state_cell(candidate_from);
    const Cell candidate_to_cell = agv_common::state_cell(candidate_to);
    for (int lookback = 1; lookback <= window; ++lookback) {
      const int recent_to_index = static_cast<int>(solution.size()) - lookback;
      const int recent_from_index = recent_to_index - 1;
      const State recent_from =
          solution[static_cast<std::size_t>(recent_from_index)]
                  [static_cast<std::size_t>(agent)];
      const State recent_to =
          solution[static_cast<std::size_t>(recent_to_index)]
                  [static_cast<std::size_t>(agent)];
      const Cell recent_from_cell = agv_common::state_cell(recent_from);
      const Cell recent_to_cell = agv_common::state_cell(recent_to);
      const long long recency = static_cast<long long>(window - lookback + 1);

      if (same_state(candidate_to, recent_from) || same_state(candidate_to, recent_to)) {
        penalty += static_cast<long long>(config.oscillation_penalty) * recency;
      } else if (same_cell(candidate_to_cell, recent_from_cell) ||
                 same_cell(candidate_to_cell, recent_to_cell)) {
        penalty += static_cast<long long>(config.oscillation_penalty) * recency / 3LL;
      }

      if (same_cell(candidate_from_cell, recent_to_cell) &&
          same_cell(candidate_to_cell, recent_from_cell) &&
          !same_cell(candidate_from_cell, candidate_to_cell)) {
        penalty += static_cast<long long>(config.oscillation_penalty) * recency * 2LL;
      }
    }
  }
  return static_cast<int>(std::min<long long>(penalty, kInfDistance / 2));
}

int score_macro_candidate(
    const Problem& problem,
    const SolverConfig& config,
    const DistanceTable& distances,
    const std::vector<int>& pressure,
    const std::vector<MacroPath>& intentions,
    const Solution& solution,
    int agent,
    const MacroPath& path,
    const std::vector<Action>& actions)
{
  const int final_distance = distance_to_goal(problem, distances, agent, path.back());
  if (final_distance >= kInfDistance) return kInfDistance;

  int score = final_distance * config.distance_weight;
  const int path_weight = std::max(1, config.distance_weight / 8);
  for (std::size_t step = 1; step < path.size(); ++step) {
    score += distance_to_goal(problem, distances, agent, path[step]) * path_weight;
  }
  for (std::size_t step = 0; step < actions.size(); ++step) {
    score += action_cost(config, actions[step]) * static_cast<int>(step + 1);
  }

  const Cell from_cell = agv_common::state_cell(path.front());
  const bool at_goal = same_cell(from_cell, problem.goals[static_cast<std::size_t>(agent)]);
  bool left_cell = false;
  int first_leave_step = static_cast<int>(path.size());
  for (std::size_t step = 1; step < path.size(); ++step) {
    if (!same_cell(agv_common::state_cell(path[step]), from_cell)) {
      left_cell = true;
      first_leave_step = static_cast<int>(step);
      break;
    }
  }

  if (pressure[static_cast<std::size_t>(agent)] > 0) {
    if (left_cell) {
      score -= config.pressure_bonus;
      score += first_leave_step * config.escape_weight;
    } else {
      score += config.pressure_bonus * 2;
    }
    score += escape_distance_from_cell(problem, path.back(), from_cell) * config.escape_weight;
  } else if (at_goal) {
    bool all_wait = true;
    for (const Action action : actions) {
      if (action != Action::kWait) {
        all_wait = false;
        break;
      }
    }
    if (all_wait) score -= config.goal_wait_bonus * 2;
  }
  const bool has_pressure = pressure[static_cast<std::size_t>(agent)] > 0;
  const bool suppress_history = use_beam_assignment(config) && has_pressure;
  const bool macro_improves =
      distance_to_goal(problem, distances, agent, path.back()) <
      distance_to_goal(problem, distances, agent, path.front());
  if ((!has_pressure && macro_improves) ||
      (has_pressure && !use_beam_assignment(config) && config.flow_pressure_bonus > 0)) {
    score += intention_score_delta(config, problem, intentions, agent, path);
  }
  if (!suppress_history) {
    score += history_score_penalty(problem, config, distances, solution, agent, path);
  }
  return score;
}

bool same_path(const MacroPath& lhs, const MacroPath& rhs)
{
  return lhs == rhs;
}

bool matches_forced_next(
    const ForcedNextStates* forced_next,
    int agent,
    const MacroPath& path)
{
  if (forced_next == nullptr || agent >= static_cast<int>(forced_next->size()) ||
      !(*forced_next)[static_cast<std::size_t>(agent)].has_value()) {
    return true;
  }
  return path.size() > 1 &&
         same_state(path[1], *(*forced_next)[static_cast<std::size_t>(agent)]);
}

bool moved_into_vacated_cell(
    const Cell& from,
    const Cell& to,
    const Cell& other_from,
    const Cell& other_to)
{
  return !same_cell(from, to) && !same_cell(other_from, other_to) &&
         same_cell(to, other_from);
}

bool has_pairwise_step_conflict(
    const Cell& lhs_from,
    const Cell& lhs_to,
    const Cell& rhs_from,
    const Cell& rhs_to)
{
  if (same_cell(lhs_to, rhs_to)) return true;
  if (same_cell(lhs_to, rhs_from) && same_cell(rhs_to, lhs_from) &&
      !same_cell(lhs_from, lhs_to)) {
    return true;
  }
  return moved_into_vacated_cell(lhs_from, lhs_to, rhs_from, rhs_to) ||
         moved_into_vacated_cell(rhs_from, rhs_to, lhs_from, lhs_to);
}

int active_action_count(const std::vector<Action>& actions)
{
  return static_cast<int>(
      std::count_if(actions.begin(), actions.end(), [](Action action) {
        return action != Action::kWait;
      }));
}

bool path_less(const MacroPath& lhs, const MacroPath& rhs)
{
  const std::size_t size = std::min(lhs.size(), rhs.size());
  for (std::size_t index = 0; index < size; ++index) {
    if (lhs[index].row != rhs[index].row) return lhs[index].row < rhs[index].row;
    if (lhs[index].col != rhs[index].col) return lhs[index].col < rhs[index].col;
    if (lhs[index].heading != rhs[index].heading) {
      return lhs[index].heading < rhs[index].heading;
    }
  }
  return lhs.size() < rhs.size();
}

bool macro_candidate_less(const MacroCandidate& lhs, const MacroCandidate& rhs)
{
  if (lhs.score != rhs.score) return lhs.score < rhs.score;
  const int lhs_active_actions = active_action_count(lhs.actions);
  const int rhs_active_actions = active_action_count(rhs.actions);
  if (lhs_active_actions != rhs_active_actions) {
    return lhs_active_actions < rhs_active_actions;
  }
  return path_less(lhs.states, rhs.states);
}

bool endpoint_pruning_candidate_less(
    const MacroCandidate& lhs,
    const MacroCandidate& rhs)
{
  const int lhs_active_actions = active_action_count(lhs.actions);
  const int rhs_active_actions = active_action_count(rhs.actions);
  if (lhs_active_actions != rhs_active_actions) {
    return lhs_active_actions < rhs_active_actions;
  }
  return macro_candidate_less(lhs, rhs);
}

void prune_macro_candidates_by_endpoint(
    const Problem& problem,
    std::vector<MacroCandidate>& candidates)
{
  std::vector<int> best_by_endpoint(
      static_cast<std::size_t>(problem.height * problem.width * 4), -1);
  std::vector<MacroCandidate> pruned;
  pruned.reserve(candidates.size());
  for (MacroCandidate& candidate : candidates) {
    const int endpoint = state_index(problem, candidate.states.back());
    const int best_index = best_by_endpoint[static_cast<std::size_t>(endpoint)];
    if (best_index < 0) {
      best_by_endpoint[static_cast<std::size_t>(endpoint)] =
          static_cast<int>(pruned.size());
      pruned.push_back(std::move(candidate));
      continue;
    }
    MacroCandidate& best = pruned[static_cast<std::size_t>(best_index)];
    if (endpoint_pruning_candidate_less(candidate, best)) {
      best = std::move(candidate);
    }
  }
  candidates = std::move(pruned);
}

void enumerate_macro_candidates(
    const Problem& problem,
    const SolverConfig& config,
    const Budget& budget,
    const DistanceTable& distances,
    const std::vector<int>& pressure,
    const std::vector<MacroPath>& intentions,
    const Solution& solution,
    int agent,
    int depth,
    MacroPath& path,
    std::vector<Action>& actions,
    std::vector<MacroCandidate>& candidates,
    std::unordered_set<std::string>& seen_paths)
{
  if (expired(budget)) return;
  if (static_cast<int>(actions.size()) == depth) {
    const std::string key = path_key(path);
    if (!seen_paths.insert(key).second) return;
    const int score = score_macro_candidate(
        problem, config, distances, pressure, intentions, solution, agent, path, actions);
    if (score >= kInfDistance) return;
    candidates.push_back(MacroCandidate{path, actions, score});
    return;
  }

  static constexpr Action kActions[4] = {
      Action::kForward, Action::kTurnLeft, Action::kTurnRight, Action::kWait};
  const State from = path.back();
  for (const Action action : kActions) {
    if (expired(budget)) return;
    const auto maybe_next = agv_common::apply_action(problem, from, action);
    if (!maybe_next.has_value()) continue;
    path.push_back(*maybe_next);
    actions.push_back(action);
    enumerate_macro_candidates(
        problem,
        config,
        budget,
        distances,
        pressure,
        intentions,
        solution,
        agent,
        depth,
        path,
        actions,
        candidates,
        seen_paths);
    actions.pop_back();
    path.pop_back();
  }
}

std::vector<MacroCandidate> build_macro_candidates(
    const Problem& problem,
    const SolverConfig& config,
    const Budget& budget,
    const DistanceTable& distances,
    const Config& current,
    const std::vector<int>& pressure,
    const std::vector<MacroPath>& intentions,
    const Solution& solution,
    int agent,
    int depth,
    const ForcedNextStates* forced_next = nullptr)
{
  MacroPath path;
  path.reserve(static_cast<std::size_t>(depth + 1));
  path.push_back(current[static_cast<std::size_t>(agent)]);
  std::vector<Action> actions;
  actions.reserve(static_cast<std::size_t>(depth));
  std::vector<MacroCandidate> candidates;
  std::unordered_set<std::string> seen_paths;
  enumerate_macro_candidates(
      problem,
      config,
      budget,
      distances,
      pressure,
      intentions,
      solution,
      agent,
      depth,
      path,
      actions,
      candidates,
      seen_paths);
  if (expired(budget)) return candidates;
  if (forced_next != nullptr) {
    candidates.erase(
        std::remove_if(
            candidates.begin(),
            candidates.end(),
            [&](const MacroCandidate& candidate) {
              return !matches_forced_next(forced_next, agent, candidate.states);
            }),
        candidates.end());
  }
  const int limit = normalized_macro_candidate_limit(config);
  if (static_cast<int>(candidates.size()) > limit) {
    // MAWPF-style pruning: discard redundant, higher-motion paths to the same endpoint
    // before selecting the top scoring candidates.
    prune_macro_candidates_by_endpoint(problem, candidates);
  }
  if (static_cast<int>(candidates.size()) > limit) {
    std::partial_sort(
        candidates.begin(),
        candidates.begin() + limit,
        candidates.end(),
        macro_candidate_less);
    candidates.resize(static_cast<std::size_t>(limit));
  }
  std::stable_sort(candidates.begin(), candidates.end(), macro_candidate_less);
  MacroPath hold_path(static_cast<std::size_t>(depth + 1),
                      current[static_cast<std::size_t>(agent)]);
  std::vector<Action> hold_actions(static_cast<std::size_t>(depth), Action::kWait);
  MacroCandidate hold_candidate{
      hold_path,
      hold_actions,
      score_macro_candidate(
          problem,
          config,
          distances,
          pressure,
          intentions,
          solution,
          agent,
          hold_path,
          hold_actions)};
  const bool has_hold = std::any_of(
      candidates.begin(), candidates.end(), [&](const MacroCandidate& candidate) {
        return same_path(candidate.states, hold_path);
      });
  if (!has_hold && hold_candidate.score < kInfDistance &&
      matches_forced_next(forced_next, agent, hold_path)) {
    if (static_cast<int>(candidates.size()) >= limit) {
      candidates.back() = hold_candidate;
    } else {
      candidates.push_back(hold_candidate);
    }
    std::stable_sort(candidates.begin(), candidates.end(), macro_candidate_less);
  }
  return candidates;
}

struct MacroStepBuilder
{
  const Problem& problem;
  const SolverConfig& config;
  const Budget& budget;
  const DistanceTable& distances;
  const Config& current;
  const std::vector<int>& occupants;
  const std::vector<MacroPath>& intentions;
  const Solution& solution;
  const ForcedNextStates* forced_next;
  std::vector<int>& pressure;
  std::vector<MacroPath>& paths;
  std::vector<int>& assigned;
  std::vector<std::vector<int>>& reserved;
  std::vector<int>& priority_age;
  int depth = 1;
  std::vector<int> visiting;

  bool can_use_path(int agent, const MacroPath& path) const
  {
    if (static_cast<int>(path.size()) != depth + 1) return false;
    for (int step = 1; step <= depth; ++step) {
      const Cell candidate_cell =
          agv_common::state_cell(path[static_cast<std::size_t>(step)]);
      const int candidate_cell_index = cell_index(problem, candidate_cell);
      const int reserved_agent =
          reserved[static_cast<std::size_t>(step)][static_cast<std::size_t>(candidate_cell_index)];
      if (reserved_agent >= 0 && reserved_agent != agent) return false;

      const Cell from_cell =
          agv_common::state_cell(path[static_cast<std::size_t>(step - 1)]);
      for (int other = 0; other < static_cast<int>(paths.size()); ++other) {
        if (!assigned[static_cast<std::size_t>(other)] || other == agent) continue;
        const Cell other_from =
            agv_common::state_cell(paths[static_cast<std::size_t>(other)]
                                             [static_cast<std::size_t>(step - 1)]);
        const Cell other_next =
            agv_common::state_cell(paths[static_cast<std::size_t>(other)]
                                             [static_cast<std::size_t>(step)]);
        if (has_pairwise_step_conflict(from_cell, candidate_cell, other_from, other_next)) {
          return false;
        }
      }
    }
    return true;
  }

  void reserve_path(int agent, const MacroPath& path)
  {
    paths[static_cast<std::size_t>(agent)] = path;
    assigned[static_cast<std::size_t>(agent)] = 1;
    for (int step = 1; step <= depth; ++step) {
      const Cell cell = agv_common::state_cell(path[static_cast<std::size_t>(step)]);
      reserved[static_cast<std::size_t>(step)]
              [static_cast<std::size_t>(cell_index(problem, cell))] = agent;
    }
  }

  std::vector<int> blockers_for(int agent, const MacroPath& path) const
  {
    std::vector<int> blockers;
    std::unordered_set<int> seen;
    for (int step = 1; step <= depth; ++step) {
      const Cell cell = agv_common::state_cell(path[static_cast<std::size_t>(step)]);
      const int occupant =
          occupants[static_cast<std::size_t>(cell_index(problem, cell))];
      if (occupant >= 0 && occupant != agent &&
          !assigned[static_cast<std::size_t>(occupant)] && seen.insert(occupant).second) {
        blockers.push_back(occupant);
      }
    }
    return blockers;
  }

  bool assign(int agent)
  {
    if (expired(budget)) return false;
    if (assigned[static_cast<std::size_t>(agent)]) return true;
    if (visiting[static_cast<std::size_t>(agent)]) return false;
    visiting[static_cast<std::size_t>(agent)] = 1;

    auto candidates =
        build_macro_candidates(
            problem,
            config,
            budget,
            distances,
            current,
            pressure,
            intentions,
            solution,
            agent,
            depth,
            forced_next);
    if (expired(budget)) {
      visiting[static_cast<std::size_t>(agent)] = 0;
      return false;
    }
    for (const MacroCandidate& candidate : candidates) {
      if (expired(budget)) {
        visiting[static_cast<std::size_t>(agent)] = 0;
        return false;
      }
      if (!can_use_path(agent, candidate.states)) continue;
      const auto assigned_snapshot = assigned;
      const auto reserved_snapshot = reserved;
      const auto paths_snapshot = paths;
      const auto pressure_snapshot = pressure;
      reserve_path(agent, candidate.states);

      bool blocked = false;
      const std::vector<int> blockers = blockers_for(agent, candidate.states);
      for (const int blocker : blockers) {
        if (expired(budget)) {
          blocked = true;
          break;
        }
        if (visiting[static_cast<std::size_t>(blocker)]) {
          continue;
        }
        pressure[static_cast<std::size_t>(blocker)] +=
            config.inherited_priority_bonus + priority_age[static_cast<std::size_t>(agent)];
        const bool blocker_assigned = assign(blocker);
        if (!blocker_assigned) {
          blocked = true;
          break;
        }
      }
      if (blocked || !can_use_path(agent, paths[static_cast<std::size_t>(agent)])) {
        assigned = assigned_snapshot;
        reserved = reserved_snapshot;
        paths = paths_snapshot;
        pressure = pressure_snapshot;
        continue;
      }
      visiting[static_cast<std::size_t>(agent)] = 0;
      return true;
    }

    const State wait_state = current[static_cast<std::size_t>(agent)];
    MacroPath hold_path(static_cast<std::size_t>(depth + 1), wait_state);
    if (matches_forced_next(forced_next, agent, hold_path) && can_use_path(agent, hold_path)) {
      reserve_path(agent, hold_path);
    }
    visiting[static_cast<std::size_t>(agent)] = 0;
    return assigned[static_cast<std::size_t>(agent)] != 0;
  }
};

struct BeamNode
{
  std::vector<MacroPath> paths;
  std::vector<int> assigned;
  long long score = 0;
};

bool hard_conflicts_with_assigned(
    const Problem& problem,
    const BeamNode& node,
    int agent,
    const MacroPath& candidate,
    int hard_steps)
{
  for (int other = 0; other < static_cast<int>(node.paths.size()); ++other) {
    if (!node.assigned[static_cast<std::size_t>(other)] || other == agent) continue;
    const MacroPath& other_path = node.paths[static_cast<std::size_t>(other)];
    for (int step = 1; step <= hard_steps; ++step) {
      const Cell candidate_cell =
          agv_common::state_cell(candidate[static_cast<std::size_t>(step)]);
      const Cell other_cell =
          agv_common::state_cell(other_path[static_cast<std::size_t>(step)]);
      const Cell candidate_from =
          agv_common::state_cell(candidate[static_cast<std::size_t>(step - 1)]);
      const Cell other_from =
          agv_common::state_cell(other_path[static_cast<std::size_t>(step - 1)]);
      if (has_pairwise_step_conflict(candidate_from, candidate_cell, other_from, other_cell)) {
        return true;
      }
    }
  }
  return false;
}

long long soft_conflict_penalty_with_assigned(
    const Problem&,
    const SolverConfig& config,
    const BeamNode& node,
    int agent,
    const MacroPath& candidate,
    int hard_steps,
    int depth)
{
  long long penalty = 0;
  const long long vertex_penalty = static_cast<long long>(config.pressure_bonus) * 6LL;
  const long long edge_penalty = static_cast<long long>(config.pressure_bonus) * 4LL;
  for (int other = 0; other < static_cast<int>(node.paths.size()); ++other) {
    if (!node.assigned[static_cast<std::size_t>(other)] || other == agent) continue;
    const MacroPath& other_path = node.paths[static_cast<std::size_t>(other)];
    for (int step = hard_steps + 1; step <= depth; ++step) {
      const Cell candidate_cell =
          agv_common::state_cell(candidate[static_cast<std::size_t>(step)]);
      const Cell other_cell =
          agv_common::state_cell(other_path[static_cast<std::size_t>(step)]);
      const Cell candidate_from =
          agv_common::state_cell(candidate[static_cast<std::size_t>(step - 1)]);
      const Cell other_from =
          agv_common::state_cell(other_path[static_cast<std::size_t>(step - 1)]);
      if (same_cell(candidate_cell, other_cell)) {
        penalty += vertex_penalty * static_cast<long long>(depth - step + 1);
      }
      const bool swap_conflict =
          same_cell(candidate_cell, other_from) && same_cell(other_cell, candidate_from) &&
          !same_cell(candidate_from, candidate_cell);
      const bool follower_conflict =
          moved_into_vacated_cell(candidate_from, candidate_cell, other_from, other_cell) ||
          moved_into_vacated_cell(other_from, other_cell, candidate_from, candidate_cell);
      if (swap_conflict) {
        penalty += edge_penalty * static_cast<long long>(depth - step + 1);
      } else if (follower_conflict) {
        penalty += edge_penalty * static_cast<long long>(depth - step + 1);
      }
    }
  }
  return penalty;
}

long long global_assignment_score(
    const Problem& problem,
    const SolverConfig& config,
    const DistanceTable& distances,
    const BeamNode& node,
    int depth)
{
  long long score = node.score;
  int moving_agents = 0;
  int goal_agents = 0;
  for (int agent = 0; agent < static_cast<int>(node.paths.size()); ++agent) {
    const MacroPath& path = node.paths[static_cast<std::size_t>(agent)];
    if (!same_cell(agv_common::state_cell(path.front()),
                   agv_common::state_cell(path[static_cast<std::size_t>(depth)]))) {
      ++moving_agents;
    }
    if (same_cell(agv_common::state_cell(path[static_cast<std::size_t>(depth)]),
                  problem.goals[static_cast<std::size_t>(agent)])) {
      ++goal_agents;
    }
    score += static_cast<long long>(
        distance_to_goal(problem, distances, agent, path[static_cast<std::size_t>(depth)])) *
             std::max(1, config.distance_weight / 2);
  }
  score -= static_cast<long long>(moving_agents) * config.move_cost;
  score -= static_cast<long long>(goal_agents) * config.goal_wait_bonus;
  return score;
}

std::vector<MacroPath> build_beam_joint_assignment(
    const Problem& problem,
    const SolverConfig& config,
    const Budget& budget,
    const DistanceTable& distances,
    const Config& current,
    const std::vector<int>& pressure,
    const std::vector<MacroPath>& intentions,
    const Solution& solution,
    const std::vector<int>& order,
    int depth,
    int hard_steps,
    const ForcedNextStates* forced_next)
{
  std::vector<MacroPath> hold_paths(current.size());
  for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
    hold_paths[static_cast<std::size_t>(agent)] =
        MacroPath(static_cast<std::size_t>(depth + 1), current[static_cast<std::size_t>(agent)]);
  }

  std::vector<BeamNode> beam;
  beam.push_back(BeamNode{hold_paths, std::vector<int>(current.size(), 0), 0});
  const int beam_width = normalized_macro_beam_width(config);

  for (const int agent : order) {
    if (expired(budget)) return hold_paths;
    std::vector<MacroCandidate> candidates =
        build_macro_candidates(
            problem,
            config,
            budget,
            distances,
            current,
            pressure,
            intentions,
            solution,
            agent,
            depth,
            forced_next);
    std::vector<BeamNode> next_beam;
    next_beam.reserve(static_cast<std::size_t>(beam_width * 2));
    for (const BeamNode& node : beam) {
      if (expired(budget)) return hold_paths;
      for (const MacroCandidate& candidate : candidates) {
        if (expired(budget)) return hold_paths;
        if (hard_conflicts_with_assigned(problem, node, agent, candidate.states, hard_steps)) {
          continue;
        }
        BeamNode next = node;
        next.paths[static_cast<std::size_t>(agent)] = candidate.states;
        next.assigned[static_cast<std::size_t>(agent)] = 1;
        next.score += candidate.score;
        next.score += soft_conflict_penalty_with_assigned(
            problem, config, node, agent, candidate.states, hard_steps, depth);
        next_beam.push_back(std::move(next));
      }
    }
    if (next_beam.empty()) return hold_paths;
    std::stable_sort(next_beam.begin(), next_beam.end(), [&](const BeamNode& lhs,
                                                             const BeamNode& rhs) {
      const long long lhs_score =
          global_assignment_score(problem, config, distances, lhs, depth);
      const long long rhs_score =
          global_assignment_score(problem, config, distances, rhs, depth);
      return lhs_score < rhs_score;
    });
    if (static_cast<int>(next_beam.size()) > beam_width) {
      next_beam.resize(static_cast<std::size_t>(beam_width));
    }
    beam = std::move(next_beam);
  }

  if (beam.empty()) return hold_paths;
  return std::min_element(beam.begin(), beam.end(), [&](const BeamNode& lhs,
                                                        const BeamNode& rhs) {
           const long long lhs_score =
               global_assignment_score(problem, config, distances, lhs, depth);
           const long long rhs_score =
               global_assignment_score(problem, config, distances, rhs, depth);
           return lhs_score < rhs_score;
         })->paths;
}

bool has_tail_conflict(
    const std::vector<MacroPath>& paths,
    int committed_steps,
    int depth)
{
  for (int step = committed_steps + 1; step <= depth; ++step) {
    for (int agent = 0; agent < static_cast<int>(paths.size()); ++agent) {
      const Cell agent_cell =
          agv_common::state_cell(paths[static_cast<std::size_t>(agent)]
                                           [static_cast<std::size_t>(step)]);
      const Cell agent_from =
          agv_common::state_cell(paths[static_cast<std::size_t>(agent)]
                                           [static_cast<std::size_t>(step - 1)]);
      for (int other = agent + 1; other < static_cast<int>(paths.size()); ++other) {
        const Cell other_cell =
            agv_common::state_cell(paths[static_cast<std::size_t>(other)]
                                             [static_cast<std::size_t>(step)]);
        const Cell other_from =
            agv_common::state_cell(paths[static_cast<std::size_t>(other)]
                                             [static_cast<std::size_t>(step - 1)]);
        if (has_pairwise_step_conflict(agent_from, agent_cell, other_from, other_cell)) {
          return true;
        }
      }
    }
  }
  return false;
}

BuildResult build_next_configs(
    const Problem& problem,
    const SolverConfig& config,
    const Budget& budget,
    const DistanceTable& distances,
    const Config& current,
    const std::vector<MacroPath>& intentions,
    const Solution& solution,
    std::vector<int>& priority_age,
    const ForcedNextStates* forced_next = nullptr)
{
  const int depth = normalized_macro_depth(config);
  std::vector<int> pressure =
      compute_pressure(problem, config, distances, current, priority_age);
  if (expired(budget)) return BuildResult{{}, {}, true};
  std::vector<int> order;
  order.reserve(current.size());
  for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
    order.push_back(agent);
  }
  std::stable_sort(order.begin(), order.end(), [&](int lhs, int rhs) {
    const int lhs_priority = pressure[static_cast<std::size_t>(lhs)] +
                             priority_age[static_cast<std::size_t>(lhs)] *
                                 config.base_priority_step;
    const int rhs_priority = pressure[static_cast<std::size_t>(rhs)] +
                             priority_age[static_cast<std::size_t>(rhs)] *
                                 config.base_priority_step;
    if (lhs_priority != rhs_priority) return lhs_priority > rhs_priority;
    const int lhs_distance = distance_to_goal(problem, distances, lhs, current[lhs]);
    const int rhs_distance = distance_to_goal(problem, distances, rhs, current[rhs]);
    if (lhs_distance != rhs_distance) return lhs_distance > rhs_distance;
    return lhs < rhs;
  });

  const int commit_steps = normalized_macro_commit_steps(config, depth);
  std::vector<MacroPath> paths;
  if (use_beam_assignment(config)) {
    paths = build_beam_joint_assignment(
        problem,
        config,
        budget,
        distances,
        current,
        pressure,
        intentions,
        solution,
        order,
        depth,
        commit_steps,
        forced_next);
    if (expired(budget)) return BuildResult{{}, std::move(paths), true};
  } else {
    std::vector<int> assigned(current.size(), 0);
    std::vector<std::vector<int>> reserved(
        static_cast<std::size_t>(depth + 1),
        std::vector<int>(static_cast<std::size_t>(problem.height * problem.width), kNoAgent));
    paths.resize(current.size());
    for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
      paths[static_cast<std::size_t>(agent)] =
          MacroPath(static_cast<std::size_t>(depth + 1), current[static_cast<std::size_t>(agent)]);
    }
    const std::vector<int> occupants = build_occupants(problem, current);
    MacroStepBuilder builder{
        problem,
        config,
        budget,
        distances,
        current,
        occupants,
        intentions,
        solution,
        forced_next,
        pressure,
        paths,
        assigned,
        reserved,
        priority_age,
        depth,
        std::vector<int>(current.size(), 0)};
    for (const int agent : order) {
      if (expired(budget)) return BuildResult{{}, std::move(paths), true};
      builder.assign(agent);
      if (expired(budget)) return BuildResult{{}, std::move(paths), true};
    }
  }
  const int effective_commit_steps =
      (use_beam_assignment(config) && commit_steps > 1 &&
       has_tail_conflict(paths, commit_steps, depth))
          ? 1
          : commit_steps;
  std::vector<Config> configs;
  configs.reserve(static_cast<std::size_t>(effective_commit_steps));
  for (int step = 1; step <= effective_commit_steps; ++step) {
    if (expired(budget)) return BuildResult{std::move(configs), std::move(paths), true};
    Config next(current.size(), State{-1, -1, -1});
    for (int agent = 0; agent < static_cast<int>(current.size()); ++agent) {
      next[static_cast<std::size_t>(agent)] =
          paths[static_cast<std::size_t>(agent)][static_cast<std::size_t>(step)];
    }
    configs.push_back(std::move(next));
  }
  return BuildResult{std::move(configs), std::move(paths), expired(budget)};
}

struct LacamLowLevelNode
{
  std::vector<int> who;
  std::vector<State> where;
  int depth = 0;

  LacamLowLevelNode() = default;

  LacamLowLevelNode(const LacamLowLevelNode& parent, int agent, const State& state)
      : who(parent.who), where(parent.where), depth(parent.depth + 1)
  {
    who.push_back(agent);
    where.push_back(state);
  }
};

struct LacamConfigHasher
{
  std::size_t operator()(const Config& config) const noexcept
  {
    std::size_t seed = config.size();
    for (const State& state : config) {
      const std::size_t value =
          static_cast<std::size_t>((state.row * 73856093) ^
                                   (state.col * 19349663) ^
                                   (state.heading * 83492791));
      seed ^= value + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
    }
    return seed;
  }
};

int lacam_heuristic(
    const Problem& problem,
    const DistanceTable& distances,
    const Config& config)
{
  int value = 0;
  for (int agent = 0; agent < static_cast<int>(config.size()); ++agent) {
    const int distance = distance_to_goal(problem, distances, agent, config[agent]);
    value += distance >= kInfDistance ? kInfDistance / 4 : distance;
  }
  return value;
}

int lacam_edge_cost(const Problem& problem, const Config& from, const Config& to)
{
  int cost = 0;
  for (int agent = 0; agent < static_cast<int>(from.size()); ++agent) {
    const Cell goal = problem.goals[static_cast<std::size_t>(agent)];
    if (!same_cell(agv_common::state_cell(from[static_cast<std::size_t>(agent)]), goal) ||
        !same_cell(agv_common::state_cell(to[static_cast<std::size_t>(agent)]), goal)) {
      ++cost;
    }
  }
  return cost;
}

std::vector<int> next_lacam_priority_age(
    const Problem& problem,
    const Config& config,
    const std::vector<int>& parent_priority_age)
{
  std::vector<int> priority_age(config.size(), 0);
  for (std::size_t agent = 0; agent < config.size(); ++agent) {
    if (same_cell(agv_common::state_cell(config[agent]), problem.goals[agent])) {
      priority_age[agent] = std::max(0, parent_priority_age[agent] - 1);
    } else {
      priority_age[agent] = parent_priority_age[agent] + 1;
    }
  }
  return priority_age;
}

std::vector<State> build_lacam_next_state_candidates(
    const Problem& problem,
    const State& state)
{
  static constexpr Action kActions[4] = {
      Action::kForward, Action::kTurnLeft, Action::kTurnRight, Action::kWait};
  std::vector<State> candidates;
  candidates.reserve(4);
  std::unordered_set<int> seen;
  for (const Action action : kActions) {
    const auto maybe_next = agv_common::apply_action(problem, state, action);
    if (!maybe_next.has_value()) continue;
    const State next = *maybe_next;
    const int index = state_index(problem, next);
    if (!seen.insert(index).second) continue;
    candidates.push_back(next);
  }
  return candidates;
}

struct LacamHNode
{
  Config config;
  LacamHNode* parent = nullptr;
  int timestep = 0;
  int g = 0;
  int h = 0;
  int f = 0;
  std::vector<int> priority_age;
  std::vector<int> order;
  std::queue<LacamLowLevelNode*> search_tree;

  LacamHNode(
      const Problem& problem,
      const SolverConfig& solver_config,
      const DistanceTable& distances,
      const Config& node_config,
      LacamHNode* parent_node)
      : config(node_config),
        parent(parent_node),
        timestep(parent_node == nullptr ? 0 : parent_node->timestep + 1),
        g(parent_node == nullptr
              ? 0
              : parent_node->g + lacam_edge_cost(problem, parent_node->config, node_config)),
        h(lacam_heuristic(problem, distances, node_config)),
        f(g + h),
        priority_age(parent_node == nullptr
                         ? std::vector<int>(node_config.size(), 0)
                         : next_lacam_priority_age(
                               problem, node_config, parent_node->priority_age)),
        order()
  {
    search_tree.push(new LacamLowLevelNode());
    order.reserve(node_config.size());
    for (int agent = 0; agent < static_cast<int>(node_config.size()); ++agent) {
      order.push_back(agent);
    }
    std::stable_sort(order.begin(), order.end(), [&](int lhs, int rhs) {
      const int lhs_priority = priority_age[static_cast<std::size_t>(lhs)] *
                               solver_config.base_priority_step;
      const int rhs_priority = priority_age[static_cast<std::size_t>(rhs)] *
                               solver_config.base_priority_step;
      if (lhs_priority != rhs_priority) return lhs_priority > rhs_priority;
      const int lhs_distance = distance_to_goal(problem, distances, lhs, node_config[lhs]);
      const int rhs_distance = distance_to_goal(problem, distances, rhs, node_config[rhs]);
      if (lhs_distance != rhs_distance) return lhs_distance > rhs_distance;
      return lhs < rhs;
    });
  }

  ~LacamHNode()
  {
    while (!search_tree.empty()) {
      delete search_tree.front();
      search_tree.pop();
    }
  }

  LacamLowLevelNode* next_lowlevel_node(
      const Problem& problem,
      std::mt19937& random)
  {
    if (search_tree.empty()) return nullptr;
    LacamLowLevelNode* node = search_tree.front();
    search_tree.pop();
    if (node->depth < static_cast<int>(config.size())) {
      const int agent = order[static_cast<std::size_t>(node->depth)];
      std::vector<State> candidates = build_lacam_next_state_candidates(
          problem, config[static_cast<std::size_t>(agent)]);
      std::shuffle(candidates.begin(), candidates.end(), random);
      for (const State& candidate : candidates) {
        search_tree.push(new LacamLowLevelNode(*node, agent, candidate));
      }
    }
    return node;
  }
};

ForcedNextStates forced_next_from_lacam_node(
    int num_agents,
    const LacamLowLevelNode& node)
{
  ForcedNextStates forced_next(static_cast<std::size_t>(num_agents));
  for (int index = 0; index < node.depth; ++index) {
    forced_next[static_cast<std::size_t>(node.who[static_cast<std::size_t>(index)])] =
        node.where[static_cast<std::size_t>(index)];
  }
  return forced_next;
}

bool config_matches_forced_next(const Config& config, const ForcedNextStates& forced_next)
{
  for (int agent = 0; agent < static_cast<int>(config.size()); ++agent) {
    if (!forced_next[static_cast<std::size_t>(agent)].has_value()) continue;
    if (!same_state(
            config[static_cast<std::size_t>(agent)],
            *forced_next[static_cast<std::size_t>(agent)])) {
      return false;
    }
  }
  return true;
}

Solution backtrack_lacam_solution(const LacamHNode* node)
{
  Solution solution;
  for (const LacamHNode* current = node; current != nullptr; current = current->parent) {
    solution.push_back(current->config);
  }
  std::reverse(solution.begin(), solution.end());
  return solution;
}

bool make_lacam_successor(
    const Problem& problem,
    const SolverConfig& config,
    const Budget& budget,
    const DistanceTable& distances,
    const LacamHNode& high_node,
    const LacamLowLevelNode& low_node,
    Config& next)
{
  SolverConfig rolling_config = config;
  rolling_config.macro_commit_steps = 1;
  const ForcedNextStates forced_next =
      forced_next_from_lacam_node(static_cast<int>(high_node.config.size()), low_node);
  std::vector<MacroPath> intentions(high_node.config.size());
  Solution history = backtrack_lacam_solution(&high_node);
  std::vector<int> priority_age = high_node.priority_age;
  BuildResult build_result = build_next_configs(
      problem,
      rolling_config,
      budget,
      distances,
      high_node.config,
      intentions,
      history,
      priority_age,
      &forced_next);
  if (build_result.timed_out || build_result.configs.empty()) return false;
  next = std::move(build_result.configs.front());
  if (!config_matches_forced_next(next, forced_next)) return false;
  std::string error;
  return agv_common::is_conflict_free_step(high_node.config, next, &error);
}

Solution start_solution(const Problem& problem)
{
  Solution solution;
  solution.push_back(problem.starts);
  return solution;
}

}  // namespace

PlanResult solve(const Problem& problem, const SolverConfig& config)
{
  PlanResult result;
  if (problem.height <= 0 || problem.width <= 0 ||
      problem.starts.size() != problem.goals.size()) {
    result.status = ResultStatus::kError;
    result.message = "invalid_problem";
    return result;
  }
  if (problem.starts.empty()) {
    result.status = ResultStatus::kSolved;
    result.solution.push_back({});
    return result;
  }
  if (has_duplicate_start_cells(problem)) {
    result.status = ResultStatus::kError;
    result.solution = start_solution(problem);
    result.message = "duplicate_start_cell";
    return result;
  }

  const int horizon = std::max(1, config.planning_horizon);
  Budget budget;
  if (config.time_limit_sec > 0.0) {
    budget.limited = true;
    budget.deadline = Clock::now() +
                      std::chrono::milliseconds(
                          std::max(1, static_cast<int>(config.time_limit_sec * 1000.0)));
  }

  const DistanceTable distances = compute_reverse_distances(problem);
  if (!starts_can_reach_goals(problem, distances, horizon)) {
    result.status = ResultStatus::kError;
    result.solution = start_solution(problem);
    result.message = "unreachable_goal";
    return result;
  }

  // Source: https://www.ijcai.org/proceedings/2019/76
  // Adaptation: requests can trigger preparatory turns before a cell is vacated.
  Solution solution;
  solution.reserve(static_cast<std::size_t>(horizon + 1));
  solution.push_back(problem.starts);
  std::vector<MacroPath> intentions(problem.starts.size());
  std::vector<int> priority_age(problem.starts.size(), 0);
  int stall_steps = 0;
  int previous_goal_count = 0;

  for (int time = 0; time < horizon;) {
    if (expired(budget)) break;
    const Config& current = solution.back();
    if (all_at_goals(problem, current)) {
      result.status = ResultStatus::kSolved;
      result.solution = std::move(solution);
      return result;
    }

    for (std::size_t agent = 0; agent < current.size(); ++agent) {
      if (same_cell(agv_common::state_cell(current[agent]), problem.goals[agent])) {
        priority_age[agent] = std::max(0, priority_age[agent] - 1);
      } else {
        ++priority_age[agent];
      }
    }

    BuildResult build_result =
        build_next_configs(
            problem, config, budget, distances, current, intentions, solution, priority_age);
    if (build_result.timed_out) break;
    intentions = build_result.paths;
    bool appended = false;
    for (Config& next : build_result.configs) {
      if (time >= horizon || expired(budget)) break;
      std::string error;
      if (!agv_common::is_conflict_free_step(solution.back(), next, &error)) {
        result.status = ResultStatus::kPartial;
        result.solution = std::move(solution);
        result.message = error;
        return result;
      }
      solution.push_back(std::move(next));
      ++time;
      appended = true;

      int goal_count = 0;
      for (std::size_t agent = 0; agent < solution.back().size(); ++agent) {
        if (same_cell(agv_common::state_cell(solution.back()[agent]), problem.goals[agent])) {
          ++goal_count;
        }
      }
      if (goal_count > previous_goal_count) {
        previous_goal_count = goal_count;
        stall_steps = 0;
      } else {
        ++stall_steps;
      }
      if (all_at_goals(problem, solution.back()) ||
          (stall_steps > config.max_stall_steps && goal_count == previous_goal_count)) {
        break;
      }
    }
    if (!appended || all_at_goals(problem, solution.back()) ||
        stall_steps > config.max_stall_steps) {
      break;
    }
  }

  if (all_at_goals(problem, solution.back())) {
    result.status = ResultStatus::kSolved;
  } else {
    result.status = ResultStatus::kPartial;
    result.message = "pibt_stalled";
  }
  result.solution = std::move(solution);
  return result;
}

PlanResult solve_lacam(const Problem& problem, const SolverConfig& config)
{
  PlanResult result;
  if (problem.height <= 0 || problem.width <= 0 ||
      problem.starts.size() != problem.goals.size()) {
    result.status = ResultStatus::kError;
    result.message = "invalid_problem";
    return result;
  }
  if (problem.starts.empty()) {
    result.status = ResultStatus::kSolved;
    result.solution.push_back({});
    return result;
  }
  if (has_duplicate_start_cells(problem)) {
    result.status = ResultStatus::kError;
    result.solution = start_solution(problem);
    result.message = "duplicate_start_cell";
    return result;
  }

  const int horizon = std::max(1, config.planning_horizon);
  Budget budget;
  if (config.time_limit_sec > 0.0) {
    budget.limited = true;
    budget.deadline = Clock::now() +
                      std::chrono::milliseconds(
                          std::max(1, static_cast<int>(config.time_limit_sec * 1000.0)));
  }

  const DistanceTable distances = compute_reverse_distances(problem);
  if (!starts_can_reach_goals(problem, distances, horizon)) {
    result.status = ResultStatus::kError;
    result.solution = start_solution(problem);
    result.message = "unreachable_goal";
    return result;
  }

  std::mt19937 random(0);
  std::deque<LacamHNode*> open;
  std::unordered_map<Config, LacamHNode*, LacamConfigHasher> explored;
  std::vector<LacamHNode*> nodes;
  nodes.reserve(1024);

  auto create_node = [&](const Config& node_config, LacamHNode* parent) {
    LacamHNode* node =
        new LacamHNode(problem, config, distances, node_config, parent);
    explored.emplace(node->config, node);
    nodes.push_back(node);
    return node;
  };

  LacamHNode* init = create_node(problem.starts, nullptr);
  LacamHNode* best = init;
  LacamHNode* goal = nullptr;
  open.push_front(init);

  while (!open.empty() && !expired(budget)) {
    LacamHNode* current = open.front();
    if (all_at_goals(problem, current->config)) {
      goal = current;
      break;
    }
    if (current->timestep >= horizon) {
      open.pop_front();
      continue;
    }

    LacamLowLevelNode* low_node = current->next_lowlevel_node(problem, random);
    if (low_node == nullptr) {
      open.pop_front();
      continue;
    }

    Config next;
    const bool has_successor =
        make_lacam_successor(problem, config, budget, distances, *current, *low_node, next);
    delete low_node;
    if (!has_successor) continue;

    const auto known = explored.find(next);
    if (known != explored.end()) {
      LacamHNode* known_node = known->second;
      if (known_node->h < best->h ||
          (known_node->h == best->h && known_node->timestep > best->timestep)) {
        best = known_node;
      }
      if (known_node != current) open.push_front(known_node);
      continue;
    }

    LacamHNode* successor = create_node(next, current);
    if (successor->h < best->h ||
        (successor->h == best->h && successor->timestep > best->timestep)) {
      best = successor;
    }
    open.push_front(successor);
  }

  if (goal != nullptr) {
    result.status = ResultStatus::kSolved;
    result.solution = backtrack_lacam_solution(goal);
  } else {
    result.status = ResultStatus::kPartial;
    result.message = expired(budget) ? "lacam_timeout" : "lacam_exhausted";
    result.solution = backtrack_lacam_solution(best);
  }

  for (LacamHNode* node : nodes) {
    delete node;
  }
  return result;
}

}  // namespace multistep_pibt
