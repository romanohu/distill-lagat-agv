#pragma once

#include <string>

#include "agv_common/types.hpp"

namespace agv_common {

bool is_valid_transition(const Problem& problem, const State& from, const State& to);
bool is_conflict_free_step(const Config& from, const Config& to, std::string* error = nullptr);
bool is_valid_solution_prefix(const Problem& problem, const Solution& solution);
bool is_solved_solution(const Problem& problem, const Solution& solution);

}  // namespace agv_common
