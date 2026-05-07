#pragma once

namespace multistep_pibt {

struct SolverConfig
{
  int planning_horizon = 192;
  double time_limit_sec = 60.0;
  int macro_depth = 3;
  int macro_candidate_limit = 48;
  int macro_commit_steps = 2;
  int macro_beam_width = 0;
  int intention_bonus = 0;
  int oscillation_penalty = 1000;
  int flow_pressure_bonus = 0;
  int history_window = 4;
  int max_stall_steps = 192;
  int base_priority_step = 16;
  int inherited_priority_bonus = 20000;
  int pressure_bonus = 10000;
  int goal_wait_bonus = 4000;
  int distance_weight = 128;
  int escape_weight = 64;
  int turn_cost = 3;
  int wait_cost = 8;
  int move_cost = 1;
};

}  // namespace multistep_pibt
