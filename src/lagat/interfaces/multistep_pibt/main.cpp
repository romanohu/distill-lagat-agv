#include <string>

#include "agv_common/parsing.hpp"
#include "agv_common/serialization.hpp"
#include "solver.hpp"

extern "C" {
const char* run_multistep_pibt(const char* map_content,
                                    const char* scene_content,
                                    int num_agents,
                                    int planning_horizon,
                                    double time_limit_sec,
                                    int macro_depth,
                                    int macro_candidate_limit,
                                    int macro_commit_steps,
                                    int macro_beam_width,
                                    int intention_bonus,
                                    int oscillation_penalty,
                                    int flow_pressure_bonus,
                                    int history_window);
const char* run_lacam_multistep_pibt(const char* map_content,
                                    const char* scene_content,
                                    int num_agents,
                                    int planning_horizon,
                                    double time_limit_sec,
                                    int macro_depth,
                                    int macro_candidate_limit,
                                    int macro_commit_steps,
                                    int macro_beam_width,
                                    int intention_bonus,
                                    int oscillation_penalty,
                                    int flow_pressure_bonus,
                                    int history_window);
}

namespace {

const char* run_solver(const char* map_content,
                       const char* scene_content,
                       int num_agents,
                       int planning_horizon,
                       double time_limit_sec,
                       int macro_depth,
                       int macro_candidate_limit,
                       int macro_commit_steps,
                       int macro_beam_width,
                       int intention_bonus,
                       int oscillation_penalty,
                       int flow_pressure_bonus,
                       int history_window,
                       bool use_lacam)
{
  thread_local std::string output;
  if (map_content == nullptr || scene_content == nullptr) {
    output = "ERROR\ninvalid_input\n";
    return output.c_str();
  }

  agv_common::Problem problem;
  std::string error;
  if (!agv_common::parse_problem(
          map_content, scene_content, "", num_agents, problem, error)) {
    agv_common::PlanResult result;
    result.status = agv_common::ResultStatus::kError;
    result.message = error;
    output = agv_common::serialize_result(result);
    return output.c_str();
  }

  multistep_pibt::SolverConfig config;
  config.planning_horizon = planning_horizon;
  config.time_limit_sec = time_limit_sec;
  config.macro_depth = macro_depth;
  config.macro_candidate_limit = macro_candidate_limit;
  config.macro_commit_steps = macro_commit_steps;
  config.macro_beam_width = macro_beam_width;
  config.intention_bonus = intention_bonus;
  config.oscillation_penalty = oscillation_penalty;
  config.flow_pressure_bonus = flow_pressure_bonus;
  config.history_window = history_window;
  output = agv_common::serialize_result(
      use_lacam ? multistep_pibt::solve_lacam(problem, config)
                : multistep_pibt::solve(problem, config));
  return output.c_str();
}

}  // namespace

const char* run_multistep_pibt(const char* map_content,
                                    const char* scene_content,
                                    int num_agents,
                                    int planning_horizon,
                                    double time_limit_sec,
                                    int macro_depth,
                                    int macro_candidate_limit,
                                    int macro_commit_steps,
                                    int macro_beam_width,
                                    int intention_bonus,
                                    int oscillation_penalty,
                                    int flow_pressure_bonus,
                                    int history_window)
{
  return run_solver(
      map_content,
      scene_content,
      num_agents,
      planning_horizon,
      time_limit_sec,
      macro_depth,
      macro_candidate_limit,
      macro_commit_steps,
      macro_beam_width,
      intention_bonus,
      oscillation_penalty,
      flow_pressure_bonus,
      history_window,
      false);
}

const char* run_lacam_multistep_pibt(const char* map_content,
                                    const char* scene_content,
                                    int num_agents,
                                    int planning_horizon,
                                    double time_limit_sec,
                                    int macro_depth,
                                    int macro_candidate_limit,
                                    int macro_commit_steps,
                                    int macro_beam_width,
                                    int intention_bonus,
                                    int oscillation_penalty,
                                    int flow_pressure_bonus,
                                    int history_window)
{
  return run_solver(
      map_content,
      scene_content,
      num_agents,
      planning_horizon,
      time_limit_sec,
      macro_depth,
      macro_candidate_limit,
      macro_commit_steps,
      macro_beam_width,
      intention_bonus,
      oscillation_penalty,
      flow_pressure_bonus,
      history_window,
      true);
}
