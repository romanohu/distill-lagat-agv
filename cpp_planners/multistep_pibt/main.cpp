#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "agv_common/parsing.hpp"
#include "agv_common/serialization.hpp"
#include "solver.hpp"

namespace {

std::string read_file(const char* path)
{
  std::ifstream stream(path);
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}

}  // namespace

int main(int argc, char* argv[])
{
  if (argc < 3) {
    std::cout << "ERROR\nmissing_input_files\n";
    return 1;
  }

  const int num_agents = (argc >= 4) ? std::stoi(argv[3]) : 1;
  multistep_pibt::SolverConfig config;
  if (argc >= 5) config.planning_horizon = std::stoi(argv[4]);
  if (argc >= 6) config.time_limit_sec = std::stod(argv[5]);
  if (argc >= 7) config.macro_depth = std::stoi(argv[6]);
  if (argc >= 8) config.macro_candidate_limit = std::stoi(argv[7]);
  if (argc >= 9) config.macro_commit_steps = std::stoi(argv[8]);
  if (argc >= 10) config.macro_beam_width = std::stoi(argv[9]);
  if (argc >= 11) config.intention_bonus = std::stoi(argv[10]);
  if (argc >= 12) config.oscillation_penalty = std::stoi(argv[11]);
  if (argc >= 13) config.flow_pressure_bonus = std::stoi(argv[12]);
  if (argc >= 14) config.history_window = std::stoi(argv[13]);

  agv_common::Problem problem;
  std::string error;
  if (!agv_common::parse_problem(
          read_file(argv[1]), read_file(argv[2]), "", num_agents, problem, error)) {
    std::cout << "ERROR\n" << error << "\n";
    return 1;
  }

  const auto result = multistep_pibt::solve(problem, config);
  std::cout << agv_common::serialize_result(result);
  return result.status == agv_common::ResultStatus::kError ? 1 : 0;
}
