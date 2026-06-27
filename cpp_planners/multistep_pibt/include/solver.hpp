#pragma once

#include "config.hpp"
#include "agv_common/types.hpp"

namespace multistep_pibt {

agv_common::PlanResult solve(
    const agv_common::Problem& problem,
    const SolverConfig& config);

agv_common::PlanResult solve_lacam(
    const agv_common::Problem& problem,
    const SolverConfig& config);

}  // namespace multistep_pibt
