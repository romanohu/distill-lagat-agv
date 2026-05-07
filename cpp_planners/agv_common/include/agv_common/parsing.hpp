#pragma once

#include <string>

#include "agv_common/types.hpp"

namespace agv_common {

bool parse_problem(
    const std::string& map_text,
    const std::string& scene_text,
    const std::string& headings_csv,
    int requested_agents,
    Problem& problem,
    std::string& error);

}  // namespace agv_common
