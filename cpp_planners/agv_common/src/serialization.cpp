#include "agv_common/serialization.hpp"

#include <sstream>

namespace agv_common {

namespace {

const char* status_text(ResultStatus status)
{
  switch (status) {
    case ResultStatus::kSolved:
      return "SOLVED";
    case ResultStatus::kPartial:
      return "PARTIAL";
    case ResultStatus::kError:
      return "ERROR";
  }
  return "ERROR";
}

}  // namespace

std::string serialize_result(const PlanResult& result)
{
  std::ostringstream output;
  output << status_text(result.status) << '\n';
  if (result.status == ResultStatus::kError) {
    output << result.message;
    if (result.message.empty() || result.message.back() != '\n') {
      output << '\n';
    }
    return output.str();
  }

  for (const auto& config : result.solution) {
    for (const auto& state : config) {
      output << state.row << ',' << state.col << ',' << state.heading << '|';
    }
    output << '\n';
  }
  return output.str();
}

}  // namespace agv_common
