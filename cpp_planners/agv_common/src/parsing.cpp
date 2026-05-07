#include "agv_common/parsing.hpp"

#include <cctype>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "agv_common/transition.hpp"

namespace agv_common {

namespace {

void trim_cr(std::string& line)
{
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
}

std::string trim_space(const std::string& text)
{
  std::size_t begin = 0;
  while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) {
    ++begin;
  }
  std::size_t end = text.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
    --end;
  }
  return text.substr(begin, end - begin);
}

std::vector<std::string> split_tab(const std::string& line)
{
  std::vector<std::string> fields;
  std::size_t start = 0;
  while (true) {
    const auto end = line.find('\t', start);
    if (end == std::string::npos) {
      fields.push_back(line.substr(start));
      return fields;
    }
    fields.push_back(line.substr(start, end - start));
    start = end + 1;
  }
}

bool parse_int(const std::string& token, int& value)
{
  try {
    std::size_t consumed = 0;
    value = std::stoi(token, &consumed);
    return consumed == token.size();
  } catch (...) {
    return false;
  }
}

bool is_valid_heading(int heading)
{
  return 0 <= heading && heading < 4;
}

bool parse_headings(const std::string& headings_csv, std::vector<int>& headings)
{
  headings.clear();
  if (headings_csv.empty()) {
    return true;
  }
  if (headings_csv.back() == ',') {
    return false;
  }
  std::istringstream stream(headings_csv);
  std::string item;
  while (std::getline(stream, item, ',')) {
    const auto token = trim_space(item);
    int heading = 0;
    if (token.empty() || !parse_int(token, heading) || !is_valid_heading(heading)) {
      return false;
    }
    headings.push_back(heading);
  }
  return true;
}

bool parse_map(const std::string& map_text, Problem& problem)
{
  std::istringstream stream(map_text);
  std::string line;
  bool saw_map = false;
  int height = -1;
  int width = -1;
  while (std::getline(stream, line)) {
    trim_cr(line);
    if (line == "map") {
      saw_map = true;
      break;
    }
    std::istringstream row(line);
    std::string key;
    int value = 0;
    if (row >> key >> value) {
      if (key == "height") {
        height = value;
      } else if (key == "width") {
        width = value;
      }
    }
  }

  if (!saw_map || height <= 0 || width <= 0) {
    return false;
  }

  Problem parsed;
  parsed.height = height;
  parsed.width = width;
  for (int row = 0; row < height; ++row) {
    if (!std::getline(stream, line)) {
      return false;
    }
    trim_cr(line);
    if (static_cast<int>(line.size()) != width) {
      return false;
    }
    for (int col = 0; col < width; ++col) {
      const char value = line[static_cast<std::size_t>(col)];
      if (value == '@' || value == 'T' || value == 'O' || value == 'W') {
        parsed.obstacles.insert(Cell{row, col});
      } else if (value != '.' && value != 'G') {
        return false;
      }
    }
  }
  problem = std::move(parsed);
  return true;
}

bool parse_scene_row(
    const std::vector<std::string>& fields,
    const std::vector<int>& headings,
    std::size_t agent,
    Problem& problem)
{
  if (fields.size() < 9) {
    return false;
  }

  int start_col = 0;
  int start_row = 0;
  int goal_col = 0;
  int goal_row = 0;
  int scene_width_or_height = 0;
  int scene_height_or_width = 0;
  if (!parse_int(fields[2], scene_width_or_height) ||
      !parse_int(fields[3], scene_height_or_width) ||
      !parse_int(fields[4], start_col) || !parse_int(fields[5], start_row) ||
      !parse_int(fields[6], goal_col) || !parse_int(fields[7], goal_row)) {
    return false;
  }

  const bool dimensions_match =
      (scene_width_or_height == problem.width && scene_height_or_width == problem.height) ||
      (scene_width_or_height == problem.height && scene_height_or_width == problem.width);
  if (!dimensions_match) {
    return false;
  }

  int heading = 0;
  if (fields.size() >= 10 && !fields[9].empty()) {
    if (!parse_int(fields[9], heading) || !is_valid_heading(heading)) {
      return false;
    }
  } else if (agent < headings.size()) {
    heading = headings[agent];
  } else if (!headings.empty()) {
    return false;
  }

  const Cell start{start_row, start_col};
  const Cell goal{goal_row, goal_col};
  if (!is_free(problem, start) || !is_free(problem, goal)) {
    return false;
  }

  problem.starts.push_back(State{start.row, start.col, heading});
  problem.goals.push_back(goal);
  return true;
}

}  // namespace

bool parse_problem(
    const std::string& map_text,
    const std::string& scene_text,
    const std::string& headings_csv,
    int requested_agents,
    Problem& problem,
    std::string& error)
{
  error.clear();
  Problem parsed;
  if (!parse_map(map_text, parsed)) {
    error = "invalid_map";
    return false;
  }

  std::vector<int> headings;
  if (!parse_headings(headings_csv, headings)) {
    error = "invalid_scene";
    return false;
  }

  std::istringstream stream(scene_text);
  std::string line;
  bool saw_scene_row = false;
  while (std::getline(stream, line)) {
    trim_cr(line);
    if (line.empty() || line.rfind("version", 0) == 0) {
      continue;
    }
    saw_scene_row = true;
    if (requested_agents > 0 &&
        static_cast<int>(parsed.starts.size()) >= requested_agents) {
      continue;
    }
    const auto fields = split_tab(line);
    if (!parse_scene_row(fields, headings, parsed.starts.size(), parsed)) {
      error = "invalid_scene";
      return false;
    }
  }

  if (!saw_scene_row) {
    error = "empty_scene";
    return false;
  }
  if (requested_agents > 0 && static_cast<int>(parsed.starts.size()) != requested_agents) {
    error = "scene_agent_count_mismatch";
    return false;
  }
  if (!headings.empty() && headings.size() > parsed.starts.size()) {
    error = "scene_agent_count_mismatch";
    return false;
  }

  problem = std::move(parsed);
  return true;
}

}  // namespace agv_common
