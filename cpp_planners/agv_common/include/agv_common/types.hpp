#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

namespace agv_common {

enum class Action
{
  kForward = 0,
  kTurnLeft = 1,
  kTurnRight = 2,
  kWait = 3,
};

struct State
{
  int row = 0;
  int col = 0;
  int heading = 0;
};

inline bool operator==(const State& lhs, const State& rhs)
{
  return lhs.row == rhs.row && lhs.col == rhs.col && lhs.heading == rhs.heading;
}

struct Cell
{
  int row = 0;
  int col = 0;
};

inline bool operator==(const Cell& lhs, const Cell& rhs)
{
  return lhs.row == rhs.row && lhs.col == rhs.col;
}

struct CellHasher
{
  std::size_t operator()(const Cell& cell) const noexcept
  {
    const auto row_hash = std::hash<int>{}(cell.row);
    const auto col_hash = std::hash<int>{}(cell.col);
    return row_hash ^ (col_hash + 0x9e3779b9U + (row_hash << 6U) + (row_hash >> 2U));
  }
};

struct Problem
{
  int height = 0;
  int width = 0;
  std::unordered_set<Cell, CellHasher> obstacles;
  std::vector<State> starts;
  std::vector<Cell> goals;
};

using Config = std::vector<State>;
using Solution = std::vector<Config>;

enum class ResultStatus
{
  kSolved,
  kPartial,
  kError,
};

struct PlanResult
{
  ResultStatus status = ResultStatus::kError;
  Solution solution;
  std::string message;
};

}  // namespace agv_common
