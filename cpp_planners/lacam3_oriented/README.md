# lacam3_oriented

LaCAM3 planner wrapper for AGV-oriented experiments.

The search core is the existing `cpp_planners/lacam3` implementation. The
Python `lacam3_oriented` interface converts the returned grid paths into the
four AGV actions: forward, turn left, turn right, and wait.
