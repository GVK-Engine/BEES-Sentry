#!/usr/bin/env bash
# Start a clean run.
#
# Gazebo's server does not always die when you close the window. If it is
# still alive, the next launch attaches to the OLD world instead of making
# a new one - the clock carries on from where it was and the robots are
# wherever they finished. That is why a run can look like it begins in the
# middle. Clearing the old processes first is the whole point of this file.
set -u
pkill -9 -f gzserver     2>/dev/null
pkill -9 -f gzclient     2>/dev/null
pkill -9 -f sentry_node  2>/dev/null
pkill -9 -f spawn_entity 2>/dev/null
sleep 2
echo "old processes cleared - sim time should start at 0"
ros2 launch bees_sentry bees_sentry.launch.py
