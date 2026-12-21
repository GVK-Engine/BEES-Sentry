# BEES-Sentry

Twelve ground robots hold a ring around a moving vehicle and keep holding it while some of them are destroyed. No commander, no reassignment, nothing broadcast between them.

![Coverage cost after losses, three controllers](docs/figures/baseline.gif)

Three of eight robots are destroyed at 20 s. The red line is bearing control with no commander: every survivor is still sitting exactly on the bearing it was given when there were eight, so every error term is zero and nothing moves. It never recovers. The blue line is gap control, back at the optimum in 1.1 s with nothing communicated.

## The problem

A convoy escort. One vehicle crosses contested ground on a known route, twelve small ground robots escort it, a decoy is present, and robots are destroyed as it goes.

The obvious approach is to assign each robot a bearing. That works until a robot dies. After a loss every survivor is still sitting exactly on the bearing it was given when the team was larger, so every error term is zero, nothing moves, and the hole stays open. It stays open until a commander recomputes the assignment and broadcasts it, and a commander is both a single point of failure and the exact thing you cannot rely on when the robots are being shot at.

So this controls the gaps between neighbours instead of positions. Each robot only ever compares the gap on its left with the gap on its right. The gaps around a ring sum to 360 degrees no matter what, so Laplacian consensus on a cycle drives all of them to 360/N, the coverage optimum. When N changes the target changes by itself. There is nothing to recompute because nothing was ever assigned.

## The comparison that matters

Three of eight robots destroyed:

| | Settles at | Time to get there |
| --- | --- | --- |
| Bearing control, no commander | 90 degrees, permanently | never |
| Bearing control, commander reassigns | 36.0 degrees, the optimum | needs the commander |
| Gap control | 36.0 degrees, the optimum | 1.1 s, nothing communicated |

## What was measured

254 seconds in Gazebo. Twelve robots, three destroyed, three reserves brought in.

| Quantity | Measured | Read it against |
| --- | --- | --- |
| Closest approach, robot to robot | 0.48 m | 0.37 m is chassis contact |
| Closest approach, robot to asset | 1.07 m | 0.37 m is contact |
| Asset off its route | 0.01 m median, 0.30 m worst | the route is 8.8 m wide |
| Quorum on the correct contact | 30 s | a decoy was present throughout |
| Changes on station | 6 | 3 losses, 3 reinforcements |
| Wreckage on the route | none, clear by 1.62, 1.85, 1.88 m | 0.37 m chassis width |

![The ring re-spaces itself after every change on station](docs/figures/recovery.png)

The widest gap against the ideal, with the roster underneath. The dashed line steps because the number on station changes, and the measured gap follows it each time without anything being recomputed. The spikes are the moment of loss, before the survivors have closed the hole.

![Angular gaps converging on the ideal spacing](docs/figures/spacing.png)

Every gap, not just the widest. From a scattered start they collapse onto the ideal by 40 s. The shaded stretches are when a wreck is sitting on the ring, where the widest gap has to exceed the ideal because no survivor can stand on that bearing.

![Separation between robots and between a robot and the asset](docs/figures/collision.png)

Collision avoidance is a velocity limiter with a control barrier function QP behind it. The QP is implemented and measured, and over the whole mission the limiter alone never let the pair distance below 0.48 m, so the barrier was never actually needed.

## The part that did not work

I tried W-MSR resilient consensus so the team could survive a robot that lies about its bearing, rather than one that simply dies. It does not work here, and the reason is structural rather than a tuning problem.

W-MSR needs every node to still have a value left after it throws away the f largest and f smallest it received, which needs more than 2f neighbours. On a ring every robot has exactly two. So even for a single liar there is nothing left after trimming.

I measured it instead of just arguing it. 25 random starting arrangements, four lie magnitudes, 100 paired runs. Switching the filter on changed the final formation error by **exactly zero degrees in every run**.

| Lie | No filter | k = 1 | k = 2 | k = 3 |
| --- | --- | --- | --- | --- |
| 20 deg | 40.3 | 40.3 | 138.4 | 140.1 |
| 45 deg | 38.6 | 38.6 | 123.7 | 135.6 |
| 90 deg | 77.3 | 77.3 | 104.0 | 110.4 |
| 120 deg | 101.9 | 101.9 | 72.3 | 103.0 |

Median formation error in degrees after 120 s, one captured robot out of eight. Widening the listening window to k neighbours each side makes trimming arithmetically possible and makes the result worse, because a false bearing changes the sort order of the ring, so the median ends up averaging robots that are not actually neighbours. A median cannot repair a permuted cycle.

The code is still here, disabled. The honest claim is resilience to robots being lost, not to robots being captured. Closing that needs a formation where each robot has more than two neighbours. A different graph, not a different filter.

## Simulation against hardware

Twelve physical GRITSBot robots on the Georgia Tech Robotarium.

Gazebo held 3.4 degrees of spacing error. Hardware held 8.4. I spent a while assuming the controller was wrong before working out it was mostly the ring radius. Gazebo ran a 1.9 m ring, the Robotarium arena only fits 0.38 m, and wheel lag that does not matter at 1.9 m is a much larger fraction of a small circumference.

Shrinking the arena by a factor of five also exposed three bugs the bigger one had hidden, all in path following rather than in the formation:

1. A keep-up gate that froze the path parameter permanently once the asset fell behind.
2. Uncommanded reserves left parked inside the formation's path.
3. A route whose half-height was smaller than the ring radius, so the crossing point of the figure of eight sat inside the escort cage and the asset could never drive through its own route.

All three were reproduced in a stub, fixed, and locked down with tests. The route now has four checks on it, including one that its half-height exceeds the ring radius, which is the condition bug 3 violated.

## The mission

![The Gazebo mission](docs/figures/gazebo.gif)

Mid-mission, after two losses. The red asset is driving its figure of eight, the orange robots are holding the ring on it, the black squares are wrecks that stay where they fell, and the blue decoy is alone in the corner where it was left. The full video has the whole arc, from the scouts sweeping an empty floor to the last reserve arriving.

![The Robotarium run](docs/figures/robotarium.gif)

The same behaviour on twelve physical GRITSBot robots at the Georgia Tech Robotarium, with the route and the escort ring projected onto the arena floor. The ring is formed and tracking here. In the full video quorum is reached at 25 s, a robot is lost at 65 s and a reserve arrives at 90 s.

Full videos: [Gazebo run](https://drive.google.com/file/d/1btFFYBNEmGpGeeiEJlvZdujqUuOEVMHe/view) · [Robotarium run, 285 s](https://drive.google.com/file/d/1Qe9Ad5wenqVglu_7Hx_oYNuMJHYqiomm/view) · [Mission replay, rendered straight from the log](https://drive.google.com/file/d/1dzeAUgKzoFdrgnw0XNnOBElrDTC970ZJ/view)

## Running it

Needs ROS 2 and Gazebo.

```bash
git clone https://github.com/GVK-Engine/BEES-Sentry.git
cd bees-sentry
colcon build --symlink-install
source install/setup.bash
./src/bees_sentry/run.sh
```

`run.sh` kills any `gzserver` left alive first. Gazebo's server does not always die with its window, and if it is still running the next launch attaches to the old world, so the clock carries on and the run looks like it starts in the middle.

```bash
cd src/bees_sentry
python -m pytest              # six test files
python study_baseline.py      # bearing control against gap control
python study_quorum.py        # asset against decoy
python study_cbf.py           # the barrier QP
python study_lag.py           # wheel lag against ring radius
python study_lasalle.py       # convergence
python study_search.py        # search, and study_search_scale.py for arena scaling
python make_baseline_figure.py
```

The study scripts run on the recorded data in this repo. `make_figures.py` and `render_mission.py` additionally need the Gazebo mission log, `gazebo_widest_gap.csv`.

## Layout

```
src/bees_sentry/           ROS 2 package, ament_python
  bees_sentry/
    sentry_core.py         the gap controller, the quorum model, the barrier QP
    sentry_node.py         the ROS 2 node
    mission.py             losses, reserves, mission state
    world.py               the asset, its route, the decoy
  launch/                  bees_sentry.launch.py
  test_*.py                six test files
  study_*.py               the experiments behind every number here
  *.npz, *.npy             recorded run data the studies read
robotarium/                the Robotarium hardware script
docs/                      the full report, and the figures
```

## What is not in here

- The time to quorum is measured, not derived. A bound would need the search folded in, and the search is a heavy-tailed walk whose hitting time this does not analyse.
- The quorum result covers the decision given the readings, not the search that produces them. It is the right design when the asset and the decoy differ substantially, and the wrong design for choosing between two comparable candidates.
- Resilience is claimed against loss, not against capture.
- Everything here is a differential-drive ground robot in a flat arena. No terrain, no outdoor sensing.

The full write-up, with the four proofs and the measurements behind each, is in [docs/BEES-Sentry-report.pdf](docs/BEES-Sentry-report.pdf).

## Author

Vamshikrishna Gadde
MS Robotics and Autonomous Systems, Arizona State University, December 2026

[vgadde5@asu.edu](mailto:vgadde5@asu.edu) · [LinkedIn](https://www.linkedin.com/in/vamshikrishna-gadde9999) · [GVK-Engine](https://github.com/GVK-Engine)

MIT licensed. See [LICENSE](LICENSE).