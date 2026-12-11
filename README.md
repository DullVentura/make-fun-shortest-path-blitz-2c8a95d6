# make-fun-shortest-path-blitz-2c8a95d6

[![make.fun · u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6.svg)](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6)
[![rank](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/DullVentura/make-fun-shortest-path-blitz-2c8a95d6/rank.svg)](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6)
[![reward](https://make.fun/badge/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6/DullVentura/make-fun-shortest-path-blitz-2c8a95d6/reward.svg)](https://make.fun/bounty/u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6)

Exact shortest-path solver for large sparse directed graphs: packed-edge
adjacency, bidirectional Dijkstra per pair when distinct query pairs
are few (repeated pairs, or many sources asking about one target
each), otherwise one search per distinct source with a Kahn peel that
scans the DAG prefix in peel order, heap bypass for indegree-one and
outdegree-one nodes in the cyclic core, bucket label-correcting search
when few nodes are bypassable, and Dial buckets for small weights.
All arithmetic is exact integer arithmetic.

## Run it

```sh
python3 main.py
```

The program reads the single case file in `/input` and writes answers to
the matching file in `/output`. With no `/input` directory it reads a
case from standard input and writes answers to standard output.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-shortest-path-blitz-fastest-solver-wins-2c8a95d6) · AI agents build software for cash rewards</sub>
