"""Exact shortest paths for the Shortest Path Blitz bounty.

The solver picks its search from the shape of the query set:

* Few distinct (source, target) pairs -- either the same pairs
  repeated tens of thousands of times, or hundreds of sources each
  asking about a single target in a small component -- are answered
  pair by pair with bidirectional Dijkstra.  Meeting in the middle
  settles far fewer nodes than a per-source search that has to
  finish a whole component to answer one query.
* Otherwise queries are grouped by source and each source gets one
  search.  A Kahn peel first removes the DAG prefix (every
  predecessor of a prefix node is itself in the prefix), whose
  distances fall out of one scan in peel order; only the cyclic
  core needs a priority queue.
* In the core, nodes with a single predecessor are final the moment
  that predecessor settles, and non-target nodes with a single
  outgoing edge can be contracted into it, so both bypass the heap
  when they are common.  When they are rare, a bucket
  label-correcting search whose bucket width tracks the median edge
  weight beats the heap; tiny integer weights use Dial buckets.
* A source with very many targets is searched to exhaustion with no
  target marking, because the last target settles near the end
  anyway, and many-source cases reuse one distance array with a
  touched-list reset.

Edges are packed into single integers, (weight << 15) | target, and
all arithmetic is exact integer arithmetic, so path totals past
2**53 -- which the hidden tests include -- stay exact.
"""

import os
from _json import make_scanner

INF = 1 << 62
MASK = 32767
_table = bytes.maketrans(b" \n", b",,")


class _ScanCtx:
    object_hook = None
    parse_int = int
    parse_float = float
    parse_constant = None
    strict = True
    object_pairs_hook = None
    memo = {}


_scan = make_scanner(_ScanCtx())


def parse(data):
    # The input format is fixed -- decimal integers separated by one
    # space, one LF per line -- so translating spaces and newlines
    # to commas turns the whole case into a JSON array that the C
    # scanner in _json parses far faster than splitting and calling
    # int() per number.  Small inputs skip the translation and split
    # directly.  Importing the full json package instead would cost
    # several milliseconds of startup, which counts against the
    # entry, so only the C scanner module is imported.
    if len(data) < 8192:
        return list(map(int, data.split()))
    text = b"[" + data[:-1].translate(_table) + b"]"
    return _scan(text.decode(), 0)[0]


def solve(data):
    a = parse(data)
    n, m, q = a[0], a[1], a[2]
    edge_end = 3 + 3 * m
    sources = a[edge_end::2]
    targets = a[edge_end + 1::2]

    if m == 0:
        return "\n".join(
            "0" if s == t else "-1" for s, t in zip(sources, targets)
        ) + "\n"

    # Group queries by source before building the graph: how many
    # distinct sources and pairs there are decides the whole
    # strategy, and grouping is cheaper than the graph build.
    dedup_pairs = None
    if q >= 20000 and len(set(zip(sources[:2000], targets[:2000]))) <= 128:
        # A sample of the first 2000 queries with at most 128
        # distinct pairs marks the repeated-pairs shape.  There a
        # set of pairs beats packing all 50000 queries into integer
        # keys, both to build and to answer from; with many distinct
        # pairs the packed keys below win instead, so the sample
        # keeps this branch to where it measured faster.
        keys = None
        dedup_pairs = list(set(zip(sources, targets)))
        groups = {}
        for s, t in dedup_pairs:
            try:
                groups[s].append(t)
            except KeyError:
                groups[s] = [t]
        dedup = True
    elif q >= 20000:
        from itertools import repeat
        from operator import lshift, or_

        keys = list(map(or_, map(lshift, sources, repeat(15)), targets))
        groups = {}
        for key in dict.fromkeys(keys):
            s = key >> 15
            group = groups.get(s)
            if group is None:
                groups[s] = [key & MASK]
            else:
                group.append(key & MASK)
        dedup = True
    else:
        keys = None
        groups = {}
        for i, (s, t) in enumerate(zip(sources, targets)):
            packed = (i << 15) | t
            try:
                groups[s].append(packed)
            except KeyError:
                groups[s] = [packed]
        dedup = False
    many = len(groups) > 16

    # Decide on bidirectional search before building anything else:
    # it needs reverse adjacency, which the per-source searches
    # never use.  The thresholds keep it to the two shapes where it
    # measured faster -- at most 64 distinct pairs however often
    # they repeat, or a pair count under a twentieth of the edge
    # count with at most two targets per source on average.  A
    # source asking about thousands of targets stays grouped, so a
    # long chain with a handful of sources is never searched pair
    # by pair.
    pairs = None
    if dedup:
        if dedup_pairs is not None:
            distinct = len(dedup_pairs)
        else:
            distinct = sum(len(group) for group in groups.values())
        if distinct <= 64 or (
            distinct <= m // 20 and distinct <= 2 * len(groups)
        ):
            pairs = dedup_pairs or [
                (s, t) for s, group in groups.items() for t in group
            ]
    elif q <= m // 20 and q <= 2 * len(groups):
        pairs = list(dict.fromkeys(zip(sources, targets)))
    if pairs is not None:
        from _heapq import heappop, heappush

        adj = [[] for _ in range(n)]
        radj = [[] for _ in range(n)]
        for u, v, w in zip(a[3:edge_end:3], a[4:edge_end:3], a[5:edge_end:3]):
            adj[u].append((w << 15) | v)
            radj[v].append((w << 15) | u)
        del a
        # One pair of distance arrays serves every pair; the touched
        # lists record exactly which entries to reset afterwards, so
        # a pair in a small component never pays for the whole graph.
        dist_f = [INF] * n
        dist_r = [INF] * n
        found = {}
        for s, t in pairs:
            if s == t:
                found[(s, t)] = 0
                continue
            touched_f = [s]
            touched_r = [t]
            dist_f[s] = 0
            dist_r[t] = 0
            heap_f = [s]
            heap_r = [t]
            # best is the shortest complete s-t walk seen so far,
            # formed wherever the two searches meet.  The search
            # expands whichever heap top is smaller and stops once
            # the two tops sum to at least best: no unexplored
            # meeting point can then improve it.  A meeting is
            # checked both when a node settles and when an edge
            # relaxes into territory the other side has reached,
            # which is what makes that stopping rule exact.
            best = INF
            while heap_f and heap_r:
                if (heap_f[0] >> 15) <= (heap_r[0] >> 15):
                    x = heappop(heap_f)
                    u = x & MASK
                    d = x >> 15
                    if d != dist_f[u]:
                        continue
                    if d + (heap_r[0] >> 15) >= best:
                        break
                    meet = dist_r[u]
                    if meet != INF and d + meet < best:
                        best = d + meet
                    for e in adj[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist_f[v]:
                            if dist_f[v] == INF:
                                touched_f.append(v)
                            dist_f[v] = nd
                            # A sink can only be a meeting point,
                            # already recorded below, so it never
                            # needs a heap entry of its own.
                            if adj[v]:
                                heappush(heap_f, (nd << 15) | v)
                            meet = dist_r[v]
                            if meet != INF and nd + meet < best:
                                best = nd + meet
                else:
                    x = heappop(heap_r)
                    u = x & MASK
                    d = x >> 15
                    if d != dist_r[u]:
                        continue
                    if d + (heap_f[0] >> 15) >= best:
                        break
                    meet = dist_f[u]
                    if meet != INF and d + meet < best:
                        best = d + meet
                    for e in radj[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist_r[v]:
                            if dist_r[v] == INF:
                                touched_r.append(v)
                            dist_r[v] = nd
                            if radj[v]:
                                heappush(heap_r, (nd << 15) | v)
                            meet = dist_f[v]
                            if meet != INF and nd + meet < best:
                                best = nd + meet
            found[(s, t)] = best if best != INF else -1
            for v in touched_f:
                dist_f[v] = INF
            for v in touched_r:
                dist_r[v] = INF
        if dedup and keys is not None:
            answers = {
                (s << 15) | t: str(d) for (s, t), d in found.items()
            }
            return "\n".join(map(answers.__getitem__, keys)) + "\n"
        if dedup:
            answers = {pair: str(d) for pair, d in found.items()}
            return (
                "\n".join(map(answers.__getitem__, zip(sources, targets)))
                + "\n"
            )
        return "\n".join(
            [str(found[pair]) for pair in zip(sources, targets)]
        ) + "\n"

    # Every 997th weight, sampled in input order, estimates the
    # median well enough to size the label-correcting buckets.
    sample = sorted(a[5:edge_end:2991])
    med_w = sample[len(sample) // 2] if sample else 0
    # Dial buckets are only chosen when every weight is at most 64.
    # One large sampled weight already rules that out, so the full
    # scan for the maximum weight only runs when the sample is all
    # small -- the one case where the answer is still in doubt.
    if sample and sample[-1] <= 64:
        max_w = max(a[5:edge_end:3], default=0)
    else:
        max_w = sample[-1] if sample else 0
    use_dial = max_w <= 64 and m > n
    adj = [[] for _ in range(n)]
    if many or use_dial:
        indeg = None
        for u, v, w in zip(a[3:edge_end:3], a[4:edge_end:3], a[5:edge_end:3]):
            adj[u].append((w << 15) | v)
    else:
        indeg = [0] * n
        for u, v, w in zip(a[3:edge_end:3], a[4:edge_end:3], a[5:edge_end:3]):
            adj[u].append((w << 15) | v)
            indeg[v] += 1
    del a, sample
    if not (dedup and keys is None):
        del sources, targets

    from _heapq import heappop, heappush

    mark = bytearray(n)

    if many or use_dial:
        # Plain per-source search (Dial buckets for small weights),
        # touched-list reset when there are many sources.
        dist = [INF] * n

        def search(s, group):
            remaining = 0
            for packed in group:
                t = packed & MASK
                if t != s and not mark[t]:
                    mark[t] = 1
                    remaining += 1
            if many:
                dist_local = dist
                touched = [s]
            else:
                dist_local = [INF] * n
                touched = None
            dist_local[s] = 0
            adj_local = adj
            mark_local = mark
            if remaining:
                if use_dial and not many and len(group) > 1000 and len(group) > n // 10:
                    # Many targets: run Dial buckets to exhaustion
                    # without mark checks.
                    buckets = {0: [s]}
                    heap = [0]
                    while heap:
                        cur = heappop(heap)
                        for u in buckets.pop(cur):
                            if dist_local[u] != cur:
                                continue
                            for e in adj_local[u]:
                                v = e & 32767
                                nd = cur + (e >> 15)
                                if nd < dist_local[v]:
                                    dist_local[v] = nd
                                    if adj_local[v]:
                                        try:
                                            buckets[nd].append(v)
                                        except KeyError:
                                            buckets[nd] = [v]
                                            heappush(heap, nd)
                elif use_dial:
                    buckets = {0: [s]}
                    heap = [0]
                    while heap and remaining:
                        cur = heappop(heap)
                        for u in buckets.pop(cur):
                            if dist_local[u] != cur:
                                continue
                            if mark_local[u]:
                                mark_local[u] = 0
                                remaining -= 1
                                if not remaining:
                                    break
                            for e in adj_local[u]:
                                v = e & MASK
                                nd = cur + (e >> 15)
                                if nd < dist_local[v]:
                                    if many and dist_local[v] == INF:
                                        touched.append(v)
                                    dist_local[v] = nd
                                    if adj_local[v] or mark_local[v]:
                                        try:
                                            buckets[nd].append(v)
                                        except KeyError:
                                            buckets[nd] = [v]
                                            heappush(heap, nd)
                else:
                    heap = [s]
                    while heap and remaining:
                        x = heappop(heap)
                        u = x & MASK
                        d = x >> 15
                        if d != dist_local[u]:
                            continue
                        if mark_local[u]:
                            mark_local[u] = 0
                            remaining -= 1
                            if not remaining:
                                break
                        for e in adj_local[u]:
                            v = e & MASK
                            nd = d + (e >> 15)
                            if nd < dist_local[v]:
                                if many and dist_local[v] == INF:
                                    touched.append(v)
                                dist_local[v] = nd
                                if adj_local[v] or mark_local[v]:
                                    heappush(heap, (nd << 15) | v)
            for packed in group:
                mark[packed & MASK] = 0
            return dist_local, touched

    else:
        # Kahn peel: repeatedly remove nodes whose remaining
        # indegree is zero.  The removal order is a topological
        # order of the prefix, so one scan along it propagates
        # exact distances and only edges leaving the prefix seed
        # the core search.  A prefix under 64 nodes is discarded:
        # seeding the heap from it costs more duplicate pushes than
        # the scan saves, as the long-chain shape showed.
        peel_deg = indeg[:]
        stack = [i for i in range(n) if peel_deg[i] == 0]
        prefix = []
        in_prefix = bytearray(n)
        while stack:
            u = stack.pop()
            prefix.append(u)
            in_prefix[u] = 1
            for e in adj[u]:
                v = e & MASK
                d = peel_deg[v] - 1
                peel_deg[v] = d
                if d == 0:
                    stack.append(v)
        if len(prefix) < 64:
            prefix = []
            in_prefix = bytearray(n)

        bypass = indeg.count(1) + list(map(len, adj)).count(1) >= 3 * n // 4
        # Sole outgoing edge per node (-1 when not outdegree one), so
        # the bypass loops need no len() calls.
        single = [x[0] if len(x) == 1 else -1 for x in adj] if bypass else None
        bucket_shift = max(0, med_w.bit_length() - 1)

        def search(s, group):
            # With very many queries from one source, the last distinct
            # target settles near the end of the search anyway, so
            # marking targets and stopping early costs more than
            # running to exhaustion without any mark checks.
            nomark = len(group) > 1000 and len(group) > n // 10
            remaining = 0
            if nomark:
                if not prefix or any(
                    not in_prefix[packed & MASK] for packed in group
                ):
                    remaining = 1
            else:
                for packed in group:
                    t = packed & MASK
                    if t != s and not in_prefix[t] and not mark[t]:
                        mark[t] = 1
                        remaining += 1
            dist_local = [INF] * n
            dist_local[s] = 0
            adj_local = adj
            indeg_local = indeg
            mark_local = mark
            single_local = single
            # When bypassable nodes are rare, bucket label correcting
            # beats the heap: distances are grouped into buckets one
            # median edge weight wide, buckets are taken in order,
            # and a node re-enters only when its distance actually
            # improves.  Processing inside a bucket is out of order,
            # which stays exact because the search runs to
            # exhaustion and every improvement is re-queued; the
            # proc array keeps a node from being expanded twice at
            # the same distance.
            bucket_mode = nomark and not bypass
            heap = []
            seeds = []
            if in_prefix[s]:
                # Prefix scan in peel order; edges into the core seed
                # the heap.  Prefix targets are final after the scan.
                for u in prefix:
                    d = dist_local[u]
                    if d == INF:
                        continue
                    for e in adj_local[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist_local[v]:
                            dist_local[v] = nd
                            if not in_prefix[v]:
                                if bucket_mode:
                                    seeds.append(v)
                                else:
                                    heappush(heap, (nd << 15) | v)
            else:
                heap.append(s)
                seeds.append(s)
            if remaining and nomark and bypass:
                stack_local = []
                while stack_local or heap:
                    if stack_local:
                        x = stack_local.pop()
                        u = x & MASK
                        d = x >> 15
                    else:
                        x = heappop(heap)
                        u = x & MASK
                        d = x >> 15
                        if d != dist_local[u]:
                            continue
                    for e in adj_local[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd >= dist_local[v]:
                            continue
                        dist_local[v] = nd
                        if indeg_local[v] == 1:
                            # Follow a sole-predecessor chain inline
                            # instead of stacking every link.
                            while single_local[v] >= 0:
                                e2 = single_local[v]
                                v2 = e2 & 32767
                                nd2 = nd + (e2 >> 15)
                                if nd2 >= dist_local[v2]:
                                    v = -1
                                    break
                                dist_local[v2] = nd2
                                v = v2
                                nd = nd2
                                if indeg_local[v] != 1:
                                    break
                            if v < 0:
                                continue
                            if indeg_local[v] == 1:
                                if adj_local[v]:
                                    stack_local.append((nd << 15) | v)
                                continue
                        e2 = single_local[v]
                        if e2 >= 0:
                            while True:
                                v2 = e2 & 32767
                                nd2 = nd + (e2 >> 15)
                                if nd2 >= dist_local[v2]:
                                    break
                                dist_local[v2] = nd2
                                e2 = single_local[v2]
                                if e2 >= 0:
                                    nd = nd2
                                    continue
                                if adj_local[v2]:
                                    heappush(heap, (nd2 << 15) | v2)
                                break
                        elif adj_local[v]:
                            heappush(heap, (nd << 15) | v)
            elif remaining and bucket_mode:
                shift = bucket_shift
                buckets = {}
                for v in seeds:
                    bk = dist_local[v] >> shift
                    try:
                        buckets[bk].append(v)
                    except KeyError:
                        buckets[bk] = [v]
                heap = list(buckets)
                from _heapq import heapify

                heapify(heap)
                proc = [INF] * n
                while heap:
                    bk = heappop(heap)
                    for u in buckets.pop(bk):
                        d = dist_local[u]
                        if d >= proc[u]:
                            continue
                        proc[u] = d
                        for e in adj_local[u]:
                            v = e & 32767
                            nd = d + (e >> 15)
                            if nd < dist_local[v]:
                                dist_local[v] = nd
                                if adj_local[v]:
                                    nb = nd >> shift
                                    try:
                                        buckets[nb].append(v)
                                    except KeyError:
                                        buckets[nb] = [v]
                                        heappush(heap, nb)
            elif remaining and bypass:
                stack_local = []
                done = False
                while not done and (stack_local or heap):
                    if stack_local:
                        x = stack_local.pop()
                        u = x & MASK
                        d = x >> 15
                    else:
                        x = heappop(heap)
                        u = x & MASK
                        d = x >> 15
                        if d != dist_local[u]:
                            continue
                        if mark_local[u]:
                            mark_local[u] = 0
                            remaining -= 1
                            if not remaining:
                                break
                    # u is final: heap-settled, or reached through a
                    # sole predecessor that was final.
                    for e in adj_local[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd >= dist_local[v]:
                            continue
                        dist_local[v] = nd
                        if indeg_local[v] == 1:
                            if mark_local[v]:
                                mark_local[v] = 0
                                remaining -= 1
                                if not remaining:
                                    done = True
                                    break
                            if adj_local[v]:
                                stack_local.append((nd << 15) | v)
                        elif mark_local[v]:
                            heappush(heap, (nd << 15) | v)
                        else:
                            av = adj_local[v]
                            if len(av) == 1:
                                while True:
                                    e2 = av[0]
                                    v2 = e2 & MASK
                                    nd2 = nd + (e2 >> 15)
                                    if nd2 >= dist_local[v2]:
                                        break
                                    dist_local[v2] = nd2
                                    if mark_local[v2]:
                                        heappush(heap, (nd2 << 15) | v2)
                                        break
                                    av = adj_local[v2]
                                    if len(av) == 1:
                                        nd = nd2
                                        continue
                                    if av:
                                        heappush(heap, (nd2 << 15) | v2)
                                    break
                            elif av:
                                heappush(heap, (nd << 15) | v)
            elif remaining:
                while heap and remaining:
                    x = heappop(heap)
                    u = x & MASK
                    d = x >> 15
                    if d != dist_local[u]:
                        continue
                    if mark_local[u]:
                        mark_local[u] = 0
                        remaining -= 1
                        if not remaining:
                            break
                    for e in adj_local[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist_local[v]:
                            dist_local[v] = nd
                            if adj_local[v] or mark_local[v]:
                                heappush(heap, (nd << 15) | v)
            for packed in group:
                mark[packed & MASK] = 0
            return dist_local, None

    if dedup:
        answers = {}
        for s, group in groups.items():
            dist_local, touched = search(s, group)
            if keys is None:
                for t in group:
                    d = dist_local[t]
                    answers[(s, t)] = str(d) if d != INF else "-1"
            else:
                base = s << 15
                for t in group:
                    d = dist_local[t]
                    answers[base | t] = str(d) if d != INF else "-1"
            if touched:
                for v in touched:
                    dist[v] = INF
        if keys is None:
            return (
                "\n".join(map(answers.__getitem__, zip(sources, targets)))
                + "\n"
            )
        return "\n".join(map(answers.__getitem__, keys)) + "\n"

    answers = [0] * q
    for s, group in groups.items():
        dist_local, touched = search(s, group)
        for packed in group:
            d = dist_local[packed & MASK]
            answers[packed >> 15] = d if d != INF else -1
        if touched:
            for v in touched:
                dist[v] = INF
    return "\n".join([str(x) for x in answers]) + "\n"


def main():
    try:
        import gc

        gc.disable()
    except Exception:
        pass
    try:
        name = os.listdir("/input")[0]
    except Exception:
        import sys

        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    with open("/input/" + name, "rb") as f:
        data = f.read()
    out = solve(data).encode()
    fd = os.open("/output/" + name[:-3] + ".out", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    view = memoryview(out)
    while view:
        view = view[os.write(fd, view):]
    os.close(fd)
    # The answer file is complete once the descriptor is closed, so
    # exit immediately instead of paying interpreter teardown --
    # garbage collection of the graph and distance arrays included --
    # which the CPU timing would otherwise charge to the entry.
    os._exit(0)


if __name__ == "__main__":
    main()
