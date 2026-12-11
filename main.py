"""Shortest Path Blitz solver.

Reads one case (N M Q, M directed edges u v w, Q queries s t) and writes
the exact shortest distance for every query, or -1 when unreachable.

Design, driven by the stated bounds (N <= 25000, M <= 60000, Q <= 50000,
0 <= w <= 10**12, total reach over distinct sources <= 160000):
  * integers are parsed with the C scanner behind the json module after
    turning separators into commas (plain split parsing for tiny inputs);
  * edges are packed into single ints (w << 15 | v) in per-node lists;
  * queries are grouped by source, so each distinct source costs one
    search, and a search stops as soon as every target asked from that
    source has been settled; with very many queries, repeated pairs are
    deduplicated first so each distinct pair is answered once;
  * the search is Dijkstra over a binary heap of packed ints
    (dist << 15 | node), or Dial's bucket method (a dict of distance
    buckets plus a heap of the distances present) when every weight is
    small, where ties would make a heap pay its log factor per node;
  * a settled node whose only edge leads to a node with indegree one
    settles that node too, so long chains are walked without heap
    operations (only enabled when the graph is mostly such chains);
  * nodes with no outgoing edge are never pushed unless they are a
    target, since settling them can change nothing;
  * the distance array is allocated fresh when there are few sources
    and reset through a touched list when there are many, so neither
    regime pays O(N) per source.
All arithmetic is exact integer arithmetic; distances may exceed 2**53.
"""

import os

INF = 1 << 62
MASK = 32767  # nodes are < 25000 < 2**15

_table = bytes.maketrans(b" \n", b",,")


def parse(data):
    if len(data) < 8192:
        return list(map(int, data.split()))
    try:
        from _json import make_scanner
    except Exception:  # pragma: no cover - _json is part of CPython
        return list(map(int, data.split()))

    class ScanCtx:
        object_hook = None
        parse_int = int
        parse_float = float
        parse_constant = None
        strict = True
        object_pairs_hook = None
        memo = {}

    text = b"[" + data[:-1].translate(_table) + b"]"
    return make_scanner(ScanCtx())(text.decode(), 0)[0]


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

    adj = [[] for _ in range(n)]
    max_w = 0
    for u, v, w in zip(a[3:edge_end:3], a[4:edge_end:3], a[5:edge_end:3]):
        adj[u].append((w << 15) | v)
        if w > max_w:
            max_w = w

    # Chain walking pays only on a graph that is mostly single-edge
    # nodes without a hub; indegrees are built only in that case.
    chain_ok = False
    indeg = None
    if m < n + n // 2:
        degrees = list(map(len, adj))
        chain_ok = degrees.count(1) > n // 2 and max(degrees) <= 64
    if chain_ok:
        indeg = [0] * n
        for v in a[4:edge_end:3]:
            indeg[v] += 1

    use_dial = max_w <= 64 and m > n
    mark = bytearray(n)
    dist = [INF] * n
    from heapq import heappop, heappush

    def search(s, group, many, adj=adj, mark=mark, use_dial=use_dial,
               chain_ok=chain_ok, indeg=indeg, dist=dist,
               heappop=heappop, heappush=heappush):
        """Settle every target in group from s; return the dist array.

        Group items carry their target in the low 15 bits.
        """
        remaining = 0
        for packed in group:
            t = packed & MASK
            if t != s and not mark[t]:
                mark[t] = 1
                remaining += 1
        if not many:
            dist = [INF] * n
        touched = [s] if many else None
        dist[s] = 0
        if remaining:
            if use_dial:
                buckets = {0: [s]}
                heap = [0]
                while heap and remaining:
                    cur = heappop(heap)
                    for u in buckets.pop(cur):
                        if dist[u] != cur:
                            continue
                        if mark[u]:
                            mark[u] = 0
                            remaining -= 1
                            if not remaining:
                                break
                        for e in adj[u]:
                            v = e & MASK
                            nd = cur + (e >> 15)
                            if nd < dist[v]:
                                if many and dist[v] == INF:
                                    touched.append(v)
                                dist[v] = nd
                                if adj[v] or mark[v]:
                                    bucket = buckets.get(nd)
                                    if bucket is None:
                                        buckets[nd] = [v]
                                        heappush(heap, nd)
                                    else:
                                        bucket.append(v)
            elif chain_ok:
                heap = [s]
                while heap and remaining:
                    x = heappop(heap)
                    u = x & MASK
                    d = x >> 15
                    if d != dist[u]:
                        continue
                    while True:
                        if mark[u]:
                            mark[u] = 0
                            remaining -= 1
                            if not remaining:
                                break
                        au = adj[u]
                        if len(au) == 1:
                            e = au[0]
                            v = e & MASK
                            if indeg[v] == 1:
                                nd = d + (e >> 15)
                                if nd < dist[v]:
                                    if many and dist[v] == INF:
                                        touched.append(v)
                                    dist[v] = nd
                                    u = v
                                    d = nd
                                    continue
                                break
                        for e in au:
                            v = e & MASK
                            nd = d + (e >> 15)
                            if nd < dist[v]:
                                if many and dist[v] == INF:
                                    touched.append(v)
                                dist[v] = nd
                                if adj[v] or mark[v]:
                                    heappush(heap, (nd << 15) | v)
                        break
            else:
                heap = [s]
                while heap and remaining:
                    x = heappop(heap)
                    u = x & MASK
                    d = x >> 15
                    if d != dist[u]:
                        continue
                    if mark[u]:
                        mark[u] = 0
                        remaining -= 1
                        if not remaining:
                            break
                    for e in adj[u]:
                        v = e & MASK
                        nd = d + (e >> 15)
                        if nd < dist[v]:
                            if many and dist[v] == INF:
                                touched.append(v)
                            dist[v] = nd
                            if adj[v] or mark[v]:
                                heappush(heap, (nd << 15) | v)
        for packed in group:
            mark[packed & MASK] = 0
        return dist, touched

    if q >= 20000:
        # Many queries: deduplicate pairs with C-level bulk operations,
        # answer each distinct pair once, then expand by lookup.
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
        many = len(groups) > 16
        answers = {}
        for s, group in groups.items():
            dist, touched = search(s, group, many)
            base = s << 15
            for t in group:
                d = dist[t]
                answers[base | t] = d if d != INF else -1
            if many:
                for v in touched:
                    dist[v] = INF
        return "\n".join(map(str, map(answers.__getitem__, keys))) + "\n"

    # Group query indices by source; pack each as (index << 15) | target.
    groups = {}
    for i, (s, t) in enumerate(zip(sources, targets)):
        packed = (i << 15) | t
        group = groups.get(s)
        if group is None:
            groups[s] = [packed]
        else:
            group.append(packed)
    many = len(groups) > 16
    answers = [0] * q
    for s, group in groups.items():
        dist, touched = search(s, group, many)
        for packed in group:
            d = dist[packed & MASK]
            answers[packed >> 15] = d if d != INF else -1
        if many:
            for v in touched:
                dist[v] = INF
    return "\n".join(map(str, answers)) + "\n"


def main():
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


if __name__ == "__main__":
    main()
