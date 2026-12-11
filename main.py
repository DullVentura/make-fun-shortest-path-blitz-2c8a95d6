"""Shortest Path Blitz solver.

Queries are grouped by source.  A Kahn peel separates the DAG prefix
(nodes whose predecessors are all in the prefix) from the cyclic core:
prefix distances are a single scan in peel order, and only core nodes
enter Dijkstra's heap.  Inside the core, a node with indegree one is
final as soon as its sole predecessor settles, so it is relaxed from a
stack instead of the heap, and a non-target node with outdegree one is
contracted into its sole outgoing edge.  When few nodes are bypassable,
a bucket label-correcting search (bucket width near the median edge
weight) replaces the heap; small integer weights use Dial buckets.
With very many queries from one source the search runs to exhaustion
without target marking, since the last target settles near the end
anyway.  Many-source cases use plain per-source Dijkstra with a
touched-list reset.  Exact integer arithmetic throughout, so answers
past 2**53 stay exact.
"""

import os

INF = 1 << 62
MASK = 32767
_table = bytes.maketrans(b" \n", b",,")


def parse(data):
    if len(data) < 8192:
        return list(map(int, data.split()))
    from _json import make_scanner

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

    # Group queries by source first: the regime depends on source count.
    if q >= 20000:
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

    max_w = max(a[5:edge_end:3], default=0)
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
    sample = sorted(a[5:edge_end:2991])
    med_w = sample[len(sample) // 2] if sample else 0
    del a, sources, targets, sample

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
                                        bucket = buckets.get(nd)
                                        if bucket is None:
                                            buckets[nd] = [v]
                                            heappush(heap, nd)
                                        else:
                                            bucket.append(v)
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
                                        bucket = buckets.get(nd)
                                        if bucket is None:
                                            buckets[nd] = [v]
                                            heappush(heap, nd)
                                        else:
                                            bucket.append(v)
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
        # Kahn peel of the DAG prefix.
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
            # Bucket (Dial-style, width ~median edge weight) label
            # correcting beats the heap when few nodes are bypassable;
            # it is only used run-to-exhaustion, where its out-of-order
            # processing is still exact.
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
            elif remaining and nomark:
                shift = bucket_shift
                buckets = {}
                for v in seeds:
                    bk = dist_local[v] >> shift
                    bucket = buckets.get(bk)
                    if bucket is None:
                        buckets[bk] = [v]
                    else:
                        bucket.append(v)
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
                                    bucket = buckets.get(nb)
                                    if bucket is None:
                                        buckets[nb] = [v]
                                        heappush(heap, nb)
                                    else:
                                        bucket.append(v)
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
            base = s << 15
            for t in group:
                d = dist_local[t]
                answers[base | t] = str(d) if d != INF else "-1"
            if touched:
                for v in touched:
                    dist[v] = INF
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
    # Skip interpreter teardown: the answer file is already written.
    os._exit(0)


if __name__ == "__main__":
    main()
