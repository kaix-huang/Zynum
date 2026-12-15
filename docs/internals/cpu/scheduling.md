# CPU capacity and placement

Separate physical topology, the CPU allocation visible to the process, actual task
placement and measured performance. Processor numbers identify logical CPUs for a
session. They cannot identify durable performance classes or determine numerical results.
The [threading contract](threading.md) defines resource ownership, concurrency and
submission behavior.

## Linux

Affinity masks can restrict execution within an assigned cpuset. Record the inherited
mask and the topology inside it, including cores, SMT siblings, caches and NUMA domains.
Include the submitting thread, helper policy, reported Zynum capacity and comparator
settings in the record. Noncontiguous CPU numbering is valid.

The [compatibility policy](../../../src/numerics/execution/policy.zig) derives an allowed
CPU from the inherited affinity mask when explicit worker placement is used.
Placement may help diagnose migration, SMT contention or NUMA locality. Keep an
embedding application's caller and helpers within the allocation and account for
contention between them.

## macOS AArch64

Topology queries describe capacity and cache groupings. QoS expresses scheduling
intent and Mach tags hint at placement. These mechanisms do not establish pinning to a
specific CPU or performance class. Report the exact mechanism and collect actual
placement or task-duration evidence.

Treat heterogeneous splits as a hypothesis. Use capacity weights only when repeated
traces show imbalance and complete-call measurements improve. Keep a uniform route
and ensure the algorithm is correct with fewer helpers or placement on one capacity
class. Helper identity must remain independent of numerical ownership.

## Diagnose a split

State independent work, minimum useful grain, output ownership, workspace and
merge cost. Measure task bodies, submission, waiting and merge separately. Change
one placement or weighting choice at a time and compare complete calls in balanced,
fresh-process runs. More even task times can accompany a slower call.

Check restricted allocations and off-gate shapes before keeping a placement policy.
Use [tuning](../../performance/tuning.md) for retention and rollback and
[benchmarking](../../performance/benchmarking.md) for recording the environment.
