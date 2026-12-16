# Running derivative workflows

This page is for users who request processing with `nro run` and want to know
what nro does with that request. It covers how selectors become work, how nro
decides what to rerun, and how work reaches CPU and GPU workers. It applies to
the `anat`, `func`, `clean`, `dynconn`, `microparcellation`, `networks`, and
`contrasts` modules. [Orchestration design](orchestration-design.md) documents
the internals for developers.

## Requesting work

A request names the work you want with selectors. Selectors narrow projects,
participants, modules, workflows, runs, spaces, smoothing levels, tasks, and
contrasts. An omitted selector means all applicable values, with one exception:
when a new `nro run` request omits the workflow, nro selects `main`. A bare
request therefore does not run every defined workflow.

```bash
nro run -p t20 -P nptl -m networks -w main -s fsnative -S 2
```

nro compiles the requested terminal work items and everything they depend on.
Selecting an endpoint together with one of its upstream modules does not
create duplicate demand. A request that names no module takes its endpoints
from each selected workflow. In `main`, the endpoints are `dynconn`,
`networks`, and `contrasts`. Contrasts uses contrasts set `main` unless the
request selects other contrasts or another set. The networks configuration chooses
`dynconn` or `microparcellation` as its source, and that choice is fixed before
planning.

From `clean` onward, space and smoothing are separate work-item entities.
Giving several values requests every combination. nro does not register
combinations that no request uses.

Exact run selectors take the form `--run ENTITY=VALUE[,VALUE...]`. Values for
one entity are alternatives, and different entities must all match. For
example, `--run task=Rest,Movie run=01` selects run 01 of either task.

Commands that act on work already in the registry do not expand selectors this
way. `run --resume` treats every omitted selector as all matching registered
work, including the workflow. Both `run --resume` and `status --update` keep
each work item's recorded workflow and entity values. Registry repair starts
from derivatives that already exist. None of these operations combine selector
values taken from different registry rows.

[Work commands](commands/work.md) lists every selector, execution resource,
status mode, cancellation rule, and repair boundary.

## What happens after you submit

`nro run` starts the scheduler if it is not already running, or joins the one
that is. The scheduler queues planning requests and handles them one at a time
in the order they arrive. Each request is planned from the requesting branch's
pinned source in a separate subprocess, which does not open the scheduler
registry. Separate scheduler threads keep coordinating workers while planning
runs. After the last activity, the scheduler stays available for 12 hours
before it exits.

The planner returns complete work-item specifications before any work is
submitted. Workers then ask the scheduler for ready work items and run each one
in its own subprocess. Inside a work item, the module builds its complete
runner graph before checking freshness. The shared runner executes or skips
each declared step and writes the completion record.

### Reuse of earlier plans

Planning a participant can take time, so nro caches each participant's plan.
The cache key covers the compiled workflow and module lineages, the relevant
contrasts definitions and markup, protected site definitions, the execution
source, and the participant's source-BIDS inventory and metadata. Repeating an
equivalent request recovers the compiled dependency graph instead of
rebuilding every module plan. Later requests also see cache entries and
scientific revisions written by earlier ones, so they compile only scopes that
changed or are new.

Adding, removing, or changing relevant source metadata invalidates the entry.
For imaging files, planning fingerprints the header and the inventory, while
workers and authoritative assessment still check artifact inputs by content.
The cache only speeds up planning. It never decides whether an artifact is
fresh.

### Reuse of earlier results

When the scheduler admits a request, it reassesses only fresh artifacts whose
scientific contracts could satisfy the submitted graph, along with their
dependency closure. Missing, stale, and unrelated historical records cannot be
reused, so nro does not examine them.

Periodic maintenance applies the same check, limited to active attempts,
pending resource-specific steps, and their upstream closure. Queued work never
waits on a scan of unrelated history. A full filesystem reconciliation happens
only when you run `nro status --update`.

## Workers and resources

The worker pool has three resource classes: general, long-CPU, and GPU.

General and long-CPU workers claim complete work items and share the global CPU
concurrency limit. The long-CPU class is reserved for calibrated MSMAll
anatomy. Its workers start with 48 hours, eight CPUs, and at least 64 GB of
memory.

GPU workers run single steps. When a runner reaches a step marked for GPU
execution, it yields. The scheduler records a durable step task, releases the
general worker, and starts a GPU worker once that task is ready. The GPU worker
rebuilds the same fixed module graph, verifies the same inputs and contract,
and runs only the named step. The parent work item then returns to the front of
the general queue and resumes from the fresh step outputs. GPU workers never
claim complete work items, and they exit as soon as no GPU step is ready.

CPU and GPU pools have separate limits. The site setting `concurrency` limits
general derivative and ingestion work. `gpu_concurrency` limits GPU step tasks
and defaults to one. Resource classes, device identifiers, and handoffs affect
only how work runs. They do not change scientific contracts or freshness.

A GPU handoff leaves upstream validation unchanged. Every step follows the same
freshness and publication rules. A claim records the current upstream
generations. nro rejects completion if the work-item contract, its generation,
or those captured dependencies changed while the work ran on either the CPU or
the GPU.

## Shared submission

Slurm charges fairshare to the user who submits a job. So that one user's
priority does not limit the whole pool, each user who runs work lends their
fairshare to it. `nro run` starts a small Slurm job for you, called a
submission agent, unless one is already queued or running. The agent asks
the scheduler for work, submits worker jobs as you, and reports their job IDs.

The scheduler spreads new workers across the live agents in proportion to each
user's Slurm fairshare factor, which it reads from `sshare` and caches for a
minute. Your fairshare can therefore pay for other users' work, and theirs for
yours. A replacement worker that must wait for an earlier one goes to the
earlier worker's owner when that user has an agent. Otherwise it is submitted
without the dependency, because Slurm may refuse dependencies between users.
When no agent is live, the scheduler submits workers as its own user.

Workers that were submitted before a higher-priority user joined can stay
queued behind other work. Every five minutes the scheduler checks workers
that have been pending for at least ten minutes because of priority or
resources. Using the parts of each job's Slurm priority reported by `sprio`, it
estimates the priority the job would have if another user with an agent
submitted it now. A resubmitted job loses the age priority it has accrued, so
the estimate subtracts the job's age and fairshare parts and adds the other
user's fairshare part. The job moves only when the estimate beats its current
priority by at least 10% and by at least 5% of the cluster's fairshare weight.
A long wait raises a job's age priority, so it becomes less likely to move.

To move a job, the scheduler cancels it only if it is still pending, confirms
that it is gone, and submits the same script through the other user's agent.
The new job takes over the old job's worker slot, so concurrency limits are
never exceeded. Each worker moves at most once an hour, and a pass moves at
most ten workers. Moves are written to the scheduler log.

An agent requests one CPU and 2 GB for the scheduler's wall time, on the
scheduler's partition and account. Before its time limit it submits its own
replacement. It exits after an hour with no active scheduler.

`nro stop --user` takes you out of the pool, as described under
[`nro stop`](commands/work.md#nro-stop). If you own the scheduler, the
scheduler asks another user's agent to submit a replacement controller and
keeps serving until the replacement is running. It then hands over its launch
claim and exits, so no third controller can start in between. If the
replacement has not started after 30 minutes, or you passed `--now`, the old
scheduler hands over without waiting, and commands and workers wait for the
replacement.

## Configuration and freshness

Workflows select one configuration ID per configuration class from the external
[definitions store](definitions.md). Resolution produces a complete scientific
configuration and a separate execution snapshot. Compiled definitions that are
equivalent share work even when their YAML is formatted differently.
[Workflows and configuration](configuration.md) explains which settings are
scientific.

A work-item contract records the substantive configuration, direct inputs,
dependency topology and generations, processing policy, and required outputs.
Command formatting, scheduler resources, Git identity, and source-capture paths
do not affect freshness. The filesystem remains the authority on whether
outputs exist and satisfy their contracts.

By default, `nro status` reports saved state without checking files.
`nro status --update` performs the authoritative assessment and updates the
registry. It may cancel an active attempt whose contract is obsolete.
[Work-item planning and execution](work-item-lifecycle.md) describes the full
state model.

## Requests from development branches

A development checkout sends its compiled graph and execution recipe to the
installed central scheduler. The scheduler finds compatible artifacts from
ancestor branches and assigns output paths that the branch owns. Each attempt
runs from the source and site settings captured at submission, so one worker
can serve different branches in turn without keeping any branch's imports. See
[development](development.md#requests-and-execution) for inheritance and
cross-branch invalidation.

## Direct module execution

The installed `nro` command is the normal entry point. For diagnosis, each
module can also be run directly:

```bash
python -m nro.modules.anat -p t20 -P nptl -w main
python -m nro.modules.func -p t20 -P nptl -w main \
  --run task=Rest run=01
python -m nro.modules.clean -p t20 -P nptl -w main \
  --space fsnative --smoothing 2 --run task=Rest run=01
python -m nro.modules.dynconn -p t20 -P nptl -w main \
  --space fsnative --smoothing 2
python -m nro.modules.microparcellation -p t20 -P nptl -w main \
  --space fsnative --smoothing 2
python -m nro.modules.networks -p t20 -P nptl -w main \
  --space fsnative --smoothing 2
python -m nro.modules.contrasts -p t20 -P nptl -w main \
  --task langlocSN --model main --space fsnative --smoothing 2
```

These commands use the same configuration compiler, execution context, runner,
and artifact contracts as scheduled work. Scientific results and freshness
rules are the same either way.

## Scheduler internals

Most users can skip this section. It describes where the scheduler keeps its
state, which matters when you inspect the control root or diagnose the
scheduler itself.

The configured private control root has this layout:

```text
CONTROL/
  shared/scheduler/registry.sqlite3
  shared/scheduler/service/{progress,status.json,status-static-*,status-dynamic-*}
  shared/scheduler/service/agents/<user>.json
  branches/<branch-id>/registry.sqlite3
```

The scheduler database is the only authority for requests, attempts, workers,
Slurm submissions, and the concurrency limit. Its only long-lived client is a
Slurm controller job that runs while the scheduler is active. Commands and
workers send it direct TCP requests. A request that can be retried stays in
SQLite until its result commits.

Each branch database records that branch's compiled scientific contracts,
workflow lineages, and artifact observations. All projects and branches share
worker capacity this way, and the scheduler never imports development code.

Cached status reads an atomic JSON snapshot. The `status.json` manifest
combines a reusable static graph with a small dynamic-state component, so
routine execution changes do not rewrite the whole cached report. The scheduler
publishes a new snapshot after a change once requests have paused for two
seconds. While requests keep arriving, it publishes at most every 30 seconds,
so cached status can lag that much behind.

The scheduler log prefixes each line with a UTC timestamp. Sending SIGUSR1 to a
scheduler or worker process writes the stack of every thread to its log. If the
scheduler's service loop or its registry lock makes no progress for two
minutes, the scheduler writes those stacks itself, and repeats every two
minutes while the stall lasts. When background work such as maintenance or
capacity planning causes a stall of 15 minutes, the scheduler exits with
status 75. Its lease then expires, the next command or worker starts a
replacement, and the replacement replays every recorded request. A stall inside
a command or worker request never ends the scheduler, because the replacement
would replay that request into the same stall.

The scheduler keeps current state, not an unbounded history of requests and
allocations. It preserves active demand, the provenance of existing
derivatives, unresolved diagnostics, and the dependency closures of all three.
Records for finished publications store only terminal identities, and plans for
reconciling inherited inputs are stored compressed.

Periodic compaction runs in transactions. It removes superseded attempts and
finished worker and Slurm records. It keeps every started attempt on a work
item's current revision, so `ELAPSED` in `nro status` includes interrupted and
retried attempts. Incremental vacuuming then reclaims the freed pages
gradually.
