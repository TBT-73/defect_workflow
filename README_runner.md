# The job runner (`dwf.py --conv`, `dwf.py --batch`)

The job runner is the part of `dwf.py` that runs CASTEP calculations on a cluster. For each
calculation it works out how many cores, how much memory and how much walltime the job needs, writes
the job script from your template, submits it, waits for it, and restarts it if it runs out of time.
It is the first part of `dwf.py`. Until November 2026 it was a script of its own, called
`supercell_convergence.py`.

The defect workflow, which is the rest of `dwf.py`, runs every CASTEP job through the runner, and has
its own README, `README.md`. The runner can also be used on its own, in two ways:

- **A size series** (`python3 dwf.py --conv NAME`). The runner builds one defect in a series of
  supercells of growing size, relaxes it in each, and stops once its formation energy has converged
  with the size of the cell.
- **A batch** (`python3 dwf.py --batch FILE`). The runner runs any list of CASTEP calculations you
  give it. This is how the workflow uses it.

---

## Contents

1. [What you need](#what-you-need)
2. [The size series](#the-size-series)
3. [Batch mode](#batch-mode)
4. [The job template](#the-job-template)
5. [Cores, nodes, partitions and memory](#cores-nodes-partitions-and-memory)
6. [Walltimes and restarts](#walltimes-and-restarts)
7. [Dry runs](#dry-runs)
8. [Running, stopping and carrying on](#running-stopping-and-carrying-on)
9. [Output files](#output-files)
10. [Keyword reference](#keyword-reference)
11. [Troubleshooting](#troubleshooting)
12. [Examples for ARCHER2 and Cirrus](#examples-for-archer2-and-cirrus)

---

## What you need

- Python 3.9 or later, with `numpy` and `ase`. The runner needs none of the workflow's other
  packages.
- CASTEP, and a batch system. Slurm is the default; SGE and PBS can be used by setting `submit_cmd`
  and `status_cmd`.
- Optionally, `mace-torch`, for the MACE pre-relaxation of a size series.

On ARCHER2 or Cirrus, a working environment can be made like this:

```bash
module load PrgEnv-gnu cray-python
python -m venv ~/myenv && source ~/myenv/bin/activate
pip install ase mace-torch        # mace-torch only if you use prerelax : mace
```

---

## The size series

A defect in a periodic supercell interacts with its own copies in the neighbouring cells, so its
energy depends on the size of the cell. The size series finds a cell big enough for that interaction
not to matter.

### Quick start

```bash
python3 dwf.py --conv-example > CaO_SbCa.conv
```

```bash
python3 dwf.py --conv CaO_SbCa --prepare-only
```

```bash
nohup python3 dwf.py --conv CaO_SbCa > out.log 2>&1 &
```

The first command writes an annotated input file, which you then edit: the cell, the `.param`, the
job template, the defect, the host energy and the resources. The second builds and checks the inputs
without submitting anything. The third runs the series. The runner waits for its jobs, so start it
with `nohup` (or inside `tmux` or `screen`). You can stop it and run the same command again at any
time: finished and queued calculations are picked up, not repeated.

### What it calculates

For each supercell size $n$, the runner works out

$$
E_f^*(n) = E_{\text{defect}}(n) - E_{\text{host}}(n) + E_{\text{corr}}(n)
$$

where $E_{\text{defect}}$ is the energy of the defect supercell, $E_{\text{host}}$ the energy of the
same supercell without the defect, and $E_{\text{corr}}$ a correction for a charged defect (zero for a
neutral one; see [Charged defects](#charged-defects)). This is the formation energy without its
chemical-potential and Fermi-level terms, which are the same for every size and so don't affect the
convergence. The series stops when $E_f^*$ changes by less than `tol` from one size to the next, and
prints the full expression for the formation energy.

### What it does for each size

1. **It builds the supercell**, n copies of your relaxed primitive (or conventional) cell, in the
   shape given by `%block transform` (by default, n × n × n).
2. **It puts in the defect**, such as `Sb_Ca` and `Vac_O`.
   - The components after the first go on their nearest sites of the right kind to the first.
   - The whole defect is placed as close to the cell centre as it can be. The first component may go
     on any copy of its site in the primitive cell, or on any site that a pure translation of the
     crystal makes identical to it (for example, any of the four Ca of a conventional rock-salt
     cell). The runner picks the copy that puts the components' mean position nearest the centre.
   - The complex keeps the same shape and orientation in every supercell: it is only moved, never
     turned.
   - The table of sizes at the start shows how far the defect's centre is from the cell's centre
     (`off-centre/A`). This isn't always zero, because a defect has to sit on lattice sites. When the
     cell centre is a lattice site, for example, the midpoint of a nearest-neighbour Ca–O pair can get
     no closer to it than half a bond length.
   - Defect cells run **without symmetry** (`symmetry_generate` is removed), so that the relaxation
     can break it. The pristine supercells keep their symmetry.
3. **It sets the k-points**: a Monkhorst–Pack grid with the same spacing as your primitive cell's,
   or the one `kgrid` or `kspacing` gives.
4. **It can pre-relax the defect cell with MACE**, if you ask it to.
5. **It runs a CASTEP dry run**, which gives the number of k-points and an estimate of the memory.
6. **It plans and submits the relaxation.** It chooses the cores or nodes, the partition and the
   walltime, writes `job.sh` from your template, and submits a relaxation of the defect cell. Only the
   atoms move; the lattice stays at the bulk value (`fix_all_cell : true`).
7. **It keeps the relaxation going.** A relaxation that runs out of time stops cleanly and is
   resubmitted to carry on.
8. **It gets the energy.** Once the relaxation has converged, the runner either takes its final
   energy (`singlepoint : false`), or runs a single point on the relaxed structure
   (`singlepoint : true`).
9. **It gets the host's energy.** With `bulk_mode : supercell`, each pristine supercell is run with the
   same settings, and its energy is used. With `bulk_mode : peratom`, the host's energy is the number
   of atoms times `e_bulk`.

The first pass runs the two smallest sizes together. Each later pass adds the next size, until the
energy has converged or the sizes run out.

### The input file

The settings go in `<seedname>.conv`, which is written like a CASTEP `.param` file: one
`keyword : value` per line (an equals sign or a space also works), `%block name` ... `%endblock name`
for blocks, keywords in any case, and `#` or `!` to start a comment. File names are relative to the
input file. An unknown or misspelt keyword is rejected, with a suggestion.
`python3 dwf.py --conv-example` prints a template with every keyword explained.

A minimal input:

```
cell      : CaO_convent.cell
param     : CaO.param
jobscript : job_template.sh

%block defect
Sb_Ca
Vac_O
%endblock defect

e_bulk      : -721.83 eV
tol         : 0.05 eV
sizes       : 2 3 4 5
singlepoint : false
```

### How to write the defect

- `X_Y` is element X on a Y site, for example `Sb_Ca`.
- `Vac_Y` is a Y vacancy, for example `Vac_O`.
- `X_Y:k` uses the k-th Y site of the primitive cell, for example `Vac_O:2`.
- `X_Y@s` gives the substituted atom a starting spin of s, in unpaired electrons. For example,
  `Sb_Ca@3` writes `SPIN=3` on the Sb in the defect's `.cell`. It is only a starting guess. It isn't
  used for the pristine cells, and it doesn't change the work directory's name. Check the
  `net spin of system` line near the top of the `.castep` file, or of the dry run's: it should read
  3.000. If it doesn't, CASTEP has kept its own default total spin, so add `spin : 3` to the `.param`
  as well (the runner uses it for the defect runs only). With `fix_occupancy : false`, CASTEP holds
  the total spin only for its first `spin_fix` SCF cycles (10 by default) and then lets it relax. With
  `fix_occupancy : true`, the occupancies, and so the spin, stay as set.
- For vanadium, use its atomic number (`23_Ca`), because `V_Ca` would be ambiguous.

### The host's energy must match

Use the relaxed host cell, and the energy per atom from that same calculation, with the same cut-off,
functional and pseudopotentials as `param`. With `bulk_mode : supercell` this is checked for you: the
`E_host-N*e_bulk` column of the results table should be close to zero.

### Charged defects

Put the charge in **both** the `.param` and the `geom_param` (for example `charge : -1`). The
relaxations read `geom_param`, but the single points, whose energies are used, read the `.param`. The
runner removes `charge` and `spin` for the pristine cells. It stops before submitting anything if the
two files disagree, and afterwards it reads the charge each defect actually ran with from its
`.castep` file.

The starting spin has to suit the number of electrons: an even number of electrons needs an even
spin, for example `Sb_Ca@2` for the triplet −1 state of Sb_Ca + V_O.

**Why a correction is needed.** A charged defect in a periodic cell interacts with its own copies, and
with the uniform background charge that CASTEP adds to keep the cell neutral. That spurious energy
shrinks only as $1/L$, where $L$ is the size of the cell, so the uncorrected $E_f^*$ creeps with size
(by about 0.04 to 0.06 eV between the 2×2×2 and 3×3×3 CaO cells for a charge of −1) and may never get
within `tol`. The correction removes most of it.

- **Makov–Payne, to first order** (`charge_correction : mp`). This is the energy of a point charge in
  a lattice of its copies, with the neutralising background, screened by the static dielectric
  constant:
  $$
  E_1 = \frac{q^2 \alpha_M}{2 \varepsilon L}
  $$
  where $q$ is the charge, $\varepsilon$ the static dielectric constant, and $\alpha_M$ the Madelung
  constant of the cell's lattice. The runner works out $\alpha_M/L$ for the actual supercell with an
  Ewald sum, so any cell shape works. With $L = V^{1/3}$, $\alpha_M$ is 2.837 for a simple cubic
  lattice and 2.888 for FCC and BCC lattices.
- **Lany–Zunger** (`charge_correction : lz`, the default). A real defect's charge is spread out
  rather than a point, and its screened interaction is smaller. Lany and Zunger found that this
  scaling works well:
  $$
  E_{\text{corr}} = \left[1 + c_{\text{sh}}\left(1 - \frac{1}{\varepsilon}\right)\right] E_1
  $$
  where the shape factor $c_{\text{sh}}$ is −0.369 for a simple cubic cell, −0.343 for FCC, −0.342
  for BCC, and about −1/3 otherwise. For a large $\varepsilon$, the correction is about two thirds of
  $E_1$.
- `charge_correction : none` turns the correction off, and a note reminds you that $E_f^*$ may not
  converge.

Set `dielectric` to the static dielectric constant (electronic plus ionic, for example from DFPT). It
is required for a charged defect unless the correction is off. For CaO with a charge of −1 and
$\varepsilon = 11.95$, the Lany–Zunger correction is 0.117 eV in the 2×2×2 cell and 0.078 eV in the
3×3×3 cell.

The results table then shows the charge and the correction, and $E_f^*$ (the value compared with
`tol`) is the corrected one. `convergence.json` also holds the uncorrected value, `E_f_raw`.

**Limits.** There is no potential alignment (it needs CASTEP's electrostatic potential), no dipole or
quadrupole term, and $\varepsilon$ is a single number, so use an average for an anisotropic host.
These matter less for convergence, which compares sizes, than for absolute formation energies. For
final formation energies, apply a full scheme, such as Freysoldt's or Kumagai and Oba's, in your
analysis.

### MACE pre-relaxation

```
prerelax         : mace
prerelax_model   : medium-mpa-0
prerelax_fmax    : 0.05 eV/ang
prerelax_steps   : 500
prerelax_threads : 8
```

With these settings, each defect cell is first relaxed with a MACE foundation model, with the atoms
moving and the cell fixed, using ASE's LBFGS optimiser. This runs on the machine where the runner
runs. CASTEP then starts from that structure, so it needs fewer geometry steps. The final structure
and energy are still CASTEP's.

- The result is kept in `prerelax.json` (the structure, the number of steps, the energy change and the
  largest move), with the optimiser's log in `prerelax.log`. A stored result is reused, and the log
  says so.
- A different model or tolerance rewrites the inputs of the calculations that haven't been submitted
  yet.
- `prerelax_model` takes any `mace_mp` model name (such as `matpes-pbe`) or a `.model` file.
- `prerelax_rattle` adds small random displacements first, to break symmetry, and `prerelax_device`
  can be `cuda`.
- For each relaxation, the log reports how far CASTEP moved the atoms from the MACE structure.

Keep `prerelax_threads` modest on a shared login node.

---

## Batch mode

Batch mode runs any list of CASTEP calculations with the same machinery as the size series: dry runs,
layouts, partitions, walltimes, restarts, the `STOP` file, and carrying on. It builds no supercells
or defects: each job runs the structure it is given.

```bash
python3 dwf.py --batch jobs.batch
```

The defect workflow runs every CASTEP job this way, with the structures it builds. It also uses the
runner's functions to build supercells and place defects, and to submit and check its MACE jobs.

### The batch file

A batch file is written like a `.conv` file. It holds:

- the runner settings: `jobscript`, `cores_per_node`, `charging`, `max_nodes` or `max_cores`,
  `%block partitions`, `walltime`, `max_restarts`, `delete_check`, the `dryrun_` settings, `poll` and
  so on;
- `param`, the `.param` every job starts from (the runner sets `task`), and `geom_param`, a separate
  `.param` for the relaxations, if you want one;
- `cell`, the `.cell` from which every job copies `species_pot` and its other settings (but not its
  structure or k-points);
- `kspacing`, for jobs without their own grid, and `energy` and `workdir` (by default
  `batch_<file name>`);
- `max_jobs`, the most jobs to have in the queue at once, and `tolerate_failures`, which marks a job
  that fails as failed and carries on with the others;
- `pack` and `array` (below);
- `%block jobs`, with one job per line: `name  structure-file  [option=value ...]`.

A job you cancel with `scancel` isn't a failure: it goes back into the runner's queue. (When the
workflow runs the batch, it also takes up `max_jobs` and a few other settings from `NAME.run` while
it runs; see `README.md`.)

Each job line can have these options. Structure files are read with ASE.

| Option | What it does |
|---|---|
| `kind=geom` or `kind=sp` | A relaxation, which carries on from its `.check` file when it runs out of time, or anything else. |
| `task=...` | The CASTEP task, for example `phonon+efield`. |
| `fix_cell=false` | Relaxes the cell as well as the atoms. |
| `symmetry=true` | Keeps the `.cell`'s symmetry keywords. |
| `kgrid=1,1,1` | The job's own Monkhorst–Pack grid. |
| `offset=gamma` | A grid offset, `gamma` or three numbers. |
| any other `keyword=value` | A `.param` keyword for this job only, for example `charge=-1` or `spin=2`. |

An example:

```
jobscript      : archer2.sh
cores_per_node : 128
max_nodes      : 2
param    : CaO.param
cell     : CaO_prim.cell
kspacing : 0.05
max_jobs : 8
tolerate_failures : true

%block jobs
host    CaO_prim.cell   kind=geom  fix_cell=false  symmetry=true
d1_q0   cand1.cell      kind=geom  kgrid=1,1,1  charge=0   spin=1  spin_polarized=true
d1_qm1  cand1.cell      kind=geom  kgrid=1,1,1  charge=-1  spin=0  spin_polarized=true
%endblock jobs
```

Each job gets its own folder, dry run, plan, walltime and restarts, as in a size series. Jobs that
would give the same dry run share one. If a job's inputs change after it was set up, it is set up
again if it never ran. If it has run, the runner stops; `--force` keeps its results.
`--resubmit-failed` starts failed jobs again from the beginning.

At the end, the results are printed as a table and written to `batch_results.json` in the work
directory. While the runner waits, it keeps a file called `progress.txt` there. Its first line gives
the number of finished jobs, and below it is one line for each job as it finishes, such as
`[14:02:11] 1,201/4,980  job_17: done`. So `tail -f progress.txt` follows the batch. The log also
gives the count every 10 minutes. The runner
keeps each job's `job_info.json` in memory once it has read it, and doesn't read a finished job's
output again, so its own work grows only in step with the number of jobs, even for thousands of
jobs. Because of this, don't edit a `job_info.json` file while the runner is running.

From Python, call `run_batch(workdir, jobs, args, cell_text, param_text, ...)`. Its comment in
`dwf.py` lists the job options.

### Several jobs on one node (`pack : N`)

Every job waits in the queue on its own. With `pack : N`, up to N jobs share one Slurm job, which
waits in the queue only once.

**On a machine that hands out whole nodes** (`charging : node`), the N jobs share one node, each on
`cores_per_node`/N cores. Each job is planned for its share as usual, from its k-points and its dry
run's memory. Together the jobs get three-quarters of the node's memory, in proportion to their cores,
and a job that doesn't fit in its share runs on its own. The pack's script, `packs/pack_NNN/job.sh`
in the work directory, is made of the template's `#SBATCH` lines for one whole node (with
`--exclusive`, and without `--ntasks-per-node` and `--cpus-per-task`), followed by one background line
per job, and then `wait`. Each job's line changes to the job's folder and runs the template's CASTEP
line with `srun --nodes=1 --ntasks=n --cpus-per-task=c --exact --mem=...M` in front of it.

**On a machine that charges by the core** (`charging : core`), the pack asks for its jobs' own cores
instead: the first job in the queue and the jobs after it on the same partition, as long as their
cores fit on one node. For example, four jobs of 64 cores give a pack of
`--ntasks-per-node=256 --cpus-per-task=1`, without `--exclusive`. Each job runs in the pack with its
own `srun --exact`, its own processes and cores per process, and `--mem-per-cpu` for the memory its
cores bring. That value comes from `SLURM_MEM_PER_CPU`, which Slurm sets in the job, so that the jobs'
memory adds up to the pack's; if Slurm doesn't set it, the partition's memory per core is used.

In both cases:

- Each job's output, including its `slurm-<job id>.out`, stays in its own folder, and its
  `job_info.json` records the pack.
- When fewer than N jobs are left, they share the node evenly. A job left on its own is planned for
  whole nodes.
- A job that needs a restart runs on its own, when `max_jobs` leaves a place.
- The pack keeps all its cores until its last job ends, and you are charged for them, so pack jobs
  that take about as long as each other.
- The template's CASTEP line must use `srun`.

### Job arrays (`array : N`)

For thousands of jobs on Slurm, the runner can submit the waiting jobs as job arrays of up to N tasks,
instead of one `sbatch` each. Each job is planned as usual, just before it goes. Jobs whose `job.sh`
asks for the same resources (the same script, apart from the job's name, seed and walltime) go into
one array, and others go into arrays of their own. A job left on its own goes as a plain job.

The array's script, `packs/array_NNN/job.sh`, is that `job.sh` with `--array=0-<n-1>`, the longest of
the jobs' walltimes, and a name for the group. In place of the CASTEP line, it reads the task's folder
and seed from line `SLURM_ARRAY_TASK_ID + 1` of `tasks.txt` beside it (the folder, a tab, then the
seed), goes to that folder, and runs CASTEP there, with the output in
`slurm-<array job id>_<task>.out`. Each job is recorded with its task's id,
`<array job id>_<task>`, so `squeue`, `sacct`, timings and restarts work as for a job of its own. A
restart goes as a job of its own, when `max_jobs` leaves a place.

`max_jobs` still counts every task, as Slurm does for its limits on each user. The queue holds at most
`max_jobs` tasks, and is topped up with a new array once `array_min` places are free, or once there
is room for all the jobs left. By default `array_min` is a quarter of N, or of `max_jobs` if that is
smaller, and it is capped at N and `max_jobs`. A bigger `array_min` sends fewer, bigger arrays, but
the queue runs lower while the runner waits for the places. The runner reads the queue once per check
for all the jobs, with `squeue -h -r -u $USER -o '%i %T'`, and doesn't use `status_cmd`.

Sites limit the size of an array. Slurm's default allows 1,000 tasks, and
`scontrol show config | grep -i maxarray` shows your site's limit; keep N within it. Without `pack`,
the template's CASTEP line doesn't need `srun`.

### Arrays of packs (`array` and `pack` together)

With both settings, each task of an array is a pack: one node (or, with `charging : core`, its jobs'
cores of a shared node) running M jobs side by side (`pack : M`), each with its own `srun --exact`,
cores and memory, as in a pack. With `pack : 40` on 40-core nodes, that is one job per core, and an
array of 50 tasks runs 2,000 such jobs on 50 nodes from a single `sbatch`.

Jobs planned to share a node that would run alike there (the same processes, cores per process,
threads, memory and partition) go M to a task, in one array, `packs/pack_array_NNN/job.sh`. With
`charging : core`, a task holds as many as fit on a node's cores, up to M. The script has the pack's
`#SBATCH` lines with `--array=0-<packs - 1>` and the longest of all its jobs' walltimes. In place of
the CASTEP line, it loops over the task's M jobs, which are lines task × M + 1 to (task + 1) × M of
`tasks.txt`. It starts each in its own folder in the background, with its output in
`slurm-<array job id>_<task>.out` there, and then waits for them all.

Every task is a full pack. The jobs left over, fewer than M, go as a pack of their own, each planned
for more of the node as with `pack` alone, and a job left on its own gets whole nodes. A group too
small for two full packs goes as plain packs, and jobs too big to share a node go in plain arrays.
`max_jobs` and `array_min` count tasks, so `max_jobs : 500` queues up to 500 × M jobs at once. Without
`mem_per_core` or `%block partitions`, the runner can't know a node's memory, so jobs that differ only
in their dry runs' memory share an array, each given the most that any of them needs.

### Dry runs in one job (`dryrun_pack : N`)

With `dryrun_on : compute`, each dry run is otherwise a job of its own. `dryrun_pack : N` runs up to N
of them side by side in one job, `packs/dryrun_NNN/job.sh`. Its script has the dry-run template's
`#SBATCH` lines for N processes on one node, with `dryrun_partition`, `dryrun_time` and
`dryrun_options`, then one background line per dry run (`srun --ntasks=1 --exact --mem=<dryrun_mem_gb>`),
and then `wait`.

On a partition whose nodes are shared, ask for the memory too, for example
`dryrun_options : --mem={MEM_GB}G`, where `{MEM_GB}` then becomes N times `dryrun_mem_gb`. With
`charging : core`, the memory comes with the cores instead: each dry run gets the cores that hold
`dryrun_mem_gb`, and its `srun` asks for their memory with `--mem-per-cpu`.

---

## The job template

Copy the job script you normally use for CASTEP, and put placeholders in it. The runner fills them in
for each job:

| Placeholder | Replaced by |
|---|---|
| `{SEED}` | the seedname (required) |
| `{NCORES}` | the number of MPI processes |
| `{NODES}`, `{TASKS_PER_NODE}`, `{CPUS_PER_TASK}` | the layout, with `cores_per_node`: nodes, processes per node, and cores per process |
| `{JOBNAME}` | the job's name |
| `{NKPTS}` | the number of k-points |
| `{PARTITION}` | the partition chosen |
| `{MEM_GB}`, `{MEM_MB}` | the estimated total memory |
| `{MEM_PER_NODE_GB}` | the estimated memory per node |
| `{MEM_PER_CORE_GB}`, `{MEM_PER_CORE_MB}` | the estimated memory per process |

The memory estimates include `mem_safety`. The runner also sets `#SBATCH --partition`, the
partition's extra options, and `--time` itself, replacing whatever the template has, in either
spelling (for example `-p` or `--partition`). With `charging : core`, it adds `#SBATCH --exclusive`
to a job on whole nodes, and removes it from a job on part of a node. If the template has no `#!`
first line, `#!/bin/bash` is added.

The template's `#SBATCH --time` is **the longest any job may run** (see
[Walltimes and restarts](#walltimes-and-restarts)).

The template can also go inside the input file, as `%block jobscript`.

---

## Cores, nodes, partitions and memory

### Machines without `cores_per_node`

Each job gets up to `max_cores` cores, chosen for k-point parallelisation. When there are fewer
k-points than cores, all the k-points run in parallel, and the remaining processes do G-vector
parallelisation. `cores` sets an exact count instead.

### Machines that hand out whole nodes (for example ARCHER2)

Set `cores_per_node` and `max_nodes`, and use `{NODES}` and `{TASKS_PER_NODE}` in the template. The
runner tries every layout of nodes times processes per node, and ranks them by these rules, in order:

1. the fewest k-points per process;
2. a number of processes that divides evenly into the k-points (for example 126 of 128 cores for 14
   k-points);
3. the most processes;
4. the fewest nodes.

### Machines that charge by the core (for example Cirrus)

Some machines share their nodes between jobs and charge only for the cores a job asks for, with the
memory tied to the cores. On Cirrus, each core brings 2.66 GB on the `standard` partition or 5.33 GB
on `highmem`, and a job can't ask for memory with `--mem`. There a job should ask for just what it
needs. Set:

```
cores_per_node : 288
charging       : core
max_cores      : 64
%block partitions
standard   2.66
highmem    5.33
%endblock partitions
```

and use `{NODES}`, `{TASKS_PER_NODE}` and `{CPUS_PER_TASK}` in the template, which must have
`--cpus-per-task={CPUS_PER_TASK}`. The runner then plans each job in four stages.

1. **Processes.** As on machines without `cores_per_node`: up to `max_cores` (or exactly `cores`),
   with k-point parallelisation first.
2. **Memory.** The job goes on the first partition where one core's memory holds one process, and asks
   for just its processes' cores on one node (`--nodes=1`, `--ntasks-per-node` equal to the number of
   processes, `--cpus-per-task=1`), sharing the node with other jobs. If no partition has enough,
   each process gets as many cores as its memory needs (`--cpus-per-task`), on the partition where
   that asks for the fewest cores in total (with ties going to the partition listed first). For
   example, 32 processes of 4.5 GB each would need 64 cores on `standard`, or 32 on `highmem`, which
   is taken. With `omp_threads : auto`, the extra cores run OpenMP threads.
3. **Whole nodes.** A job with more processes than a node has cores, or one that doesn't fit on one
   node however its cores are spread, takes whole nodes with `#SBATCH --exclusive`. Cirrus requires
   this for a job on more than one node, and charges for the whole nodes. The job uses up to
   `max_nodes` nodes, by default as many as `max_cores` needs. They are laid out as on a whole-node
   machine, using all their cores. The runner picks the best layout on the fewest nodes that hold the
   processes, with fewer processes per node if the memory needs it.
4. **Dry runs** (`dryrun_on : compute`) ask for the cores that hold `dryrun_mem_gb` (4 GB, so 2 cores
   on `standard`), and never for `--exclusive`.

The log says what each job asks for, for example:

```
submitted big: job 1004 on 32 processes x 2 cores (64 cores of a shared node, highmem), walltime 24:00:00
```

In batch mode, `pack` and `dryrun_pack` cut the waiting in the queue (see
[Batch mode](#batch-mode)). Cirrus takes no `--mem` option for a job; whether it accepts
`--mem-per-cpu` on the job steps inside a pack is worth checking on the first pack, in each job's
`slurm-<id>.out`.

### OpenMP threads on under-filled nodes (`omp_threads`)

When a job needs more memory per process than a full node allows, the runner puts fewer MPI processes
on each node, and some cores sit idle (for example 49 of 128). With `omp_threads : auto`, each process
runs OpenMP threads on those spare cores instead: as many threads as it has cores
(`--cpus-per-task`), up to 4. `omp_threads : N` uses up to N, and `1` (the default) keeps one thread
per process.

The runner sets `OMP_NUM_THREADS` in each job script, replacing the template's value, and adds
`export OMP_PLACES=cores`, `export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK` and `--cpus-per-task` if
the template doesn't have them. The node and memory request don't change, so the threads cost nothing
extra. Expect a speed-up of tens of percent rather than a doubling, because not all of CASTEP is
threaded. Each thread adds a little memory, which `mem_safety` normally covers. The log shows the
layout, for example `12 nodes x 49 processes x 2 threads`, and the `.castep` header shows
`OpenMP threads per process`. Walltime estimates from earlier one-thread runs will be on the long side
for threaded jobs, which is safe.

### Partitions

```
%block partitions
standard   2   --qos=standard
highmem    4   --qos=highmem
%endblock partitions
```

Each line is `name  GB_per_core  [max_cores]  [extra #SBATCH options]`. A job goes on the **first**
partition where it fits in memory with full nodes. Only if none fits are fewer processes put on each
node, on whichever partition gives the best layout; the log says so ("N of 128 cores per node used,
to fit the memory"). With `charging : core`, "fits" means one core per process; otherwise the job
goes where more cores per process take the fewest cores in total.

### How the memory is estimated

The runner estimates the memory each process needs from the dry run, which CASTEP runs as one
process:

$$
M_{\text{process}} = \left(B + O + S\left(r + \frac{1 - r}{p}\right)\right) \times \texttt{mem\_safety}
$$

where $B$ is the dry run's baseline memory, $O$ its other memory, $S$ its model plus electronic
memory, $p$ the number of processes, and $r$ the value of `mem_replicated`: the fraction of $S$ that
every process keeps its own copy of. The rest of $S$ is shared out between the processes.

With `mem_replicated : auto` (the default), $r$ starts at 0.25. It is then measured from the "Peak
Memory Use" that CASTEP prints at the end of each run, including a relaxation that stopped at its
`run_time`. The largest value from the biggest cell measured so far is used for every job planned
afterwards, including resubmitted ones. The log shows each new value:

```
mem_replicated : 0.050 (measured from sc_3x3x3_defect_geom: peak 4.76 GB per process on 252 processes)
```

The starting value of 0.25 is cautious, so until something has been measured, jobs may be placed on
under-filled high-memory nodes. If you already know a good value, for example from an earlier run, set
it directly, such as `mem_replicated : 0.05`.

`baseline_mb` replaces CASTEP's baseline estimate, which is sometimes mostly reserved virtual memory.

---

## Walltimes and restarts

### How walltimes are chosen (`walltime : auto`)

- **The ceiling.** The template's `--time`, or a `--time=` on a partition line, is the most any job may
  ask for. `max_walltime` (for example `max_walltime : 12:00:00`) replaces both, so the ceiling can be
  set without editing the template. In the workflow it can be set for each step.
- **The estimate.** Once some jobs have finished, later ones ask for less. The runner takes the
  measured time per SCF cycle, and scales it to the new cell by the number of k-points, times the
  number of electrons to a power $a$, divided by the number of processes. The power $a$ is fitted from
  the sizes done so far, and is 3 until there are two of them. This time per cycle is multiplied by the
  number of SCF cycles the biggest finished relaxation needed, and then by `walltime_safety` (1.5). A
  relaxation also gets the margin by which its `run_time` stops it early (below), so that it isn't
  stopped before the estimated time.
- **Rounding.** Walltimes are rounded up to 15 minutes, with at least 30 minutes.
- **Single points** on a relaxed cell use that cell's own relaxation timing.
- **The first single points** (`sp_walltime`). Until a job has finished there is nothing to estimate
  from, so the first single points of the pristine cells would ask for the full `--time`, and wait
  longer in the queue. Set, for example, `sp_walltime : 4:00:00` to ask for that instead. A single
  point that runs out of time is resubmitted with the full `--time`, which counts as one of its
  restarts.
- `walltime : fixed` always asks for the ceiling.

### Stopping cleanly before the time limit

Each relaxation gets CASTEP's `run_time` set 5 minutes below its walltime. As each geometry step
starts, CASTEP checks that it has time for another one as long as the last ("Insufficient time for
another iteration" if not). If it hasn't, it writes its `.check` file and stops between geometry
steps, and the next job carries on from there. The 5 minutes cover what CASTEP's own check doesn't:
the job's start-up before CASTEP's clock starts, a geometry step that runs longer than the last (a
line search's extra steps), writing the `.check` file, and shutting down. A job that is killed at the
limit anyway gets twice the margin on each restart, up to half the walltime.

Because of this check, a relaxation with long geometry steps gives back up to one step's time at the
end of each job. If that wastes a lot, make each step cheaper (fewer atoms or k-points) rather than
the margin smaller.

### Automatic restarts (`max_restarts`, default 10)

A job that doesn't finish is resubmitted automatically:

| What happened | What the runner does |
|---|---|
| CASTEP stopped at its `run_time` ("Insufficient time for another iteration") | Carries on from the `.check` file (`continuation : default`). Any `reuse` line, such as the ground-state `.check` that a ΔSCF excited state started from, is removed, because CASTEP takes one or the other. |
| Slurm killed the job at its time limit | A relaxation carries on from its `.check` file, if there is one, and uses a larger `run_time` margin next time. A single point starts again. |
| CASTEP couldn't read the `.check` file, or stopped before it finished writing it | Puts the `.check` file aside (or deletes it, with `delete_check : true`), and restarts the relaxation **from the structure of its last geometry step**, read from the `.castep` (or `-out.cell`) file. |
| The job was killed with no `.check` file | Restarts from the last geometry step rather than from the beginning. |
| A second unreadable `.check` file for the same calculation | From then on, that calculation always restarts from its last geometry step. |

Every restart:

- asks for the longest walltime;
- renames the old `.err` files;
- plans the job again with the memory measured so far, so a badly placed job can move to a fuller
  layout or another partition.

In batch mode, which the workflow uses for every CASTEP step:

- a job that was cancelled while it ran (`scancel`; Slurm says CANCELLED) carries on in the same way,
  but this doesn't count as a restart, and a job cancelled before it started just goes back into the
  queue. Neither is a failure;
- a restart waits for a place under `max_jobs`. It is made ready at once, and sent as soon as there is
  room, before any job that hasn't run yet. A pack or array task that ran out of time restarts one job
  per calculation, so without this rule a round of packs reaching their time limit together could put
  many times `max_jobs` jobs in the queue. (A size series sends its restarts straight away.)

The runner stops, with an explanation, if a job made no progress, already had the longest walltime,
and can't be given more processes.

A relaxation that reaches `geom_max_iter` without converging is **not** restarted automatically. The
runner stops and tells you to raise `geom_max_iter` in the `.param`.

---

## Dry runs

By default each dry run is a small batch job (`dryrun.sh`) made from your template. CASTEP runs as one
process with `--dryrun`, because the memory estimate expects a serial dry run. These settings send dry
runs somewhere cheap:

```
dryrun_partition : standard
dryrun_time      : 0:20:0
dryrun_options   : --qos=standard
```

- `dryrun_jobscript` gives the dry runs a separate template.
- `dryrun_on : login` runs them on the machine where the runner runs, with `dryrun_cmd` (for example
  `castep.serial --dryrun {seed}`).
- On ARCHER2, don't send dry runs to the shared `serial` partition with a whole-node template,
  because it rejects exclusive jobs.

---

## Running, stopping and carrying on

| Command or action | What it does |
|---|---|
| `--prepare-only` | Builds all the inputs and job scripts, and submits nothing. |
| `--no-wait` | Submits what is needed, reports, and exits. |
| `--resubmit-failed` | Resubmits the existing job script of a failed calculation once, after you have fixed the cause. |
| `--force` | Reuses a work directory that was set up with different inputs. Not recommended. |
| `--batch FILE` | Runs the jobs listed in a batch file instead of a size series. |
| `touch <workdir>/STOP` | Stops the runner cleanly at its next check of the queue, from any login node. Submitted jobs keep running. |
| running the same command again | Carries on where it left off. |

When it starts, the runner logs the node and process id it runs on, and the path of the `STOP` file.

The work directory (`conv_<cell>_<defect>` by default) records the inputs in `setup.json`. If you
change the `.cell`, the `.param`, the defect, the transform, the k-point spacing or the MACE settings,
the runner refuses to mix results; give it a new `workdir` instead.

A size that was already set up keeps the defect site it was set up on, even if an older version of the
runner, which didn't centre the defect, set it up. Its results stay valid, because it is the same
defect, only moved. The table of sizes lists these sizes in a note. To have one centred, delete its
folders, or use a new `workdir`.

---

## Output files

In the work directory of a size series:

| File | What it holds |
|---|---|
| `convergence.txt`, `convergence.json` | The results table: size, atoms, shortest image distance, k-point grid, energies, $E_f^*$ and its change (plus the charge and correction for a charged defect). |
| `setup.json` | A fingerprint of the inputs. |
| `<seedname>.conv` | A copy of the input file used. |
| `sc_NxNxN_defect_geom/` | The relaxation. |
| `sc_NxNxN_defect/` | The single point, with `singlepoint : true`. |
| `sc_NxNxN_bulk/` | The pristine supercell, with `bulk_mode : supercell`. |

Each calculation's folder holds the CASTEP inputs and outputs, `job.sh`, `dryrun.sh`,
`<seed>.dryrun.castep` and `job_info.json`. That last file records the layout, memory and walltime
planned, every job that ran (its id, walltime, processes, and how it ended), and the measured timings
and memory.

After restarts you may also see `<seed>.cell.start` (the structure the calculation first started
from), `<seed>.check.bad` (an unreadable checkpoint) and `*.err.<timestamp>` (old error files).

### Disk space (`delete_check : true`)

`.check` files can be tens to hundreds of GB for the larger cells. With `delete_check : true`:

- each calculation's `.check` file (and any `.check.bad`) is deleted once the calculation has
  **finished successfully**, including calculations that finished before the runner started;
- an unreadable `.check` file is deleted straight away;
- the `.check` file of a relaxation that is still carrying on is kept until it converges.

Each deletion is logged with its size.

---

## Keyword reference

Defaults are in brackets.

**Input files**

| Keyword | What it does |
|---|---|
| `cell` | The host cell (required). |
| `param` | The CASTEP `.param` (required). The runner sets `task`. |
| `geom_param` | A separate `.param` for the relaxations. With it, a single point with `param` always follows each relaxation. |
| `jobscript` | The job template, as a file or as `%block jobscript`. |

**The defect and its convergence (size series)**

| Keyword | What it does |
|---|---|
| `%block defect` | The defect (required). |
| `e_bulk` | The host's energy per atom, in eV; required with `bulk_mode : peratom`. |
| `tol` [0.05 eV] | The series has converged when $E_f^*$ changes by less than this between consecutive sizes. |
| `charge_correction` [`lz`] | `lz`, `mp` or `none`, for a charged defect. |
| `dielectric` | The static dielectric constant, required for a charged defect unless the correction is off. |
| `sizes` [2 3 4 5] | The sizes n to try, smallest first. |
| `%block transform` [identity] | The supercell shape: size n is n times this 3 × 3 integer matrix. |
| `bulk_mode` [`peratom`] | `peratom` takes the host's energy as N times `e_bulk`. `supercell` also runs every pristine supercell and uses its energy. |
| `energy` [`auto`] | `auto`, `final`, `free` or `0K`. `auto` uses the 0 K estimate when CASTEP prints one. |
| `singlepoint` [`true`] | `true` runs a single point on each relaxed cell for the energy. `false` takes the energy at the end of the relaxation. |
| `workdir` | The work directory. |

**k-points**

| Keyword | What it does |
|---|---|
| `kgrid` | A Monkhorst–Pack grid of the primitive cell, from which the spacing is taken. |
| `kspacing` | The spacing itself, in 1/Å (CASTEP's units, which include the factor 2π). |

**Resources**

| Keyword | What it does |
|---|---|
| `max_cores` [32] | The most MPI processes a job may use, without `cores_per_node` or with `charging : core`. |
| `cores` | An exact core count for every job. |
| `cores_per_node` | The number of cores per node. |
| `max_nodes` [1] | The most nodes a job may use. With `charging : core`, by default as many as `max_cores` needs. |
| `charging` [`node`] | With `cores_per_node`, whether the machine charges whole nodes (each job fills its nodes) or shares them and charges by the core (each job asks for just its cores). |
| `omp_threads` [1] | `auto` or N: OpenMP threads per process, on cores left idle by under-filled nodes (with `charging : core`, on a process's extra cores). |
| `%block partitions` | One partition per line (see [Partitions](#partitions)). |
| `mem_per_core` | Without partitions, the memory per core in GB. Only a warning is given otherwise; with `charging : core`, it is the memory each core brings, and is required without partitions. |
| `mem_safety` [1.05] | A safety factor on the memory estimate. |
| `mem_replicated` [`auto`] | The fraction of the dry run's memory that every process keeps its own copy of. |
| `baseline_mb` | Replaces CASTEP's baseline memory estimate, in MB. |

**Walltime and restarts**

| Keyword | What it does |
|---|---|
| `walltime` [`auto`] | `auto` estimates each job's walltime once some jobs have finished; `fixed` always asks for the ceiling. |
| `walltime_safety` [1.5] | A safety factor on the walltime estimate. |
| `sp_walltime` | The walltime of a first single point, before there is an estimate. |
| `max_walltime` [the template's `--time`] | The longest a job may run, replacing the template's and a partition line's `--time`. |
| `max_restarts` [10] | How many times a job may be resubmitted. |
| `delete_check` [`false`] | Deletes each `.check` file once its calculation has finished successfully. |

**MACE (size series)**

| Keyword | What it does |
|---|---|
| `prerelax` [`none`] | `mace` pre-relaxes each defect cell with MACE. |
| `prerelax_model` [`medium-mpa-0`] | The MACE model, by name or file. |
| `prerelax_fmax` [0.05 eV/Å], `prerelax_steps` [500] | When the MACE relaxation stops. |
| `prerelax_rattle` [0] | Random displacements, in Å, before the MACE relaxation, to break symmetry. |
| `prerelax_device` [`cpu`], `prerelax_threads` [8] | Where and how MACE runs. |

**Dry runs**

| Keyword | What it does |
|---|---|
| `dryrun_on` [`compute`] | `compute` sends the dry runs as small jobs; `login` runs them where the runner runs. |
| `dryrun_partition`, `dryrun_time`, `dryrun_options`, `dryrun_jobscript` | The partition, time, other `#SBATCH` options and template of the dry-run jobs. |
| `dryrun_cores` [1], `dryrun_mem_gb` [4] | The processes and memory of a dry-run job. |
| `dryrun_cmd` [`castep.mpi --dryrun {seed}`] | The command for `dryrun_on : login`. |
| `dryrun_timeout` [900 s] | How long a dry run on the login node may take. |
| `dryrun_pack` [1] | In batch mode, runs up to N dry runs side by side in one job. |

**The scheduler**

| Keyword | What it does |
|---|---|
| `submit_cmd` [`sbatch`] | The command that submits a job. |
| `status_cmd` [`squeue` or `qstat`] | The command that lists queued and running jobs. |
| `poll` [120 s] | How often the queue is checked. |

**Batch mode**

| Keyword | What it does |
|---|---|
| `max_jobs` [no limit] | The most jobs to have in the queue at once. |
| `tolerate_failures` [`false`] | Marks a job that fails as failed and carries on with the others. |
| `pack` [1] | Runs up to N jobs side by side on one node, in one job. It needs `cores_per_node`; with `charging : core`, it packs jobs on part of a node, as many as one node holds. |
| `array` [1] | Submits the jobs as Slurm job arrays of up to N tasks, with jobs planned alike in one array. Each task still counts in `max_jobs`, and with `pack` each task is a pack. |
| `array_min` [a quarter of `array`, or of `max_jobs` if smaller] | With `array`, the free places in the queue the runner waits for before it sends another array. |
| `%block jobs`, with `param`, `geom_param`, `cell`, `kspacing`, `energy` and `workdir` | See [Batch mode](#batch-mode). |

**Run control**

`prepare_only`, `no_wait`, `resubmit_failed` and `force` can also be set in the input file, with the
same effect as the command-line options.

---

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `unknown keyword 'xyz'` | A typo, or a shell command pasted into the input file. Fix the line. |
| `... was set up with a different param ...` | The inputs have changed since the work directory was made. Use a new `workdir`. |
| Jobs on `highmem` with most cores idle | `mem_replicated` is still at its cautious starting value of 0.25. It corrects itself after the first job finishes, or you can set it yourself. |
| A `could not read its .check file` warning | The `.check` file was cut short, often because the **disk quota** is full. The relaxation carries on from its last geometry step. Check your quota (for example with `lfs quota -hu $USER /work/<project>`), and consider `delete_check : true`. |
| `did not converge within geom_max_iter` | Raise `geom_max_iter` in the `.param` (for example to 100), add `continuation : default` to that calculation's `.param`, and run again with `--resubmit-failed`. |
| `the SCF did not converge` | Raise `max_scf_cycles` or adjust the mixing, delete that calculation's folder, and run again. |
| `ran out of time before it finished a single geometry step` | Give it more nodes (`max_nodes`) or cores (`max_cores`), or a longer `#SBATCH --time`. |
| `charging : core needs cores_per_node`, or `... the memory comes with the cores` | With `charging : core`, give `cores_per_node` and the memory per core (`%block partitions` or `mem_per_core`). |
| `the jobscript template needs {CPUS_PER_TASK}` | With `charging : core`, a process may need more than one core for its memory. Add `#SBATCH --cpus-per-task={CPUS_PER_TASK}` to the template. |
| `Serial nodes are shared nodes` (ARCHER2) | The dry runs went to the `serial` partition with an exclusive template. Use `dryrun_partition : standard`. |
| The runner stopped when you logged out | It was started without `nohup` or `tmux`. Run the same command again. |

**A known limitation.** If, after a failed continuation, you delete a relaxation's `.check` file **and**
its `.err` files by hand, the runner can't tell what happened, and stops with "finished without
completing". To get it going again, remove `continuation : default` from that calculation's `.param`
and run again with `--resubmit-failed`. Better, keep the `.err` files, so that the runner can restart
the calculation on its own.

---

## Examples for ARCHER2 and Cirrus

### ARCHER2

`CaO_SbCa.conv`:

```
cell      : CaO_convent.cell
param     : CaO.param
jobscript : job_template.sh

%block defect
Sb_Ca
Vac_O
%endblock defect

e_bulk      : -721.83 eV
tol         : 0.05 eV
sizes       : 2 3 4 5
bulk_mode   : supercell
singlepoint : false

cores_per_node : 128
max_nodes      : 12
%block partitions
standard   2   --qos=standard
highmem    4   --qos=highmem
%endblock partitions

walltime     : auto
max_restarts : 20
delete_check : true

prerelax         : mace
prerelax_model   : medium-mpa-0
prerelax_threads : 8

dryrun_on        : compute
dryrun_partition : standard
dryrun_time      : 0:20:0
dryrun_options   : --qos=standard
poll             : 120
```

`job_template.sh`:

```bash
#!/bin/bash
#SBATCH --job-name={JOBNAME}
#SBATCH --time=24:00:00
#SBATCH --nodes={NODES}
#SBATCH --ntasks-per-node={TASKS_PER_NODE}
#SBATCH --cpus-per-task={CPUS_PER_TASK}
#SBATCH --account=<budget>
#SBATCH --partition=standard
#SBATCH --qos=standard

export OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

module load castep

srun --distribution=block:block --hint=nomultithread castep.mpi {SEED}
```

To run it:

```bash
module load PrgEnv-gnu cray-python
source ~/myenv/bin/activate
python3 dwf.py --conv CaO_SbCa --prepare-only
nohup python3 dwf.py --conv CaO_SbCa > out.log 2>&1 &
tail -f out.log
```

**Settings worth testing first, for cost:**

- **k-points.** By default the runner keeps your bulk k-point density, which is very dense for large
  insulating supercells. Try `kspacing : 0.04`, and compare $E_f^*$ for the 2×2×2 cell at both
  settings.
- **Cut-off.** Formation energies converge with cut-off faster than total energies do, and a
  fixed-cell relaxation needs no stress convergence.
- **Geometry tolerances.** `geom_energy_tol` is per atom, so it becomes looser, in total-energy terms,
  as the cells grow. Consider `geom_energy_tol : 5e-6 eV` with `elec_energy_tol : 5e-7 eV`, and
  `geom_max_iter : 100`.

### Cirrus

Cirrus shares its nodes (288 cores) between jobs and charges by the core, with 2.66 GB per core on
`standard` and 5.33 GB on `highmem`. The same series as above, with `charging : core`:

```
cell      : CaO_convent.cell
param     : CaO.param
jobscript : cirrus.sh

%block defect
Sb_Ca
Vac_O
%endblock defect

e_bulk      : -721.83 eV
tol         : 0.05 eV
sizes       : 2 3 4 5
bulk_mode   : supercell
singlepoint : false

cores_per_node : 288
charging       : core
max_cores      : 288           # up to a node; more takes whole nodes (--exclusive)
%block partitions
standard   2.66
highmem    5.33
%endblock partitions

walltime     : auto
max_restarts : 20
delete_check : true

dryrun_on   : compute
dryrun_time : 0:20:00
poll        : 120
```

`cirrus.sh` (the QoS `standard` serves both partitions):

```bash
#!/bin/bash
#SBATCH --job-name={JOBNAME}
#SBATCH --time=24:00:00
#SBATCH --nodes={NODES}
#SBATCH --ntasks-per-node={TASKS_PER_NODE}
#SBATCH --cpus-per-task={CPUS_PER_TASK}
#SBATCH --account=<budget>
#SBATCH --partition=standard
#SBATCH --qos=standard

module load castep

export OMP_NUM_THREADS=1
export OMP_PLACES=cores
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

srun --distribution=block:block --hint=nomultithread castep.mpi {SEED}
```

A size whose k-points and memory fit in, say, 96 processes asks for
`--nodes=1 --ntasks-per-node=96 --cpus-per-task=1`, and is charged for 96 cores. One that needs 3 GB
per process on 96 processes goes to `highmem` at one core each (96 cores) rather than to `standard` at
two cores each (192). Check the first jobs with
`sacct -j <job id> --format=JobID,Partition,AllocCPUS,ReqMem,MaxRSS,Elapsed`.
