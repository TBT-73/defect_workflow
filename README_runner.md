# The job runner (`dwf.py --conv`, `dwf.py --batch`)

Part of `dwf.py` (PART 1 of the file); until November 2026 it was a script of its own,
`supercell_convergence.py`, and it still works on its own, through `dwf.py`'s options below.

Supercell-size convergence of a defect formation energy with CASTEP, using ASE to build the
supercells. The script builds a series of defect supercells, sizes and submits the CASTEP jobs
for you (Slurm), relaxes each defect cell, and stops once the formation energy has converged
with cell size.

It computes

    E_f*(n) = E_defect(n) - E_host(n) + E_corr(n)

for each supercell size n: the formation energy without the chemical-potential and Fermi-level
terms. Those terms are the same for every size, so they don't affect convergence. E_corr is 0 for
a neutral defect and an image-charge correction for a charged one (see
[Charged defects](#charged-defects)). It stops when
|E_f*(n) - E_f*(previous n)| < `tol`, and prints the full expression for E_f.

The same machinery can also run any list of CASTEP calculations ([Batch mode](#batch-mode)):
the defect workflow, the rest of `dwf.py`, runs all its CASTEP jobs that way. The workflow has
its own README, `README.md`.

---

## Contents

1. [Requirements](#requirements)
2. [Quick start](#quick-start)
3. [What the script does](#what-the-script-does)
4. [The input file](#the-input-file)
   - [Charged defects](#charged-defects)
5. [The jobscript template](#the-jobscript-template)
6. [Resources: cores, nodes, partitions, memory](#resources-cores-nodes-partitions-memory)
7. [Walltimes and automatic restarts](#walltimes-and-automatic-restarts)
8. [MACE pre-relaxation](#mace-pre-relaxation)
9. [Dry runs](#dry-runs)
10. [Running, stopping and resuming](#running-stopping-and-resuming)
11. [Output files](#output-files)
12. [Batch mode](#batch-mode)
13. [Keyword reference](#keyword-reference)
14. [Troubleshooting](#troubleshooting)
15. [ARCHER2 example](#archer2-example)
16. [Cirrus example](#cirrus-example)

---

## Requirements

- Python 3.9+ (what `dwf.py` needs) with `numpy` and `ase`; the runner needs nothing else of
  the workflow's packages.
- CASTEP, plus a batch system: Slurm by default. SGE/PBS work through `submit_cmd` and `status_cmd`.
- **Optional:** `mace-torch` (Python 3.9+) for the MACE pre-relaxation: `pip install mace-torch`.

On ARCHER2 or Cirrus a working environment is:

```bash
module load PrgEnv-gnu cray-python
python -m venv ~/myenv && source ~/myenv/bin/activate
pip install ase mace-torch        # mace-torch only if you use prerelax : mace
```

---

## Quick start

```bash
python3 dwf.py --conv-example > CaO_SbCa.conv       # annotated template input
# edit CaO_SbCa.conv: cell, param, jobscript, defect, e_bulk, resources ...
python3 dwf.py --conv CaO_SbCa --prepare-only       # build and check the inputs
nohup python3 dwf.py --conv CaO_SbCa > out.log 2>&1 &   # run it
```

The script waits for its jobs, so run it with `nohup` (or in `tmux`/`screen`). You can stop it
and rerun the same command at any time: finished and queued calculations are picked up, not
repeated.

---

## What the script does

For each size *n* in `sizes`:

1. **Builds the supercell** n·T of your relaxed primitive (or conventional) cell. T is the identity unless you give `%block transform`.
2. **Inserts the defect** (substitutions and/or vacancies, e.g. `Sb_Ca` + `Vac_O`):
   - the components after the first go on their nearest sites to it, and the whole defect is put as close to the cell centre as it can be. The first component can go on any copy of its primitive-cell site, or of a site that a pure translation of the crystal makes identical to it (all four Ca of a conventional rocksalt cell, for example). The script picks the copy that puts the mean position of the components nearest the centre;
   - the relative geometry, and the orientation, are the same in every supercell: the complex is only moved, never turned;
   - the size table at the start shows how far the defect's centre is from the cell centre (`off-centre/A`). It isn't always zero, because a defect has to sit on lattice sites: when the cell centre is a lattice site, the midpoint of a nearest-neighbour Ca–O pair can get no closer to it than half a bond length;
   - defect cells are run **without symmetry** (`symmetry_generate` is removed), so the relaxation can break it. The pristine supercells keep it.
3. **Sets the k-points:** a Monkhorst–Pack grid with the same spacing as your primitive cell (or `kgrid`/`kspacing`).
4. **Optionally pre-relaxes** the defect cell with a MACE foundation model.
5. **Runs a CASTEP dry run** to get the number of k-points and the memory estimate.
6. **Plans and submits the relaxation:** it chooses cores/nodes, partition and walltime, writes `job.sh` from your template, and submits a geometry optimisation of the defect cell. Only the atoms move; the lattice is fixed at the bulk value (`fix_all_cell : true`).
7. **Keeps relaxations running:** a relaxation that runs out of time stops cleanly and is resubmitted to carry on.
8. **Gets the energy:** once a relaxation has converged, the script either takes the final energy of the relaxation (`singlepoint : false`) or runs a single point on the relaxed structure (`singlepoint : true`).
9. **Gets E_host:** with `bulk_mode : supercell` each pristine supercell is also run with identical settings and its energy used as E_host. With `bulk_mode : peratom`, E_host = N_host × `e_bulk`.

The first pass runs the two smallest sizes together. Each later pass adds the next size until
|ΔE_f*| < `tol` or the sizes run out.

---

## The input file

Settings go in `<seedname>.conv`, written like a CASTEP `.param`/`.cell` file:

- `keyword : value` lines (`=` or a space also work);
- `%block name … %endblock name` for blocks;
- keywords in any case, and `#` or `!` starting a comment.

File names are relative to the input file. Unknown or misspelt keywords are rejected with a
suggestion. `python3 dwf.py --conv-example` prints a fully annotated template.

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

### Defect notation

- `X_Y`: element X on a Y site (`Sb_Ca`).
- `Vac_Y`: a Y vacancy (`Vac_O`).
- `X_Y:k`: the k-th Y site of the primitive cell (`Vac_O:2`).
- `X_Y@s`: give the substituted atom a starting spin of s, in units of ħ/2 (unpaired electrons). For example, `Sb_Ca@3` writes `SPIN=3` on the Sb in the defect `.cell`. It's a starting guess only. It isn't used for the pristine cells, and it doesn't change the work directory name. Check the `net spin of system` line in the `.castep` header (or the dry run's): it should read 3.000. If it doesn't, CASTEP has kept its own default total spin; add `spin : 3` to the `.param` as well (the script uses it for the defect runs only). With `fix_occupancy : false`, CASTEP holds the total spin only for its first `spin_fix` SCF cycles (10 by default) and then lets it relax. With `fix_occupancy : true`, the occupancies, and so the spin, stay as set.
- Use the atomic number for vanadium (`23_Ca`), since `V_Ca` would be ambiguous.

### Important: settings must match `e_bulk`

Use the relaxed host cell, and the energy per atom from that same calculation: same cut-off,
functional and pseudopotentials as `param`. With `bulk_mode : supercell` this is checked for
you (the `E_host-N*e_bulk` column).

### Charged defects

Put the charge in **both** the `.param` and the `geom_param` (e.g. `charge : -1`). The relaxations
read `geom_param`, but the single points, whose energies are used, read `.param`. The script removes
`charge` (and `spin`) for the pristine cells. Before submitting anything it stops if the two files
disagree, and afterwards it reads the charge each defect actually ran with from its `.castep`.

Remember that the starting spin has to match the electron count: an even count needs an even spin
(in ħ/2), e.g. `Sb_Ca@2` for the triplet −1 state of Sb_Ca–V_O.

**Why a correction is needed.** A charged defect in a periodic cell interacts with its own images
and with the uniform neutralising background CASTEP adds. That spurious energy shrinks only as 1/L,
so the uncorrected E_f* creeps with cell size (by roughly 0.04–0.06 eV between the 2×2×2 and
3×3×3 CaO cells for q = −1) and may never get within `tol`. The correction removes most of it:

- **Makov–Payne, first order** (`charge_correction : mp`): `E1 = q² α_M / (2 ε L)`, the energy of a
  point charge q in a lattice of its images with a neutralising background, screened by the static
  dielectric constant ε. α_M/L is computed for the actual supercell by an Ewald sum, so any cell
  shape works (α_M = 2.837 for simple cubic, 2.888 for FCC and BCC, with L = V^(1/3)).
- **Lany–Zunger** (`charge_correction : lz`, the default): `[1 + c_sh (1 − 1/ε)] E1`. A real
  defect charge is spread out, not a point, and the screened interaction is smaller; Lany and
  Zunger found this scaling, with shape factor c_sh = −0.369 (simple cubic), −0.343 (FCC),
  −0.342 (BCC), about −1/3 otherwise. For large ε it is about 2/3 of E1.
- `charge_correction : none` turns it off (a note reminds you E_f* may not converge).

Set `dielectric` to the static dielectric constant (electronic + ionic, e.g. from DFPT); it is
required for a charged defect unless the correction is off. For CaO with q = −1 and ε = 11.95,
the Lany–Zunger correction is 0.117 eV for the 2×2×2 cell and 0.078 eV for the 3×3×3.

The results table then shows `q` and `E_corr`, and E_f* (the value compared with `tol`) is the
corrected one; `convergence.json` also has the uncorrected `E_f_raw`.

**Limits.** No potential alignment (it needs CASTEP's electrostatic potential), no dipole or
quadrupole terms, and ε is a single number (use an average for anisotropic hosts). These matter
less for convergence, which compares sizes, than for absolute formation energies. For final
formation energies, apply a full scheme (e.g. Freysoldt or Kumagai–Oba) in your analysis.

---

## The jobscript template

Copy the jobscript you normally use for CASTEP and put placeholders in it:

| Placeholder | Replaced by |
|---|---|
| `{SEED}` | the seedname (required) |
| `{NCORES}` | number of MPI processes |
| `{NODES}`, `{TASKS_PER_NODE}`, `{CPUS_PER_TASK}` | the layout with `cores_per_node`: nodes, processes per node, cores per process |
| `{JOBNAME}` | job name |
| `{NKPTS}` | number of k-points |
| `{PARTITION}` | chosen partition |
| `{MEM_GB}`, `{MEM_MB}` | estimated total memory |
| `{MEM_PER_NODE_GB}` | estimated memory per node |
| `{MEM_PER_CORE_GB}`, `{MEM_PER_CORE_MB}` | estimated memory per process |

Memory estimates include `mem_safety`. The script also sets `#SBATCH --partition`, the
partition's extra options and `--time` itself, replacing whatever the template has (in either
spelling, e.g. `-p` or `--partition`). With `charging : core` it also adds `#SBATCH --exclusive`
to a job on whole nodes and takes it out of a job on part of a node. If the template has no `#!`
first line, `#!/bin/bash` is added.

The `#SBATCH --time` in the template is the **longest any job may run**. See
[Walltimes](#walltimes-and-automatic-restarts).

The template can also go inline in the input file as `%block jobscript`.

---

## Resources: cores, nodes, partitions, memory

### Core-based machines

Each job gets up to `max_cores` cores, chosen for k-point parallelisation. When there are fewer
k-points than cores, all k-points run in parallel and the rest is filled with G-vector
parallelism. `cores` forces an exact count.

### Whole-node machines (e.g. ARCHER2)

Set `cores_per_node` and `max_nodes`, and use `{NODES}`/`{TASKS_PER_NODE}` in the template. The
script tries every nodes × processes-per-node layout and ranks them by:

1. the fewest k-points per process;
2. a process count that divides evenly with the k-points (e.g. 126 of 128 cores for 14 k-points);
3. the most processes;
4. the fewest nodes.

### Machines that charge by the core (`charging : core`, e.g. Cirrus)

Some machines share their nodes between jobs and charge only for the cores a job asks for, with
the memory tied to the cores: on Cirrus each core brings 2.66 GB (`standard`) or 5.33 GB
(`highmem`), and `--mem` can't be given. There a job should ask for just what it needs. Set

```
cores_per_node : 288
charging       : core
max_cores      : 64
%block partitions
standard   2.66
highmem    5.33
%endblock partitions
```

and use `{NODES}`, `{TASKS_PER_NODE}` and `{CPUS_PER_TASK}` in the template (it must have
`--cpus-per-task={CPUS_PER_TASK}`). Then, for each job:

1. **Processes** as on core-based machines: up to `max_cores` (or exactly `cores`), k-point
   parallelisation first.
2. **Memory.** The job goes on the first partition where one core's memory holds a process, and
   asks for just its processes' cores on one node (`--nodes=1`, `--ntasks-per-node=` the
   processes, `--cpus-per-task=1`), sharing the node with other jobs. If no partition has enough,
   each process gets as many cores as its memory needs (`--cpus-per-task`), on the partition
   where that asks for the fewest cores in all (ties: the partition listed first). E.g. 32
   processes of 4.5 GB each ask for 64 cores on `standard`, or 32 on `highmem`, which is taken.
   With `omp_threads : auto`, the extra cores run OpenMP threads.
3. **Whole nodes.** A job with more processes than a node has cores, or one that doesn't fit on
   one node however its cores are spread, takes whole nodes with `#SBATCH --exclusive` (Cirrus
   requires it for a job on more than one node, and charges for the whole nodes), up to
   `max_nodes` (by default as many as `max_cores` needs). Those are laid out as on whole-node
   machines, using all their cores: the best layout on the fewest nodes that hold the processes,
   with fewer processes per node if the memory needs it.
4. **Dry runs** (`dryrun_on : compute`) ask for the cores that hold `dryrun_mem_gb` (4 GB: 2
   cores on `standard`), and never for `--exclusive`.

The log gives what each job asks for, e.g.

```
submitted big: job 1004 on 32 processes x 2 cores (64 cores of a shared node, highmem), walltime 24:00:00
```

**Fewer waits in the queue (batch mode).** Each job still waits in the queue on its own. With
`pack : N`, up to N jobs on part of a node go in one job instead: the first in the queue and the
ones after it on the same partition, as long as their cores fit on one node. The pack asks for all
their cores (e.g. 4 jobs of 64 cores: `--ntasks-per-node=256 --cpus-per-task=1`, no `--exclusive`),
and each job runs in it with its own `srun --exact`, its own processes and cores per process, and
`--mem-per-cpu` for the memory its cores bring (`SLURM_MEM_PER_CPU`, which Slurm sets in the job, so
that the jobs' memory adds up to the pack's; the partition's GB per core if it isn't set). Each job
keeps its own plan. `dryrun_pack : N` does the same for the dry runs: N of them in one job, each
with the cores for `dryrun_mem_gb`, at most a node's worth. A pack holds all its cores until its
last job ends, and you are charged for them, so pack jobs that take about as long as each other: dry
runs, A1's single points, a step's screening runs. Cirrus takes no `--mem` options for a job;
whether it takes `--mem-per-cpu` on the job steps inside one is worth checking on the first pack
(`slurm-<id>.out` in each job's folder). See the [Cirrus example](#cirrus-example).

### OpenMP threads on underpopulated nodes (`omp_threads`)

When a job needs more memory per process than a full node allows, the script runs fewer MPI
processes per node, so some cores sit idle (e.g. 49 of 128). With `omp_threads : auto`, each process
runs OpenMP threads on those spare cores instead: as many as it has cores (`--cpus-per-task`), up to 4.
`omp_threads : N` uses up to N; `1` (the default) keeps one thread per process.

The script sets `OMP_NUM_THREADS` in each jobscript (replacing the template's value), and adds
`export OMP_PLACES=cores`, `export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK` and `--cpus-per-task`
if the template lacks them. The node and memory request don't change, so the threads cost nothing
extra. Expect a speed-up of tens of percent rather than a doubling, since not all of CASTEP is
threaded. Each thread adds a little memory, which `mem_safety` normally covers. The log shows the
layout, e.g. `12 nodes x 49 processes x 2 threads`, and the `.castep` header shows `OpenMP threads per
process`. Walltime estimates from earlier one-thread runs will be on the long side for threaded jobs,
which is safe.

### Partitions

```
%block partitions
standard   2   --qos=standard
highmem    4   --qos=highmem
%endblock partitions
```

Each line is `name GB_per_core [max_cores] [extra #SBATCH options]`. A job goes on the **first**
partition where it fits in memory with full nodes. Only if none fits are fewer processes put on
each node, on whichever partition gives the best layout; the log says so ("N of 128 cores per
node used, to fit the memory"). With `charging : core`, "fits" means one core per process, and
otherwise the job goes where more cores per process take the fewest cores
([above](#machines-that-charge-by-the-core-charging--core-eg-cirrus)).

### Memory model

The memory per process is estimated from the serial dry run as

    (baseline + other + S × (r + (1 − r)/p)) × mem_safety

where S is the dry run's *Model* + *Electronic* memory, p the number of processes, and
r = `mem_replicated` (the fraction of S every process keeps its own copy of).

With `mem_replicated : auto` (the default):

- r starts at 0.25;
- it is then measured from the "Peak Memory Use" CASTEP prints at the end of each run, including a relaxation that stopped at run_time;
- the largest value from the biggest cell measured so far is used for every job planned afterwards, including resubmitted jobs.

The log shows each new value:

```
mem_replicated : 0.050 (measured from sc_3x3x3_defect_geom: peak 4.76 GB per process on 252 processes)
```

The 0.25 starting value is cautious. Until something has been measured, jobs may be placed on
underpopulated high-memory nodes. If you already know a good value (e.g. from an earlier run),
set it directly, e.g. `mem_replicated : 0.05`.

`baseline_mb` replaces CASTEP's "baseline" estimate, which is sometimes mostly reserved virtual
memory.

---

## Walltimes and automatic restarts

### Walltimes (`walltime : auto`)

- **The ceiling:** the template's `--time`, or a `--time=` on a partition line, is the most any job may ask for. `max_walltime` (e.g. `max_walltime : 12:00:00`) replaces both, so the ceiling can be set without editing the template; in `dwf.py` it can be set for each step.
- **How the estimate works:** once jobs have finished, later ones ask for less. The script takes the measured time per SCF cycle and scales it to the new cell by k-points × electrons^a ÷ processes. The exponent a is fitted from the sizes done so far, and is 3 until there are two. That is multiplied by the SCF cycles the biggest finished relaxation needed, then by `walltime_safety` (1.5). A relaxation also gets the margin its `run_time` stops it by (below), so it isn't stopped before the estimated time.
- **Rounding:** up to 15 minutes, with at least 30 minutes.
- **Single points** on a relaxed cell use that cell's own relaxation timing.
- **First single points** (`sp_walltime`): until a job has finished there is nothing to estimate from, so the first pristine-cell single points would ask for the full `--time` and wait longer in the queue. Set e.g. `sp_walltime : 4:00:00` to ask for that instead. If one runs out of time, it is resubmitted with the full `--time` (this counts towards `max_restarts`).
- `walltime : fixed` always uses the ceiling.

### Clean stops

Each relaxation gets CASTEP's `run_time` 5 minutes below its walltime (`RUN_TIME_MARGIN`).
As each geometry iteration starts, CASTEP checks that it has time for one as long as the last
("Insufficient time for another iteration" if not); it then writes its `.check` and stops, so
it stops between geometry steps on its own, and the continuation carries on from there. The 5
minutes cover what CASTEP's own check doesn't: the job's start-up before CASTEP's clock starts,
an iteration that runs longer than the last (a line search's extra steps), writing the
`.check`, and shutting down. A job killed at the limit anyway gets twice the margin on each
restart (at most half the walltime). The check also means a relaxation whose geometry
iterations are long gives back up to one iteration's time at the end of each job: make each
iteration cheaper (fewer atoms, k-points) rather than the margin smaller.

### Automatic restarts (`max_restarts`, default 10)

A job that doesn't finish is resubmitted automatically:

| What happened | What the script does |
|---|---|
| CASTEP stopped at run_time ("Insufficient time for another iteration") | carries on from the `.check` (`continuation : default`; a `reuse` line, such as the ground-state `.check` a ΔSCF excited state started from, is removed, as CASTEP takes one or the other) |
| Slurm killed it at the time limit | relaxation: carries on from the `.check` if there is one, and uses a larger run_time margin next time; single point: starts again |
| CASTEP couldn't read the `.check`, or stopped without finishing writing it | puts the `.check` aside (or deletes it with `delete_check : true`) and restarts the relaxation **from the structure of its last geometry step**, read from the `.castep` (or `-out.cell`) |
| killed with no `.check` | restarts from its last geometry step rather than from scratch |
| a second unreadable `.check` for the same calculation | from then on that calculation always restarts from its last geometry step |

Every restart:

- uses the longest walltime;
- renames the old `.err` files;
- plans the job again with the memory measured so far, so a badly placed job can move to a fuller layout or another partition;
- in batch mode, a job cancelled while it ran (`scancel`; Slurm says CANCELLED) carries on the same way, but doesn't count as a restart, and one cancelled before it started just goes back in the queue: neither is a failure;
- in batch mode (`--batch`, and every CASTEP step of `dwf.py`), waits for a place under `max_jobs`: it is made ready at once, and sent as soon as there is room, before any job that hasn't run yet. A pack or job-array task that ran out of time restarts one job per calculation, so without this a round of packs reaching their time limit together could put many times `max_jobs` jobs in the queue (a size series, `--conv`, sends its restarts straight away, as it always has).

The script stops with an explanation if a job made no progress, already had the longest
walltime, and can't be given more processes.

A relaxation that reaches `geom_max_iter` without converging is **not** restarted
automatically. The script stops and tells you to raise `geom_max_iter` in the `.param`.

---

## MACE pre-relaxation

```
prerelax         : mace
prerelax_model   : medium-mpa-0
prerelax_fmax    : 0.05 eV/ang
prerelax_steps   : 500
prerelax_threads : 8
```

- **What happens:** each defect cell is first relaxed with a MACE foundation model, positions only with the cell fixed, using ASE's LBFGS. This runs on the machine the script runs on. CASTEP then starts from that structure, so it needs fewer geometry steps. The final structure and energy are still CASTEP's.
- **Where the results go:** `prerelax.json` holds the structure, step count, energy change and largest move; `prerelax.log` holds the optimiser log. A stored result is reused, and the log says so.
- **Changing settings:** a different model or tolerance rewrites the inputs of calculations not yet submitted.
- **Models:** `prerelax_model` takes any `mace_mp` model name (e.g. `matpes-pbe`) or a `.model` file.
- **Options:** `prerelax_rattle` adds small random displacements first, to break symmetry. `prerelax_device` can be `cuda`.
- **Reporting:** for each relaxation, the log reports how far CASTEP moved the atoms from the MACE structure.

Keep `prerelax_threads` modest on a shared login node.

---

## Dry runs

By default each dry run is a small batch job (`dryrun.sh`) made from your template. CASTEP is
run as one process with `--dryrun`, because the memory model expects a serial estimate. Use
these to send dry runs somewhere cheap:

```
dryrun_partition : standard
dryrun_time      : 0:20:0
dryrun_options   : --qos=standard
```

- `dryrun_jobscript` gives a separate template.
- `dryrun_on : login` runs them where the script runs, using `dryrun_cmd` (e.g. `castep.serial --dryrun {seed}`).
- **ARCHER2:** don't send dry runs to the shared `serial` partition with a whole-node template; it rejects exclusive jobs.

---

## Running, stopping and resuming

| Command / action | Effect |
|---|---|
| `--prepare-only` | build all inputs and jobscripts, submit nothing |
| `--no-wait` | submit what is needed, report, and exit |
| `--resubmit-failed` | resubmit the existing jobscript of a failed calculation once (after you've fixed it) |
| `--force` | reuse a work directory set up with different inputs (not recommended) |
| `--batch FILE` | run the jobs listed in a batch file instead of a size series ([Batch mode](#batch-mode)) |
| `touch <workdir>/STOP` | stop the script cleanly at its next poll, from any login node; submitted jobs keep running |
| rerun the same command | carries on where it left off |

At startup the script logs the node and process ID it runs on, and the path of the STOP file.

The work directory (`conv_<cell>_<defect>` by default) records the inputs in `setup.json`. If
you change the `.cell`, `.param`, defect, transform, k-point spacing or MACE settings, the script
refuses to mix results. Give it a new `workdir` instead.

A size that was already set up keeps the defect site it was set up on, even when an older version
of the script (which didn't centre the defect) set it up: its results stay valid, since it is the
same defect, only moved. The size table lists these sizes in a note. To have one centred, delete
its directories (or use a new `workdir`).

---

## Output files

In the work directory:

| File | Contents |
|---|---|
| `convergence.txt` / `convergence.json` | the results table: size, atoms, shortest image distance, k-grid, energies, E_f*, ΔE_f* (plus charge and E_corr for a charged defect) |
| `setup.json` | fingerprint of the inputs |
| `<seedname>.conv` | copy of the input file used |
| `sc_NxNxN_defect_geom/` | the relaxation |
| `sc_NxNxN_defect/` | the single point (with `singlepoint : true`) |
| `sc_NxNxN_bulk/` | the pristine supercell (with `bulk_mode : supercell`) |

Each calculation directory has the CASTEP inputs and outputs, `job.sh`, `dryrun.sh`,
`<seed>.dryrun.castep` and `job_info.json`. That last file records:

- the layout, memory and walltime planned;
- every job run (id, walltime, processes, how it ended);
- the measured timings and memory.

After restarts you may also see:

- `<seed>.cell.start`: the structure it first started from;
- `<seed>.check.bad`: an unreadable checkpoint;
- `*.err.<timestamp>`: old error files.

### Disk space: `delete_check : true`

`.check` files can be tens to hundreds of GB for the larger cells. With `delete_check : true`:

- each calculation's `.check` (and any `.check.bad`) is deleted once it has **finished successfully**, including ones that finished before the script started;
- an unreadable `.check` is deleted straight away;
- the `.check` of a relaxation that is still carrying on is kept until it converges.

Each deletion is logged with its size.

---

## Batch mode

The same machinery (dry runs, layouts, partitions, walltimes, restarts, STOP, resuming) can run
any list of CASTEP calculations instead of a size series. In batch mode the script builds no
supercells or defects: each job runs the structure it is given. The defect workflow runs every
CASTEP job this way, with the structures it builds (with the runner's own `build_supercell`,
`anchor_site` and `translation_copies`); it also submits and checks its MACE jobs with the
runner's `send_job` and `job_active`. You can also use batch mode directly:

```bash
python3 dwf.py --batch jobs.batch
```

A batch file is written like a `.conv` file and holds:

- the runner settings: `jobscript`, `cores_per_node`, `charging`, `max_nodes` or `max_cores`,
  `%block partitions`, `walltime`, `max_restarts`, `delete_check`, `dryrun_*`, `poll`, ...;
- `param` (and `geom_param` for the relaxations): the `.param` every job starts from (the
  script sets `task`);
- `cell`: the `.cell` every job copies `species_pot` and its other settings from (not its
  structure or k-points);
- `kspacing` (for jobs without their own grid), `energy`, `workdir` (default
  `batch_<file name>`);
- `max_jobs` (the most jobs queued at once), `tolerate_failures` (a job that fails is marked
  failed and the others carry on), `pack` and `array` (below). A job cancelled with `scancel` isn't
  a failure: it goes back in the queue. (Under `dwf.py`, `max_jobs` and a few other settings are
  also taken up from `NAME.run` while it runs: see its README.)
- `%block jobs`, one job per line: `name  structure-file  [option=value ...]`.

Job options: `kind=geom|sp` (a relaxation, carried on from its `.check` when it runs out of
time, or anything else), `task=...` (e.g. `phonon+efield`), `fix_cell=false` (a variable-cell
relaxation), `symmetry=true` (keep the `.cell`'s symmetry keywords), `kgrid=1,1,1`,
`offset=gamma`; anything else is a `.param` keyword for that job only (`charge=-1`, `spin=2`).
Structure files are read with ASE.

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

Each job gets its own directory, dry run, plan, walltime and restarts, as in a size series;
jobs that would give the same dry run share one. A job whose inputs change after it was set up
is set up again if it never ran; if it has run, the script stops (`--force` keeps its results).
`--resubmit-failed` starts failed jobs again from the beginning. The results are printed as a
table at the end and written to `batch_results.json` in the work directory. While it waits,
`progress.txt` there lists the jobs as they finish, each with the count so far
(`[14:02:11] 1,201/4,980  job_17: done`), under the count as its first line, so `tail -f` follows
it, and the log has the count every 10 minutes. The script keeps each
job's `job_info.json` in memory once it has read it (it is the only thing that writes them, so
don't edit one while it runs) and doesn't read a finished job's output again, so its own work grows
only in step with the number of jobs, thousands of them included. From Python, call
`run_batch(workdir, jobs, args, cell_text, param_text, ...)`: its comment in the script lists
the job options.

**Several small jobs on one node (`pack : N`).** On machines that hand out whole nodes
(`charging : node`), N jobs can share one node in one batch job, each on `cores_per_node`/N cores
(with `charging : core`, a pack asks for its jobs' own cores instead:
[above](#machines-that-charge-by-the-core-charging--core-eg-cirrus)). Each is
planned for its share as usual (its k-points, the memory from its dry run); the jobs get `PACK_MEM`
(three quarters) of the node's memory between them, in proportion to their cores, and one that
doesn't fit in its share runs on its own. The pack's script, `packs/pack_NNN/job.sh` in the work
directory, is the template's `#SBATCH` lines for one whole node (with `--exclusive`, without
`--ntasks-per-node` and `--cpus-per-task`) followed by one background line per job - `cd` to its
directory, then `srun --nodes=1 --ntasks=n --cpus-per-task=c --exact --mem=...M` and the rest of
the template's CASTEP line - and `wait`. Each job's output, including `slurm-<job id>.out`, stays
in its own directory, and its `job_info.json` records the pack. When fewer than N jobs are left
they share the node evenly; a job left on its own is planned for whole nodes. A job that needs a
restart runs on its own, when `max_jobs` leaves a place. The template's CASTEP line must use `srun`. With `array` as well, the
packs go as job arrays, one pack a task (below).

**Job arrays (`array : N`).** For thousands of jobs, on Slurm: the jobs waiting to go are
submitted as job arrays of up to N tasks, instead of one `sbatch` each. Each job is planned as
usual, just before it goes; jobs whose `job.sh` asks for the same (the same script but for the
job's name, seed and walltime) go in one array, others in arrays of their own, and a job left on its
own goes as a job. The array's script, `packs/array_NNN/job.sh` in the work directory, is that
`job.sh` with `--array=0-<n-1>`, the longest of the jobs' walltimes and a job name for the group; in
place of the CASTEP line it reads the task's directory and seed from `tasks.txt` beside it (line
`SLURM_ARRAY_TASK_ID` + 1: the directory, a tab, the seed), goes there and runs CASTEP on that
seed, with the output in `slurm-<array job id>_<task>.out` there. Each job is recorded with its
task's job id, `<array job id>_<task>`, so `squeue`, `sacct`, timings and restarts work as for a job
of its own; a restart goes as a job of its own, when `max_jobs` leaves a place. `max_jobs` still counts every task, as Slurm does
against its per-user limits: the queue holds at most `max_jobs` tasks and is topped up with a new
array once `array_min` places are free (by default a quarter of N, or of `max_jobs` if that is
smaller; capped at N and `max_jobs`), or room for all the jobs left. A bigger `array_min` sends
fewer, bigger arrays, but the queue runs lower while the script waits for the places. The
queue is then read once a poll for all the jobs, with `squeue -h -r -u $USER -o '%i %T'`
(`status_cmd` isn't used). Sites cap an array's size (Slurm's default `MaxArraySize` allows 1,000
tasks; `scontrol show config | grep -i maxarray` shows yours): keep N within it. The template's
CASTEP line needn't use `srun` (with `pack` too, it must).

**Arrays of packs (`array` and `pack` together).** With both, each task of an array is a pack: a
node (with `charging : core`, its jobs' cores of a shared node) running M jobs side by side
(`pack : M`), each with its own `srun --exact`, cores and memory as in a pack. With `pack : 40` on
40-core nodes that is one job a core, and an array of 50 tasks runs 2,000 such jobs on 50 nodes
from one `sbatch`. Jobs planned to share a node that run alike there (the same processes, cores
per process, threads, memory and partition) go M to a task (with `charging : core`, as many as a
node's cores hold, up to M) in one array, `packs/pack_array_NNN/job.sh`: the pack's `#SBATCH`
lines with `--array=0-<packs - 1>` and the longest of all its jobs' walltimes, and in place of the
CASTEP line a loop over the task's M jobs - lines task × M + 1 to (task + 1) × M of `tasks.txt`
beside it (the directory, a tab, the seed) - that starts each in its own directory in the
background, with its output in `slurm-<array job id>_<task>.out` there, and then waits for them
all. Every task is a full pack: the jobs left over, fewer than M, go as a pack of their own, each
planned for more of the node as with `pack` alone (one left alone gets whole nodes), and a group
too small for two full packs goes as packs. Jobs too big to share a node go in plain arrays, as
above. `max_jobs` and `array_min` count tasks (Slurm jobs), so `max_jobs : 500` queues up to
500 × M jobs at once. Each job is recorded with its task's job id, so `squeue`, `sacct`, timings
and restarts work as for a job of its own; a restart runs on its own. Without `mem_per_core` or
`%block partitions` the script can't know a node's memory, so jobs that differ only in what their
dry runs ask for share an array, each given the most any of them needs.

**Dry runs in one job (`dryrun_pack : N`).** With `dryrun_on : compute`, each dry run is otherwise a
job of its own. `dryrun_pack : N` runs up to N of them side by side in one job
(`packs/dryrun_NNN/job.sh`): the dry-run template's `#SBATCH` lines for N processes on one node,
with `dryrun_partition`, `dryrun_time` and `dryrun_options`, then one background line per dry run
(`srun --ntasks=1 --exact --mem=<dryrun_mem_gb>`) and `wait`. On a partition whose nodes are shared,
ask for the memory too, e.g. `dryrun_options : --mem={MEM_GB}G` (`{MEM_GB}` is then N ×
`dryrun_mem_gb`). With `charging : core` the memory comes with the cores instead: each dry run gets
the cores that hold `dryrun_mem_gb`, and its `srun` asks for their memory with `--mem-per-cpu` (the
job's `SLURM_MEM_PER_CPU` for each).

---

## Keyword reference

Defaults in brackets.

**Input files**

- `cell`: host cell, required.
- `param`: CASTEP `.param`, required. The script sets `task`.
- `geom_param`: a separate `.param` for the relaxations. With it set, a single point is always run with `param`.
- `jobscript`: template file, or `%block jobscript`.

**Defect and convergence**

- `%block defect`: required.
- `e_bulk`: eV/atom; required with `bulk_mode : peratom`.
- `tol` [0.05 eV].
- `charge_correction` [lz | mp | none], `dielectric`: for charged defects, see [Charged defects](#charged-defects).
- `sizes` [2 3 4 5].
- `%block transform`: supercell matrix T; size n uses n·T.
- `bulk_mode` [peratom | supercell].
- `energy` [auto | final | free | 0K]: auto uses the 0 K estimate if printed.
- `singlepoint` [true]: false takes the energy from the end of the relaxation.
- `workdir`.

**k-points**

- `kgrid`: the primitive MP grid to take the spacing from.
- `kspacing`: the spacing itself, in 1/Å (CASTEP's 2π units).

**Resources**

- `max_cores` [32], `cores`.
- `cores_per_node`, `max_nodes` [1; with `charging : core`, as many as `max_cores` needs].
- `charging` [node | core]: with `cores_per_node`, whether the machine charges whole nodes (each job fills its nodes) or shares them and charges by the core (each job asks for just its cores, see [above](#machines-that-charge-by-the-core-charging--core-eg-cirrus)).
- `omp_threads` [1]: auto | N, OpenMP threads per process on cores left idle by underpopulated nodes (with `charging : core`, on a process's extra cores).
- `%block partitions`.
- `mem_per_core`: without partitions, a warning only (with `charging : core`, the memory each core brings: required without partitions).
- `mem_safety` [1.05].
- `mem_replicated` [auto].
- `baseline_mb`.

**Walltime and restarts**

- `walltime` [auto | fixed].
- `walltime_safety` [1.5].
- `sp_walltime` [none]: walltime for a first single point with no estimate yet.
- `max_walltime` [the template's `--time`]: the longest a job may run, replacing the template's and a partition line's `--time`.
- `max_restarts` [10].
- `delete_check` [false].

**MACE**

- `prerelax` [none | mace].
- `prerelax_model` [medium-mpa-0].
- `prerelax_fmax` [0.05 eV/Å].
- `prerelax_steps` [500].
- `prerelax_rattle` [0].
- `prerelax_device` [cpu].
- `prerelax_threads` [8].

**Dry runs**

- `dryrun_on` [compute | login].
- `dryrun_partition`, `dryrun_time`, `dryrun_options`, `dryrun_jobscript`.
- `dryrun_cores` [1], `dryrun_mem_gb` [4].
- `dryrun_cmd` [castep.mpi --dryrun {seed}].
- `dryrun_timeout` [900 s].
- `dryrun_pack` [1]: batch mode, see Batch mode.

**Scheduler**

- `submit_cmd` [sbatch].
- `status_cmd`: defaults to squeue or qstat.
- `poll` [120 s].

**Batch mode**

- `max_jobs` [no limit]: the most jobs queued at once.
- `tolerate_failures` [false]: a job that fails is marked failed and the others carry on.
- `pack` [1]: run up to N jobs side by side on one node, in one job (needs `cores_per_node`; with `charging : core`, jobs on part of a node, as many as one node holds).
- `array` [1]: submit the jobs as Slurm job arrays of up to N tasks, those planned alike in one (each task still counts in `max_jobs`; with `pack`, each task is a pack of jobs side by side on one node).
- `array_min` [a quarter of `array`, or of `max_jobs` if smaller]: with `array`, the free places in the queue (of `max_jobs`) the script waits for before it sends another array, so the fewest tasks such an array has (unless fewer jobs are left); capped at `array` and `max_jobs`.
- `dryrun_pack` [1]: run up to N dry runs side by side in one job (`dryrun_on : compute`).
- `%block jobs`, plus `param`, `geom_param`, `cell`, `kspacing`, `energy`, `workdir`: see [Batch mode](#batch-mode).

**Run control**

`prepare_only`, `no_wait`, `resubmit_failed`, `force`. These can also be set in the file.

---

## Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| `unknown keyword 'xyz'` | a typo, or a shell command pasted into the `.conv`; fix the line |
| `… was set up with a different param …` | inputs changed since the work directory was made; use a new `workdir` |
| jobs on highmem with most cores idle | `mem_replicated` is still at 0.25; it corrects itself after the first job finishes, or set it by hand |
| `could not read its .check file` warning | the `.check` was cut short, often because the **disk quota** is full. The relaxation carries on from its last geometry step. Check with `lfs quota -hu $USER /work/<project>` (or SAFE), and consider `delete_check : true` |
| `did not converge within geom_max_iter` | raise `geom_max_iter` in the `.param` (e.g. 100), add `continuation : default` to that calculation's `.param`, and rerun with `--resubmit-failed` |
| `the SCF did not converge` | raise `max_scf_cycles` or adjust the mixing, delete that calculation's directory and rerun |
| `ran out of time before it finished a single geometry step` | give it more nodes (`max_nodes`) or cores (`max_cores`), or a longer `#SBATCH --time` |
| `charging : core needs cores_per_node` / `... the memory comes with the cores` | with `charging : core`, give `cores_per_node` and the memory per core (`%block partitions` or `mem_per_core`) |
| `the jobscript template needs {CPUS_PER_TASK}` | with `charging : core` a process may need more than one core for its memory: add `#SBATCH --cpus-per-task={CPUS_PER_TASK}` |
| `Serial nodes are shared nodes` (ARCHER2) | dry runs went to `serial` with an exclusive template; use `dryrun_partition : standard` |
| script stopped when you logged out | it was started without `nohup`/`tmux`; rerun the same command |

**Known limitation:** if you delete a relaxation's `.check` **and** its `.err` files by hand
after a failed continuation, this version can't tell what happened. It stops with "finished
without completing". To get it going, remove `continuation : default` from that calculation's
`.param` and rerun with `--resubmit-failed`, or keep the `.err` files so it can restart on its
own.

---

## ARCHER2 example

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
#SBATCH --account=e89
#SBATCH --partition=standard
#SBATCH --qos=standard

export OMP_NUM_THREADS=1
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

module load castep

srun --distribution=block:block --hint=nomultithread castep.mpi {SEED}
```

Run it:

```bash
module load PrgEnv-gnu cray-python
source ~/myenv/bin/activate
python3 dwf.py --conv CaO_SbCa --prepare-only
nohup python3 dwf.py --conv CaO_SbCa > out.log 2>&1 &
tail -f out.log
```

### Settings worth testing first (cost)

- **k-points:** the default keeps your bulk k-point density, which is very dense for large insulating supercells. Try `kspacing : 0.04` and compare E_f* for the 2x2x2 at both settings.
- **Cut-off:** formation energies converge with cut-off faster than total energies, and a fixed-cell relaxation needs no stress convergence.
- **Geometry tolerances:** `geom_energy_tol` is per atom, so it gets looser in total-energy terms as cells grow. Consider `geom_energy_tol : 5e-6 eV` with `elec_energy_tol : 5e-7 eV`, and `geom_max_iter : 100`.

---

## Cirrus example

Cirrus shares its nodes (288 cores) between jobs and charges by the core, with 2.66 GB per core
on `standard` and 5.33 GB on `highmem`. The same series as above, with `charging : core`:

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
`--nodes=1 --ntasks-per-node=96 --cpus-per-task=1` and is charged for 96 cores; one that needs 3 GB per
process on 96 processes goes to `highmem` at one core each (96 cores) rather than `standard` at
two (192). Check the first jobs with
`sacct -j <job id> --format=JobID,Partition,AllocCPUS,ReqMem,MaxRSS,Elapsed`.
