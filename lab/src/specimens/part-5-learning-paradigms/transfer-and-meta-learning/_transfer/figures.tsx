/**
 * Transfer, continual and meta-learning runs trained in the page's worker (`runs.ts`, composed from omai-engine's
 * autodiff, nn, losses and optim): domain adaptation of a small network from labelled source to unlabelled target
 * moons; continual learning of a task sequence with naive fine-tuning, EWC or replay; and MAML on sinusoids against a
 * pretrained baseline.
 */
import { useCallback, useEffect } from 'react'
import { cartesian, contours, heatmap, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import type { AdaptationMethod, AdaptationRun, ContinualMethod, ContinualRun, MamlRun, Shift } from './runs'
import { fmt } from './shared'
import { TrainBar, useTrainedRun } from './train'

type Tok = ReturnType<typeof useTokens>
type Rows = number[][]
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
/** Rows of a [n × 2] row-major array. */
const pairsOf = (v: ArrayLike<number>): Rows => Array.from({ length: v.length / 2 }, (_, i) => [v[2 * i], v[2 * i + 1]])
/** One point set per class, source filled and target small rings. */
function domainPoints(t: Tok, x: Rows, y: readonly number[], domain: 'source' | 'target'): PointSet[] {
  return [0, 1].map((c) => {
    const idx = y.flatMap((v, i) => (v === c ? [i] : []))
    return {
      name: `${domain} ${c}`,
      x: idx.map((i) => x[i][0]),
      y: idx.map((i) => x[i][1]),
      colour: tab(t, c),
      ...(domain === 'source' ? { size: 5 } : { size: 4, symbol: 'emptyCircle', opacity: 0.6 }),
    }
  })
}
/** A field row-major in (y, x) as heatmap rows (row 0 at the bottom). */
const fieldRows = (v: ArrayLike<number>, g: number): Rows =>
  Array.from({ length: g }, (_, i) => Array.from({ length: g }, (_, j) => v[i * g + j]))

/** A player over a run's checkpoints that opens at checkpoint 0 for every new run. */
function useCheckpoints(run: unknown, count: number) {
  const playback = usePlayback(Math.max(1, count), { fps: 4 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  return { playback, index: Math.min(playback.frame, Math.max(0, count - 1)) }
}

// ── 1 · Domain adaptation ───────────────────────────────────────────────────────────────────────────────────────────

const METHODS: readonly { value: AdaptationMethod; label: string }[] = [
  { value: 'source-only', label: 'source only' },
  { value: 'mmd', label: 'MMD' },
  { value: 'coral', label: 'CORAL' },
  { value: 'dann', label: 'DANN (gradient reversal)' },
]
const SHIFTS: readonly { value: Shift; label: string }[] = [
  { value: 'rotation', label: 'rotation' },
  { value: 'translation', label: 'translation' },
  { value: 'scale', label: 'scale' },
]
type DaSettings = {
  shift: Shift
  amount: number
  seed: number
  method: AdaptationMethod
  lambda: number
  steps: number
}

export function DomainAdaptationSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    shift: 'rotation' as Shift,
    amount: 0.8,
    seed: 1,
    method: 'dann' as AdaptationMethod,
    lambda: 1,
    steps: 1500,
  })
  const trained = useTrainedRun<DaSettings, AdaptationRun>(values, (s) => ({ task: 'adaptation', ...s }), 'training')
  const run = trained.shown?.result
  const shots = run?.checkpoints ?? []
  const { playback, index } = useCheckpoints(run, shots.length)
  const shot = shots[index]
  const box = 2.5
  const pickStep = (v: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - v) < Math.abs(shots[best].step - v)) best = i
    })
    playback.pause()
    playback.seek(best)
  }
  const buildInputs = useCallback(
    (fig: Figure) => {
      const g = run?.gridX.length ?? 0
      const axis = run ? Array.from(run.gridX) : []
      const field = shot && g ? fieldRows(shot.field, g) : null
      return cartesian(
        [
          ...(field
            ? [
                heatmap(field, { x: axis, y: axis, ramp: 'rdbu', range: [0, 1], label: 'P(class 1)', opacity: 0.45 }),
                contours(field, { x: axis, y: axis, levels: [0.5], colour: t.fg, width: 1.5, labels: false }),
              ]
            : []),
          ...(run
            ? [
                points([
                  ...domainPoints(t, run.source.x, run.source.y, 'source'),
                  ...domainPoints(t, run.target.x, run.target.y, 'target'),
                ]),
              ]
            : [lines([{ x: [-box, box], y: [0, 0], colour: t.grid }])]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x₁', limits: [-box, box] },
          y: { label: 'x₂', limits: [-box, box] },
        },
      )
    },
    [run, shot, t],
  )
  const buildFeatures = useCallback(
    (fig: Figure) =>
      cartesian(
        shot && run
          ? [
              points([
                ...domainPoints(t, pairsOf(shot.sourceFeatures), run.source.y, 'source'),
                ...domainPoints(t, pairsOf(shot.targetFeatures), run.target.y, 'target'),
              ]),
            ]
          : [lines([{ x: [-1, 1], y: [0, 0], colour: t.grid }])],
        { figure: fig, aspect: 'equal', legend: false, x: { label: 'feature 1' }, y: { label: 'feature 2' } },
      ),
    [run, shot, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run
              ? [{ name: 'target accuracy', x: run.history.step, y: run.history.targetAccuracy, colour: t.tab2 }]
              : [{ x: [0, values.steps], y: [0.3, 0.3], colour: t.grid }],
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'Adam step', limits: [0, run?.steps ?? values.steps] },
          y: { label: 'target accuracy', limits: [0.3, 1] },
        },
      ),
    [run, values.steps, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Domain adaptation: aligning features across a shift"
      purpose="A classifier trained only on the source fails on a shifted target; adding a penalty that makes the target's features look like the source's (a small MMD or CORAL distance, or a discriminator that cannot tell them apart) moves the decision boundary with the data, without any target labels."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · domains" columns={3}>
            <Select label="target shift" value={values.shift} options={SHIFTS} onChange={(v) => set({ shift: v })} />
            <NumberField
              label="amount (radians, units or scale − 1)"
              value={values.amount}
              onChange={(v) => set({ amount: v })}
              min={0}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · method" columns={3}>
            <Select label="alignment" value={values.method} options={METHODS} onChange={(v) => set({ method: v })} />
            <NumberField
              label="λ (DANN 1, MMD 10, CORAL 100 work)"
              value={values.lambda}
              onChange={(v) => set({ lambda: v })}
              min={0}
              max={10000}
              step={0.1}
              ladder={[0.1, 1, 10, 100]}
            />
            <NumberField
              label="Adam steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[500, 1500, 3000]}
            />
          </ControlPanel>
          <TrainBar
            run={trained}
            status={
              trained.running
                ? `${Math.round(trained.progress * values.steps)} / ${values.steps} steps`
                : run
                  ? `${run.steps} steps trained`
                  : 'press Train to start'
            }
          />
          <Player controller={playback} stamp={(i) => `step ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'source accuracy', value: shot ? fmt(shot.sourceAccuracy) : '—' },
        { label: 'target accuracy', value: shot ? fmt(shot.targetAccuracy) : '—' },
      ]}
      caption="Two moons in the source domain and an independent draw rotated, translated or scaled in the target. A 2 → 32 → 32 → 2 tanh feature extractor, a linear head and, for DANN, a 2 → 32 → 1 discriminator behind the gradient-reversal layer; Adam on 64 rows of each domain per step. Target labels only score the run. Left: P(class 1) of the classifier (red to blue) with its ½ boundary, source points filled (blue class 0, orange class 1) and target points as small rings in the same colours. Middle: the 2-d features of both domains. Right: target accuracy over training. Play the checkpoints or drag the step marker."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <div>
          <p className="text-center text-xs text-muted-foreground">
            {run ? 'inputs and the decision boundary' : 'press Train to start'}
          </p>
          <ResponsiveChart aspect={1} build={buildInputs} />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">features</p>
          <ResponsiveChart aspect={1} build={buildFeatures} />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">target accuracy</p>
          <ResponsiveChart
            aspect={1}
            build={buildAccuracy}
            overlay={
              shot && run ? (
                <DraggableLine
                  axis="x"
                  value={shot.step}
                  min={0}
                  max={run.steps}
                  label={`step ${shot.step}`}
                  onChange={pickStep}
                />
              ) : undefined
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 2 · Continual learning ──────────────────────────────────────────────────────────────────────────────────────────

type ClSettings = { tasks: number; method: ContinualMethod; lambda: number; memory: number; seed: number }
const CL_METHODS: readonly { value: ContinualMethod; label: string }[] = [
  { value: 'naive', label: 'naive fine-tuning' },
  { value: 'ewc', label: 'EWC' },
  { value: 'replay', label: 'experience replay' },
]

export function ContinualSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ tasks: 3, method: 'ewc' as ContinualMethod, lambda: 1000, memory: 20, seed: 2 })
  const trained = useTrainedRun<ClSettings, ContinualRun>(values, (s) => ({ task: 'continual', ...s }), 'training')
  const run = trained.shown?.result
  const fields = run?.fields ?? []
  const { playback, index } = useCheckpoints(run, fields.length)
  const box = 4
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run
              ? run.accuracy.map((a, k) => ({ name: `task ${k + 1}`, x: run.steps, y: a, colour: tab(t, k) }))
              : [{ x: [0, values.tasks * 400], y: [0.3, 0.3], colour: t.grid }],
          ),
        ],
        {
          figure: fig,
          legend: Boolean(run),
          x: { label: 'training step (tasks in turn)', limits: [0, (run?.tasks ?? values.tasks) * 400] },
          y: { label: 'accuracy', limits: [0.3, 1] },
        },
      ),
    [run, values.tasks, t],
  )
  const buildField = useCallback(
    (fig: Figure) => {
      const f = fields[index]
      const axis = run ? Array.from(run.gridX) : []
      return cartesian(
        f && run
          ? [
              heatmap(fieldRows(f, axis.length), {
                x: axis,
                y: axis,
                ramp: 'rdbu',
                range: [0, 1],
                label: 'P(class 1)',
                opacity: 0.5,
              }),
              contours(fieldRows(f, axis.length), {
                x: axis,
                y: axis,
                levels: [0.5],
                colour: t.fg,
                width: 1.5,
                labels: false,
              }),
            ]
          : [lines([{ x: [-box, box], y: [0, 0], colour: t.grid }])],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x₁', limits: [-box, box] },
          y: { label: 'x₂', limits: [-box, box] },
        },
      )
    },
    [fields, index, run, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Continual learning: forgetting and its remedies"
      purpose="Trained on one task after another, a network overwrites what made the earlier tasks work (catastrophic forgetting); EWC anchors the weights the old tasks relied on, as measured by their Fisher information, and replay keeps a few old examples in every batch."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · tasks and strategy" columns={4}>
            <NumberField
              label="tasks"
              value={values.tasks}
              onChange={(v) => set({ tasks: v })}
              min={2}
              max={6}
              step={1}
              integer
              ladder={[2, 3, 4]}
            />
            <Select label="strategy" value={values.method} options={CL_METHODS} onChange={(v) => set({ method: v })} />
            {values.method === 'ewc' && (
              <NumberField
                label="EWC λ"
                value={values.lambda}
                onChange={(v) => set({ lambda: v })}
                min={0}
                max={1e6}
                step={1}
                ladder={[100, 1000, 10000]}
              />
            )}
            {values.method === 'replay' && (
              <NumberField
                label="memory per task"
                value={values.memory}
                onChange={(v) => set({ memory: v })}
                min={1}
                max={300}
                step={1}
                integer
                ladder={[5, 20, 50]}
              />
            )}
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <TrainBar
            run={trained}
            status={
              trained.running
                ? `${Math.min(values.tasks, Math.floor(trained.progress * values.tasks))} / ${values.tasks} tasks`
                : run
                  ? `${run.tasks} tasks trained`
                  : 'press Train to start'
            }
          />
          <Player
            controller={playback}
            stamp={(i) => `after task ${Math.min(i, Math.max(0, fields.length - 1)) + 1}`}
          />
        </div>
      }
      readouts={
        run ? run.accuracy.map((a, k) => ({ label: `task ${k + 1} at the end`, value: fmt(a[a.length - 1]) })) : []
      }
      caption="Rotating tasks: two Gaussian classes per task, each task in its own region with its class axis turned by 90°. One 2 → 32 → 32 → 2 tanh network, 400 Adam steps per task, batches of 32; EWC's Fisher from 100 examples per task; replay mixes the memory into every batch. Left: the accuracy on every task (one colour per task) as training moves through them. Right: P(class 1) after the chosen task over all the task regions (red to blue, ½ boundary in ink); earlier regions keep their boundary only under EWC or replay."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <div>
          <p className="text-center text-xs text-muted-foreground">
            {run ? 'accuracy on each task' : 'press Train to start'}
          </p>
          <ResponsiveChart aspect={1.2} build={buildAccuracy} />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">
            {fields.length ? `after task ${index + 1}` : 'decision field'}
          </p>
          <ResponsiveChart aspect={1.2} build={buildField} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ── 3 · MAML ────────────────────────────────────────────────────────────────────────────────────────────────────────

type MamlSettings = { order: 'first' | 'second'; innerRate: number; steps: number; seed: number }
const ORDERS: readonly { value: 'first' | 'second'; label: string }[] = [
  { value: 'second', label: 'MAML (second order)' },
  { value: 'first', label: 'first-order MAML' },
]

export function MamlSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ order: 'second' as 'first' | 'second', innerRate: 0.01, steps: 2000, seed: 1 })
  const trained = useTrainedRun<MamlSettings, MamlRun>(values, (s) => ({ task: 'maml', ...s }), 'meta-training')
  const run = trained.shown?.result
  const shots = run?.checkpoints ?? []
  const { playback, index } = useCheckpoints(run, shots.length)
  const shot = shots[index]
  const clip = (a: ArrayLike<number>) => Array.from(a, (v) => Math.max(-5.5, Math.min(5.5, v)))
  const buildTask = useCallback(
    (fig: Figure) => {
      if (!run)
        return cartesian([lines([{ x: [-5, 5], y: [0, 0], colour: t.grid }])], {
          figure: fig,
          x: { label: 'x', limits: [-5, 5] },
          y: { label: 'y', limits: [-5.5, 5.5] },
        })
      const g = Array.from(run.grid)
      return cartesian(
        [
          lines([
            { name: 'truth', x: g, y: Array.from(run.truth), colour: t.fg, dash: 'dashed' },
            ...(shot
              ? [
                  {
                    name: 'MAML, 0 steps',
                    x: g,
                    y: clip(shot.maml[0]),
                    colour: t.tab0,
                    width: 1,
                    dash: 'dashed' as const,
                    opacity: 0.6,
                  },
                  { name: 'MAML, 1 step', x: g, y: clip(shot.maml[1]), colour: t.tab0, width: 1.2, opacity: 0.8 },
                  { name: 'MAML, 10 steps', x: g, y: clip(shot.maml[2]), colour: t.tab0 },
                  { name: 'pretrained, 10 steps', x: g, y: clip(shot.pretrained[2]), colour: t.tab1 },
                ]
              : []),
          ]),
          points([{ name: 'support', x: run.support.x, y: run.support.y, colour: t.fg, size: 7 }]),
        ],
        { figure: fig, legend: true, x: { label: 'x', limits: [-5, 5] }, y: { label: 'y', limits: [-5.5, 5.5] } },
      )
    },
    [run, shot, t],
  )
  const ks = Array.from({ length: 11 }, (_, k) => k)
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            shot
              ? [
                  {
                    name: 'MAML',
                    x: ks,
                    y: Array.from(shot.mamlCurve, (v) => Math.min(6, v)),
                    colour: t.tab0,
                    markers: true,
                  },
                  {
                    name: 'pretrained',
                    x: ks,
                    y: Array.from(shot.pretrainedCurve, (v) => Math.min(6, v)),
                    colour: t.tab1,
                    markers: true,
                  },
                ]
              : [{ x: [0, 10], y: [0, 0], colour: t.grid }],
          ),
        ],
        {
          figure: fig,
          legend: Boolean(shot),
          x: { label: 'adaptation steps on 10 points', limits: [0, 10] },
          y: { label: 'query MSE (20 new tasks)', limits: [0, 6] },
        },
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- ks is a constant
    [shot, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="MAML: an initialisation built for fine-tuning"
      purpose="MAML trains the starting weights so that one gradient step on a handful of points of a new task already fits it; a network pretrained on all tasks at once learns their average instead, and a few steps from there barely help."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · meta-learning" columns={4}>
            <Select label="variant" value={values.order} options={ORDERS} onChange={(v) => set({ order: v })} />
            <NumberField
              label="inner step size α"
              value={values.innerRate}
              onChange={(v) => set({ innerRate: v })}
              min={0.0001}
              max={1}
              step={0.0001}
              ladder={[0.001, 0.01, 0.05]}
            />
            <NumberField
              label="meta-updates"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[500, 2000, 5000]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <TrainBar
            run={trained}
            status={
              trained.running
                ? `${Math.round(trained.progress * values.steps)} / ${values.steps} meta-updates`
                : run
                  ? `${run.steps} meta-updates trained`
                  : 'press Train to start'
            }
          />
          <Player controller={playback} stamp={(i) => `update ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`} />
        </div>
      }
      readouts={[
        { label: 'meta-update', value: shot ? String(shot.step) : '—' },
        {
          label: 'MAML MSE after 1 / 10 steps',
          value: shot ? `${fmt(shot.mamlCurve[1])} / ${fmt(shot.mamlCurve[10])}` : '—',
        },
        {
          label: 'pretrained after 1 / 10',
          value: shot ? `${fmt(shot.pretrainedCurve[1])} / ${fmt(shot.pretrainedCurve[10])}` : '—',
        },
        {
          label: 'test task',
          value: run ? `A = ${fmt(run.testTask.amplitude, 2)}, φ = ${fmt(run.testTask.phase, 2)}` : '—',
        },
      ]}
      caption="A 1 → 40 → 40 → 1 ReLU network (inputs scaled to [−1, 1]); each meta-update draws 8 tasks y = A sin(x − φ), A ∈ [0.1, 5], φ ∈ [0, π], with 10 support and 10 query points, adapts by one inner step and updates the initialisation by Adam on the query loss (through the inner gradient for second order). The baseline is pretrained by Adam on the same points as one regression. Left: an unseen task (dashed), its 10 support points, and the fits from MAML's initialisation after 0, 1 and 10 steps of size α (blue, darkening), and the pretrained network's after 10 (orange). Right: query MSE on 20 unseen tasks against adaptation steps."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <div>
          <p className="text-center text-xs text-muted-foreground">{run ? 'an unseen task' : 'press Train to start'}</p>
          <ResponsiveChart aspect={1.2} build={buildTask} />
        </div>
        <div>
          <p className="text-center text-xs text-muted-foreground">few-shot adaptation</p>
          <ResponsiveChart aspect={1.2} build={buildCurve} />
        </div>
      </div>
    </FigureFrame>
  )
}
