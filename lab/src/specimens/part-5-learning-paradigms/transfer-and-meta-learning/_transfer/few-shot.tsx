/**
 * Few-shot learning and label shift: prototypical networks trained episodically on direction classes (composed from
 * omai-engine calls in ./prototypical), with the nearest-prototype map of the input plane and the embedding; and BBSE
 * against prior-shift EM (omai-engine/learn) estimating the target's class priors as the shift grows.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Play } from 'lucide-react'
import { adjustPriors, blackBoxShiftEstimate, emPriorAdjustment } from 'omai-engine/learn'
import { multinomial } from 'omai-engine/linear'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { prototypicalRun, type PrototypicalOptions, type PrototypicalRun } from './prototypical'
import { fmt } from './shared'

const xs = (v: ArrayLike<number>) => Array.from({ length: v.length / 2 }, (_, i) => v[2 * i])
const ys = (v: ArrayLike<number>) => Array.from({ length: v.length / 2 }, (_, i) => v[2 * i + 1])

/** The last value that was not undefined (a finished run stays while a new one computes). */
function useLast<T>(value: T | undefined): T | undefined {
  const [last, setLast] = useState(value)
  if (value !== undefined && value !== last) setLast(value)
  return value ?? last
}

const BUTTON =
  'inline-flex h-8 items-center gap-1.5 rounded-md border border-border px-3 text-sm font-medium hover:bg-muted disabled:opacity-50'

// ── Prototypical networks ───────────────────────────────────────────────────────────────────────────────────────────

/** The class boundaries of a categorical grid (row-major in (y, x) on gridX × gridX), as one NaN-broken curve. */
function boundaries(map: readonly number[], gridX: readonly number[]) {
  const g = gridX.length
  const h = g > 1 ? (gridX[1] - gridX[0]) / 2 : 0
  const x: number[] = []
  const y: number[] = []
  for (let r = 0; r < g; r++)
    for (let c = 0; c < g; c++) {
      const v = map[r * g + c]
      if (c + 1 < g && map[r * g + c + 1] !== v) {
        const e = gridX[c] + h
        x.push(e, e, Number.NaN)
        y.push(gridX[r] - h, gridX[r] + h, Number.NaN)
      }
      if (r + 1 < g && map[(r + 1) * g + c] !== v) {
        const e = gridX[r] + h
        x.push(gridX[c] - h, gridX[c] + h, Number.NaN)
        y.push(e, e, Number.NaN)
      }
    }
  return { x, y }
}

export function PrototypicalSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    ways: 5,
    shots: 1,
    trainWays: 8,
    noise: 0.06,
    count: 1000,
    rate: 3e-3,
    seed: 1,
    map: 'learned embedding' as 'learned embedding' | 'raw inputs',
  })
  const settings: PrototypicalOptions = {
    ways: v.ways,
    shots: v.shots,
    trainWays: v.trainWays,
    angularNoise: v.noise,
    episodes: v.count,
    stepSize: v.rate,
    seed: v.seed,
  }
  const [trained, setTrained] = useState<PrototypicalOptions | null>(null)
  const job = useJob<PrototypicalRun>({
    stages: [
      {
        name: 'training',
        run: function* () {
          if (trained === null) throw new Error('nothing to train')
          return yield* prototypicalRun(trained)
        },
      },
    ],
    inputs: [trained],
    active: trained !== null,
  })
  const run = useLast(job.result)
  const training = job.phase === 'running'
  const shots = run?.checkpoints ?? []
  // A new run opens at checkpoint 0.
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const raw = v.map === 'raw inputs'
  const ways = run?.ways ?? v.ways
  const names = Array.from({ length: ways }, (_, c) => `class ${c + 1}`)
  const classColours = useMemo(() => Array.from({ length: ways }, (_, c) => slot(t, c)), [t, ways])

  const map = run && shot ? (raw ? run.rawMap : shot.map) : null
  const buildPlane = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (run && map) {
        const g = run.gridX.length
        const z = Array.from({ length: g }, (_, r) => map.slice(r * g, (r + 1) * g))
        layers.push(
          heatmap(z, {
            x: [run.gridX[0], run.gridX[g - 1]],
            y: [run.gridX[0], run.gridX[g - 1]],
            smooth: 'cells',
            ramp: ways > 1 ? classColours : [classColours[0], classColours[0]],
            range: [0, Math.max(1, ways - 1)],
            colourBar: false,
            opacity: 0.35,
          }),
          lines([{ name: '__boundary', ...boundaries(map, run.gridX), colour: t.muted, width: 1 }]),
        )
      }
      if (run) {
        const d = run.demo
        layers.push(
          points([
            {
              x: d.query.x.map((p) => p[0]),
              y: d.query.x.map((p) => p[1]),
              groups: d.query.y,
              groupNames: Object.fromEntries(names.map((nm, c) => [String(c), `__q${nm}`])),
              size: 4,
              opacity: 0.6,
            },
          ]),
          points([
            {
              x: d.support.x.map((p) => p[0]),
              y: d.support.x.map((p) => p[1]),
              groups: d.support.y,
              groupNames: Object.fromEntries(names.map((nm, c) => [String(c), nm])),
              size: 9,
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        title: trained === null ? 'press Train to start' : 'nearest prototype in the plane',
        aspect: 'equal',
        x: { label: 'x₁', limits: [-3.2, 3.2] },
        y: { label: 'x₂', limits: [-3.2, 3.2] },
      })
    },
    [run, map, ways, classColours, names, t, trained],
  )
  const buildEmbedding = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (run && shot) {
        const d = run.demo
        layers.push(
          points([
            {
              x: xs(shot.query),
              y: ys(shot.query),
              groups: d.query.y,
              groupNames: Object.fromEntries(names.map((nm, c) => [String(c), `__q${nm}`])),
              size: 4,
              opacity: 0.6,
            },
          ]),
          points([
            {
              x: xs(shot.support),
              y: ys(shot.support),
              groups: d.support.y,
              groupNames: Object.fromEntries(names.map((nm, c) => [String(c), nm])),
              size: 8,
            },
          ]),
          points([
            {
              name: 'prototypes',
              x: xs(shot.prototypes),
              y: ys(shot.prototypes),
              colour: t.fg,
              size: 10,
              labels: names.map((_, c) => String(c + 1)),
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        title: 'the episode in the embedding',
        aspect: 'equal',
        x: { label: 'embedding 1' },
        y: { label: 'embedding 2' },
      })
    },
    [run, shot, names, t],
  )
  const episodesShown = run?.episodes ?? v.count
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                {
                  name: 'training episode',
                  x: run.history.episode,
                  y: run.history.accuracy,
                  colour: t.muted,
                  width: 1,
                  opacity: 0.6,
                },
                {
                  name: 'raw-input prototypes',
                  x: [0, run.episodes],
                  y: [run.rawAccuracy, run.rawAccuracy],
                  colour: t.muted,
                  dash: 'dashed',
                },
                {
                  name: 'test episodes',
                  x: shots.map((c) => c.episode),
                  y: shots.map((c) => c.accuracy),
                  colour: t.fg,
                  markers: true,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'accuracy on unseen classes',
          x: { label: 'training episode', limits: [0, Math.max(1, episodesShown)] },
          y: { label: 'query accuracy', limits: [0, 1] },
        },
      ),
    [run, shots, t, episodesShown],
  )
  const pickEpisode = (e: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.episode - e) < Math.abs(shots[best].episode - e)) best = i
    })
    pause()
    seek(best)
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prototypical networks: few-shot classes by distance to a mean"
      purpose="A prototypical network classifies a query by the nearest class mean of a few labelled examples in a learned embedding; training on a new episode of new classes every step teaches a metric that ignores what does not identify a class, here the distance from the origin."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · episodes" columns={4}>
            <NumberField
              label="ways N (test)"
              value={v.ways}
              onChange={(x) => set({ ways: x })}
              min={2}
              max={8}
              step={1}
              integer
              ladder={[3, 5, 8]}
            />
            <NumberField
              label="shots K"
              value={v.shots}
              onChange={(x) => set({ shots: x })}
              min={1}
              max={20}
              step={1}
              integer
              ladder={[1, 5]}
            />
            <NumberField
              label="ways while training"
              value={v.trainWays}
              onChange={(x) => set({ trainWays: x })}
              min={2}
              max={20}
              step={1}
              integer
              ladder={[5, 8, 15]}
            />
            <NumberField
              label="angular noise (radians)"
              value={v.noise}
              onChange={(x) => set({ noise: x })}
              min={0}
              max={1}
              step={0.01}
              ladder={[0.03, 0.06, 0.12]}
            />
          </ControlPanel>
          <ControlPanel title="2 · training" columns={4}>
            <NumberField
              label="episodes"
              value={v.count}
              onChange={(x) => set({ count: x })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[300, 1000, 3000]}
            />
            <NumberField
              label="Adam step size"
              value={v.rate}
              onChange={(x) => set({ rate: x })}
              min={1e-5}
              max={1}
              log
              ladder={[1e-3, 3e-3, 1e-2]}
            />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={9999}
              step={1}
              integer
            />
            <div className="flex items-end gap-2">
              <button type="button" className={BUTTON} onClick={() => setTrained({ ...settings })}>
                <Play className="size-3.5" />
                Train
              </button>
              <span className="pb-1.5 text-xs text-muted-foreground tabular-nums">
                {training
                  ? `${Math.round(job.progress * (trained?.episodes ?? 0))} / ${trained?.episodes ?? 0} episodes`
                  : run
                    ? `${run.done} / ${run.episodes} episodes`
                    : ''}
              </span>
            </div>
          </ControlPanel>
          <ControlPanel title="3 · map">
            <Select
              label="prototypes compared in"
              value={v.map}
              options={['learned embedding', 'raw inputs'] as const}
              onChange={(x) => set({ map: x })}
            />
          </ControlPanel>
          <ControlPanel title="4 · checkpoints">
            <Player controller={playback} stamp={(i) => `episode ${shots[i]?.episode ?? 0}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'episode', value: shot ? String(shot.episode) : '—' },
        { label: 'test accuracy (embedding)', value: shot ? fmt(shot.accuracy) : '—' },
        { label: 'test accuracy (raw inputs)', value: run ? fmt(run.rawAccuracy) : '—' },
      ]}
      caption="Each class is a direction from the origin (angle plus Gaussian noise) at a radius uniform on [0.3, 3], and every episode draws new classes. A 2 → 32 → 32 → 2 tanh embedding (omai mlp) is trained by Adam on one episode per step (the cross-entropy of softmax(−‖f(x) − c_k‖²) over its queries, 5 per class). Left: a fixed test episode, its support points (large, class colours) and queries (small), over the class of the nearest prototype for each point of the plane, compared in the learned embedding or in the raw inputs. Middle: the episode in the embedding, prototypes in ink. Right: accuracy over 100 unseen test episodes at the checkpoints (ink), against raw-input prototypes (dashed), and each training episode's query accuracy (faint). Press Train; play the checkpoints or drag the episode marker."
    >
      <div className={`grid grid-cols-1 gap-2 md:grid-cols-3${training ? 'opacity-60' : ''}`}>
        <ResponsiveChart aspect={1} build={buildPlane} />
        <ResponsiveChart aspect={1} build={buildEmbedding} />
        <ResponsiveChart
          aspect={1}
          build={buildAccuracy}
          overlay={
            shot ? (
              <DraggableLine
                axis="x"
                value={shot.episode}
                min={0}
                max={Math.max(1, episodesShown)}
                onChange={pickEpisode}
                label={`episode ${shot.episode}`}
              />
            ) : undefined
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Label shift ─────────────────────────────────────────────────────────────────────────────────────────────────────

const SKEWS = {
  'class 1 dominates (0.8, 0.15, 0.05)': [0.8, 0.15, 0.05],
  'class 3 rare (0.45, 0.45, 0.1)': [0.45, 0.45, 0.1],
  'class 3 dominates (0.1, 0.2, 0.7)': [0.1, 0.2, 0.7],
}
type SkewName = keyof typeof SKEWS
const SKEW_NAMES = Object.keys(SKEWS) as SkewName[]
const UNIFORM = [1 / 3, 1 / 3, 1 / 3]
const SHIFTS = Array.from({ length: 11 }, (_, i) => i / 10)
const K = 3
const CLASSES = [0, 1, 2]
const S_AXIS = { label: 'shift s (0 = source priors)', limits: [0, 1] as [number, number] }
const tv = (p: ArrayLike<number>, q: ArrayLike<number>) =>
  0.5 * Array.from(p).reduce((s, x, c) => s + Math.abs(x - q[c]), 0)
const argmaxRows = (p: ArrayLike<number>) =>
  Array.from({ length: p.length / K }, (_, i) => {
    let best = 0
    for (let c = 1; c < K; c++) if (p[i * K + c] > p[i * K + best]) best = c
    return best
  })

/**
 * Three unit-variance Gaussian classes at the corners of an equilateral triangle of side `separation`, labels drawn
 * from `priors`: the same class-conditionals in both domains, only the priors move (aifn's labelShiftDomains).
 */
function labelShiftSample(
  path: readonly (string | number)[],
  n: number,
  separation: number,
  priors: readonly number[],
) {
  const r = separation / (2 * Math.sin(Math.PI / K))
  const u = toFlat(uniform(keyFromPath(0, ...path, 'labels'), [n]))
  const e = toFlat(normal(keyFromPath(0, ...path, 'noise'), [n, 2]))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    let c = 0
    let acc = priors[0]
    while (u[i] > acc && c < K - 1) acc += priors[++c]
    y.push(c)
    x.push([r * Math.cos((2 * Math.PI * c) / K) + e[2 * i], r * Math.sin((2 * Math.PI * c) / K) + e[2 * i + 1]])
  }
  return { x, y }
}

type ShiftSweep = {
  truth: number[][]
  bbse: number[][]
  em: number[][]
  error: { bbse: number[]; em: number[]; none: number[] }
  accuracy: { none: number[]; em: number[]; oracle: number[] }
}

/** BBSE and EM against the truth at each shift s: target priors (1 − s)·uniform + s·skew, averaged over trials. */
function* labelShiftSweep(
  skew: readonly number[],
  separation: number,
  sourceSize: number,
  n: number,
  trials: number,
  seed: number,
): Generator<number, ShiftSweep> {
  const root = ['lab/label-shift', seed] as const
  // The source: a classifier fitted on one half, the confusion matrix from the other.
  const src = labelShiftSample([...root, 'source'], 2 * sourceSize, separation, UNIFORM)
  const fitX = src.x.slice(0, sourceSize)
  const fitY = src.y.slice(0, sourceSize)
  const model = multinomial().fit({ x: fitX, y: fitY })
  const posteriors = (x: number[][]) => Array.from(toFlat(model.predictProba(x)))
  const rowsOf = (p: number[]) => Array.from({ length: p.length / K }, (_, i) => p.slice(i * K, (i + 1) * K))
  // EM and the correction divide by the priors the classifier was fitted under: its training labels' frequencies.
  const fitted = [0, 0, 0]
  for (const c of fitY) fitted[c] += 1 / fitY.length
  const heldY = src.y.slice(sourceSize)
  const heldPred = argmaxRows(posteriors(src.x.slice(sourceSize)))
  const out: ShiftSweep = {
    truth: [],
    bbse: [],
    em: [],
    error: { bbse: [], em: [], none: [] },
    accuracy: { none: [], em: [], oracle: [] },
  }
  for (const [step, sh] of SHIFTS.entries()) {
    const truth = UNIFORM.map((u, c) => (1 - sh) * u + sh * skew[c])
    const b = [0, 0, 0]
    const e = [0, 0, 0]
    const err = { bbse: 0, em: 0, none: 0 }
    const acc = { none: 0, em: 0, oracle: 0 }
    for (let trial = 0; trial < trials; trial++) {
      const tgt = labelShiftSample([...root, 'target', step, trial], n, separation, truth)
      const p = rowsOf(posteriors(tgt.x))
      const bb = blackBoxShiftEstimate(heldY, heldPred, argmaxRows(p.flat()), {
        method: 'hard',
        classes: CLASSES,
      }).targetPriors
      const em = emPriorAdjustment(fitted, p).targetPriors
      const score = (q: ArrayLike<number>) => argmaxRows(q).reduce((h, x, i) => h + (x === tgt.y[i] ? 1 : 0), 0) / n
      for (let c = 0; c < K; c++) {
        b[c] += bb[c] / trials
        e[c] += em[c] / trials
      }
      err.bbse += tv(bb, truth) / trials
      err.em += tv(em, truth) / trials
      err.none += tv(UNIFORM, truth) / trials
      acc.none += score(p.flat()) / trials
      acc.em += score(toFlat(adjustPriors(p, fitted, em))) / trials
      acc.oracle += score(toFlat(adjustPriors(p, fitted, truth))) / trials
    }
    out.truth.push(truth)
    out.bbse.push(b)
    out.em.push(e)
    out.error.bbse.push(err.bbse)
    out.error.em.push(err.em)
    out.error.none.push(err.none)
    out.accuracy.none.push(acc.none)
    out.accuracy.em.push(acc.em)
    out.accuracy.oracle.push(acc.oracle)
    yield (step + 1) / SHIFTS.length
  }
  return out
}

export function LabelShiftSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    skew: 'class 1 dominates (0.8, 0.15, 0.05)' as SkewName,
    separation: 2,
    shift: 0.6,
    source: 2000,
    n: 1000,
    trials: 5,
    seed: 1,
  })
  const { skew, separation, shift, source, n, trials, seed } = v
  const job = useJob<ShiftSweep>({
    stages: [
      {
        name: 'sweep',
        run: function* () {
          return yield* labelShiftSweep(SKEWS[skew], separation, source, n, trials, seed)
        },
      },
    ],
    inputs: [skew, separation, source, n, trials, seed],
  })
  const r = useLast(job.result)
  const fade = job.phase === 'running' ? 0.45 : 1
  const at = Math.round(shift * 10)
  const setShift = (x: number) => set({ shift: Math.min(1, Math.max(0, Math.round(x * 10) / 10)) })
  const fmtP = (p: number[] | undefined) => (p ? p.map((x) => fmt(x, 2)).join(', ') : '—')
  const marker = (
    <DraggableLine
      axis="x"
      value={shift}
      min={0}
      max={1}
      step={0.1}
      onChange={setShift}
      label={`s = ${fmt(shift, 2)}`}
    />
  )

  const buildPriors = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines(
                CLASSES.map((c) => ({
                  name: `class ${c + 1}`,
                  x: SHIFTS,
                  y: r.truth.map((p) => p[c]),
                  colour: slot(t, c),
                  opacity: fade,
                })),
              ),
              points(
                CLASSES.map((c) => ({
                  name: `BBSE ${c + 1}`,
                  x: SHIFTS,
                  y: r.bbse.map((p) => p[c]),
                  colour: slot(t, c),
                  size: 7,
                  opacity: fade,
                })),
              ),
              points(
                CLASSES.map((c) => ({
                  name: `EM ${c + 1}`,
                  x: SHIFTS,
                  y: r.em.map((p) => p[c]),
                  colour: slot(t, c),
                  symbol: 'rect',
                  size: 7,
                  opacity: fade,
                })),
              ),
            ]
          : [],
        { figure: fig, title: 'target priors', x: S_AXIS, y: { label: 'target prior', limits: [0, 1] } },
      ),
    [r, t, fade],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                { name: 'no correction', x: SHIFTS, y: r.error.none, colour: t.fg, dash: 'dashed', opacity: fade },
                { name: 'BBSE', x: SHIFTS, y: r.error.bbse, colour: slot(t, 3), markers: true, opacity: fade },
                { name: 'EM', x: SHIFTS, y: r.error.em, colour: slot(t, 4), markers: true, opacity: fade },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'error in the priors',
          x: S_AXIS,
          y: { label: 'total-variation error of the priors', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [r, t, fade],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        r
          ? [
              lines([
                {
                  name: 'uncorrected',
                  x: SHIFTS,
                  y: r.accuracy.none,
                  colour: slot(t, 3),
                  markers: true,
                  opacity: fade,
                },
                { name: 'EM-corrected', x: SHIFTS, y: r.accuracy.em, colour: slot(t, 4), markers: true, opacity: fade },
                { name: 'true priors', x: SHIFTS, y: r.accuracy.oracle, colour: t.fg, dash: 'dashed', opacity: fade },
              ]),
            ]
          : [],
        { figure: fig, title: 'target accuracy', x: S_AXIS, y: { label: 'target accuracy' } },
      ),
    [r, t, fade],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Label shift: estimating the target's class priors"
      purpose="When only the class priors change between domains, a source classifier's predictions on unlabelled target data reveal the new priors: BBSE inverts the source confusion matrix, EM re-weights the posteriors until the priors are self-consistent, and either estimate corrects the classifier."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · domains" columns={3}>
            <Select
              label="target priors at full shift"
              value={skew}
              options={SKEW_NAMES}
              onChange={(x) => set({ skew: x })}
            />
            <NumberField
              label="class separation"
              value={separation}
              onChange={(x) => set({ separation: x })}
              min={0.5}
              max={5}
              step={0.1}
            />
            <NumberField label="shift s shown" value={shift} onChange={setShift} min={0} max={1} step={0.1} />
          </ControlPanel>
          <ControlPanel title="2 · samples" columns={4}>
            <NumberField
              label="labelled source points (each half)"
              value={source}
              onChange={(x) => set({ source: x })}
              min={50}
              max={20000}
              step={1}
              integer
              ladder={[200, 2000, 10000]}
            />
            <NumberField
              label="unlabelled target points"
              value={n}
              onChange={(x) => set({ n: x })}
              min={50}
              max={20000}
              step={1}
              integer
              ladder={[200, 1000, 5000]}
            />
            <NumberField
              label="trials per shift"
              value={trials}
              onChange={(x) => set({ trials: x })}
              min={1}
              max={50}
              step={1}
              integer
              ladder={[1, 5, 20]}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'true priors', value: fmtP(r?.truth[at]) },
        { label: 'BBSE', value: fmtP(r?.bbse[at]) },
        { label: 'EM', value: fmtP(r?.em[at]) },
        {
          label: 'accuracy uncorrected → EM-corrected',
          value: r ? `${fmt(r.accuracy.none[at])} → ${fmt(r.accuracy.em[at])}` : '—',
        },
      ]}
      caption="Three unit-variance Gaussian classes with the same class-conditionals in both domains, with target priors (1 − s)·uniform + s·(the chosen skew); a multinomial logistic regression (omai multinomial) fitted on the chosen number of uniform-prior source points, its confusion matrix from as many more (one source sample, so its errors bias every estimate the same way; more source points shrink them); EM and the correction divide by the class frequencies of its training half. At each s, blackBoxShiftEstimate (hard labels) and emPriorAdjustment estimate the target priors from the unlabelled target sample, averaged over the trials. Left: the true priors (lines, class colours) against BBSE (circles) and EM (squares). Middle: total-variation error of each estimate and of assuming no shift (dashed). Right: target accuracy of the source classifier, of its posteriors re-weighted by the EM priors (adjustPriors), and by the true priors. Drag the shift marker on any panel."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={buildPriors} overlay={marker} />
        <ResponsiveChart aspect={1} build={buildError} overlay={marker} />
        <ResponsiveChart aspect={1} build={buildAccuracy} overlay={marker} />
      </div>
    </FigureFrame>
  )
}
