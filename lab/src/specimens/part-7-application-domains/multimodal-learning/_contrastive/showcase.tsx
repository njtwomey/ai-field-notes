/**
 * Showcase: contrastive alignment of two views (a tiny CLIP). Coloured shapes are seen twice, as a small image and as
 * a noisy caption of their attributes (`shapes.ts`); two MLP encoders map the views onto the unit circle (or sphere)
 * and are trained in the worker by CLIP's symmetric InfoNCE with a learnable temperature (`clip.ts`, composed from
 * omai-engine's nn, losses, optim and autodiff). Drawn at a checkpoint: the embeddings, the batch similarities,
 * zero-shot classification by the class captions, retrieval, and Wang & Isola's alignment and uniformity
 * (omai-engine/learn). For d > 2 the circle view is omai-engine's `pca` of the last checkpoint's embeddings.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Backdrop,
  Choice,
  ControlPanel,
  cx,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { pca } from 'omai-engine/decomposition'
import { toArray } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import {
  embed,
  retrieve,
  similarities,
  testPairs,
  zeroShot,
  type AblationRun,
  type ClipJob,
  type ClipRun,
  type Knobs,
  type TemperatureSetting,
} from './clip'
import { PAIRED_COLOURS, PAIRED_SHAPES, PAIRED_SIZES } from './shapes'

const f3 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(100 * v)}%` : '—')
const range = (n: number) => Array.from({ length: n }, (_, i) => i)

type Rows = number[][]

/** Pairs drawn on the circle. */
const SHOWN = 160
/** The batch shown as a similarity matrix and in the retrieval gallery. */
const BATCH = 12
const TOP_K = 4
const CELLS = range(BATCH).map((i) => i + 1)
const ATTRIBUTES = { shape: PAIRED_SHAPES, colour: PAIRED_COLOURS, size: PAIRED_SIZES } as const
type AttributeName = keyof typeof ATTRIBUTES
const TEMPERATURES = ['learned', '0.02', '0.05', '0.1', '0.3', '1'] as const
type TemperatureName = (typeof TEMPERATURES)[number]
const temperatureSetting = (t: TemperatureName): TemperatureSetting => (t === 'learned' ? 'learned' : Number(t))
const CIRCLE = (() => {
  const a = range(121).map((k) => (2 * Math.PI * k) / 120)
  return { x: a.map(Math.cos), y: a.map(Math.sin) }
})()

const createWorker = () => new Worker(new URL('./clip.worker.ts', import.meta.url), { type: 'module' })

/**
 * A run in the worker for a setup (null until Train is pressed). Stop cancels it; the last finished run stays on show
 * with the setup it was trained with.
 */
function useWorkerRun<S, R>(setup: S | null, jobOf: (s: S) => ClipJob) {
  const [stopped, setStopped] = useState<S | null>(null)
  const active = setup !== null && stopped !== setup
  const job = useJob<R>({
    inputs: [setup],
    active,
    stages: [workerStage<undefined, R>({ name: 'train', createWorker, input: () => jobOf(setup as S) })],
  })
  const [shown, setShown] = useState<{ setup: S; result: R } | null>(null)
  if (setup !== null && job.result !== undefined && shown?.result !== job.result)
    setShown({ setup, result: job.result })
  return {
    running: job.phase === 'running',
    stopped: setup !== null && stopped === setup,
    error: job.error === undefined ? null : String(job.error),
    stop: () => setStopped(setup),
    done: job.phase === 'done' ? 1 : job.progress,
    shown,
  }
}

/** The Train / Stop button, a progress bar while running and a status line. */
function TrainRow({
  run,
  trained,
  stale,
  onTrain,
  status,
  label = 'Retrain',
}: {
  run: ReturnType<typeof useWorkerRun>
  trained: boolean
  stale: boolean
  onTrain: () => void
  status: string
  label?: string
}) {
  return (
    <div className="flex flex-wrap items-center gap-3 text-xs">
      <button
        type="button"
        className={cx(
          'rounded-md border px-3 py-1 font-medium',
          run.running
            ? 'border-destructive text-destructive hover:bg-destructive/10'
            : !trained || stale || run.stopped
              ? 'border-primary bg-primary text-primary-foreground hover:bg-primary/90'
              : 'border-input hover:bg-muted',
        )}
        onClick={run.running ? run.stop : onTrain}
      >
        {run.running ? 'Stop' : trained ? label : 'Train'}
      </button>
      {run.running && <progress className="h-1.5 w-40" value={run.done} max={1} />}
      <span className={!trained || stale || run.error ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}>
        {status}
      </span>
    </div>
  )
}

/** A click on a chart, in data coordinates. */
function Pick({ onPick }: { onPick: (p: readonly [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return <Backdrop onPointerDown={(e) => onPick(dataOf(e))} cursor="pointer" />
}

/** A shape image (one row of view A, channel-major) as an SVG of coloured cells: the data's own RGB values. */
function ShapeImage({ row: x, size, label }: { row: readonly number[]; size: number; label: string }) {
  const P = size * size
  const c = (v: number) => Math.round(255 * Math.max(0, Math.min(1, v)))
  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      className="size-full"
      role="img"
      aria-label={label}
      shapeRendering="crispEdges"
    >
      {range(P).map((i) => (
        <rect
          key={i}
          x={i % size}
          y={Math.floor(i / size)}
          width={1.02}
          height={1.02}
          fill={`rgb(${c(x[i])},${c(x[P + i])},${c(x[2 * P + i])})`}
        />
      ))}
    </svg>
  )
}

/** Points of one marker, split by group, one set per group in its palette slot (named by the group's level). */
function groupSets(
  t: Tokens,
  xy: Rows,
  ids: readonly number[],
  groups: readonly number[],
  names: readonly string[],
  symbol: string,
  size: number,
): PointSet[] {
  return names.flatMap((name, g) => {
    const idx = ids.filter((i) => groups[i] === g)
    if (idx.length === 0) return []
    return [{ name, x: idx.map((i) => xy[i][0]), y: idx.map((i) => xy[i][1]), colour: slot(t, g), symbol, size }]
  })
}

// ── The training figure ──────────────────────────────────────────────────────────────────────────────────────────────

interface Setup {
  knobs: Knobs
  options: { dim: number; batchSize: number; temperature: TemperatureSetting; steps: number; seed: number }
}

export function ClipShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    n: 1500,
    heldOut: 2,
    captionNoise: 0.15,
    jitter: 0.3,
    dim: 2,
    batchSize: 32,
    temperature: 'learned' as TemperatureName,
    steps: 1000,
    seed: 1,
    colourBy: 'shape' as AttributeName,
    pairs: true as boolean,
    prototypes: false as boolean,
  })
  const current: Setup = {
    knobs: { n: values.n, heldOut: values.heldOut, captionNoise: values.captionNoise, jitter: values.jitter },
    options: {
      dim: values.dim,
      batchSize: values.batchSize,
      temperature: temperatureSetting(values.temperature),
      steps: values.steps,
      seed: values.seed,
    },
  }
  // Nothing trains until Train is pressed; the run shown keeps the setup it was trained with.
  const [trained, setTrained] = useState<Setup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const run = useWorkerRun<Setup, ClipRun>(trained, (s) => ({
    kind: 'run',
    seed: s.options.seed,
    knobs: s.knobs,
    options: { ...s.options, initialTemperature: s.options.temperature === 'learned' ? 0.1 : s.options.temperature },
  }))
  const result = run.shown?.result ?? null
  const shown = run.shown?.setup ?? current

  // The test pairs, rebuilt here from the same seed as the worker's.
  const testSeed = shown.options.seed
  const { heldOut, captionNoise, jitter } = shown.knobs
  const test = useMemo(
    () => testPairs(testSeed, { n: 0, heldOut, captionNoise, jitter }),
    [testSeed, heldOut, captionNoise, jitter],
  )

  // The player opens at step 0; a new run starts at 0 again.
  const checkpoints = useMemo(() => result?.checkpoints ?? [], [result])
  const player = usePlayback(Math.max(1, checkpoints.length), { fps: 10 })
  const { pause, seek } = player
  useEffect(() => {
    pause()
    seek(0)
  }, [checkpoints, pause, seek])
  const index = Math.min(player.frame, Math.max(0, checkpoints.length - 1))
  const cp = checkpoints[index] ?? null
  const d = result?.config.dim ?? shown.options.dim

  // Embeddings at the checkpoint: the test pairs and the class captions (prototypes).
  const emb = useMemo(
    () =>
      cp
        ? {
            za: embed(cp.params, test.a, 'a'),
            zb: embed(cp.params, test.b, 'b'),
            zp: embed(cp.params, test.prototypes, 'b'),
          }
        : null,
    [cp, test],
  )
  // A 2-D view: the embedding itself for d = 2, else the top two principal axes of the last checkpoint's embeddings.
  const lastParams = checkpoints.at(-1)?.params
  const project = useMemo(() => {
    if (!lastParams || d === 2) return (z: Rows) => z
    const both = [...embed(lastParams, test.a, 'a'), ...embed(lastParams, test.b, 'b')]
    const fitted = pca.with({ nComponents: 2 }).fit({ x: both })
    return (z: Rows) => (z.length === 0 ? [] : (toArray(fitted.transform(z)) as Rows))
  }, [lastParams, test, d])
  const picture = useMemo(
    () => (emb ? { a: project(emb.za), b: project(emb.zb), p: project(emb.zp) } : null),
    [emb, project],
  )

  // The batch of the similarity matrix and the gallery: the first BATCH test pairs.
  const batch = useMemo(() => {
    if (!emb) return null
    const za = emb.za.slice(0, BATCH)
    const zb = emb.zb.slice(0, BATCH)
    return { za, zb, z: similarities(za, zb) }
  }, [emb])

  // Retrieval: an image or a caption of the batch, picked in the gallery, on the circle or on the matrix.
  const [pick, setPick] = useState<{ view: 'a' | 'b'; i: number }>({ view: 'a', i: 0 })
  const matches = useMemo(() => {
    if (!batch) return null
    const [from, to] = pick.view === 'a' ? [batch.za, batch.zb] : [batch.zb, batch.za]
    return retrieve(from[pick.i], to, TOP_K)
  }, [batch, pick])
  const zeroShotPick = emb && pick.view === 'a' ? zeroShot([emb.za[pick.i]], emb.zp)[0] : null

  const attr = values.colourBy
  const levels = ATTRIBUTES[attr]
  const groups = test[attr]
  const protoGroups = useMemo(() => {
    const j = attr === 'shape' ? 0 : attr === 'size' ? 1 : 2
    return test.combinationCodes.map((c) => c[j])
  }, [test, attr])

  const pickNearest = useCallback(
    ([x, y]: readonly [number, number]) => {
      if (!picture) return
      let best = 0
      let bd = Number.POSITIVE_INFINITY
      for (let i = 0; i < BATCH; i++) {
        const dd = (picture.a[i][0] - x) ** 2 + (picture.a[i][1] - y) ** 2
        if (dd < bd) [best, bd] = [i, dd]
      }
      setPick({ view: 'a', i: best })
    },
    [picture],
  )
  const { pairs: showPairs, prototypes: showPrototypes } = values
  const buildCircle = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [lines([{ x: CIRCLE.x, y: CIRCLE.y, colour: t.grid, width: 1, name: 'unit circle' }])]
      if (picture) {
        const ids = range(Math.min(SHOWN, picture.a.length))
        if (showPairs)
          layers.push(
            lines([
              {
                x: ids.flatMap((i) => [picture.a[i][0], picture.b[i][0], Number.NaN]),
                y: ids.flatMap((i) => [picture.a[i][1], picture.b[i][1], Number.NaN]),
                colour: t.muted,
                width: 0.6,
                opacity: 0.7,
                name: 'pairs',
              },
            ]),
          )
        const sets = [
          ...groupSets(t, picture.a, ids, groups, levels, 'circle', 6),
          ...groupSets(t, picture.b, ids, groups, levels, 'rect', 6),
          ...(showPrototypes
            ? groupSets(t, picture.p, range(picture.p.length), protoGroups, levels, 'diamond', 13)
            : []),
        ]
        const at = pick.view === 'a' ? picture.a[pick.i] : picture.b[pick.i]
        layers.push(
          points([
            ...sets,
            { name: 'picked', x: [at[0]], y: [at[1]], colour: t.accent, size: 14, symbol: 'circle', opacity: 0.9 },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        title: d === 2 ? 'embeddings on the unit circle' : `d = ${d}: principal-axis view`,
        x: { label: d === 2 ? 'z₁' : 'principal axis 1', limits: [-1.25, 1.25] },
        y: { label: d === 2 ? 'z₂' : 'principal axis 2', limits: [-1.25, 1.25] },
        aspect: 'equal',
      })
    },
    [t, picture, showPairs, showPrototypes, groups, levels, protoGroups, pick, d],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(batch
            ? [
                heatmap(batch.z, {
                  x: CELLS,
                  y: CELLS,
                  smooth: 'cells',
                  ramp: 'rdbu',
                  centre: 0,
                  range: [-1, 1],
                  label: 'cos(zᵃᵢ, zᵇⱼ)',
                }),
              ]
            : []),
          points([{ name: 'true pairs', x: CELLS, y: CELLS, colour: t.fg, symbol: 'rect', size: 6 }]),
          points([
            {
              name: 'picked',
              x: [0.5],
              y: [pick.i + 1],
              colour: t.accent,
              symbol: 'triangle',
              size: 10,
              symbolRotate: 90,
            },
          ]),
        ],
        {
          figure: fig,
          title: `similarities in a batch of ${BATCH} (diagonal: true pairs)`,
          x: { label: 'caption j', limits: [0.5, BATCH + 0.5], ticks: { interval: 1 } },
          y: { label: 'image i', limits: [0.5, BATCH + 0.5], ticks: { interval: 1 }, inverse: true },
          aspect: 'equal',
          legend: false,
        },
      ),
    [batch, pick, t],
  )

  // The training curves, against step, with a draggable checkpoint marker.
  const steps = shown.options.steps
  const curves = useMemo(() => {
    if (!result) return null
    const cs = result.checkpoints
    return {
      steps: result.losses.map((_, s) => s),
      at: cs.map((c) => c.step),
      seen: cs.map((c) => c.zeroShotSeen),
      held: cs.map((c) => c.zeroShotHeldOut),
      heldOnly: cs.map((c) => c.zeroShotHeldOutOnly),
      top1: cs.map((c) => c.retrievalTop1),
      alignment: cs.map((c) => c.alignment),
      uniformity: cs.map((c) => c.uniformity),
    }
  }, [result])
  const curveChart = useCallback(
    (
      title: string,
      y: { label: string; scale?: 'log'; limits?: [number, number] },
      sets: Parameters<typeof lines>[0],
    ) =>
      (fig: Figure) =>
        cartesian(curves ? [lines(sets)] : [], {
          figure: fig,
          title,
          x: { label: 'step', limits: [0, steps] },
          y,
          legend: sets.length > 1,
        }),
    [curves, steps],
  )
  const buildLoss = useMemo(
    () =>
      curveChart('minibatch InfoNCE', { label: 'loss' }, [
        { x: curves?.steps ?? [], y: result?.losses ?? [], colour: slot(t, 0), width: 1, name: 'loss' },
      ]),
    [curveChart, curves, result, t],
  )
  const buildTau = useMemo(
    () =>
      curveChart('temperature τ', { label: 'τ', scale: 'log' }, [
        { x: curves?.steps ?? [], y: result?.temperatures ?? [], colour: slot(t, 1), width: 1.5, name: 'τ' },
      ]),
    [curveChart, curves, result, t],
  )
  const buildAccuracy = useMemo(
    () =>
      curveChart('zero-shot and retrieval (test)', { label: 'accuracy', limits: [0, 1] }, [
        { x: curves?.at ?? [], y: curves?.seen ?? [], colour: slot(t, 0), name: 'seen classes' },
        { x: curves?.at ?? [], y: curves?.held ?? [], colour: slot(t, 1), name: 'held-out (of 24)' },
        {
          x: curves?.at ?? [],
          y: curves?.heldOnly ?? [],
          colour: slot(t, 1),
          dash: 'dashed',
          name: 'held-out (of held-out)',
        },
        { x: curves?.at ?? [], y: curves?.top1 ?? [], colour: slot(t, 2), name: 'retrieval top-1' },
      ]),
    [curveChart, curves, t],
  )
  const buildAlignment = useMemo(
    () =>
      curveChart('alignment and uniformity (test)', { label: 'alignment, uniformity' }, [
        { x: curves?.at ?? [], y: curves?.alignment ?? [], colour: slot(t, 3), name: 'alignment' },
        { x: curves?.at ?? [], y: curves?.uniformity ?? [], colour: slot(t, 4), name: 'uniformity' },
      ]),
    [curveChart, curves, t],
  )
  const pickStep = (v: number) => {
    let best = 0
    for (let i = 1; i < checkpoints.length; i++)
      if (Math.abs(checkpoints[i].step - v) < Math.abs(checkpoints[best].step - v)) best = i
    pause()
    seek(best)
  }
  const marker =
    cp && !run.running ? (
      <DraggableLine axis="x" value={cp.step} onChange={pickStep} min={0} max={steps} step={1} label="checkpoint" />
    ) : undefined

  const heldNames = test.heldNames
  const status = !trained
    ? 'Not trained yet: choose the settings, then press Train.'
    : run.error
      ? `failed: ${run.error}`
      : run.running
        ? `training: ${Math.round(100 * run.done)}%…`
        : run.stopped
          ? 'Stopped before the end: press Retrain.'
          : stale
            ? 'Settings changed since this run: press Retrain to train with them.'
            : `${steps} steps · ${checkpoints.length} checkpoints`
  const caption =
    `Data: ${shown.knobs.n} seeded training pairs of a ${test.imageSize} × ${test.imageSize} RGB image and a 9-entry caption ` +
    `(shape, size and colour one-hots plus noise); ` +
    (heldNames.length ? `${heldNames.join(', ')} never appear in training. ` : 'no combination is held out. ') +
    `Model: two MLPs (input → 32 → d, ReLU), outputs normalised onto the unit ${d === 2 ? 'circle' : 'sphere'}` +
    (d === 2 ? '' : ', drawn by its two principal axes at the last checkpoint') +
    `; loss: symmetric InfoNCE with in-batch negatives and τ ` +
    (shown.options.temperature === 'learned'
      ? 'learned as log(1/τ) from 0.1'
      : `fixed at ${shown.options.temperature}`) +
    '; Adam, step size 0.01, in the worker. Circles are images, squares captions; a line joins each pair. Drag the ' +
    'checkpoint line on any curve, or use the player. Click a point on the circle, a row of the matrix, or an item ' +
    `of the gallery to retrieve its nearest matches. The matrix holds cosine similarities of a batch of ${BATCH}: ` +
    'training raises the diagonal (each image with its own caption) and lowers the rest, but two objects of the same ' +
    'class have near-identical captions, so their off-diagonal cells stay bright.'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Train a tiny CLIP, then watch the two views align"
      purpose="Two encoders, one for images and one for captions, are trained so that each object's two embeddings meet on the unit circle while the batch's other pairs are pushed apart; then a caption alone classifies images it was never trained to label."
      playback={player}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data: shapes seen as an image and as a caption" columns={4}>
            <NumberField
              label="training pairs"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={100}
              max={5000}
              step={100}
              integer
              ladder={[500, 1500, 3000]}
            />
            <NumberField
              label="held-out shape–colour pairs"
              value={values.heldOut}
              onChange={(v) => set({ heldOut: v })}
              min={0}
              max={6}
              step={1}
              integer
            />
            <NumberField
              label="caption noise sd"
              value={values.captionNoise}
              onChange={(v) => set({ captionNoise: v })}
              min={0}
              max={0.6}
              step={0.05}
            />
            <NumberField
              label="position and rotation jitter"
              value={values.jitter}
              onChange={(v) => set({ jitter: v })}
              min={0}
              max={1}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="2 · encoders and loss" columns={3}>
            <Choice
              label="embedding dimension d"
              value={values.dim}
              options={[2, 3, 8].map((v) => ({ value: v, label: String(v) }))}
              onChange={(v) => set({ dim: v })}
            />
            <NumberField
              label="batch size (B − 1 negatives)"
              value={values.batchSize}
              onChange={(v) => set({ batchSize: v })}
              min={2}
              max={512}
              step={1}
              integer
              ladder={[4, 8, 16, 32, 64, 128]}
            />
            <Select
              label="temperature τ"
              value={values.temperature}
              options={TEMPERATURES.map((v) => ({ value: v, label: v }))}
              onChange={(v) => set({ temperature: v })}
            />
            <NumberField
              label="Adam steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={5000}
              step={10}
              integer
              ladder={[300, 1000, 2000]}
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
          <ControlPanel title="3 · view" columns={3}>
            <Choice
              label="colour points by"
              value={values.colourBy}
              options={(['shape', 'colour', 'size'] as const).map((v) => ({ value: v, label: v }))}
              onChange={(v) => set({ colourBy: v })}
            />
            <Toggle label="lines joining pairs" value={values.pairs} onChange={(v) => set({ pairs: v })} />
            <Toggle label="class captions" value={values.prototypes} onChange={(v) => set({ prototypes: v })} />
          </ControlPanel>
          <TrainRow
            run={run}
            trained={trained !== null}
            stale={stale}
            onTrain={() => setTrained(JSON.parse(JSON.stringify(current)) as Setup)}
            status={status}
          />
          {checkpoints.length > 0 && (
            <div className="w-full">
              <Player controller={player} stamp={(i) => `checkpoint: step ${checkpoints[i]?.step ?? 0}`} />
            </div>
          )}
        </div>
      }
      readouts={[
        { label: 'step', value: cp ? String(cp.step) : '—' },
        { label: 'temperature τ', value: cp ? f3(cp.temperature) : '—' },
        { label: 'test InfoNCE (one batch of 300)', value: cp ? f3(cp.loss) : '—' },
        { label: 'alignment (lower: pairs closer)', value: cp ? f3(cp.alignment) : '—' },
        { label: 'uniformity (lower: more spread)', value: cp ? f3(cp.uniformity) : '—' },
        { label: 'zero-shot, seen classes', value: cp ? pct(cp.zeroShotSeen) : '—' },
        { label: 'zero-shot, held-out (all 24 candidates)', value: cp ? pct(cp.zeroShotHeldOut) : '—' },
        { label: 'zero-shot, held-out (among held-out)', value: cp ? pct(cp.zeroShotHeldOutOnly) : '—' },
        { label: 'retrieval top-1 (same class)', value: cp ? pct(cp.retrievalTop1) : '—' },
      ]}
      caption={caption}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid w-full gap-3 md:grid-cols-2">
          <ResponsiveChart aspect={1.1} build={buildCircle} overlay={<Pick onPick={pickNearest} />} />
          <ResponsiveChart
            aspect={1.1}
            build={buildMatrix}
            overlay={
              <Pick
                onPick={([, y]) => setPick({ view: 'a', i: Math.max(0, Math.min(BATCH - 1, Math.round(y) - 1)) })}
              />
            }
          />
        </div>
        <div className="grid w-full gap-3 md:grid-cols-2">
          <ResponsiveChart aspect={720 / 360} build={buildLoss} overlay={marker} />
          <ResponsiveChart aspect={720 / 360} build={buildTau} overlay={marker} />
          <ResponsiveChart aspect={720 / 360} build={buildAccuracy} overlay={marker} />
          <ResponsiveChart aspect={720 / 360} build={buildAlignment} overlay={marker} />
        </div>
        <Gallery
          pick={pick}
          setPick={setPick}
          matches={matches}
          imageRow={(i) => test.a[i]}
          imageSize={test.imageSize}
          caption={(i) => test.combinationNames[test.combination[i]]}
          zeroShot={zeroShotPick === null ? null : test.combinationNames[zeroShotPick]}
          heldOut={(i) => test.heldOut[i] === 1}
        />
      </div>
    </FigureFrame>
  )
}

/** The batch as a gallery of images and captions; picking one lists its nearest matches in the other view. */
function Gallery({
  pick,
  setPick,
  matches,
  imageRow,
  imageSize,
  caption,
  zeroShot: zeroShotName,
  heldOut,
}: {
  pick: { view: 'a' | 'b'; i: number }
  setPick: (p: { view: 'a' | 'b'; i: number }) => void
  matches: { index: number[]; similarity: number[] } | null
  imageRow: (i: number) => readonly number[]
  imageSize: number
  caption: (i: number) => string
  zeroShot: string | null
  heldOut: (i: number) => boolean
}) {
  const ids = range(BATCH)
  const item = (view: 'a' | 'b', i: number, small = false) =>
    view === 'a' ? (
      <span className={cx('block overflow-hidden rounded-sm border border-border', small ? 'size-8' : 'size-11')}>
        <ShapeImage row={imageRow(i)} size={imageSize} label={`image ${i + 1}: ${caption(i)}`} />
      </span>
    ) : (
      <span className="inline-flex items-center gap-1.5 text-xs">{caption(i)}</span>
    )
  return (
    <div className="flex flex-col gap-3 text-sm">
      <div className="text-xs font-medium text-muted-foreground">
        retrieval in the batch: pick an image or a caption (italic: a held-out class)
      </div>
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="images">
        {ids.map((i) => (
          <button
            key={i}
            type="button"
            aria-pressed={pick.view === 'a' && pick.i === i}
            onClick={() => setPick({ view: 'a', i })}
            className={cx(
              'rounded-md p-0.5',
              pick.view === 'a' && pick.i === i ? 'ring-2 ring-primary' : 'hover:bg-muted',
            )}
            title={caption(i)}
          >
            {item('a', i)}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap gap-1.5" role="group" aria-label="captions">
        {ids.map((i) => (
          <button
            key={i}
            type="button"
            aria-pressed={pick.view === 'b' && pick.i === i}
            onClick={() => setPick({ view: 'b', i })}
            className={cx(
              'rounded-md border px-2 py-1',
              heldOut(i) && 'italic',
              pick.view === 'b' && pick.i === i ? 'border-primary bg-primary/10' : 'border-border hover:bg-muted',
            )}
          >
            {item('b', i)}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-3 rounded-md border border-border p-2">
        <span className="text-xs text-muted-foreground">
          {pick.view === 'a' ? 'image' : 'caption'} {pick.i + 1}
        </span>
        {item(pick.view, pick.i, true)}
        <span className="text-xs text-muted-foreground">→ nearest {pick.view === 'a' ? 'captions' : 'images'}:</span>
        {matches ? (
          matches.index.map((j, r) => (
            <span
              key={j}
              className={cx(
                'inline-flex items-center gap-1.5 rounded px-1 tabular-nums',
                j === pick.i && 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-400',
              )}
              title={j === pick.i ? 'its own pair' : undefined}
            >
              {item(pick.view === 'a' ? 'b' : 'a', j, true)}
              <span className="text-xs">
                {r + 1}. {f3(matches.similarity[r])}
                {j === pick.i ? ' ✓' : ''}
              </span>
            </span>
          ))
        ) : (
          <span className="text-xs text-muted-foreground">press Train</span>
        )}
        {zeroShotName && (
          <span className="text-xs">
            zero-shot class: <b>{zeroShotName}</b>{' '}
            {zeroShotName === caption(pick.i) ? '✓' : `(true: ${caption(pick.i)})`}
          </span>
        )}
      </div>
    </div>
  )
}

// ── The ablation figure ──────────────────────────────────────────────────────────────────────────────────────────────

const ABLATION_BATCHES = [4, 16, 64] as const
const ABLATION_TEMPERATURES: readonly TemperatureSetting[] = [0.02, 0.1, 0.5, 'learned']
const BATCH_SYMBOLS = ['circle', 'rect', 'triangle'] as const
const temperatureName = (t: TemperatureSetting) => (t === 'learned' ? 'τ learned' : `τ = ${t}`)

interface AblationSetup {
  steps: number
  dim: number
}

export function ClipAblation() {
  const t = useTokens()
  const { values, set } = useParams({ steps: 400, dim: 2 })
  const current: AblationSetup = { steps: values.steps, dim: values.dim }
  const [trained, setTrained] = useState<AblationSetup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const run = useWorkerRun<AblationSetup, AblationRun[]>(trained, (s) => ({
    kind: 'ablation',
    seed: 1,
    knobs: { n: 1500 },
    options: { ...s, seed: 1, batchSizes: ABLATION_BATCHES, temperatures: ABLATION_TEMPERATURES },
  }))
  const runs = useMemo(() => run.shown?.result ?? [], [run.shown])
  const total = ABLATION_BATCHES.length * ABLATION_TEMPERATURES.length
  const bIndex = (b: number) => (ABLATION_BATCHES as readonly number[]).indexOf(b)
  const best = runs.length ? runs.reduce((a, b) => (b.zeroShotSeen > a.zeroShotSeen ? b : a)) : null

  const buildTradeoff = useCallback(
    (fig: Figure) =>
      cartesian(
        runs.length
          ? [
              points(
                runs.map((r) => {
                  const k = ABLATION_TEMPERATURES.indexOf(r.temperature)
                  return {
                    name: temperatureName(r.temperature),
                    x: [r.alignment],
                    y: [r.uniformity],
                    colour: slot(t, k),
                    symbol: BATCH_SYMBOLS[bIndex(r.batchSize)],
                    size: 10,
                  }
                }),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'alignment against uniformity',
          x: { label: 'alignment (lower: pairs closer)', limits: { kind: 'auto', includeZero: true } },
          y: { label: 'uniformity (lower: more spread)' },
        },
      ),
    [runs, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        ABLATION_TEMPERATURES.flatMap((temp, k) => {
          const rs = runs.filter((r) => r.temperature === temp)
          return rs.length
            ? [
                lines([
                  {
                    name: temperatureName(temp),
                    x: rs.map((r) => bIndex(r.batchSize)),
                    y: rs.map((r) => r.zeroShotSeen),
                    colour: slot(t, k),
                    markers: true,
                  },
                ]),
              ]
            : []
        }),
        {
          figure: fig,
          title: 'zero-shot accuracy by batch size',
          x: {
            label: 'batch size',
            limits: [-0.3, ABLATION_BATCHES.length - 0.7],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? String(ABLATION_BATCHES[v] ?? '') : ''),
          },
          y: { label: 'zero-shot accuracy, seen classes', limits: [0, 1] },
        },
      ),
    [runs, t],
  )
  const status = !trained
    ? `Not run yet: ${total} runs of ${current.steps} steps each, one after another.`
    : run.error
      ? `failed: ${run.error}`
      : run.running
        ? `${Math.floor(run.done * total)} / ${total} runs…`
        : run.stopped
          ? 'Stopped before the end: press Rerun.'
          : stale
            ? 'Settings changed: press Rerun.'
            : `${runs.length} / ${total} runs`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ablation: batch size and temperature trade alignment against uniformity"
      purpose="More negatives per batch spread the embeddings out (uniformity falls at every temperature) and lift zero-shot accuracy; a very low temperature keeps pairs tightest but spreads them least."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · runs" columns={2}>
            <NumberField
              label="Adam steps per run"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={20}
              max={3000}
              step={10}
              integer
              ladder={[200, 400, 1000]}
            />
            <Choice
              label="embedding dimension d"
              value={values.dim}
              options={[2, 8].map((v) => ({ value: v, label: String(v) }))}
              onChange={(v) => set({ dim: v })}
            />
          </ControlPanel>
          <TrainRow
            run={run}
            trained={trained !== null}
            stale={stale}
            onTrain={() => setTrained({ ...current })}
            status={status}
            label="Rerun"
          />
        </div>
      }
      readouts={[
        { label: 'runs', value: `${runs.length} / ${total}` },
        {
          label: 'best zero-shot (seen)',
          value: best
            ? `${pct(best.zeroShotSeen)} at B = ${best.batchSize}, ${temperatureName(best.temperature)}`
            : '—',
        },
      ]}
      caption={
        'Each point is one tiny CLIP trained from the same initialisation on the same 1500 pairs (in the worker; the ' +
        'charts fill when the last run ends), scored on 300 test pairs by Wang & Isola’s alignment E‖zᵃ − zᵇ‖² and ' +
        'uniformity log E exp(−2‖z − z′‖²) (omai-engine alignment and uniformity). Colour is the temperature, marker ' +
        'the batch size (circle 4, square 16, triangle 64). The best corner is the bottom left: pairs together, ' +
        'everything else spread out.'
      }
    >
      <div className="grid w-full gap-3 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildTradeoff} />
        <ResponsiveChart aspect={1.2} build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}
