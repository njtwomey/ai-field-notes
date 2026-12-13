/**
 * Showcase: Bishop's inverse problem. A squared-error MLP and a mixture density network with K components, trained side
 * by side in the page's worker (`mdn-run.ts`, composed from omai-engine's `mlp`, `mixtureDensityNll` and its
 * optimisers) on t ~ U(0, 1) observed through x = t + 0.3 sin(2πt) + ε. The densities, modes and means drawn come from
 * the networks at a checkpoint and from the problem's truth (its branches by Brent's method, p(t | x) by quadrature).
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points, referenceLines, rug, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { colourScale, sequentialRamp } from 'omai-render/theme'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { TrainingCurves } from './curves'
import {
  bishopForward,
  bishopPosterior,
  bishopSolutions,
  gridLogDensity,
  mdnData,
  meanAt,
  mixtureAt,
  mixtureMean,
  mixtureModes,
  rowLogDensity,
  type MdnRun,
  type MdnRunInput,
} from './mdn-run'
import { createWorker, f3, methodOf, OPTIMISERS, SLOT, useCheckpoint, useNetworks, type Optimiser } from './shared'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]

const DATA_SEED = 1
const N = 400
const X_RANGE: [number, number] = [-0.15, 1.15]
const T_RANGE: [number, number] = [-0.1, 1.1]
const G = 111
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
const XS = grid(...X_RANGE, G)
const TS = grid(...T_RANGE, G)
const XS_ROWS = XS.map((x) => [x])
const TS_ROWS = TS.map((t) => [t])
const NOISES: readonly { value: number; label: string }[] = [0.02, 0.05, 0.1].map((v) => ({
  value: v,
  label: String(v),
}))
/** Weight bins of the component means: each bin one marker colour on the blues ramp. */
const WEIGHT_BINS = [0.03, 0.2, 0.4, 0.6, 0.8, 1.0001]

export function InverseShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    noise: 0.05,
    components: 3,
    width: 20,
    optimiser: 'adam' as Optimiser,
    stepSize: 0.01,
    memory: 10,
    steps: 2000,
    seed: 1,
  })
  const settings: MdnRunInput = {
    data: { problem: 'bishop', n: N, noise: values.noise, seed: DATA_SEED },
    components: values.components,
    hidden: [values.width],
    method: methodOf(values.optimiser, values.stepSize, values.memory),
    steps: values.steps,
    seed: values.seed,
  }
  const trained = useWorkerRun<MdnRunInput, MdnRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings
  const nets = useNetworks(run)
  const { shot, playback, pickStep, stamp } = useCheckpoint(run)

  // The data of the run shown (the same draw as in the worker), and its truth.
  const noise = shown.data.noise
  const data = useMemo(() => mdnData({ problem: 'bishop', n: N, noise, seed: DATA_SEED }), [noise])
  const dataPoints = useMemo(() => ({ x: data.x.map((r) => r[0] ?? 0), t: data.y.map((r) => r[0] ?? 0) }), [data])
  const branches = useMemo(() => {
    const ts = grid(0, 1, 301)
    return { x: ts.map(bishopForward), t: ts }
  }, [])
  const trueMean = useMemo(() => XS.map((x) => bishopPosterior(x, noise, []).mean), [noise])

  // The probe: a draggable x.
  const [probe, setProbe] = useState(0.5)
  const x0 = Math.min(X_RANGE[1], Math.max(X_RANGE[0], probe))

  // Both networks on the grid of x at the checkpoint.
  const fit = useMemo(() => {
    if (!nets || !shot || !run) return null
    const mix = mixtureAt(nets, shot.mixture, XS_ROWS, run)
    // p(t | x) per column, scaled by the column's maximum so every x shows its shape; rows are t (row 0 at the bottom).
    const lp = gridLogDensity(mix, TS_ROWS)
    const top = XS.map((_, j) => Math.max(...lp.map((r) => r[j] ?? -Infinity)))
    const z = lp.map((r) => r.map((v, j) => Math.exp(v - (top[j] ?? 0))))
    const means: { x: number; t: number; w: number }[] = []
    // Every third x, so each mark's fill (its weight) shows.
    for (let j = 0; j < G; j += 3)
      (mix.weights[j] ?? []).forEach((w, k) => {
        if (w >= WEIGHT_BINS[0]!) means.push({ x: XS[j] ?? 0, t: mix.means[j]?.[k]?.[0] ?? 0, w })
      })
    return {
      z,
      means,
      mdnMean: mixtureMean(mix).map((r) => r[0] ?? 0),
      netMean: meanAt(nets, shot.mean, XS_ROWS, run).map((r) => r[0] ?? 0),
    }
  }, [nets, shot, run])

  // The slice at the probe.
  const slice = useMemo(() => {
    const truthDensity = bishopPosterior(x0, noise, TS).density
    const solutions = bishopSolutions(x0)
    if (!nets || !shot || !run) return { truthDensity, solutions, mdn: null, modes: [], net: Number.NaN }
    const mix = mixtureAt(nets, shot.mixture, [[x0]], run)
    const row = { weights: mix.weights[0] ?? [], means: mix.means[0] ?? [], scales: mix.scales[0] ?? [] }
    const all = mixtureModes(row)
    // Modes holding a visible share of the peak; a very narrow spurious bump is dropped.
    const modes = all.filter((m) => m.density > 0.05 * (all[0]?.density ?? 0))
    return {
      truthDensity,
      solutions,
      mdn: rowLogDensity(row, TS_ROWS).map(Math.exp),
      modes,
      net: meanAt(nets, shot.mean, [[x0]], run)[0]?.[0] ?? Number.NaN,
    }
  }, [nets, shot, run, noise, x0])

  const weightColour = useMemo(() => colourScale(sequentialRamp('blues'), [0, 1]), [])
  const title = !run ? (trained.running ? 'training…' : 'press Train to start') : undefined
  const dataLayer = useMemo(
    () =>
      points([
        { name: 'data', x: dataPoints.x, y: dataPoints.t, colour: t.muted, size: 3, opacity: 0.5, outline: false },
      ]),
    [dataPoints, t],
  )

  const buildMean = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        dataLayer,
        lines([
          { name: 'true branches', x: branches.x, y: branches.t, colour: t.fg, width: 1 },
          { name: 'true E[t | x]', x: XS, y: trueMean, colour: t.fg, width: 1, dash: 'dashed' },
          ...(fit ? [{ name: 'squared-error network', x: XS, y: fit.netMean, colour: tab(t, SLOT.mean) }] : []),
        ]),
      ]
      return cartesian(layers, {
        figure: fig,
        legend: false,
        title: title ?? 'squared error: the conditional mean',
        x: { label: 'x (input)', limits: X_RANGE },
        y: { label: 't (target)', limits: T_RANGE },
      })
    },
    [dataLayer, branches, trueMean, fit, title, t],
  )

  const buildDensity = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (fit)
        layers.push(
          heatmap(fit.z, { x: XS, y: TS, ramp: 'blues', range: [0, 1], label: 'p(t | x) / max', opacity: 0.55 }),
        )
      layers.push(dataLayer)
      if (fit) {
        const sets: PointSet[] = []
        for (let b = 0; b + 1 < WEIGHT_BINS.length; b++) {
          const lo = WEIGHT_BINS[b] ?? 0
          const hi = WEIGHT_BINS[b + 1] ?? 1
          const inBin = fit.means.filter((m) => m.w >= lo && m.w < hi)
          if (inBin.length === 0) continue
          sets.push({
            name: `component means, weight ${f3(lo)}–${f3(Math.min(1, hi))}`,
            x: inBin.map((m) => m.x),
            y: inBin.map((m) => m.t),
            colour: weightColour((lo + Math.min(1, hi)) / 2),
            size: 6,
          })
        }
        if (sets.length > 0) layers.push(points(sets))
        layers.push(lines([{ name: 'MDN mean', x: XS, y: fit.mdnMean, colour: tab(t, SLOT.mdn), dash: 'dashed' }]))
      }
      return cartesian(layers, {
        figure: fig,
        legend: false,
        title: title ?? `MDN p(t | x), K = ${shown.components}`,
        x: { label: 'x (input)', limits: X_RANGE },
        y: { label: 't (target)', limits: T_RANGE },
      })
    },
    [fit, dataLayer, weightColour, title, shown.components, t],
  )

  const buildSlice = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([
          { name: 'true p(t | x)', x: TS, y: slice.truthDensity, colour: t.fg, width: 1, dash: 'dashed' },
          ...(slice.mdn ? [{ name: 'MDN p(t | x)', x: TS, y: slice.mdn, colour: tab(t, SLOT.mdn) }] : []),
        ]),
        rug(slice.solutions, { name: 'true branches', colour: t.fg, length: 12 }),
      ]
      if (slice.modes.length > 0)
        layers.push(
          points([
            {
              name: 'MDN modes',
              x: slice.modes.map((m) => m.value[0] ?? 0),
              y: slice.modes.map((m) => m.density),
              colour: tab(t, SLOT.mdn),
              size: 7,
            },
          ]),
        )
      if (Number.isFinite(slice.net))
        layers.push(
          referenceLines({ x: [{ value: slice.net, label: 'squared error' }] }, { colour: tab(t, SLOT.mean) }),
        )
      return cartesian(layers, {
        figure: fig,
        legend: false,
        title: `the slice at x = ${x0.toFixed(2)}`,
        x: { label: 't', limits: T_RANGE },
        y: { label: `p(t | x = ${x0.toFixed(2)})` },
      })
    },
    [slice, x0, t],
  )

  const probeLine = (
    <DraggableLine
      axis="x"
      value={x0}
      onChange={setProbe}
      min={X_RANGE[0]}
      max={X_RANGE[1]}
      step={0.005}
      label={`x = ${x0.toFixed(2)}`}
    />
  )
  const h = run?.history
  const hi = h && shot ? h.step.indexOf(shot.step) : -1
  const status = trained.running
    ? `${Math.round(trained.progress * shown.steps)} / ${shown.steps} steps`
    : run
      ? `${run.steps} steps trained`
      : ''

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bishop's inverse problem: the conditional mean against a mixture density network"
      purpose="Predict t from x where x = t + 0.3 sin 2πt + ε: in the fold three values of t share one x. The squared error fits the conditional mean, which cuts through the gaps; a mixture density network fits p(t | x) itself."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={1}>
            <Select label="noise σ on x" value={values.noise} options={NOISES} onChange={(v) => set({ noise: v })} />
          </ControlPanel>
          <ControlPanel title="2 · networks (same body)" columns={2}>
            <NumberField
              label="MDN components K"
              value={values.components}
              onChange={(v) => set({ components: v })}
              min={1}
              max={10}
              step={1}
              integer
              ladder={[1, 2, 3, 5, 8]}
            />
            <NumberField
              label="hidden width (one tanh layer)"
              value={values.width}
              onChange={(v) => set({ width: v })}
              min={2}
              max={64}
              step={1}
              integer
              ladder={[5, 10, 20, 40]}
            />
          </ControlPanel>
          <ControlPanel title="3 · optimiser (full batch)" columns={2}>
            <Select
              label="optimiser"
              value={values.optimiser}
              options={OPTIMISERS}
              onChange={(v) => set({ optimiser: v })}
            />
            {values.optimiser === 'adam' ? (
              <NumberField
                label="step size"
                value={values.stepSize}
                onChange={(v) => set({ stepSize: v })}
                min={1e-5}
                max={1}
                step={1e-5}
                log
                ladder={[0.003, 0.01, 0.03]}
              />
            ) : (
              <NumberField
                label="memory (curvature pairs)"
                value={values.memory}
                onChange={(v) => set({ memory: v })}
                min={1}
                max={50}
                step={1}
                integer
                ladder={[5, 10, 20]}
              />
            )}
          </ControlPanel>
          <ControlPanel title="4 · run" columns={2}>
            <NumberField
              label="steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={20000}
              step={1}
              integer
              ladder={[1000, 2000, 3000]}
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
          <TrainBar run={trained} status={status} />
          <Player controller={playback} stamp={stamp} />
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'MDN NLL', value: h && hi >= 0 ? f3(h.nll[hi]) : '—' },
        { label: 'squared-error NLL', value: h && hi >= 0 ? f3(h.meanNll[hi]) : '—' },
        { label: 'probe x', value: f3(x0) },
        { label: 'true branches', value: slice.solutions.map(f3).join(', ') || 'none' },
        { label: 'MDN modes', value: slice.modes.map((m) => f3(m.value[0])).join(', ') || '—' },
        { label: 'squared-error t̂', value: f3(slice.net) },
      ]}
      caption={`The run in the page's worker (composed from omai-engine): ${N} points (noise σ ${noise}), two MLPs with one tanh layer of ${shown.hidden[0]} units trained by the chosen full-batch optimiser (Adam with gradients clipped to norm 10, or L-BFGS) from the same seed, one on the squared error (blue) and one on the mixture negative log-likelihood mixtureDensityNll with K = ${shown.components} Gaussians (π by softmax, σ by exp plus a floor of 0.001), inputs standardised. Left: the data, the true branches of the inverse (ink) and its conditional mean E[t | x] (dashed), with the squared-error network, which follows the mean through the gaps between branches. Middle: the MDN's p(t | x), each column scaled to its maximum, with each component's mean drawn where its weight is above 3%, coloured by its weight (pale: switched off, dark: carrying the column), and the MDN's own mean (dashed). Right: the slice at the probe, the MDN's density with its modes (found by L-BFGS from each component mean) against the true p(t | x) (dashed) and the true branches (ticks); the squared-error prediction is the vertical line. Drag the probe x on the left or middle chart; play the checkpoints from step 0, or drag the step marker on either curve.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1.1} build={buildMean} overlay={probeLine} />
        <ResponsiveChart aspect={1.1} build={buildDensity} overlay={probeLine} />
        <ResponsiveChart aspect={1.1} build={buildSlice} />
      </div>
      <TrainingCurves run={run} step={shot?.step} onStep={pickStep} steps={shown.steps} />
    </FigureFrame>
  )
}
