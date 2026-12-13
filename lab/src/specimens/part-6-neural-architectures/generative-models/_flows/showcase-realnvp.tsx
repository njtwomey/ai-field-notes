/**
 * RealNVP trained in the page's worker (`realnvp-run.ts`, composed from omai-engine's coupling blocks and
 * optimisers): the model density, samples, and the data pushed through each coupling layer towards the Gaussian
 * base, played over checkpoints.
 */
import { useCallback, useEffect, useState } from 'react'
import { cartesian, heatmap, lines, points, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import type { FlowData, RealNvpInput, RealNvpRun } from './realnvp-run'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8]
const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

const DATASETS: readonly { value: FlowData; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'ring', label: '8 Gaussians on a ring' },
  { value: 'pinwheel', label: 'pinwheel' },
  { value: 'spirals', label: 'two spirals' },
]
const WIDTHS: readonly { value: number; label: string }[] = [16, 32, 64].map((w) => ({ value: w, label: String(w) }))

const createWorker = () => new Worker(new URL('./flows.worker.ts', import.meta.url), { type: 'module' })

const columns = (a: ArrayLike<number>, n = a.length / 2) => ({
  x: Array.from({ length: n }, (_, i) => a[2 * i]),
  y: Array.from({ length: n }, (_, i) => a[2 * i + 1]),
})
const rows = (v: readonly number[], g: number) => Array.from({ length: g }, (_, i) => v.slice(i * g, (i + 1) * g))

/** A placeholder layer so an empty panel keeps its axes. */
const blank = (t: Tok, b: number): Layer => lines([{ x: [-b, b], y: [0, 0], colour: t.grid, width: 0.5 }])

export function RealNvpShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    data: 'moons' as FlowData,
    layers: 6,
    width: 32,
    steps: 1500,
    rate: 1e-3,
    seed: 1,
  })
  const settings: RealNvpInput = { ...values }
  const trained = useWorkerRun<RealNvpInput, RealNvpRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shots = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, shots.length), { fps: 4 })
  const { pause, seek } = playback
  // A new run opens at its first checkpoint.
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }
  // The layer shown is bounded by the trained model (by the setup before training); null shows the last layer.
  const [layerPick, setLayerPick] = useState<number | null>(null)
  const layers = shot ? shot.layers.length - 1 : values.layers
  const layer = Math.min(layerPick ?? layers, layers)
  const box = run?.box ?? 3
  const scaleMax = (() => {
    const lastShot = shots[shots.length - 1]
    return lastShot ? Math.max(1e-9, ...lastShot.density) : 1
  })()
  const at = run && shot ? run.nll.step.findIndex((s) => s >= shot.step) : -1

  const buildDensity = useCallback(
    (fig: Figure) => {
      const g = run?.gridX.length ?? 0
      return cartesian(
        shot && run && g
          ? [
              heatmap(rows(shot.density, g), {
                x: run.gridX,
                y: run.gridX,
                ramp: 'blues',
                range: [0, scaleMax],
                label: 'p(x)',
                opacity: 0.85,
              }),
              points([
                { name: 'samples', ...columns(shot.samples), colour: t.tab1, size: 2, opacity: 0.6, outline: false },
              ]),
            ]
          : [blank(t, box)],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: run ? 'model density and samples' : 'press Train to start',
          x: { label: 'x₁', limits: [-box, box] },
          y: { label: 'x₂', limits: [-box, box] },
        },
      )
    },
    [run, shot, scaleMax, box, t],
  )
  const buildPushed = useCallback(
    (fig: Figure) => {
      const layerData = shot?.layers[layer]
      const sets: PointSet[] = []
      if (layerData && run) {
        const groups = Array.from(new Set(run.layerLabels)).sort((p, q) => p - q)
        for (const c of groups) {
          const idx = run.layerLabels.flatMap((l, i) => (l === c ? [i] : []))
          sets.push({
            name: `class ${c}`,
            x: idx.map((i) => layerData[2 * i]),
            y: idx.map((i) => layerData[2 * i + 1]),
            colour: tab(t, c),
            size: 4,
            outline: false,
          })
        }
      }
      return cartesian(sets.length > 0 ? [points(sets)] : [blank(t, 4)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        title: `data after ${layer} coupling layer${layer === 1 ? '' : 's'}`,
        x: { label: 'coordinate 1', limits: [-4, 4] },
        y: { label: 'coordinate 2', limits: [-4, 4] },
      })
    },
    [run, shot, layer, t],
  )
  const buildNll = useCallback(
    (fig: Figure) =>
      cartesian(
        run
          ? [
              lines([
                ...(Number.isFinite(run.trueNll)
                  ? [
                      {
                        name: 'true density',
                        x: [0, run.steps],
                        y: [run.trueNll, run.trueNll],
                        colour: t.fg,
                        dash: 'dashed' as const,
                      },
                    ]
                  : []),
                { name: 'flow', x: run.nll.step, y: run.nll.value, colour: t.tab0 },
              ]),
            ]
          : [lines([{ x: [0, values.steps], y: [0, 0], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: 'negative log-likelihood',
          x: { label: 'Adam step', limits: [0, run?.steps ?? values.steps] },
          y: { label: 'negative log-likelihood per point' },
        },
      ),
    [run, values.steps, t],
  )
  const status = trained.running
    ? `${Math.round(trained.progress * values.steps)} / ${values.steps} steps`
    : run
      ? `${run.steps} steps trained`
      : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RealNVP: a coupling flow on 2-d data"
      purpose="A normalising flow is an invertible map from data to a Gaussian whose log-Jacobian is cheap: each affine coupling layer rescales and shifts one coordinate by a network of the other, so the density of a point is the Gaussian density of its image times the product of the scales, and samples are Gaussian draws mapped back."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and flow" columns={3}>
            <Select label="data" value={values.data} options={DATASETS} onChange={(v) => set({ data: v })} />
            <NumberField
              label="coupling layers"
              value={values.layers}
              onChange={(v) => set({ layers: v })}
              min={1}
              max={16}
              step={1}
              integer
              ladder={[2, 4, 6, 8]}
            />
            <Choice
              label="conditioner width (2 layers)"
              value={values.width}
              options={WIDTHS}
              onChange={(v) => set({ width: v })}
            />
          </ControlPanel>
          <ControlPanel title="2 · training run" columns={3}>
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
            <NumberField
              label="step size"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={1e-5}
              max={0.1}
              step={1e-5}
              log
              ladder={[3e-4, 1e-3, 3e-3]}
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
          <ControlPanel title="3 · show" columns={2}>
            <NumberField
              label="layer shown (0 = data, last = base)"
              value={layer}
              onChange={(v) => setLayerPick(Math.round(v) >= layers ? null : Math.round(v))}
              min={0}
              max={layers}
              step={1}
              integer
            />
          </ControlPanel>
          <Player
            controller={playback}
            stamp={(i) => `checkpoint: step ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'NLL', value: run && at >= 0 ? fmt(run.nll.value[at] ?? Number.NaN) : '—' },
        { label: "true density's NLL", value: run ? fmt(run.trueNll) : '—' },
        { label: 'layer shown', value: shot ? `${layer} of ${layers}` : '—' },
      ]}
      caption="A RealNVP flow composed from omai-engine's nn blocks: alternating affine coupling layers (blocks.AffineCoupling, log-scales bounded by tanh), each conditioner a ReLU MLP with its output layer zeroed, so training starts from the identity map and the standard normal density; Adam on minibatches of 128, gradients clipped to norm 50, in the page's worker. Left: the model density p(x) on one colour scale for the run (the final model's maximum), with samples from fixed Gaussian draws. Middle: 500 data points after the chosen number of layers, coloured by mode; after the last they should look like N(0, I). Right: the negative log-likelihood of those points over training, with the true density's for reference where it is known (the ring; the flow cannot go much below it). Play the checkpoints or drag the step marker."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1} build={buildDensity} />
        <ResponsiveChart aspect={1} build={buildPushed} />
        <ResponsiveChart
          aspect={1}
          build={buildNll}
          overlay={
            shot && run ? (
              <DraggableLine
                axis="x"
                value={shot.step}
                onChange={pickStep}
                min={0}
                max={run.steps}
                label={`step ${shot.step}`}
              />
            ) : undefined
          }
        />
      </div>
    </FigureFrame>
  )
}
