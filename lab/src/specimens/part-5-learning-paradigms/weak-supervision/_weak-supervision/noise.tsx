/**
 * Showcase: testing for class-conditional label noise from anchor points (Poyiadzi, Yang, Twomey and
 * Santos-Rodriguez 2022; Yang et al. 2024, the local maximum-likelihood version). omai-engine has no noise test: the
 * data, anchors, test, power and simulation are composed from engine calls in `./noise-test` (the simulation runs in
 * `./noise.worker`); the lab draws them.
 */
import { useCallback, useMemo, useState } from 'react'
import { normal as normalLaw } from 'omai-engine/dists'
import { tensor, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useHeldRange } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import {
  layoutAnchors,
  noiseTest,
  noiseTestPower,
  noisySample,
  SIMULATION_KS,
  type NoiseLayout,
  type NoiseSimulation,
  type NoiseSimulationInput,
  type NoiseTestModel,
} from './noise-test'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatValue(Number(v.toPrecision(3))) : '—'
const LAYOUTS: { value: NoiseLayout; label: string }[] = [
  { value: 'gaussians', label: 'two Gaussians (2022 paper)' },
  { value: 'xor', label: 'symmetric XOR (2024 paper)' },
  { value: 'asymmetric-xor', label: 'asymmetric XOR (2024 paper)' },
]
const MODELS: { value: NoiseTestModel; label: string }[] = [
  { value: 'parametric', label: 'parametric: logistic MLE' },
  { value: 'local', label: 'local likelihood (2024)' },
]
const RATES = Array.from({ length: 21 }, (_, i) => (0.4 * i) / 20)
const density = (mean: number, sd: number, xs: readonly number[]) =>
  Array.from(toFlat(normalLaw(mean, sd).prob(tensor([...xs]))))
const rate = (v: number) => Math.round(Math.min(0.4, Math.max(0, v)) * 100) / 100

export function NoiseTestFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    layout: 'gaussians' as NoiseLayout,
    n: 1000,
    seed: 1,
    alpha: 0,
    beta: 0.1,
    model: 'parametric' as NoiseTestModel,
    bandwidth: 1,
    k: 4,
    delta: 0,
  })
  const { layout, n, seed, alpha, beta, model, bandwidth, k, delta } = values
  const data = useMemo(
    () => noisySample(seed, `lab-noise-${layout}`, { n, layout, alpha, beta }),
    [layout, n, seed, alpha, beta],
  )
  const anchors = useMemo(
    () => layoutAnchors(seed, `lab-noise-anchors-${layout}`, layout, k, delta),
    [layout, seed, k, delta],
  )
  const result = useMemo(
    () => noiseTest(data.x, data.y, anchors, { model, bandwidth }),
    [data, anchors, model, bandwidth],
  )
  const v = result.variance
  // The analytic power over the α–β plane, at this dataset's v.
  const power = useMemo(
    () => RATES.map((b) => RATES.map((a) => (a + b < 1 ? noiseTestPower({ variance: v, alpha: a, beta: b }) : NaN))),
    [v],
  )
  const sd = Math.sqrt(v)
  const etaAlt = (1 - alpha + beta) / 2
  const sdAlt = 4 * etaAlt * (1 - etaAlt) * sd
  const lo = Math.min(0.5 - 5 * sd, etaAlt - 5 * sdAlt)
  const hi = Math.max(0.5 + 5 * sd, etaAlt + 5 * sdAlt)
  const flippedCount = data.flipped.filter(Boolean).length
  const fit = useMemo(() => {
    const all = data.x.flat()
    return [Math.min(...all), Math.max(...all)] as const
  }, [data])
  const box = useHeldRange(fit, layout)
  const scatter = useCallback(
    (fig: Figure) => {
      const of = (keep: (i: number) => boolean) => {
        const ids = data.x.flatMap((_, i) => (keep(i) ? [i] : []))
        return { x: ids.map((i) => data.x[i]?.[0] ?? NaN), y: ids.map((i) => data.x[i]?.[1] ?? NaN) }
      }
      const flipped = of((i) => data.flipped[i] === true)
      return cartesian(
        [
          ...(flipped.x.length > 0
            ? [points([{ name: 'flipped', ...flipped, colour: t.tab3, symbol: 'emptyCircle', size: 9 }])]
            : []),
          points([
            { name: 'noisy label 0', ...of((i) => data.y[i] === 0), colour: t.tab0, size: 4 },
            { name: 'noisy label 1', ...of((i) => data.y[i] === 1), colour: t.tab1, size: 4 },
          ]),
          points([
            {
              name: 'anchors',
              x: anchors.map((a) => a[0] ?? NaN),
              y: anchors.map((a) => a[1] ?? NaN),
              colour: t.fg,
              size: 11,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: box }, y: { label: 'x₂', limits: box } },
      )
    },
    [data, anchors, box, t],
  )
  const powerChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(power, { x: [0, 0.4], y: [0, 0.4], ramp: 'blues', range: [0, 1], label: 'power' }),
          lines([{ name: 'H₀: α = β', x: [0, 0.4], y: [0, 0.4], colour: t.fg, dash: 'dashed', width: 1 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: 'power over the noise rates',
          x: { label: 'α', limits: [0, 0.4] },
          y: { label: 'β', limits: [0, 0.4] },
        },
      ),
    [power, t],
  )
  const lawChart = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: 201 }, (_, i) => lo + ((hi - lo) * i) / 200)
      const nullD = density(0.5, sd, xs)
      const z = 1.959963984540054
      const tail = nullD.map((d, i) => (Math.abs((xs[i] ?? 0) - 0.5) > z * sd ? d : NaN))
      const top = Math.max(...nullD)
      return cartesian(
        [
          lines([{ name: 'rejection region (5%)', x: xs, y: tail, colour: t.tab3, area: true, width: 0 }]),
          lines([
            { name: 'H₀: N(½, v)', x: xs, y: nullD, colour: t.tab0 },
            { name: 'under these α, β', x: xs, y: density(etaAlt, sdAlt, xs), colour: t.tab1, dash: 'dashed' },
            { name: 'observed η̄', x: [result.meanEstimate, result.meanEstimate], y: [0, top], colour: t.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'η̄ against its null law',
          x: { label: 'η̄, the mean noisy posterior at the anchors', limits: [lo, hi] },
          y: { label: 'density', limits: { kind: 'auto', includeZero: true } },
        },
      )
    },
    [lo, hi, sd, etaAlt, sdAlt, result, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Is the label noise class-conditional? A z-test at the anchor points"
      purpose="At an anchor point the clean posterior is ½, so the noisy posterior is (1 − α + β)/2: exactly ½ under uniform noise, off ½ when the classes are flipped at different rates. The test asks whether the fitted posterior averages ½ over the anchors."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <Select label="classes" value={layout} options={LAYOUTS} onChange={(l) => set({ layout: l })} />
            <NumberField
              label="training points N"
              value={n}
              onChange={(x) => set({ n: x })}
              min={50}
              max={5000}
              integer
              ladder={[500, 1000, 2000]}
            />
            <NumberField label="seed" value={seed} onChange={(x) => set({ seed: x })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · noise rates (or drag the point in the α–β plane)" columns={2}>
            <NumberField
              label="α = P(ỹ = 0 | y = 1)"
              value={alpha}
              onChange={(x) => set({ alpha: x })}
              min={0}
              max={0.4}
              step={0.01}
              ladder={[0, 0.05, 0.1, 0.2]}
            />
            <NumberField
              label="β = P(ỹ = 1 | y = 0)"
              value={beta}
              onChange={(x) => set({ beta: x })}
              min={0}
              max={0.4}
              step={0.01}
              ladder={[0, 0.05, 0.1, 0.2]}
            />
          </ControlPanel>
          <ControlPanel title="3 · test" columns={4}>
            <Select label="model" value={model} options={MODELS} onChange={(m) => set({ model: m })} />
            {model === 'local' && (
              <NumberField
                label="bandwidth h"
                value={bandwidth}
                onChange={(x) => set({ bandwidth: x })}
                min={0.05}
                max={10}
                log
                ladder={[0.5, 1, 2]}
              />
            )}
            <NumberField
              label="anchors k"
              value={k}
              onChange={(x) => set({ k: x })}
              min={1}
              max={64}
              integer
              ladder={[1, 2, 4, 8, 16]}
            />
            <NumberField
              label="anchor relaxation δ"
              value={delta}
              onChange={(x) => set({ delta: x })}
              min={0}
              max={0.49}
              step={0.01}
              ladder={[0, 0.05, 0.1]}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'η̄', value: f3(result.meanEstimate) },
        { label: '√v under H₀', value: f3(sd) },
        { label: 'z', value: f3(result.statistic) },
        { label: 'p-value', value: f3(result.pValue) },
        { label: 'at 5%', value: result.pValue < 0.05 ? 'reject uniform noise' : 'retain uniform noise' },
        { label: '(1 − α + β)/2', value: f3(etaAlt) },
        { label: 'labels flipped', value: `${flippedCount} of ${n}` },
        { label: 'power at (α, β), level 5%', value: f3(noiseTestPower({ variance: v, alpha, beta })) },
      ]}
      caption={`${n} points of the ${layout} layout with labels flipped at α = ${alpha} for class 1 and β = ${beta} for class 0, and k = ${k} anchors (${delta > 0 ? `relaxed to |η − ½| ≤ ${delta}` : 'strict, η = ½'}). The test fits ${model === 'parametric' ? 'a logistic regression by maximum likelihood (Poyiadzi et al. 2022)' : `a local likelihood logistic regression at each anchor, bandwidth ${bandwidth} (Yang et al. 2024)`} to the noisy labels by omai-engine's Newton method and compares η̄ with N(½, v). Left: colour is the noisy label, rings the flipped points, ink marks the anchors. Middle: the analytic power (Eq. 11) over the noise rates at this v; the diagonal α = β is the null; drag the point to set α and β. Right: the null law of η̄ with the 5% rejection region shaded, the law under these noise rates (dashed) and the observed η̄ (ink).`}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr_3fr]">
        <ResponsiveChart square build={scatter} />
        <ResponsiveChart
          square
          build={powerChart}
          overlay={
            <DraggablePoints
              points={[[alpha, beta]]}
              labels={[`(${alpha}, ${beta})`]}
              colour={t.fg}
              constrain={inBox([0, 0.4], [0, 0.4])}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ alpha: rate(p[0]), beta: rate(p[1]) })
              }}
            />
          }
        />
        <ResponsiveChart square build={lawChart} />
      </div>
    </FigureFrame>
  )
}

export function NoiseSimulationFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    layout: 'gaussians' as NoiseLayout,
    n: 500,
    repeats: 40,
    seed: 1,
    tau: 0.1,
    alpha: 0,
    beta: 0.1,
    model: 'parametric' as NoiseTestModel,
    bandwidth: 1,
    delta: 0,
  })
  const settings: NoiseSimulationInput = values
  // The simulation runs only on a press of the run button: hundreds of fits take seconds (minutes for the local model).
  const [requested, setRequested] = useState<NoiseSimulationInput | null>(null)
  const stages = useMemo(
    () =>
      requested === null
        ? []
        : [
            workerStage<unknown, NoiseSimulation>({
              name: 'simulating',
              createWorker: () => new Worker(new URL('./noise.worker.ts', import.meta.url), { type: 'module' }),
              input: () => requested,
            }),
          ],
    [requested],
  )
  const job = useJob<NoiseSimulation>({ stages, inputs: [requested], active: requested !== null })
  const [shown, setShown] = useState<NoiseSimulation | null>(null)
  if (job.phase === 'done' && job.result !== undefined && job.result !== shown) setShown(job.result)
  const running = job.phase === 'running'
  const stale = shown !== null && JSON.stringify(shown.input) !== JSON.stringify(settings)
  const nullRates = SIMULATION_KS.map((_, i) => shown?.rejected05[2 * i] ?? NaN)
  const altRates = SIMULATION_KS.map((_, i) => shown?.rejected05[2 * i + 1] ?? NaN)
  const rates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'size (uniform noise)', x: [...SIMULATION_KS], y: nullRates, colour: t.tab2, markers: true },
            { name: 'power (class-conditional)', x: [...SIMULATION_KS], y: altRates, colour: t.tab1, markers: true },
            { name: 'level 5%', x: [0.8, 20], y: [0.05, 0.05], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: shown === null ? 'press “run the simulation”' : undefined,
          x: { label: 'anchors k', limits: [0.8, 20], scale: 'log' },
          y: { label: 'share of datasets rejected at 5%', limits: [0, 1.02] },
        },
      ),
    [nullRates, altRates, shown, t],
  )
  const pChart = useCallback(
    (fig: Figure) => {
      const nullP = shown ? SIMULATION_KS.flatMap((_, i) => shown.pValues[2 * i] ?? []) : []
      return cartesian(
        nullP.length > 0
          ? [histogram(nullP, { bins: 10, range: [0, 1], colour: t.tab2, name: 'null p-values' })]
          : [lines([{ x: [0, 1], y: [NaN, NaN] }])],
        {
          figure: fig,
          x: { label: 'p-value under uniform noise (all k)', limits: [0, 1] },
          y: { label: 'datasets', limits: { kind: 'auto', includeZero: true } },
        },
      )
    },
    [shown, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Size and power by simulation"
      purpose="Under uniform noise the test should reject 5% of datasets at the 5% level (its p-values uniform); under class-conditional noise it should reject more often, and more anchors should make it reject more often still."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select label="classes" value={values.layout} options={LAYOUTS} onChange={(l) => set({ layout: l })} />
            <NumberField
              label="training points N"
              value={values.n}
              onChange={(x) => set({ n: x })}
              min={50}
              max={5000}
              integer
              ladder={[500, 1000, 2000]}
            />
            <NumberField
              label="datasets per cell"
              value={values.repeats}
              onChange={(x) => set({ repeats: x })}
              min={5}
              max={500}
              integer
              ladder={[40, 100, 500]}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={9999}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · noise" columns={3}>
            <NumberField
              label="uniform τ (null)"
              value={values.tau}
              onChange={(x) => set({ tau: x })}
              min={0}
              max={0.45}
              step={0.01}
              ladder={[0, 0.1, 0.2]}
            />
            <NumberField
              label="α (alternative)"
              value={values.alpha}
              onChange={(x) => set({ alpha: x })}
              min={0}
              max={0.45}
              step={0.01}
              ladder={[0, 0.1]}
            />
            <NumberField
              label="β (alternative)"
              value={values.beta}
              onChange={(x) => set({ beta: x })}
              min={0}
              max={0.45}
              step={0.01}
              ladder={[0.05, 0.1, 0.2]}
            />
          </ControlPanel>
          <ControlPanel title="3 · test" columns={3}>
            <Choice label="model" value={values.model} options={MODELS} onChange={(m) => set({ model: m })} />
            {values.model === 'local' && (
              <NumberField
                label="bandwidth h"
                value={values.bandwidth}
                onChange={(x) => set({ bandwidth: x })}
                min={0.05}
                max={10}
                log
                ladder={[0.5, 1, 2]}
              />
            )}
            <NumberField
              label="anchor relaxation δ"
              value={values.delta}
              onChange={(x) => set({ delta: x })}
              min={0}
              max={0.49}
              step={0.01}
              ladder={[0, 0.05, 0.1]}
            />
          </ControlPanel>
          <div className="flex items-center gap-3 text-sm">
            <button
              type="button"
              className="rounded-md border px-3 py-1.5 font-medium hover:bg-muted disabled:opacity-50"
              disabled={running}
              onClick={() => setRequested({ ...settings })}
            >
              run the simulation
            </button>
            <span className="text-muted-foreground" aria-busy={running}>
              {running
                ? `simulating… ${Math.round(job.progress * 100)}% of ${SIMULATION_KS.length * 2 * (requested?.repeats ?? 0)} datasets`
                : stale
                  ? 'the settings changed since the last run'
                  : ''}
            </span>
          </div>
        </div>
      }
      readouts={SIMULATION_KS.map((k, i) => ({
        label: `k = ${k}: size · power`,
        value: `${f3(nullRates[i])} · ${f3(altRates[i])}`,
      }))}
      caption={
        shown
          ? `For each k, ${shown.input.repeats} datasets of N = ${shown.input.n} under uniform noise τ = ${shown.input.tau} (the null) and ${shown.input.repeats} under α = ${shown.input.alpha}, β = ${shown.input.beta}, each with its own k anchors (δ = ${shown.input.delta}), tested by the ${shown.input.model === 'parametric' ? 'parametric' : 'local likelihood'} test in a worker. Left: rejection rates at 5% (size under the null, power under the alternative); the dashed line is the level. Right: the null p-values, which should be flat. With anchors drawn far from the data, the local test's neighbourhoods empty and its power can fall as k grows (Yang et al.'s empty-neighbourhood problem).`
          : 'Set the data, the noise and the test, then run the simulation: for each k it tests datasets under uniform noise (the null) and under the class-conditional rates (the alternative) and reports how often each is rejected at 5%.'
      }
    >
      <div className={`grid gap-4 md:grid-cols-2 ${running ? 'opacity-40' : ''}`}>
        <ResponsiveChart aspect={1.3} build={rates} />
        <ResponsiveChart aspect={1.3} build={pChart} />
      </div>
    </FigureFrame>
  )
}
