import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, heatmap, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { train, visibleMarginal, type Negative } from './bm'

/** Seeded uniform draws. */
function draws(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  return () => item(g.uniform([]))
}

const V = 4
const EPOCHS = 2000
const STATES = Array.from({ length: 1 << V }, (_, c) => c)
/** Visible vector of a state index, v1 first: bit k of the index is unit k + 1. */
const bits = (c: number) => Array.from({ length: V }, (_, k) => (c >> k) & 1).join('')
const indexOf = (s: string) => [...s].reduce((c, b, k) => c | (b === '1' ? 1 << k : 0), 0)

type Dataset = 'bars' | 'parity'
const DATASETS: { value: Dataset; label: string }[] = [
  { value: 'bars', label: 'bars on a 2 × 2 grid' },
  { value: 'parity', label: 'even parity' },
]
const NEGATIVES: { value: Negative; label: string }[] = [
  { value: 'exact', label: 'exact' },
  { value: 'gibbs', label: 'Gibbs chains' },
]

function distribution(name: Dataset): Float64Array {
  const p = new Float64Array(1 << V)
  if (name === 'bars') for (const s of ['1100', '0011', '1010', '0101']) p[indexOf(s)] = 0.25
  else
    for (const c of STATES) {
      const ones = [...bits(c)].filter((b) => b === '1').length
      if (ones % 2 === 0) p[c] = 1 / 8
    }
  return p
}

/** [0, the largest value] padded by 5%, for axes that start at zero. */
const fromZero = (values: Iterable<number>): [number, number] => {
  let top = 0
  for (const v of values) if (Number.isFinite(v)) top = Math.max(top, v)
  return [0, (top || 1) * 1.05]
}

/**
 * A Boltzmann machine with four visible and up to four hidden units, every pair connected, trained by gradient ascent on
 * the exact log-likelihood of a distribution over the 16 visible vectors. Every state is enumerated, so the model's
 * distribution and the KL divergence to the data are exact at every epoch.
 */
export function BoltzmannLearning() {
  const tk = useTokens()
  const { values: p, set } = useParams({
    dataset: 'parity' as Dataset,
    H: 2,
    negative: 'exact' as Negative,
    rate: 0.5,
    temperature: 1,
    seed: 1,
  })
  const { dataset, H, negative, rate, temperature, seed } = p

  const data = useMemo(() => distribution(dataset), [dataset])
  const snapshots = useMemo(
    () => train(data, V, H, { epochs: EPOCHS, rate, negative, uniform: draws(seed), init: 2, chains: 50 }),
    [data, H, rate, negative, seed],
  )
  // The walk through the epochs restarts at 0 for a new training run.
  const pb = usePlayback(EPOCHS + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [snapshots, pause, seek])
  const epoch = Math.min(pb.frame, EPOCHS)
  const go = (v: number) => seek(Math.max(0, Math.min(EPOCHS, Math.round(v))))
  const snap = snapshots[epoch]
  const n = V + H
  const marginal = useMemo(
    () => (temperature === 1 ? snap.marginal : visibleMarginal({ V, H, w: snap.w, b: snap.b }, temperature)),
    [snap, H, temperature],
  )

  const modelBars = useMemo(() => Array.from(marginal), [marginal])
  const dataPoints = useMemo(() => Array.from(data), [data])
  const epochs = useMemo(() => snapshots.map((_, e) => e), [snapshots])
  const kls = useMemo(() => snapshots.map((s) => s.kl), [snapshots])
  const units = useMemo(() => Array.from({ length: n }, (_, i) => i + 1), [n])
  // Symmetric weights with the biases on the diagonal.
  const weights = useMemo(
    () =>
      units.map((_, i) => units.map((__, j) => (i === j ? snap.b[i] : snap.w[Math.min(i, j) * n + Math.max(i, j)]))),
    [units, snap, n],
  )
  const bound = useMemo(() => Math.max(1, ...weights.flat().map(Math.abs)), [weights])
  const top = [...STATES].sort((a, b) => marginal[b] - marginal[a]).slice(0, 4)

  // Axes that only grow while the data set stays the same.
  const probRange = useHeldRange(fromZero([...modelBars, ...dataPoints]), dataset)
  const klRange = useHeldRange(fromZero(kls), dataset)

  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              x: STATES,
              height: modelBars,
              width: 0.8,
              name: `model $p(\\mathbf{v})$, $T = ${formatNumber(temperature)}$`,
              colour: tk.tab0,
              opacity: 1,
            },
          ]),
          points([{ name: 'data', x: STATES, y: dataPoints, colour: tk.fg, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'visible state index', limits: [-0.5, 15.5], ticks: { interval: 1 } },
          y: { label: 'probability', limits: probRange },
        },
      ),
    [modelBars, dataPoints, temperature, probRange, tk],
  )
  const surface = useMemo(() => {
    const ramp = [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive]
    return heatmap(weights, {
      x: units,
      y: units,
      smooth: 'cells',
      ramp,
      centre: 0,
      range: [-bound, bound],
      label: '$w$',
    })
  }, [weights, units, bound, tk.mode])
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian([surface], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'unit (1–4 visible)', limits: [0.5, n + 0.5], ticks: { interval: 1 } },
        y: { label: 'unit', limits: [0.5, n + 0.5], ticks: { interval: 1 } },
      }),
    [surface, n],
  )
  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\mathrm{KL}(\\text{data} \\parallel \\text{model})$', x: epochs, y: kls, colour: tk.tab0 },
          ]),
          points([{ name: 'now', x: [epoch], y: [snap.kl], colour: tk.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'epoch', limits: [0, EPOCHS] }, y: { label: 'KL (nats)', limits: klRange } },
      ),
    [epochs, kls, epoch, snap, klRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A Boltzmann machine learns a distribution"
      playback={pb}
      caption={
        <>
          The data are a distribution over the 16 binary vectors v = (v1, v2, v3, v4); the state index on the x-axis is
          v1 + 2v2 + 4v3 + 8v4. Bars on a 2 × 2 grid are four vectors (1100, 0011, 1010, 0101); even parity is the eight
          vectors with an even number of ones. Step through the epochs: each moves every weight by the rate times the
          difference between how often its two units are on together with the data clamped and with the model running
          freely. Even parity has no pairwise correlations, so with no hidden units the model stays uniform over all 16
          vectors; with two hidden units it learns after a long plateau. Gibbs chains replace the exact model averages
          with 50 persistent chains, and a large rate then makes learning noisy. The temperature only changes how the
          trained model is displayed, as p(v) at temperature T. Drag the epoch line on the trace.
        </>
      }
      controls={
        <>
          <Select label="data" value={dataset} options={DATASETS} onChange={(v) => set({ dataset: v })} />
          <NumberField
            label="hidden units"
            value={H}
            onChange={(v) => set({ H: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <Select label="model averages" value={negative} options={NEGATIVES} onChange={(v) => set({ negative: v })} />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={1}
            log
            ladder={[0.05, 0.1, 0.25, 0.5, 1]}
          />
          <NumberField
            label="display temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.25}
            max={3}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
          <Player controller={pb} stamp={(k) => 'epoch ' + k} />
        </>
      }
      readouts={[
        { label: 'epoch', value: String(epoch) },
        { label: 'KL(data ‖ model)', value: formatNumber(snap.kl) },
        { label: 'most probable v', value: top.map((c) => bits(c) + ' ' + formatNumber(marginal[c])).join(', ') },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
        <div role="img" aria-label="Model and data probabilities of the 16 visible vectors" className="min-w-0">
          <ResponsiveChart className="min-w-0" aspect={1.7} build={buildBars} />
        </div>
        <div role="img" aria-label="Weights between units, with biases on the diagonal" className="min-w-0">
          <ResponsiveChart className="min-w-0" aspect={1.15} build={buildWeights} />
        </div>
      </div>
      <div role="img" aria-label="KL divergence from the data to the model over training" className="mt-3">
        <ResponsiveChart
          className="min-w-0"
          aspect={4}
          narrowAspect={2}
          build={buildTrace}
          overlay={
            <DraggableLine
              colour={tk.tab1}
              axis="x"
              value={epoch}
              onChange={go}
              min={0}
              max={EPOCHS}
              step={1}
              label="epoch"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
