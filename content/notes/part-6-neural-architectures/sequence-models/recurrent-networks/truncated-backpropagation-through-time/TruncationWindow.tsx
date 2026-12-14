import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  adjointNorms,
  elmanWeights,
  lagProfile,
  randomSequence,
  rescale,
  stepJacobians,
  truncationStart,
  unitVector,
  unrollElman,
} from '../_shared/recurrent'

/** Hidden units, sequence length and the seed of the weights, inputs and readout. */
const N = 16
const T = 60
const SEED = 5
const BASE = elmanWeights(N, 1, 1, SEED)
const INPUTS = randomSequence(T, SEED)
const READOUT = unitVector(N, SEED)
const LAGS = Array.from({ length: T }, (_, k) => k)
const STEPS = Array.from({ length: T }, (_, k) => k + 1)
/** Signals below this are drawn at the floor of the colour scale. */
const FLOOR = -8

/** Whole decades around the positive values: a log axis that grows only in decade steps. */
function decades(values: readonly number[]): [number, number] {
  const positive = values.filter((v) => v > 0 && Number.isFinite(v))
  if (positive.length === 0) return [1e-8, 1]
  const lo = Math.max(1e-16, Math.min(...positive))
  const hi = Math.max(...positive)
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/**
 * Full against truncated backpropagation through time on one 60-step sequence. Every loss L_t = r·h_t sends a signal
 * back to every earlier state; truncated BPTT(k₁, k₂) keeps only the part inside each update's window of k₂ states.
 */
export function TruncationWindow() {
  const t = useTokens()
  const { values, set } = useParams({ k1: 10, k2: 10, rho: 1.2, delay: 15 })
  const { k1, k2, rho, delay } = values

  const norms = useMemo(() => {
    const weights = rescale(BASE, rho)
    const states = unrollElman(weights, INPUTS)
    return adjointNorms(stepJacobians(weights, INPUTS, states), READOUT)
  }, [rho])
  const profile = useMemo(() => lagProfile(norms, k1, k2), [norms, k1, k2])
  const yRange = useHeldRange(decades(profile.full), String(rho))

  const buildLags = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'full BPTT', x: LAGS, y: profile.full, colour: t.tab0, width: 2.5 },
            {
              name: `truncated BPTT(${k1}, ${k2})`,
              x: LAGS,
              y: profile.truncated.map((v) => (v > 0 ? v : Number.NaN)),
              colour: t.tab1,
              width: 2.5,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'lag $\\ell = t - k$ (steps back from the loss)', limits: [0, T - 1] },
          y: { label: 'mean $\\|\\partial L_t / \\partial \\mathbf{h}_{t-\\ell}\\|$', scale: 'log', limits: yRange },
        },
      ),
    [profile, k1, k2, yRange, t],
  )

  const grids = useMemo(() => {
    const log = (v: number) => Math.max(FLOOR, Math.log10(v))
    const all = norms.map((row) => row.map((v) => (Number.isFinite(v) && v > 0 ? log(v) : Number.NaN)))
    const kept = norms.map((row, i) => {
      const start = truncationStart(i + 1, T, k1, k2)
      return row.map((v, k) => (k + 1 >= start && k <= i && v > 0 ? log(v) : Number.NaN))
    })
    return { all, kept }
  }, [norms, k1, k2])

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grids.all, {
            x: STEPS,
            y: STEPS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [FLOOR, 0],
            opacity: 0.18,
            colourBar: false,
          }),
          heatmap(grids.kept, {
            x: STEPS,
            y: STEPS,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [FLOOR, 0],
            label: '$\\log_{10} \\|\\partial L_t / \\partial \\mathbf{h}_k\\|$',
            cellText: (v, row, col) => `loss at step ${row + 1}, state ${col + 1}: 10^${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'state step $k$', limits: [0.5, T + 0.5] },
          y: { label: 'loss step $t$', limits: [0.5, T + 0.5] },
        },
      ),
    [grids],
  )

  const updates = Math.ceil(T / k1)
  const dropped = k2 < k1
  const atDelay = { full: profile.full[delay] ?? 0, cut: profile.truncated[delay] ?? 0, kept: profile.kept[delay] ?? 0 }
  const longest = Math.max(...LAGS.filter((lag) => (profile.kept[lag] ?? 0) > 0))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What truncation cuts from the gradient"
      caption={`A 16-unit tanh recurrent network with random weights at spectral radius $\\rho$ reads 60 random inputs. Each loss $L_t = \\mathbf{r} \\cdot \\mathbf{h}_t$, read through a fixed unit readout $\\mathbf{r}$, sends a signal $\\|\\partial L_t / \\partial \\mathbf{h}_k\\|$ back to every earlier state $k$. The heat map shows it for every pair: full BPTT uses the whole lower triangle, faint here, and truncated BPTT($k_1$, $k_2$) keeps only the bright cells. Every $k_1$ steps it backpropagates the losses since its last update through the last $k_2$ states, so the kept cells form one triangle per update when $k_1 = k_2$, and a band of width $k_2$ when $k_1 = 1$. The top chart averages each diagonal: the mean signal at each lag $\\ell$. Truncation sets every lag of $k_2$ or more to zero, and thins the lags just below $k_2$. Drag the vertical line to a delay $d$: in a delayed-recall task, where the target at step $t$ is the input at step $t - d$, the lag-$d$ terms are the only ones that can teach the dependency.`}
      controls={
        <>
          <NumberField
            label="$k_1$ (steps between updates)"
            value={k1}
            onChange={(v) => set({ k1: v })}
            min={1}
            max={T}
            step={1}
            integer
          />
          <NumberField
            label="$k_2$ (steps backpropagated)"
            value={k2}
            onChange={(v) => set({ k2: v })}
            min={1}
            max={T}
            step={1}
            integer
          />
          <NumberField
            label="spectral radius $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0.5}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'updates per sequence', value: String(updates) },
        { label: 'states stored per update', value: `${Math.min(k2, T)} (full BPTT: ${T})` },
        { label: 'longest lag with a gradient', value: String(longest) },
        { label: `lag-${delay} signal, full`, value: formatNumber(atDelay.full) },
        { label: 'truncated', value: atDelay.cut > 0 ? formatNumber(atDelay.cut) : '0' },
        { label: `share of lag-${delay} terms kept`, value: `${Math.round(100 * atDelay.kept)}%` },
        ...(dropped ? [{ label: 'warning', value: '$k_2 < k_1$: some losses get no gradient' }] : []),
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.5}
          build={buildLags}
          overlay={
            <DraggableLine
              axis="x"
              value={delay}
              min={1}
              max={T - 1}
              step={1}
              label={`delay $d = ${delay}$`}
              colour={t.tab2}
              onChange={(v) => set({ delay: Math.round(v) })}
            />
          }
        />
        <ResponsiveChart aspect={720 / 420} narrowAspect={1} build={buildGrid} />
      </div>
    </FigureFrame>
  )
}
