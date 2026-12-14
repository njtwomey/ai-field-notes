import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial } from 'omai-engine/dists'
import { linspace, tensor, toFlat } from 'omai-engine/tensor'

/** Series length and number of labelled anomalous segments. */
const N = 10000
const SEGMENTS = 5
const RATES = toFlat(linspace(0.0005, 0.2, 400))

const f1 = (precision: number, recall: number) =>
  precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0

/** P(D = d) for d = 0..L at each flag rate, with D ~ Binom(L, p) flagged points: one row per rate, one vector call. */
function flaggedPmf(L: number, rates: readonly number[]): number[][] {
  const counts = tensor(Array.from({ length: L + 1 }, (_, d) => [d]))
  const flat = toFlat(binomial(L, [...rates]).prob(counts))
  return rates.map((_, j) => Array.from({ length: L + 1 }, (_, d) => flat[d * rates.length + j]))
}

/**
 * Expected precision, recall and F1 of a detector that flags each point independently with probability p, scored
 * point-wise, with point adjustment (PA), and with PA%K. Under PA%K a segment counts as fully detected when at least
 * K% of its L points are flagged; otherwise only its flagged points count.
 */
function expectedScores(L: number, p: number, K: number, pmf: readonly number[]) {
  const positives = SEGMENTS * L
  const fp = p * (N - positives)
  const need = Math.max(1, Math.ceil((K / 100) * L))
  // E[TP per segment] = Σ_d P(D = d)·(L if d ≥ need else d), with D ~ Binom(L, p) flagged points.
  let tpK = 0
  for (let d = 0; d <= L; d++) tpK += pmf[d] * (d >= need ? L : d)
  const detected = 1 - Math.pow(1 - p, L)
  const tpPa = L * detected
  const point = f1(positives / N, p)
  const pa = f1((SEGMENTS * tpPa) / (SEGMENTS * tpPa + fp), tpPa / L)
  const paK = f1((SEGMENTS * tpK) / (SEGMENTS * tpK + fp), tpK / L)
  return { point, pa, paK }
}

const P_MIN = 0.0001
const P_MAX = 0.2

export function PointAdjustFigure() {
  const tk = useTokens()
  const { values: state, set } = useParams({ L: 100, p: 0.05, K: 20 })

  const pmfs = useMemo(() => flaggedPmf(state.L, RATES), [state.L])
  const curves = useMemo(
    () => RATES.map((r, j) => expectedScores(state.L, r, state.K, pmfs[j])),
    [state.L, state.K, pmfs],
  )
  const at = expectedScores(state.L, state.p, state.K, flaggedPmf(state.L, [state.p])[0])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'point-wise F1', x: RATES, y: curves.map((c) => c.point), colour: tk.tab0, width: 2 },
            { name: 'point-adjusted F1', x: RATES, y: curves.map((c) => c.pa), colour: tk.tab1, width: 2 },
            {
              name: `PA%K F1 (K = ${state.K}%)`,
              x: RATES,
              y: curves.map((c) => c.paK),
              colour: tk.tab2,
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'flag rate p', limits: [0, 0.2] }, y: { label: 'expected F1', limits: [0, 1] } },
      ),
    [curves, state.K, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A random detector under point adjustment"
      caption={`A series of ${N.toLocaleString()} points holds ${SEGMENTS} anomalous segments of $L$ points each. The "detector" ignores the data and flags each point independently with probability $p$. The curves are its F1, computed from expected counts, as $p$ varies: point-wise (blue), point-adjusted (orange) and PA%K (green). Point-wise, a random detector scores little. Point adjustment credits a whole segment once any point in it is flagged, so long segments hand the random detector a high F1. PA%K credits the segment only when at least $K$% of it is flagged. Drag the vertical line to set $p$.`}
      controls={
        <>
          <NumberField
            label="segment length L"
            value={state.L}
            onChange={(v) => set({ L: v })}
            min={1}
            max={400}
            step={1}
            integer
            ladder={[10, 50, 100, 400]}
          />
          <NumberField
            label="flag rate p"
            value={state.p}
            onChange={(v) => set({ p: v })}
            min={P_MIN}
            max={P_MAX}
            log
            ladder={[0.001, 0.01, 0.05, 0.1]}
            format={(v) => v.toFixed(4)}
          />
          <NumberField
            label="PA%K threshold K (%)"
            value={state.K}
            onChange={(v) => set({ K: v })}
            min={0}
            max={100}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'anomalous share', value: formatNumber((SEGMENTS * state.L) / N) },
        { label: 'point-wise F1', value: formatNumber(at.point) },
        { label: 'point-adjusted F1', value: formatNumber(at.pa) },
        { label: 'PA%K F1', value: formatNumber(at.paK) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab3}
            axis="x"
            value={state.p}
            min={P_MIN}
            max={P_MAX}
            label="p"
            onChange={(v) => set({ p: Math.min(P_MAX, Math.max(P_MIN, v)) })}
          />
        }
      />
    </FigureFrame>
  )
}
