import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { TRUE_EFFECTS, backfitTrace, simulateTwoTerm, termEffect } from './additive-backfit'

const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

const N = 200
const NOISE = 0.4
const K = 12
const MAX_SWEEPS = 30
/** Eight frames a sweep, the coefficients interpolated between sweeps; frame 0 is sweep 1. */
const PER_SWEEP = 8
const FRAMES = (MAX_SWEEPS - 1) * PER_SWEEP + 1
const sweepAt = (f: number) => 1 + f / PER_SWEEP
const GRID = toFlat(linspace(0, 1, 101))
const GRID_ROWS = GRID.map((g) => [g, g])

export function AdditiveFit({ initialRho = 0 }: { initialRho?: number }) {
  const { values, set } = useParams({ rho: initialRho, logLambda: -3, seed: 2 })
  const { rho, logLambda, seed } = values
  const tk = useTokens()

  const data = useMemo(() => simulateTwoTerm(seed, rho, N, NOISE), [rho, seed])
  const trace = useMemo(() => backfitTrace(data.x, data.y, K, 10 ** logLambda, MAX_SWEEPS), [data, logLambda])
  const gridX = useMemo(() => trace.rowsAt(GRID_ROWS), [trace])
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // A new backfitting trace opens at the first sweep.
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const u = sweepAt(playback.frame)
  const sweep = Math.min(Math.floor(u), MAX_SWEEPS)
  const current = trace.cycles[sweep - 1]
  const next = trace.cycles[Math.min(sweep, MAX_SWEEPS - 1)]
  const blend = u - sweep
  // Coefficients between two sweeps, so the smooths glide; each smooth is linear in them.
  const beta = useMemo(() => current.beta.map((b, i) => b + blend * ((next.beta[i] ?? b) - b)), [current, next, blend])
  const alpha = beta[0]

  const fAtData = useMemo(() => trace.columns.map((cols) => termEffect(trace.X, trace.p, cols, beta)), [trace, beta])
  const fOnGrid = useMemo(
    () => trace.columns.map((cols) => termEffect(gridX, trace.p, cols, beta)),
    [trace, gridX, beta],
  )
  const r2 = (() => {
    const ybar = mean(data.y)
    const rss = data.y.reduce((s, y, i) => s + (y - alpha - fAtData[0][i] - fAtData[1][i]) ** 2, 0)
    const tss = data.y.reduce((s, y) => s + (y - ybar) ** 2, 0)
    return 1 - rss / tss
  })()
  const gap = Math.max(...beta.map((b, i) => Math.abs(b - trace.joint[i])))

  const panel = useCallback(
    (j: 0 | 1) => (fig: Figure) => {
      const xj = j === 0 ? data.x1 : data.x2
      const other = fAtData[1 - j]
      const partial = data.y.map((y, i) => y - alpha - other[i])
      const trueMean = mean(xj.map(TRUE_EFFECTS[j]))
      const sub = j === 0 ? '₁' : '₂'
      return cartesian(
        [
          points([{ name: 'partial residuals', x: xj, y: partial, colour: tk.muted }]),
          lines([
            {
              name: 'true effect',
              x: GRID,
              y: GRID.map((g) => TRUE_EFFECTS[j](g) - trueMean),
              colour: tk.tab2,
              dash: 'dashed',
            },
            { name: `f${sub}`, x: GRID, y: fOnGrid[j], colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: `x${sub}`, limits: [0, 1] }, y: { label: `f${sub}(x${sub})`, limits: [-2.5, 2.5] } },
      )
    },
    [fAtData, fOnGrid, data, alpha, tk],
  )
  const build0 = useMemo(() => panel(0), [panel])
  const build1 = useMemo(() => panel(1), [panel])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Backfitting an additive model"
      caption="Two hundred points from $y = 1 + \sin(2\pi x_1) + 4(x_2 - \tfrac{1}{2})^2$ plus noise, fitted with one cubic regression spline of dimension 12 per input at a fixed $\lambda$. Each panel shows one fitted smooth, centred to mean zero over the data, over its partial residuals: $y$ minus the intercept and the other smooth. Play to watch the smooths change over 30 backfitting cycles (the stamp counts them); the gap readout is the largest difference from the coefficients of the joint penalised fit, which backfitting converges to. With independent inputs a few sweeps suffice; as the correlation $\rho$ between the inputs grows (concurvity), backfitting needs more sweeps and the two smooths trade signal between them."
      controls={
        <>
          <NumberField
            label="input correlation ρ"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="log₁₀ λ"
            value={logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-6}
            max={2}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `sweep ${Math.floor(sweepAt(f))} of ${MAX_SWEEPS}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'corr(x₁, x₂)', value: formatNumber(data.corr) },
        { label: 'edf f₁, f₂', value: `${formatNumber(trace.edfTerms[0])}, ${formatNumber(trace.edfTerms[1])}` },
        { label: 'largest change of η in this sweep', value: formatNumber(current.change) },
        {
          label: 'sweeps to converge',
          value: trace.convergedAt > 0 ? String(trace.convergedAt) : `> ${MAX_SWEEPS}`,
        },
        { label: 'gap to joint fit', value: gap.toExponential(1) },
        { label: 'R²', value: formatNumber(r2) },
      ]}
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={build0} />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={build1} />
      </div>
    </FigureFrame>
  )
}
