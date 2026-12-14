import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { colourScale, formatNumber, relativeLuminance } from 'omai-render/theme'
import { type Fit, monotonicFit, type TeamGame, teamPayoffs, vdnFit, weightsFor } from '../_shared/value-decomposition'

const GAMES: { value: TeamGame; label: string }[] = [
  { value: 'climbing', label: 'climbing game' },
  { value: 'penalty', label: 'penalty game' },
  { value: 'monotone', label: 'monotone game' },
]
const DEFAULT_PENALTY: Record<TeamGame, number> = { climbing: -30, penalty: -100, monotone: 0 }
const IDX = [0, 1, 2]
const NAMES = ['A', 'B', 'C']
const fmt = (v: number) => formatNumber(Number(v.toFixed(1)))
const joint = ([i, j]: readonly [number, number]) => `(${NAMES[i]}, ${NAMES[j]})`

/** A 3 x 3 table drawn as a matrix: agent 1's actions down the rows (A at the top), agent 2's across the columns. */
function tableChart(
  fig: Figure,
  title: string,
  q: readonly (readonly number[])[],
  range: [number, number],
  ramp: string[],
  greedy: readonly [number, number],
  best: readonly [number, number],
  ink: string,
) {
  const flip = (i: number) => 2 - i
  const cells = IDX.flatMap((i) => IDX.map((j) => [i, j] as const))
  const cellColour = colourScale(ramp, [range[0], 0, range[1]])
  const box = (i: number, j: number) => {
    const y = flip(i)
    return {
      x: [j - 0.46, j + 0.46, j + 0.46, j - 0.46, j - 0.46],
      y: [y - 0.46, y - 0.46, y + 0.46, y + 0.46, y - 0.46],
    }
  }
  return cartesian(
    [
      heatmap(
        [...q].reverse().map((row) => [...row]),
        {
          x: IDX,
          y: IDX,
          smooth: 'cells',
          range,
          ramp,
          centre: 0,
          colourBar: false,
          cellText: (v, row, col) => `agent 1 ${NAMES[flip(row)]}, agent 2 ${NAMES[col]}: ${fmt(v)}`,
        },
      ),
      lines([{ name: 'best joint action', ...box(best[0], best[1]), colour: ink, width: 2 }]),
      points([
        // Each value in dark or light text, whichever contrasts with its cell (as omai's matrix does).
        ...(['#0a0a0a', '#ffffff'] as const).flatMap((text) => {
          const own = cells.filter(
            ([i, j]) => relativeLuminance(cellColour(q[i]?.[j] ?? 0)) > 0.4 === (text === '#0a0a0a'),
          )
          return own.length === 0
            ? []
            : [
                {
                  name: 'values',
                  x: own.map(([, j]) => j),
                  y: own.map(([i]) => flip(i)),
                  colour: text,
                  symbol: 'none' as const,
                  labels: own.map(([i, j]) => fmt(q[i]?.[j] ?? 0)),
                  labelPosition: 'inside' as const,
                },
              ]
        }),
        {
          name: 'greedy joint action',
          x: [greedy[1] - 0.3],
          y: [flip(greedy[0]) + 0.3],
          colour: ink,
          symbol: 'diamond',
          size: 10,
        },
      ]),
    ],
    {
      figure: fig,
      aspect: 'equal',
      legend: false,
      title,
      x: {
        label: 'agent 2',
        limits: [-0.5, 2.5],
        ticks: { interval: 1 },
        format: (v) => NAMES[Math.round(v)] ?? '',
        splitLine: false,
      },
      y: {
        label: 'agent 1',
        limits: [-0.5, 2.5],
        ticks: { interval: 1 },
        format: (v) => NAMES[flip(Math.round(v))] ?? '',
        splitLine: false,
      },
    },
  )
}

/**
 * What value decomposition can represent on a one-step team game (`../_shared/value-decomposition`: VDN by engine
 * least squares, the best monotonic table by engine quadratic programs): the payoffs, VDN's best additive fit and the
 * best monotonic fit, each with its greedy joint action.
 */
export function MonotonicFit() {
  const t = useTokens()
  const { values, set } = useParams({ game: 'climbing' as TeamGame, penalty: -30, weight: 1 })
  const { game, penalty, weight } = values
  const r = useMemo(() => teamPayoffs(game, penalty), [game, penalty])
  const w = useMemo(() => weightsFor(r, weight), [r, weight])
  const best = useMemo(() => {
    const flat = r.flatMap((row, i) => row.map((v, j) => ({ v, i, j })))
    const top = flat.reduce((a, b) => (b.v > a.v ? b : a))
    return [top.i, top.j] as [number, number]
  }, [r])
  const fits = useMemo<{ vdn: Fit; mono: Fit }>(() => ({ vdn: vdnFit(r, w), mono: monotonicFit(r, w) }), [r, w])
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t],
  )
  const range = useMemo<[number, number]>(() => {
    const all = [...r.flat(), ...fits.vdn.q.flat(), ...fits.mono.q.flat()].map(Math.abs)
    const m = Math.max(1, ...all)
    return [-m, m]
  }, [r, fits])
  const payoffOf = (a: readonly [number, number]) => r[a[0]]?.[a[1]] ?? 0

  const buildPayoff = useCallback(
    (fig: Figure) => tableChart(fig, 'payoff $R$', r, range, ramp, best, best, t.fg),
    [r, range, ramp, best, t],
  )
  const buildVdn = useCallback(
    (fig: Figure) => tableChart(fig, 'VDN: $u_1 + u_2$', fits.vdn.q, range, ramp, fits.vdn.greedy, best, t.fg),
    [fits, range, ramp, best, t],
  )
  const buildMono = useCallback(
    (fig: Figure) => tableChart(fig, 'best monotonic (QMIX)', fits.mono.q, range, ramp, fits.mono.greedy, best, t.fg),
    [fits, range, ramp, best, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a factored joint value can represent"
      caption={`Two agents each choose A, B or C and share the payoff $R$. Value decomposition learns a joint value from which each agent can pick its action alone. VDN's joint value is a sum $u_1(a_1) + u_2(a_2)$; the middle table is the sum that best fits $R$ in weighted least squares (omai lstsq). QMIX's joint value is a monotonic function of the per-agent utilities; on one state that is any table whose entries increase along some ranking of each agent's actions, and the right table is the best such fit over every pair of rankings (omai isotonicRegression2d). The outlined cell is the best joint action; the diamond marks each table's greedy joint action, the one the agents would play. In the climbing game miscoordination next to the optimum (A, A) costs $k$, and for strongly negative $k$ both fits steer away from it: at $k = -30$ both play (C, C), which pays 5 against the optimum's 11. The weight multiplies the squared error on every joint action except the best one. Small weights make the fit match the optimum first, as weighted QMIX does, and recover (A, A): at $k = -30$ below about 0.5 for the monotonic fit and about 0.1 for VDN. The monotone game's payoffs already increase along both agents' rankings, so the monotonic fit is exact.`}
      controls={
        <>
          <Select
            label="game"
            value={game}
            options={GAMES}
            onChange={(v) => set({ game: v, penalty: DEFAULT_PENALTY[v] })}
          />
          <NumberField
            label="miscoordination penalty $k$"
            value={penalty}
            onChange={(v) => set({ penalty: v })}
            min={-200}
            max={10}
            step={1}
            disabled={game === 'monotone'}
          />
          <NumberField
            label="weight on other joint actions"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.2, 1]}
          />
        </>
      }
      readouts={[
        { label: 'best joint action', value: `${joint(best)}: ${fmt(payoffOf(best))}` },
        { label: 'VDN plays', value: `${joint(fits.vdn.greedy)}: ${fmt(payoffOf(fits.vdn.greedy))}` },
        { label: 'monotonic plays', value: `${joint(fits.mono.greedy)}: ${fmt(payoffOf(fits.mono.greedy))}` },
        { label: 'weighted squared error: VDN / monotonic', value: `${fmt(fits.vdn.error)} / ${fmt(fits.mono.error)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" square build={buildPayoff} />
        <ResponsiveChart className="min-w-0" square build={buildVdn} />
        <ResponsiveChart className="min-w-0" square build={buildMono} />
      </div>
    </FigureFrame>
  )
}
