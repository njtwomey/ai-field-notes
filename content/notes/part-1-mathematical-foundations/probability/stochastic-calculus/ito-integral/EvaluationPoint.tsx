import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { joinPaths } from '../_shared/sde'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const FINE = 2 ** 12
const MAX_PATHS = 30
/** Points drawn per running sum; finer grids are thinned for drawing only. */
const DRAWN = 512

const POINTS = [
  { key: 'left', sums: 'left-point sums (Itô)', mean: 'mean 0', limit: '½(W² − t): Itô', slot: 0 },
  { key: 'mid', sums: 'average-point sums (Stratonovich)', mean: 'mean t/2', limit: '½W²: Stratonovich', slot: 1 },
  { key: 'right', sums: 'right-point sums', mean: 'mean t', limit: '½(W² + t): right point', slot: 2 },
] as const

/** The site palette's colour of categorical slot k, from the theme tokens. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

type Curve = {
  name: string
  x: number[]
  y: number[]
  colour: string
  width?: number
  opacity?: number
  dash?: 'dashed'
}

/** Brownian path p on [0, 2] on the fine grid. Path 0 keeps seed 3; path p > 0 has its own stream. */
function brownian(p: number): Float64Array {
  const rs = new Generator(keyFromPath(0, p === 0 ? 3 : 3000 + p))
  const b = new Float64Array(FINE + 1)
  const sd = Math.sqrt(2 / FINE)
  for (let i = 1; i <= FINE; i++) b[i] = b[i - 1] + sd * item(rs.normal([]))
  return b
}

/**
 * Running sums Σ W(τ_j) ΔW_j for Brownian paths on [0, 2], with τ_j the left end, the average of the two ends, or the
 * right end of each step. They converge to ½(W² − t), ½W² and ½(W² + t), whose means are 0, t/2 and t.
 */
export function EvaluationPoint() {
  const tk = useTokens()
  const { values: state, set } = useParams({ k: 6, count: 8 })
  const paths = useMemo(() => Array.from({ length: state.count }, (_, p) => brownian(p)), [state.count])

  const { curves, finals } = useMemo(() => {
    const m = 2 ** state.k
    const stride = FINE / m
    const every = Math.max(1, Math.ceil(m / DRAWN))
    const many = paths.length > 1
    // finals[p][i]: sum at t = 2 on path p with evaluation point i.
    const finals: number[][] = []
    const sums: { x: number[]; y: number[] }[][] = [[], [], []]
    for (const path of paths) {
      const t: number[] = [0]
      const y: number[][] = [[0], [0], [0]]
      const s = [0, 0, 0]
      for (let j = 1; j <= m; j++) {
        const a = path[(j - 1) * stride]
        const b = path[j * stride]
        const d = b - a
        s[0] += a * d
        s[1] += ((a + b) / 2) * d
        s[2] += b * d
        if (j % every === 0 || j === m) {
          t.push((2 * j) / m)
          for (let i = 0; i < 3; i++) y[i].push(s[i])
        }
      }
      finals.push(s)
      for (let i = 0; i < 3; i++) sums[i].push({ x: t, y: y[i] })
    }
    // One series per evaluation point, its paths joined with breaks.
    const out: Curve[] = POINTS.map((pt, i) => ({
      name: pt.sums,
      ...joinPaths(sums[i]),
      colour: slotColour(tk, pt.slot),
      ...(many ? { width: 1, opacity: 0.45 } : {}),
    }))
    if (many) {
      // Exact means of the three sums at every k: E[W_j ΔW_j] = 0, E[W_{j+1} ΔW_j] = Δt, and the average of the two.
      POINTS.forEach((pt, i) =>
        out.push({ name: pt.mean, x: [0, 2], y: [0, i], colour: slotColour(tk, pt.slot), dash: 'dashed' }),
      )
    } else {
      // One path: the limits ½(W² ∓ t) and ½W² on the fine grid, thinned for drawing.
      const path = paths[0]
      const ft: number[] = []
      const lim: number[][] = [[], [], []]
      for (let i = 0; i <= FINE; i += 16) {
        const ti = (2 * i) / FINE
        const w2 = path[i] ** 2
        ft.push(ti)
        lim[0].push((w2 - ti) / 2)
        lim[1].push(w2 / 2)
        lim[2].push((w2 + ti) / 2)
      }
      POINTS.forEach((pt, i) =>
        out.push({ name: pt.limit, x: ft, y: lim[i], colour: slotColour(tk, pt.slot), dash: 'dashed' }),
      )
    }
    return { curves: out, finals }
  }, [paths, state.k, tk])

  const many = state.count > 1
  const avg = (i: number) => finals.reduce((s, f) => s + f[i], 0) / finals.length
  const gap = finals.reduce((s, f) => s + f[2] - f[0], 0) / finals.length
  const pre = many ? 'mean ' : ''
  const yRange = useHeldRange(niceRange(padRange(extentOf(curves.flatMap((c) => c.y)) ?? [-1, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 't', limits: [0, 2] },
        y: { label: '∫₀ᵗ W dW', limits: yRange },
      }),
    [curves, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the integrand is evaluated changes the integral"
      caption="Brownian paths on [0, 2]; the paths field sets how many. For each path the three solid lines are the running sums Σ W(τⱼ)(W(tⱼ₊₁) − W(tⱼ)) over 2ᵏ steps, with τⱼ the left end of each step (Itô), the average of the two ends (Stratonovich) or the right end. With one path the dashed curves are ½(W² − t), ½W² and ½(W² + t), on which the three sums settle as k grows. With several paths each sum is a light line and the dashed lines are the exact means 0, t/2 and t: the left and right sums separate by t on average, and the average-point sum sits halfway between. The gap on each path is Σ(ΔW)², which tends to t."
      controls={
        <>
          <NumberField
            label="k (2ᵏ steps)"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_PATHS}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: `${pre}left sum at t = 2`, value: formatNumber(avg(0)) },
        { label: `${pre}average-point sum`, value: formatNumber(avg(1)) },
        { label: `${pre}right sum`, value: formatNumber(avg(2)) },
        { label: `${pre}right − left = Σ(ΔW)²`, value: formatNumber(gap) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
