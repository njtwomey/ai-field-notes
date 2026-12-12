import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Figure, type Range } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, usePlayback, useTokens } from 'omai-render/react'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { BOX, exact, slackLayers, svmLayers } from './plot'
import { C0, X, Y, dualObjective, gram, smo, weights } from './solver'

const K = gram(X)
const TRACE = smo(X, Y, C0, 1e-12)
const T = TRACE.steps.length
const SUB = '₀₁₂₃₄₅₆₇₈₉'
const sub = (i: number) => String(i + 1).replace(/\d/g, (d) => SUB[Number(d)])

/** α and b after t steps, and the errors E_t = f(x_t) − y_t they give. */
function stateAt(t: number) {
  const alpha = t === 0 ? X.map(() => 0) : TRACE.steps[t - 1].alpha
  const b = t === 0 ? 0 : TRACE.steps[t - 1].b
  const E = X.map((_, s) => alpha.reduce((f, a, r) => f + a * Y[r] * K[r][s], b) - Y[s])
  return { alpha, b, E, w: weights(X, Y, alpha), objective: dualObjective(K, Y, alpha) }
}

/** The pair's move in the (α_i, α_j) plane, parametrised by α_j along the line y_i α_i + y_j α_j = constant. */
function pairGeometry(t: number) {
  const s = TRACE.steps[t]
  const ai = (aj: number) => s.aiOld + Y[s.i] * Y[s.j] * (s.ajOld - aj)
  return { s, ai }
}

// One window for every step, so the box does not jump: it holds [0, C]² and every unclipped optimum.
const LIM = (() => {
  let lo = 0
  let hi = C0
  for (let t = 0; t < T; t++) {
    const { s, ai } = pairGeometry(t)
    lo = Math.min(lo, s.ajUnclipped, ai(s.ajUnclipped))
    hi = Math.max(hi, s.ajUnclipped, ai(s.ajUnclipped))
  }
  // Pad and round outwards to quarter units so that the ticks are round numbers.
  return [Math.floor((lo - 0.1) * 4) / 4, Math.ceil((hi + 0.1) * 4) / 4] as [number, number]
})()

/** A range that only grows: the union of every range it has been given (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const grid = (a: number, b: number, n: number) => Array.from({ length: n + 1 }, (_, k) => a + ((b - a) * k) / n)

/** SMO on the six-point example, one pair update per step, from α = 0 to the exact optimum. */
export function SmoStepper() {
  const tk = useTokens()
  const pb = usePlayback(T + 1, { fps: 60 })
  const t = Math.min(pb.frame, T)
  const cur = useMemo(() => stateAt(t), [t])
  const next = t < T ? pairGeometry(t) : null
  const s = next?.s

  const buildData = useCallback(
    (fig: Figure) => {
      const layers = [...svmLayers(X, Y, cur.w, cur.b, tk), ...slackLayers(X, Y, cur.w, cur.b, tk)]
      if (t < T) {
        const { i, j } = TRACE.steps[t]
        layers.push(
          points([
            {
              name: 'next pair',
              x: [X[i][0], X[j][0]],
              y: [X[i][1], X[j][1]],
              colour: tk.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: BOX.x },
        y: { label: 'x₂', limits: BOX.y },
      })
    },
    [cur, t, tk],
  )

  const buildBox = useCallback(
    (fig: Figure) => {
      if (t >= T) return cartesian([], { figure: fig })
      const { s: st, ai } = pairGeometry(t)
      return cartesian(
        [
          lines([
            { name: 'box [0, C]²', x: [0, C0, C0, 0, 0], y: [0, 0, C0, C0, 0], colour: tk.muted, width: 1 },
            { name: 'constraint line', x: LIM.map(ai), y: [...LIM], colour: tk.muted, width: 1, dash: 'dashed' },
            { name: 'segment [L, H]', x: [ai(st.L), ai(st.H)], y: [st.L, st.H], colour: tk.tab2, width: 2 },
          ]),
          points([
            { name: 'before', x: [st.aiOld], y: [st.ajOld], colour: tk.muted },
            { name: 'unclipped', x: [ai(st.ajUnclipped)], y: [st.ajUnclipped], colour: tk.tab3 },
            { name: 'after', x: [st.ai], y: [st.aj], colour: tk.fg, symbol: 'diamond', size: 14 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: `α${sub(st.i)}`, limits: LIM },
          y: { label: `α${sub(st.j)}`, limits: LIM },
        },
      )
    },
    [t, tk],
  )

  const curve = useMemo(() => {
    if (t >= T) return null
    const { s: st, ai } = pairGeometry(t)
    const alpha = [...cur.alpha]
    const D = (aj: number) => {
      alpha[st.i] = ai(aj)
      alpha[st.j] = aj
      return dualObjective(K, Y, alpha)
    }
    const lo = Math.min(st.L, st.ajOld, st.ajUnclipped) - 0.25
    const hi = Math.max(st.H, st.ajOld, st.ajUnclipped) + 0.25
    const all = grid(lo, hi, 80)
    const inside = grid(st.L, st.H, 20)
    return { st, D, all, allD: all.map(D), inside, insideD: inside.map(D) }
  }, [cur, t])
  const xCurve = useHeldRange(curve ? niceRange(padRange(extentOf(curve.all) ?? [0, 1], 0.02)) : [0, 1])
  const yCurve = useHeldRange(curve ? niceRange(padRange(extentOf(curve.allD) ?? [0, 1], 0.04)) : [0, 1])

  const buildCurve = useCallback(
    (fig: Figure) => {
      if (!curve) return cartesian([], { figure: fig })
      const { st, D } = curve
      return cartesian(
        [
          lines([
            { name: 'D along the line', x: curve.all, y: curve.allD, colour: tk.muted, width: 1 },
            { name: 'segment [L, H]', x: curve.inside, y: curve.insideD, colour: tk.tab2, width: 2 },
          ]),
          points([
            { name: 'before', x: [st.ajOld], y: [D(st.ajOld)], colour: tk.muted },
            { name: 'unclipped', x: [st.ajUnclipped], y: [D(st.ajUnclipped)], colour: tk.tab3 },
            { name: 'after', x: [st.aj], y: [D(st.aj)], colour: tk.fg, symbol: 'diamond', size: 14 },
          ]),
        ],
        { figure: fig, x: { label: `α${sub(st.j)}`, limits: xCurve }, y: { label: 'D', limits: yCurve } },
      )
    },
    [curve, xCurve, yCurve, tk],
  )

  const up = (r: number) => (Y[r] > 0 ? cur.alpha[r] < C0 : cur.alpha[r] > 0)
  const low = (r: number) => (Y[r] > 0 ? cur.alpha[r] > 0 : cur.alpha[r] < C0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SMO, one pair at a time"
      caption="Step through SMO from α = 0 with C = 1/2. The left plot shows the boundary after t steps and marks the next pair: i has the smallest error E among the points in I_up, j the largest among those in I_low. The right plot shows the pair in the (αᵢ, αⱼ) plane: the constraint Σ αₜyₜ = 0 keeps it on the dashed line, the box [0, C]² cuts that line to the feasible segment, and the update jumps to the unclipped optimum or, if that lies outside, to the nearest end. The plot below them shows the dual objective D along the same line: a parabola with curvature −η."
      playback={pb}
      controls={
        <div className="w-full" aria-label="SMO steps taken">
          <Player controller={pb} stamp={(v) => `${v} of ${T}`} />
        </div>
      }
      readouts={
        s
          ? [
              { label: 'next pair (i, j)', value: `(x${s.i + 1}, x${s.j + 1})` },
              { label: 'Eᵢ, Eⱼ', value: `${exact(s.E[s.i])}, ${exact(s.E[s.j])}` },
              { label: 'gap Eⱼ − Eᵢ', value: exact(s.gap) },
              { label: 'η = ‖xᵢ − xⱼ‖²', value: exact(s.eta) },
              { label: 'αⱼ unclipped', value: exact(s.ajUnclipped) },
              { label: '[L, H]', value: `[${exact(s.L)}, ${exact(s.H)}]` },
              { label: 'αⱼ, αᵢ after', value: `${exact(s.aj)}, ${exact(s.ai)}` },
              { label: 'b after', value: exact(s.b) },
              { label: 'dual objective now', value: exact(cur.objective) },
            ]
          : [
              { label: 'gap', value: '0: every E in I_up ≥ every E in I_low, so KKT holds' },
              { label: 'dual objective', value: exact(cur.objective) },
              { label: 'w', value: `(${exact(cur.w[0])}, ${exact(cur.w[1])})` },
              { label: 'b', value: exact(cur.b) },
            ]
      }
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2 md:items-start">
          <div role="img" aria-label="The data, the current boundary and the next SMO pair">
            <ResponsiveChart aspect={1.25} build={buildData} />
          </div>
          {next ? (
            <div role="img" aria-label="The pair's feasible segment in the box">
              <ResponsiveChart square build={buildBox} />
            </div>
          ) : (
            <p className="self-center text-center text-xs text-muted-foreground">
              SMO has stopped. No pair can raise the dual objective.
            </p>
          )}
        </div>
        {curve ? (
          <div role="img" aria-label="The dual objective along the pair's line">
            <ResponsiveChart aspect={720 / 240} build={buildCurve} />
          </div>
        ) : null}
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>point</TableHead>
              <TableHead className="text-right">y</TableHead>
              <TableHead className="text-right">α</TableHead>
              <TableHead className="text-right">E = f − y</TableHead>
              <TableHead className="text-center">in I_up</TableHead>
              <TableHead className="text-center">in I_low</TableHead>
              <TableHead className="text-right">ξ = max(0, −yE)</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {X.map((p, r) => (
              <TableRow key={r} className={s && (r === s.i || r === s.j) ? 'bg-muted' : undefined}>
                <TableCell className="py-1 font-mono text-xs">
                  x{r + 1} ({p[0]}, {p[1]})
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {Y[r] > 0 ? '+1' : '−1'}
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">{exact(cur.alpha[r])}</TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">{exact(cur.E[r])}</TableCell>
                <TableCell className="py-1 text-center text-xs">{up(r) ? '✓' : ''}</TableCell>
                <TableCell className="py-1 text-center text-xs">{low(r) ? '✓' : ''}</TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {exact(Math.max(0, -Y[r] * cur.E[r]))}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </FigureFrame>
  )
}
