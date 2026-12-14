import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'
import { joinPaths } from '../_shared/sde'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const FINE = 2 ** 16
const KS = Array.from({ length: 16 }, (_, i) => i + 1)
const MAX_PATHS = 30

type Stats = { quot: number; qv: number }[]
const statsCache = new Map<number, Stats>()

/**
 * For path p on [0, 1] and every resolution k: mean |ΔW|/h and Σ(ΔW)² at step h = 2^−k. Path p has its own random
 * stream (path 0 keeps seed 7), so adding paths leaves the existing ones unchanged. Cached: each path costs 2^16 draws.
 */
function pathStats(p: number): Stats {
  const hit = statsCache.get(p)
  if (hit) return hit
  const rs = new Generator(keyFromPath(0, p === 0 ? 7 : 7000 + p))
  const b = new Float64Array(FINE + 1)
  const sd = Math.sqrt(1 / FINE)
  for (let i = 1; i <= FINE; i++) b[i] = b[i - 1] + sd * item(rs.normal([]))
  const out = KS.map((kk) => {
    const m = 2 ** kk
    const stride = FINE / m
    let quot = 0
    let qv = 0
    for (let j = 1; j <= m; j++) {
      const d = b[j * stride] - b[(j - 1) * stride]
      quot += Math.abs(d) * m
      qv += d * d
    }
    return { quot: quot / m, qv }
  })
  statsCache.set(p, out)
  return out
}

/**
 * Brownian paths on [0, 1], each viewed at steps h = 2^−k. The difference quotient ΔW/h has typical size √(2/(πh)) and
 * never settles, while the sum of (ΔW)² settles at 1 on every path: (dW)² behaves like dt.
 */
export function RoughPath() {
  const tk = useTokens()
  const { values: state, set } = useParams({ k: 4, count: 10 })

  // Statistics at every resolution, computed once per path; the k field only picks a column.
  const stats = useMemo(() => Array.from({ length: state.count }, (_, p) => pathStats(p)), [state.count])
  const avg = useMemo(
    () =>
      KS.map((_, i) => ({
        quot: stats.reduce((s, st) => s + st[i].quot, 0) / stats.length,
        qv: stats.reduce((s, st) => s + st[i].qv, 0) / stats.length,
      })),
    [stats],
  )

  const curves = useMemo(() => {
    const many = stats.length > 1
    const thin = many ? { width: 1, opacity: 0.45 } : {}
    return [
      {
        name: many ? 'mean |ΔW| / h, each path' : 'mean |ΔW| / h',
        ...joinPaths(stats.map((st) => ({ x: KS, y: st.map((s) => s.quot) }))),
        colour: tk.tab0,
        ...thin,
      },
      {
        name: many ? 'Σ (ΔW)², each path' : 'Σ (ΔW)²',
        ...joinPaths(stats.map((st) => ({ x: KS, y: st.map((s) => s.qv) }))),
        colour: tk.tab1,
        ...thin,
      },
      ...(many
        ? [
            { name: 'mean |ΔW| / h, average', x: KS, y: avg.map((s) => s.quot), colour: tk.tab0 },
            { name: 'Σ (ΔW)², average', x: KS, y: avg.map((s) => s.qv), colour: tk.tab1 },
          ]
        : []),
      {
        name: '√(2 / (π h))',
        x: KS,
        y: KS.map((kk) => Math.sqrt((2 * 2 ** kk) / Math.PI)),
        dash: 'dashed' as const,
        colour: tk.muted,
        width: 1,
        opacity: 0.7,
      },
      { name: 'T = 1', x: [1, 16], y: [1, 1], dash: 'dashed' as const, colour: tk.fg },
    ]
  }, [stats, avg, tk])

  const now = avg[state.k - 1]
  const qvs = stats.map((st) => st[state.k - 1].qv)
  const many = state.count > 1

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'k', limits: [1, 16] },
        y: { label: 'value', scale: 'log', limits: [0.02, 300] },
      }),
    [curves],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why ordinary calculus fails on a Brownian path"
      caption="Brownian paths on $[0, 1]$, each sampled with step $h = 2^{-k}$; the paths field sets how many. With several paths each one is a light line and the solid lines average them. The average slope $|\Delta W|/h$ grows like $1/\sqrt{h}$ without limit on every path, so no path has a derivative. The sum of squared increments settles at 1, the length of the interval, and the paths bunch ever closer around it as $h$ shrinks: over a step of length $h$, $(\Delta W)^2$ is about $h$. Drag the vertical line or use the field to change $k$. The $y$ axis is logarithmic."
      controls={
        <>
          <NumberField
            label="k (step h = 2⁻ᵏ)"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={16}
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
        { label: 'h', value: formatNumber(2 ** -state.k) },
        { label: many ? 'mean |ΔW| / h (average)' : 'mean |ΔW| / h', value: formatNumber(now.quot) },
        { label: many ? 'Σ (ΔW)² (average)' : 'Σ (ΔW)²', value: formatNumber(now.qv) },
        ...(many
          ? [
              {
                label: 'Σ (ΔW)² range over paths',
                value: `${formatNumber(Math.min(...qvs))} – ${formatNumber(Math.max(...qvs))}`,
              },
            ]
          : []),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab2}
            axis="x"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={16}
            step={1}
            label="k"
          />
        }
      />
    </FigureFrame>
  )
}

const box = { shape: 'box' as const, w: 3.4, h: 1.1 }
const spec: DiagramSpec = {
  unit: 40,
  nodes: [
    { id: 'bm', x: 1.5, y: 1, ...box, label: 'Brownian motion', tone: 'neutral' },
    { id: 'ito', x: 5.5, y: 1, ...box, label: 'Itô integral', tone: 0 },
    { id: 'lemma', x: 9.5, y: 1, ...box, label: "Itô's lemma", tone: 0 },
    { id: 'sde', x: 13.5, y: 1, ...box, label: 'SDEs', tone: 0 },
    { id: 'fp', x: 9.5, y: 3.5, ...box, label: 'Fokker–Planck', tone: 1 },
    { id: 'ou', x: 13.5, y: 3.5, ...box, label: 'Ornstein–Uhlenbeck', tone: 1 },
    { id: 'em', x: 17.5, y: 3.5, ...box, label: 'Euler–Maruyama', tone: 1 },
    { id: 'rev', x: 5.5, y: 6, ...box, label: 'reverse-time SDE', tone: 2 },
    { id: 'pf', x: 9.5, y: 6, ...box, label: 'probability-flow ODE', tone: 2 },
    { id: 'tw', x: 13.5, y: 6, ...box, label: "Tweedie's formula", tone: 2 },
    { id: 'diff', x: 9.5, y: 8.5, shape: 'box', w: 5, h: 1.1, label: 'diffusion models', highlight: true },
  ],
  edges: [
    { from: 'bm', to: 'ito' },
    { from: 'ito', to: 'lemma' },
    { from: 'lemma', to: 'sde' },
    { from: 'sde:s', to: 'ou:n' },
    { from: 'sde:e', to: 'em:n', via: [[17.5, 1]] },
    { from: 'lemma:s', to: 'fp:n' },
    { from: 'fp:w', to: 'rev:n', via: [[5.5, 3.5]] },
    { from: 'fp:s', to: 'pf:n' },
    { from: 'ou:s', to: 'tw:n', dashed: true },
    {
      from: 'rev:s',
      to: 'diff:n',
      via: [
        [5.5, 7.25],
        [9.5, 7.25],
      ],
    },
    { from: 'pf:s', to: 'diff:n' },
    {
      from: 'tw:s',
      to: 'diff:n',
      via: [
        [13.5, 7.25],
        [9.5, 7.25],
      ],
    },
  ],
}

/** The order of ideas in this section, from Brownian motion to diffusion models. */
export function SectionMap() {
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The route from Brownian motion to diffusion models"
      caption="Each box is a note in this section; an arrow means the idea at its tail is used to build the idea at its head. Itô's lemma drives everything below it: it gives the Fokker–Planck equation for densities, which in turn gives the reverse-time SDE and the probability-flow ODE. The Ornstein–Uhlenbeck process is the forward noising process of a diffusion model, and Tweedie's formula turns its denoiser into a score."
    >
      <Diagram
        spec={spec}
        ariaLabel="Map of the stochastic calculus section: Brownian motion, Itô integral, Itô's lemma, SDEs, then Fokker–Planck, Ornstein–Uhlenbeck and Euler–Maruyama, then reverse-time SDE, probability-flow ODE and Tweedie's formula, all feeding diffusion models"
      />
    </FigureFrame>
  )
}
