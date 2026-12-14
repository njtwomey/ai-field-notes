import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** Schedules of Song et al. (2021): β(t) linear from 0.1 to 20 on [0, 1]; σ(t) = 0.01 · 5000ᵗ, from 0.01 to 50. */
const B_MIN = 0.1
const B_MAX = 20
const S_MIN = 0.01
const S_MAX = 50
const TS = toFlat(linspace(0.002, 1, 250))
const intBeta = (t: number) => B_MIN * t + 0.5 * (B_MAX - B_MIN) * t * t

type Sde = 'vp' | 'subvp' | 've'
const KERNELS: Record<Sde, { label: string; m: (t: number) => number; s: (t: number) => number }> = {
  vp: { label: 'VP', m: (t) => Math.exp(-intBeta(t) / 2), s: (t) => Math.sqrt(1 - Math.exp(-intBeta(t))) },
  subvp: { label: 'sub-VP', m: (t) => Math.exp(-intBeta(t) / 2), s: (t) => 1 - Math.exp(-intBeta(t)) },
  ve: {
    label: 'VE',
    m: () => 1,
    s: (t) => Math.sqrt(Math.max(S_MIN ** 2 * (S_MAX / S_MIN) ** (2 * t) - S_MIN ** 2, 0)),
  },
}
/** Time grid of the sample paths, from x₀ at t = 0. */
const PATH_TS = [0, ...TS]
/** Largest |x| on the path panel for each SDE; VE paths reach about ±100 at t = 1. */
const PATH_RANGE: Record<Sde, [number, number]> = { vp: [-3.5, 3.5], subvp: [-3.5, 3.5], ve: [-120, 120] }

/**
 * One path of the forward SDE from x₀, sampled with the exact transition. Every one of the three SDEs is linear, so
 * x_t | x_u ~ N(r x_u, s(t)² − r² s(u)²) with r = m(t)/m(u): the variance at t is the variance at u, scaled by r²,
 * plus the variance added between u and t. `z` holds one standard normal per step.
 */
function forwardPath(k: (typeof KERNELS)[Sde], x0: number, z: Float64Array) {
  const y = [x0]
  for (let i = 1; i < PATH_TS.length; i++) {
    const u = PATH_TS[i - 1]
    const t = PATH_TS[i]
    const r = k.m(t) / k.m(u)
    const su = u === 0 ? 0 : k.s(u)
    y.push(r * y[i - 1] + Math.sqrt(Math.max(k.s(t) ** 2 - r * r * su * su, 0)) * z[i - 1])
  }
  return y
}

const STEP_CHOICES = ['50', '200', '1000'] as const
type Steps = (typeof STEP_CHOICES)[number]
const SDE_OPTIONS: { value: Sde; label: string }[] = (Object.keys(KERNELS) as Sde[]).map((s) => ({
  value: s,
  label: KERNELS[s].label,
}))
const STEP_OPTIONS: { value: Steps; label: string }[] = STEP_CHOICES.map((s) => ({ value: s, label: s }))
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

/**
 * The transition kernel x_t | x₀ ~ N(m(t) x₀, s(t)²) of the three SDE families, with DDPM's discrete √ᾱ_i and
 * √(1 − ᾱ_i) for the matching linear schedule β_i = β(t_i)/N overlaid on the VP curves.
 */
export function NoiseSchedules() {
  const tk = useTokens()
  const { values: state, set } = useParams({ sde: 'vp' as Sde, steps: '50' as Steps, x0: 1, count: 10 })
  const n = Number(state.steps)

  // One noise stream per path, shared by the three SDEs, so switching the SDE keeps the draws and raising the count
  // adds paths without changing the others.
  const noise = useMemo(
    () =>
      Array.from({ length: state.count }, (_, k) => {
        const rs = new Generator(keyFromPath(0, 61 * 1000 + k))
        return Float64Array.from({ length: PATH_TS.length - 1 }, () => item(rs.normal([])))
      }),
    [state.count],
  )

  const pathCurves = useMemo(() => {
    const k = KERNELS[state.sde]
    const mean = PATH_TS.map((t) => k.m(t) * state.x0)
    const sd = PATH_TS.map((t) => (t === 0 ? 0 : k.s(t)))
    const paths = noise.map((z) => ({ x: PATH_TS, y: forwardPath(k, state.x0, z) }))
    const x: number[] = []
    const y: number[] = []
    for (const p of paths) {
      x.push(...p.x, NaN)
      y.push(...p.y, NaN)
    }
    const band = [1, -1].flatMap((sign) => [...PATH_TS.map((_, i) => mean[i] + 2 * sign * sd[i]), NaN])
    return [
      { name: 'sample paths', x, y, colour: tk.tab2, ...(paths.length > 1 ? { width: 1, opacity: 0.45 } : {}) },
      { name: 'mean $m(t) x_0$', x: PATH_TS, y: mean, colour: tk.tab0 },
      { name: 'mean $\\pm 2 s(t)$', x: [...PATH_TS, NaN, ...PATH_TS, NaN], y: band, colour: tk.tab1 },
    ]
  }, [state.sde, state.x0, noise, tk])

  const ddpm = useMemo(() => {
    const t: number[] = []
    const m: number[] = []
    const s: number[] = []
    let ab = 1
    let gap = 0
    const every = Math.max(1, Math.round(n / 50))
    for (let i = 1; i <= n; i++) {
      const beta = (B_MIN + ((B_MAX - B_MIN) * (i - 1)) / (n - 1)) / n
      ab *= 1 - beta
      gap = Math.max(gap, Math.abs(Math.sqrt(ab) - KERNELS.vp.m(i / n)))
      if (i % every === 0) {
        t.push(i / n)
        m.push(Math.sqrt(ab))
        s.push(Math.sqrt(1 - ab))
      }
    }
    return { t, m, s, gap }
  }, [n])

  const scaleLayers = useMemo(() => {
    const k = KERNELS[state.sde]
    const curves = lines([
      { name: 'signal scale $m(t)$', x: TS, y: TS.map(k.m), colour: tk.tab0 },
      { name: 'noise scale $s(t)$', x: TS, y: TS.map(k.s), colour: tk.tab1 },
    ])
    if (state.sde !== 'vp') return [curves]
    return [
      curves,
      points([
        { name: `DDPM $\\sqrt{\\bar{\\alpha}_i}$, $N$ = ${n}`, x: ddpm.t, y: ddpm.m, colour: tk.fg },
        { name: `DDPM $\\sqrt{1 - \\bar{\\alpha}_i}$, $N$ = ${n}`, x: ddpm.t, y: ddpm.s, colour: tk.muted },
      ]),
    ]
  }, [state.sde, n, ddpm, tk])

  const k = KERNELS[state.sde]
  const buildScales = useCallback(
    (fig: Figure) =>
      cartesian(scaleLayers, {
        figure: fig,
        x: { label: '$t$', limits: [0, 1] },
        y: { label: 'scale', scale: 'log', limits: [0.001, 100] },
      }),
    [scaleLayers],
  )
  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(pathCurves),
          points([{ x: [0], y: [state.x0], symbol: 'none', labels: ['$x_0$'], labelOffset: [8, -10] }]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, 1] }, y: { label: '$x_t$', limits: PATH_RANGE[state.sde] } },
      ),
    [pathCurves, state.x0, state.sde],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How the three forward SDEs noise a data point"
      caption="Each forward SDE turns $x_0$ into $x_t \sim \mathcal{N}(m(t) x_0, s(t)^2)$. The variance-preserving (VP) SDE shrinks the signal while the noise grows to 1; the sub-VP SDE uses the same shrinkage with less noise at every time; the variance-exploding (VE) SDE keeps the signal and grows the noise to 50. Schedules are those of Song et al. (2021); the y axis is logarithmic. In the VP view the dots are DDPM's $\sqrt{\bar{\alpha}_i}$ and $\sqrt{1 - \bar{\alpha}_i}$ for $N$ steps of the matching discrete schedule: they approach the SDE curves as $N$ grows. Below, sample paths of each forward SDE from the data point $x_0$ (drag it at $t = 0$), drawn as light lines, with the mean $m(t) x_0$ and the band of $\pm 2 s(t)$; the paths field sets how many. The VP and sub-VP paths forget $x_0$ and settle in a band of fixed width; the VE paths keep $x_0$ as their mean and spread to about $\pm 100$ (note the wider axis)."
      controls={
        <>
          <Choice label="forward SDE" value={state.sde} options={SDE_OPTIONS} onChange={(v) => set({ sde: v })} />
          <Choice
            label="DDPM steps $N$"
            value={state.steps}
            options={STEP_OPTIONS}
            onChange={(v) => set({ steps: v })}
          />
          <NumberField
            label="data point $x_0$"
            value={state.x0}
            onChange={(v) => set({ x0: v })}
            min={-2}
            max={2}
            step={0.05}
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$m(1)$', value: formatNumber(k.m(1)) },
        { label: '$s(1)$', value: formatNumber(k.s(1)) },
        { label: 'max $|\\sqrt{\\bar{\\alpha}_i} - m(t_i)|$', value: formatNumber(ddpm.gap) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={buildScales} />
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.8}
          build={buildPaths}
          overlay={
            <DraggablePoints
              colour={tk.tab3}
              points={[[0, state.x0]]}
              labels={['x₀']}
              constrain={chain(alongAxis('y', 0), inBox([0, 0], [-2, 2]))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ x0: snap(p[1]) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
