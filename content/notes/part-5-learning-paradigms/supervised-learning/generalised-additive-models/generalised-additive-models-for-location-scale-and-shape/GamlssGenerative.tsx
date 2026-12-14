import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { band, cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import {
  alongAxis,
  DraggablePoints,
  FigureFrame,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { families } from 'omai-engine/dists'
import { bsplineBasis, extendKnots, grevilleAbscissae } from 'omai-engine/nn'
import { linspace, matmul, toFlat } from 'omai-engine/tensor'
import { distributionalFamily, onValid, type FamilyName, type ParameterName } from '../_shared/distributional-families'

type LinkName = families.LinkName
type DistributionalFamilyName = FamilyName

const GRID = Array.from(toFlat(linspace(0, 1, 121)))
const DEGREE = 3
// Breaks 0, 1/3, 2/3, 1 with the boundary knots repeated: a clamped cubic knot vector.
const KNOTS = extendKnots(toFlat(linspace(0, 1, 4)).slice(1, -1), 0, 1, DEGREE)
/** Six cubic B-splines on [0, 1]; each coefficient is a control point at its Greville abscissa. */
const BASIS = bsplineBasis(GRID, KNOTS, DEGREE)
const CONTROL_X = Array.from(toFlat(grevilleAbscissae(KNOTS, DEGREE)))
const SYMBOL = { mu: '$\\mu$', sigma: '$\\sigma$', nu: '$\\nu$' } as const
const CENTILES = [0.03, 0.1, 0.25, 0.75, 0.9, 0.97]

/** Each family's parameter curves in response space, from which the starting control points are taken. */
const DEFAULTS: Record<DistributionalFamilyName, ((x: number) => number)[]> = {
  normal: [(x) => 2 + 1.5 * Math.sin(1.5 * Math.PI * x), (x) => 0.3 + 0.9 * x * x],
  'student-t': [(x) => 2 + 1.5 * Math.sin(1.5 * Math.PI * x), (x) => 0.3 + 0.9 * x * x, () => 3],
  'box-cox-cole-green': [(x) => 5 + 10 * x, (x) => 0.1 + 0.15 * x, (x) => 1 - 2 * x],
  gamma: [(x) => 2 + 4 * x, (x) => 0.3 + 0.4 * x],
  poisson: [(x) => 2 + 10 * x * x],
}

const FAMILY_OPTIONS: { value: DistributionalFamilyName; label: string }[] = [
  { value: 'normal', label: 'Normal' },
  { value: 'student-t', label: 'Student t' },
  { value: 'box-cox-cole-green', label: 'BCCG (LMS)' },
  { value: 'gamma', label: 'Gamma' },
  { value: 'poisson', label: 'Poisson' },
]
/** The links each family's parameters offer in the figure; the first is the default. */
const LINKS: Record<DistributionalFamilyName, Partial<Record<ParameterName, LinkName[]>>> = {
  normal: { mu: ['identity', 'log'], sigma: ['log', 'identity'] },
  'student-t': { mu: ['identity', 'log'], sigma: ['log', 'identity'], nu: ['log', 'identity'] },
  'box-cox-cole-green': { mu: ['identity', 'log'], sigma: ['log', 'identity'], nu: ['identity'] },
  gamma: { mu: ['log', 'identity'], sigma: ['log', 'identity'] },
  poisson: { mu: ['log', 'identity', 'sqrt'] },
}
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2][k] ?? t.fg
const fitted = (vs: number[]): Range => niceRange(padRange(extentOf(vs.filter(Number.isFinite)) ?? [0, 1], 0.04))
/** Several curves on GRID as one NaN-broken curve, so they share one legend entry. */
const joined = (ys: number[][]) => ({
  x: ys.flatMap((_, i) => (i === 0 ? GRID : [NaN, ...GRID])),
  y: ys.flatMap((y, i) => (i === 0 ? y : [NaN, ...y])),
})

export function GamlssGenerative() {
  const { values, set } = useParams({
    family: 'normal' as DistributionalFamilyName,
    centiles: false as boolean,
    density: false as boolean,
  })
  const [linkPicks, setLinkPicks] = useState<Record<string, LinkName>>({})
  const tk = useTokens()

  const name = values.family
  const family = useMemo(() => distributionalFamily(name), [name])
  const linkNames = family.parameters.map((p) => linkPicks[`${name}.${p}`] ?? LINKS[name][p]?.[0] ?? 'identity')
  const key = `${name}|${linkNames.join(',')}`
  const links = useMemo(
    () =>
      key
        .split('|')[1]
        .split(',')
        .map((l) => families.linkByName(l as LinkName)),
    [key],
  )

  const [edits, setEdits] = useState<Record<string, number[][]>>({})
  const control = useMemo(
    () =>
      edits[key] ??
      DEFAULTS[name].map((f, k) =>
        Array.from(toFlat(links[k].link(CONTROL_X.map((x) => f(Math.min(Math.max(x, 0.01), 0.99)))))),
      ),
    [edits, key, name, links],
  )
  const move = (k: number, j: number, y: number) =>
    setEdits((e) => ({
      ...e,
      [key]: control.map((c, kk) => (kk === k ? c.map((v, jj) => (jj === j ? Math.min(20, Math.max(-20, y)) : v)) : c)),
    }))

  const curves = useMemo(() => {
    const eta = control.map((c) => Array.from(toFlat(matmul(BASIS, c))))
    const theta = eta.map((e, k) => Array.from(toFlat(links[k].inverse(e))))
    const { valid, safe } = onValid(family, theta)
    const nan = (v: number[]) => v.map((x, i) => (valid[i] ? x : NaN))
    const mean = nan(family.mean(safe))
    const sd = nan(family.variance(safe).map(Math.sqrt))
    const median = nan(family.quantile(0.5, safe))
    const centiles = CENTILES.map((p) => nan(family.quantile(p, safe)))
    return { eta, theta, safe, valid, mean, sd, median, centiles }
  }, [control, links, family])

  const yLimits = useMemo(() => {
    const lo = Math.min(...curves.centiles[0].filter(Number.isFinite))
    const hi = Math.max(...curves.centiles[5].filter(Number.isFinite))
    const pad = 0.25 * (hi - lo || 1)
    return [lo - pad, hi + pad] as const
  }, [curves])

  const density = useMemo(() => {
    if (!values.density) return null
    const pick = GRID.map((_, i) => i).filter((i) => i % 2 === 0)
    const xs = pick.map((i) => GRID[i])
    const discrete = family.support === 'non-negative-integers'
    const ys = discrete
      ? Array.from({ length: Math.max(2, Math.ceil(yLimits[1]) + 1) }, (_, i) => i)
      : Array.from({ length: 100 }, (_, i) => yLimits[0] + ((i + 0.5) * (yLimits[1] - yLimits[0])) / 100)
    const theta = curves.safe.map((t) => pick.map((i) => t[i]))
    const z = ys.map((y) => family.logPdf(y, theta).map((l, j) => (curves.valid[pick[j]] ? Math.exp(l) : NaN)))
    return { xs, ys, z }
  }, [values.density, family, curves, yLimits])

  const invalid = curves.valid.filter((v) => !v).length / GRID.length
  const upper = curves.mean.map((m, i) => m + 2 * curves.sd[i])
  const lower = curves.mean.map((m, i) => m - 2 * curves.sd[i])

  // Fit, not hold: the axes follow the band and the curves as they are reshaped, frozen during a drag.
  const yFit = fitted([...upper, ...lower, ...curves.median, ...(values.centiles ? curves.centiles.flat() : [])])
  const etaFit = fitted([...curves.eta.flat(), ...control.flat()])
  const [frozen, setFrozen] = useState<{ y: Range; eta: Range } | null>(null)
  const yRange = frozen?.y ?? yFit
  const etaRange = frozen?.eta ?? etaFit

  const surface = useMemo(
    () =>
      density
        ? heatmap(density.z, {
            x: density.xs,
            y: density.ys,
            ramp: palette.sequential,
            colourBar: false,
            opacity: 0.8,
            label: 'density',
            name: 'density',
          })
        : null,
    [density],
  )
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(surface ? [surface] : []),
          band([{ name: 'mean ± 2 sd', x: GRID, lower, upper, colour: tk.tab0, opacity: 0.15 }]),
          lines([
            { name: 'mean', x: GRID, y: curves.mean, colour: tk.tab0 },
            { name: 'median', x: GRID, y: curves.median, colour: tk.fg, dash: 'dashed' },
            ...(values.centiles
              ? [{ name: 'centiles 3–97', ...joined(curves.centiles), colour: tk.muted, width: 1 }]
              : []),
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: yRange } },
      ),
    [surface, lower, upper, curves, values.centiles, yRange, tk],
  )
  const buildEta = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            family.parameters.map((p, k) => ({
              name: `$\\eta$ for ${SYMBOL[p]} (${linkNames[k]} link)`,
              x: GRID,
              y: curves.eta[k],
              colour: slotColour(tk, k),
            })),
          ),
          points(
            family.parameters.map((p, k) => ({
              name: `$\\eta$ for ${SYMBOL[p]} (${linkNames[k]} link)`,
              x: CONTROL_X,
              y: control[k],
              colour: slotColour(tk, k),
            })),
          ),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: 'link scale $\\eta_k(x)$', limits: etaRange } },
      ),
    [family, linkNames, curves, control, etaRange, tk],
  )

  const J = CONTROL_X.length
  const handlePoints = useMemo(
    () => control.flatMap((c) => c.map((v, j): [number, number] => [CONTROL_X[j], v])),
    [control],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="GAMLSS as a generative model"
      caption="Each distribution parameter is a cubic B-spline in $x$ on the link scale, $\eta_k(x) = \sum_j c_{kj} B_j(x)$. The lower panel draws every $\eta_k$ together, one colour per parameter; drag any control point $c_{kj}$ up or down, and $\theta_k(x) = g_k^{-1}(\eta_k(x))$ follows. The top panel shows the conditional distribution of $y$: the mean $\pm 2$ standard deviations (band), the median (ink dashed) and, as options, the 3rd to 97th centiles and the density. Dragging $\sigma$'s points widens or narrows the band without moving the mean. Moving $\nu$ (Student t: tail weight; BCCG: skewness) changes the centiles' spacing. With a log link $\sigma$ stays positive however far $\eta_2$ is dragged down; with the identity link the distribution is undefined wherever $\sigma \le 0$. The mean is not drawn where it does not exist (Student t with $\nu \le 1$; BCCG with $-1 \le \nu < 0$, whose upper tail is Pareto of index $|\nu|$), nor the band where the variance does not exist ($\nu \le 2$; $-2 \le \nu < 0$)."
      controls={
        <>
          <Select label="family" value={name} options={FAMILY_OPTIONS} onChange={(v) => set({ family: v })} />
          {family.parameters.map((p, k) => (
            <Select
              key={`${name}.${p}`}
              label={`${SYMBOL[p]} link`}
              value={linkNames[k]}
              options={(LINKS[name][p] ?? ['identity']).map((l) => ({ value: l, label: l }))}
              onChange={(v) => setLinkPicks((picks) => ({ ...picks, [`${name}.${p}`]: v }))}
            />
          ))}
          <Toggle label="centile curves" value={values.centiles} onChange={(v) => set({ centiles: v })} />
          <Toggle label="density" value={values.density} onChange={(v) => set({ density: v })} />
        </>
      }
      readouts={[
        { label: 'family', value: family.abbreviation },
        { label: 'share of $x$ where $\\theta$ is valid', value: `${Math.round(100 * (1 - invalid))}%` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={buildResponse} />
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.6}
          build={buildEta}
          overlay={
            <DraggablePoints
              points={handlePoints}
              constrainEach={(i) => alongAxis('y', CONTROL_X[i % J])}
              colour={(i) => slotColour(tk, Math.floor(i / J))}
              onActive={(i) => setFrozen(i >= 0 ? { y: yRange, eta: etaRange } : null)}
              onChange={(pts) => {
                const i = pts.findIndex((p, n) => p !== handlePoints[n])
                if (i >= 0) move(Math.floor(i / J), i % J, pts[i][1])
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
