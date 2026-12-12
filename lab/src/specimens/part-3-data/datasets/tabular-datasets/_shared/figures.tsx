import { useCallback, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import {
  anisotropicBlobs,
  anscombe,
  arma,
  blobs,
  checkerboard,
  circles,
  clickLogs,
  curve,
  digitFont,
  dishonestCasino,
  dopplerCurve,
  iris,
  lineData,
  moons,
  oldFaithful,
  rings,
  sCurve,
  seasonalSeries,
  shapes,
  sincCurve,
  sineCurve,
  spirals,
  stepCurve,
  swissRoll,
  xor,
  zipfianCatalogue,
} from 'omai-engine/datasets'
import { bernoulli, keyFromPath, normal } from 'omai-engine/random'
import { exp, mul, pow, square, sub, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { band, cartesian, heatmap, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { extentOf, niceRange, padRange } from 'omai-render/figure'

const flat = (v: unknown) => Array.from(toFlat(v as Value))
const rowsOf = (v: unknown) => toArray(v as Value) as number[][]
const fit = (values: readonly number[]) => niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [0, 1], 0.05))

/** A scatter per class, coloured by slot, from rows and integer labels. */
function classSets(
  t: ReturnType<typeof useTokens>,
  rows: readonly (readonly number[])[],
  labels: readonly number[],
  names: readonly string[],
  dims: readonly [number, number] = [0, 1],
): PointSet[] {
  const classes = names.length > 0 ? names.length : Math.max(0, ...labels) + 1
  return Array.from({ length: classes }, (_, c) => {
    const ids = labels.flatMap((y, i) => (y === c ? [i] : []))
    return {
      name: names[c] ?? `class ${c}`,
      x: ids.map((i) => rows[i]?.[dims[0]] ?? 0),
      y: ids.map((i) => rows[i]?.[dims[1]] ?? 0),
      colour: slot(t, c),
      size: 6,
    }
  }).filter((s) => s.x.length > 0)
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. A gallery of 2-D generators.

const GENERATORS = {
  moons: { label: 'moons', noise: { label: 'noise sd', min: 0, max: 0.4, initial: 0.1 } },
  circles: { label: 'circles', noise: { label: 'noise sd', min: 0, max: 0.3, initial: 0.05 } },
  rings: { label: 'rings', noise: { label: 'noise sd', min: 0.001, max: 0.5, initial: 0.1 } },
  spirals: { label: 'spirals', noise: { label: 'noise sd', min: 0.005, max: 0.2, initial: 0.03 } },
  xor: { label: 'XOR (Gaussian)', noise: { label: 'cluster sd', min: 0.05, max: 1, initial: 0.4 } },
  checkerboard: { label: 'checkerboard', noise: null },
  blobs: { label: 'blobs', noise: { label: 'cluster sd', min: 0.2, max: 4, initial: 1 } },
  anisotropic: { label: 'anisotropic blobs', noise: { label: 'cluster sd', min: 0.2, max: 4, initial: 1 } },
} as const
type GeneratorKey = keyof typeof GENERATORS
const GENERATOR_OPTIONS = (Object.keys(GENERATORS) as GeneratorKey[]).map((value) => ({
  value,
  label: GENERATORS[value].label,
}))

function make(which: GeneratorKey, seed: number, n: number, noise: number) {
  const key = keyFromPath(0, 'gallery', seed)
  switch (which) {
    case 'moons':
      return generate(moons, { knobs: { n, noise, spacing: 'random' }, key })
    case 'circles':
      return generate(circles, { knobs: { n, noise, factor: 0.5 }, key })
    case 'rings':
      return generate(rings, { knobs: { n, noise }, key })
    case 'spirals':
      return generate(spirals, { knobs: { n, arms: 3, noise }, key })
    case 'xor':
      return generate(xor, { knobs: { n, noise }, key })
    case 'checkerboard':
      return generate(checkerboard, { knobs: { n }, key })
    case 'blobs':
      return generate(blobs, { knobs: { n, clusterStd: noise }, key })
    default:
      return generate(anisotropicBlobs, { knobs: { n, clusterStd: noise }, key })
  }
}

export function GallerySpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    dataset: 'moons' as GeneratorKey,
    noise: GENERATORS.moons.noise.initial as number,
    n: 300,
    seed: 0,
  })
  const { dataset: generator, n, seed } = values
  const spec = GENERATORS[generator]
  const noise = spec.noise ? Math.min(spec.noise.max, Math.max(spec.noise.min, values.noise)) : 0
  const data = useMemo(() => make(generator, seed, n, noise), [generator, seed, n, noise])
  const rows = useMemo(() => rowsOf(data.data.x), [data])
  const labels = useMemo(() => flat(data.data.y).map(Math.round), [data])
  const sets = useMemo(() => classSets(t, rows, labels, data.data.classes ?? []), [t, rows, labels, data])
  const key = `${generator}:${seed}`
  const xRange = useHeldRange(fit(rows.map((r) => r[0] ?? 0)), key)
  const yRange = useHeldRange(fit(rows.map((r) => r[1] ?? 0)), key)
  const build = useCallback(
    (fig: Figure) =>
      cartesian([points(sets)], {
        figure: fig,
        aspect: 'equal',
        x: { label: data.data.featureNames?.[0] ?? 'x₀', limits: xRange },
        y: { label: data.data.featureNames?.[1] ?? 'x₁', limits: yRange },
      }),
    [sets, data, xRange, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Seeded 2-D datasets"
      purpose="The same key gives the same points: a new seed redraws everything."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="1 · generator"
            value={generator}
            options={GENERATOR_OPTIONS}
            onChange={(v) => set({ dataset: v, noise: GENERATORS[v].noise?.initial ?? 0 })}
          />
          {spec.noise && (
            <NumberField
              label={spec.noise.label}
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={spec.noise.min}
              max={spec.noise.max}
              step={0.01}
            />
          )}
          <NumberField
            label="2 · points n"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={10}
            integer
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={9999}
            step={1}
            integer
          />
        </div>
      }
      readouts={[
        { label: 'key', value: `gallery/${seed}` },
        { label: 'x', value: (data.data.x.shape as readonly number[]).join(' × ') },
        { label: 'classes', value: data.data.classes?.length ?? 0 },
      ]}
      caption={`omai ${data.data.meta.name}: ${data.data.meta.description} Axes hold while the noise and n move; a new generator or seed refits them.`}
    >
      <ResponsiveChart square build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Manifolds in three dimensions.

export function ManifoldSpecimen() {
  const { values, set } = useParams({ which: 'swiss' as 'swiss' | 's' })
  const which = values.which
  const data = useMemo(
    () => generate(which === 'swiss' ? swissRoll : sCurve, { knobs: { n: 800 }, key: keyFromPath(0, 'manifold') }),
    [which],
  )
  const rows = useMemo(() => rowsOf(data.data.x), [data])
  const along = useMemo(() => flat(data.data.y), [data])
  const view = useCallback(
    (a: number, b: number, xl: string, yl: string, equal: boolean) => (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 't along the sheet',
              x: rows.map((r) => r[a] ?? 0),
              y: rows.map((r) => r[b] ?? 0),
              values: along,
              size: 5,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          ...(equal ? { aspect: 'equal' as const } : {}),
          x: { label: xl, limits: fit(rows.map((r) => r[a] ?? 0)) },
          y: { label: yl, limits: fit(rows.map((r) => r[b] ?? 0)) },
        },
      ),
    [rows, along],
  )
  const top = useMemo(() => view(0, 2, 'x', 'z', true), [view])
  const side = useMemo(() => view(0, 1, 'x', 'y', false), [view])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Swiss roll and the S-curve"
      purpose="A flat 2-D sheet rolled or bent in three dimensions: neighbours along the sheet (similar colour) can be far apart in space, which is what a manifold embedding must undo."
      controls={
        <Select
          label="manifold"
          value={which}
          options={[
            { value: 'swiss' as const, label: 'Swiss roll' },
            { value: 's' as const, label: 'S-curve' },
          ]}
          onChange={(v) => set({ which: v })}
        />
      }
      caption={`omai ${data.data.meta.name}: ${data.data.meta.description} Colour is the coordinate t along the sheet. Left: seen from above (x, z), where the roll's turns are visible; right: from the side (x, y), the sheet's width.`}
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart square build={top} />
        <ResponsiveChart square build={side} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Real data.

const IRIS = iris()
const IRIS_ROWS = rowsOf(IRIS.x)
const IRIS_LABELS = flat(IRIS.y).map(Math.round)
const FAITHFUL = oldFaithful().data
const FAITHFUL_ROWS = rowsOf(FAITHFUL.x)
const ANSCOMBE = ([1, 2, 3, 4] as const).map((k) => ({ name: `set ${k}`, data: anscombe(k) }))
const IRIS_FEATURES = IRIS.featureNames.map((label, value) => ({ value, label }))
const LINE = { x: [3, 20], y: [4.5, 13] }

export function RealDataSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ fx: 2 as number, fy: 3 as number })
  const { fx, fy } = values
  const irisSets = useMemo(() => classSets(t, IRIS_ROWS, IRIS_LABELS, IRIS.classes, [fx, fy]), [t, fx, fy])
  const buildIris = useCallback(
    (fig: Figure) =>
      cartesian([points(irisSets)], {
        figure: fig,
        x: { label: IRIS.featureNames[fx] ?? '', limits: fit(IRIS_ROWS.map((r) => r[fx] ?? 0)) },
        y: { label: IRIS.featureNames[fy] ?? '', limits: fit(IRIS_ROWS.map((r) => r[fy] ?? 0)) },
      }),
    [irisSets, fx, fy],
  )
  const buildFaithful = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'eruptions',
              x: FAITHFUL_ROWS.map((r) => r[0] ?? 0),
              y: FAITHFUL_ROWS.map((r) => r[1] ?? 0),
              colour: t.tab0,
              size: 5,
            },
          ]),
        ],
        { figure: fig, legend: false, x: { label: 'eruption (min)' }, y: { label: 'waiting (min)' } },
      ),
    [t],
  )
  const anscombeBuilders = useMemo(
    () =>
      ANSCOMBE.map(
        ({ name, data }) =>
          (fig: Figure) =>
            cartesian(
              [
                points([{ name, x: flat(data.x), y: flat(data.y), colour: slot(t, 0), size: 7 }]),
                lines([{ name: 'y = 3 + x/2', x: LINE.x, y: LINE.y, colour: slot(t, 1), dash: 'dashed' }]),
              ],
              {
                figure: fig,
                title: name,
                legend: false,
                x: { label: 'x', limits: [2, 20] },
                y: { label: 'y', limits: [2, 14] },
              },
            ),
      ),
    [t],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Iris and Old Faithful"
        purpose="Two embedded datasets with visible structure: petal length and width split the three Iris species, and Old Faithful's eruptions fall into a short-wait and a long-wait cluster."
        controls={
          <div className="flex flex-wrap items-end gap-3">
            <Select label="Iris x" value={fx} options={IRIS_FEATURES} onChange={(v) => set({ fx: v })} />
            <Select label="Iris y" value={fy} options={IRIS_FEATURES} onChange={(v) => set({ fy: v })} />
          </div>
        }
        caption={`Left: Iris (omai iris), two of its four measurements, coloured by species. Right: Old Faithful (omai oldFaithful), eruption length against the wait before it. ${IRIS.meta.source ?? ''}. ${FAITHFUL.meta.source ?? ''}.`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.2} build={buildIris} />
          <ResponsiveChart aspect={1.2} build={buildFaithful} />
        </div>
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="Anscombe's quartet"
        purpose="Four sets with the same means, variances, correlation and least-squares line y = 3 + x/2, and four different shapes: summary statistics do not describe a dataset."
        caption={`omai anscombe(1–4). The dashed line is the least-squares fit, the same for all four. ${ANSCOMBE[0]?.data.meta.source ?? ''}`}
      >
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {anscombeBuilders.map((b, i) => (
            <ResponsiveChart key={i} aspect={1.4} build={b} />
          ))}
        </div>
      </FigureFrame>
    </>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Regression functions.

const FUNCTIONS = ['sine', 'linear', 'cubic', 'step', 'sinc', 'bump', 'doppler'] as const
type RegressionFunction = (typeof FUNCTIONS)[number]

/** The clean curve f at n random inputs (an omai generator or `curve` with no noise), sorted by x. */
function cleanCurve(fn: RegressionFunction, n: number) {
  const key = keyFromPath(0, 'regression', fn)
  const knobs = { n, noise: 0 }
  const g =
    fn === 'sine'
      ? generate(sineCurve, { knobs, key })
      : fn === 'linear'
        ? generate(lineData, { knobs, key })
        : fn === 'step'
          ? generate(stepCurve, { knobs: { ...knobs, steps: 3 }, key })
          : fn === 'sinc'
            ? generate(sincCurve, { knobs, key })
            : fn === 'doppler'
              ? generate(dopplerCurve, { knobs, key })
              : fn === 'cubic'
                ? curve(key, { fn: (x) => sub(pow(x, 3), x), range: [-1.5, 1.5], n, noise: 0, name: 'cubic' })
                : curve(key, { fn: (x) => exp(mul(square(x), -8)), range: [-1, 1], n, noise: 0, name: 'bump' })
  const x = flat(g.data.x)
  const f = flat(g.data.y)
  const order = x.map((_, i) => i).sort((a, b) => (x[a] ?? 0) - (x[b] ?? 0))
  return { x: order.map((i) => x[i] ?? 0), f: order.map((i) => f[i] ?? 0), description: g.data.meta.description }
}

export function RegressionSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ f: 'sine' as RegressionFunction, sd: 0.2, hetero: 2 })
  const { f: fn, sd, hetero } = values
  const clean = useMemo(() => cleanCurve(fn, 120), [fn])
  // y = f(x) + sd (1 + growth u) ε, with u the position of x in its range (0 to 1) and ε standard normal.
  const eps = useMemo(() => flat(normal(keyFromPath(0, 'regression-noise', fn), [120])), [fn])
  const y = useMemo(() => {
    const lo = clean.x[0] ?? 0
    const span = (clean.x.at(-1) ?? 1) - lo || 1
    return clean.f.map((v, i) => v + sd * (1 + (hetero * ((clean.x[i] ?? 0) - lo)) / span) * (eps[i] ?? 0))
  }, [clean, eps, sd, hetero])
  const xRange = useHeldRange(fit(clean.x), fn)
  const yRange = useHeldRange(fit([...y, ...clean.f]), fn)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'y', x: clean.x, y, colour: slot(t, 0), size: 5 }]),
          lines([{ name: 'f(x)', x: clean.x, y: clean.f, colour: t.fg, width: 2 }]),
        ],
        { figure: fig, x: { label: 'x', limits: xRange }, y: { label: 'y', limits: yRange } },
      ),
    [clean, y, xRange, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Noisy regression functions"
      purpose="y = f(x) + ε, where the noise sd can grow along x (heteroscedastic): the scatter widens to the right, which a constant-variance model misreads."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="1 · function f"
            value={fn}
            options={FUNCTIONS.map((v) => ({ value: v, label: v }))}
            onChange={(v) => set({ f: v })}
          />
          <NumberField label="2 · noise sd" value={sd} onChange={(v) => set({ sd: v })} min={0} max={1} step={0.01} />
          <NumberField
            label="growth to the right"
            value={hetero}
            onChange={(v) => set({ hetero: v })}
            min={0}
            max={4}
            step={0.1}
          />
        </div>
      }
      caption={`${clean.description} The clean curve comes from omai (sineCurve, lineData, stepCurve, sincCurve, dopplerCurve, or curve for the cubic and the bump) with no noise; the noise sd grows linearly from sd at the left end to (1 + growth) sd at the right. Axes hold while the noise moves; a new f refits them.`}
    >
      <ResponsiveChart aspect={1.8} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Sequences: the casino and synthetic time series.

export function SequencesSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ toLoaded: 0.05, toFair: 0.1 })
  const { toLoaded, toFair } = values
  const casino = useMemo(() => {
    const g = generate(dishonestCasino, { knobs: { length: 300, toLoaded, toFair }, key: keyFromPath(0, 'casino') })
    // Faces 1 to 6 (the generator's symbols are indexed from 0); states 0 fair, 1 loaded.
    return { rolls: flat(g.data.x).map((v) => v + 1), states: flat(g.data.y) }
  }, [toLoaded, toFair])
  const time = useMemo(() => casino.rolls.map((_, i) => i), [casino])
  const ar = useMemo(() => {
    const g = generate(arma, { knobs: { n: 300, phi1: 0.6, phi2: -0.3 }, key: keyFromPath(0, 'ar') })
    return { t: flat(g.data.times), y: flat(g.data.values) }
  }, [])
  const seasonal = useMemo(() => {
    const g = generate(seasonalSeries, {
      knobs: { n: 300, period: 24, harmonics: 2, amplitude: 1, phi: 0.6 },
      key: keyFromPath(0, 'seasonal'),
    })
    return { t: flat(g.data.times), y: flat(g.data.values) }
  }, [])
  const buildCasino = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'loaded',
              x: time,
              lower: time.map(() => 0.5),
              upper: casino.states.map((s) => (s > 0.5 ? 6.5 : 0.5)),
              colour: t.muted,
              opacity: 0.35,
            },
          ]),
          points([{ name: 'roll', x: time, y: casino.rolls, colour: slot(t, 0), size: 4 }]),
        ],
        { figure: fig, x: { label: 't', limits: [0, 299] }, y: { label: 'face', limits: [0.5, 6.5] } },
      ),
    [time, casino, t],
  )
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'AR(2)', x: ar.t, y: ar.y, colour: slot(t, 1) },
            { name: 'trend + season + AR(1) noise', x: seasonal.t, y: seasonal.y, colour: slot(t, 2) },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, 299] }, y: { label: 'value' } },
      ),
    [ar, seasonal, t],
  )
  const loadedShare = casino.states.reduce((a, b) => a + b, 0) / casino.states.length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The occasionally dishonest casino and synthetic time series"
      purpose="A hidden state changes how the data look: sixes crowd into the loaded stretches (shaded) of the casino's rolls. Below, an AR(2) series and a seasonal series with trend."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="P(fair → loaded)"
            value={toLoaded}
            onChange={(v) => set({ toLoaded: v })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="P(loaded → fair)"
            value={toFair}
            onChange={(v) => set({ toFair: v })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
        </div>
      }
      readouts={[
        { label: 'loaded share', value: loadedShare.toFixed(2) },
        { label: 'stationary loaded', value: (toLoaded / (toLoaded + toFair)).toFixed(2) },
        { label: 'sixes', value: casino.rolls.filter((r) => r === 6).length },
      ]}
      caption="Top: 300 rolls of a die that switches between fair and loaded (omai dishonestCasino, the hidden Markov model of Durbin et al.); the shading marks the loaded state. Bottom: omai arma (AR(2), φ = 0.6, −0.3) and seasonalSeries (period 24, two harmonics, AR(1) noise with φ = 0.6); every series is drawn from its own key."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={3} narrowAspect={1.8} build={buildCasino} />
        <ResponsiveChart aspect={3} narrowAspect={1.8} build={buildSeries} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. Recommendation data.

const INTERACTIONS = 20000
const SESSIONS = 2000

export function RecommendationSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ exponent: 1, eta: 1 })
  const { exponent, eta } = values
  const zipf = useMemo(() => {
    const g = generate(zipfianCatalogue, {
      knobs: { interactions: INTERACTIONS, items: 500, itemExponent: exponent },
      key: keyFromPath(0, 'zipf'),
    })
    const counts = new Array<number>(500).fill(0)
    for (const i of flat(g.data.items)) counts[i] = (counts[i] ?? 0) + 1
    const rank = counts.map((_, i) => i + 1)
    const norm = rank.reduce((s, r) => s + r ** -exponent, 0)
    return {
      rank,
      w: rank.map((r) => r ** -exponent / norm),
      seenRank: rank.filter((_, i) => (counts[i] ?? 0) > 0),
      share: counts.filter((c) => c > 0).map((c) => c / INTERACTIONS),
    }
  }, [exponent])
  const byRank = useMemo(() => {
    const g = generate(clickLogs, {
      knobs: { sessions: SESSIONS, items: 50, listLength: 10, model: 'position', eta },
      key: keyFromPath(0, 'clicks'),
    })
    const positions = flat(g.data.positions)
    const clicked = flat(g.data.values)
    const clicks = new Array<number>(10).fill(0)
    positions.forEach((p, i) => {
      clicks[p] = (clicks[p] ?? 0) + (clicked[i] ?? 0) / SESSIONS
    })
    const ranks = Array.from({ length: 10 }, (_, i) => i + 1)
    return { ranks, clicks, model: ranks.map((k) => k ** -eta) }
  }, [eta])
  const buildZipf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'observed share', x: zipf.seenRank, y: zipf.share, colour: slot(t, 0), size: 4 }]),
          lines([{ name: 'p_i ∝ i^−s', x: zipf.rank, y: zipf.w, colour: t.fg, width: 2 }]),
        ],
        { figure: fig, x: { label: 'rank', scale: 'log' }, y: { label: 'share', scale: 'log' } },
      ),
    [zipf, t],
  )
  const buildClicks = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'clicked', x: byRank.ranks, y: byRank.clicks, colour: slot(t, 2), markers: true },
            {
              name: 'examined, π(k) = k^−η',
              x: byRank.ranks,
              y: byRank.model,
              colour: slot(t, 1),
              dash: 'dashed',
              markers: true,
            },
          ]),
        ],
        { figure: fig, x: { label: 'rank k', limits: [0.5, 10.5] }, y: { label: 'rate per session', limits: [0, 1] } },
      ),
    [byRank, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Zipf catalogues and click logs"
      purpose="Popularity falls as a power of rank (a straight line on log–log axes, slope −s), and position bias makes clicks fall with rank even for equally relevant items."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="Zipf exponent s"
            value={exponent}
            onChange={(v) => set({ exponent: v })}
            min={0.3}
            max={2}
            step={0.01}
          />
          <NumberField
            label="position bias η"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0}
            max={2}
            step={0.01}
          />
        </div>
      }
      caption="Left: 20,000 interactions with a 500-item catalogue whose popularity is p_i ∝ i^−s (omai zipfianCatalogue). Right: a click log of 2,000 sessions under the position-based model (omai clickLogs): the rank-k result is examined with probability π(k) = k^−η (dashed, the model's) and clicked if examined and relevant; the logging policy ranks ten of 50 items."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildZipf} />
        <ResponsiveChart aspect={1.2} build={buildClicks} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 7. Test images.

type ImageKey = 'shapes' | 'checkerboard' | 'gradient' | 'digits'
const FONT = toArray(digitFont()) as number[][][]

export function ImagesSpecimen() {
  const { values, set } = useParams({ which: 'shapes' as ImageKey, noise: 0 })
  const { which, noise } = values
  const noisy = which === 'shapes' || which === 'digits'
  // Image rows, top row first.
  const image = useMemo((): number[][] => {
    if (which === 'shapes') {
      const g = generate(shapes, { knobs: { n: 1, size: 64, perImage: 3, noise }, key: keyFromPath(0, 'image') })
      return (toArray(g.data.images) as number[][][][])[0]?.map((row) => row.map((px) => px[0] ?? 0)) ?? []
    }
    // An 8-pixel checkerboard and a gradient at 30°, both 64 × 64.
    if (which === 'checkerboard')
      return Array.from({ length: 64 }, (_, r) =>
        Array.from({ length: 64 }, (_, c) => (Math.floor(r / 8) + Math.floor(c / 8)) % 2),
      )
    if (which === 'gradient') {
      const [ux, uy] = [Math.cos(Math.PI / 6), Math.sin(Math.PI / 6)]
      const span = 63 * (ux + uy)
      return Array.from({ length: 64 }, (_, r) => Array.from({ length: 64 }, (_, c) => (c * ux + (63 - r) * uy) / span))
    }
    // Ten 5 × 7 glyphs (omai digitFont) side by side, 3% of pixels flipped and Gaussian noise added.
    const flips = flat(bernoulli(keyFromPath(0, 'digits', 'flip'), 0.03, [7, 60]))
    const eps = flat(normal(keyFromPath(0, 'digits', 'noise'), [7, 60]))
    return Array.from({ length: 7 }, (_, r) =>
      Array.from({ length: 60 }, (_, c) => {
        const glyph = FONT[Math.floor(c / 6)]
        const col = c % 6
        const v = col === 5 ? 0 : (glyph?.[r]?.[col] ?? 0)
        const flipped = (flips[r * 60 + c] ?? 0) > 0 ? 1 - v : v
        return flipped + noise * (eps[r * 60 + c] ?? 0)
      }),
    )
  }, [which, noise])
  const grid = useMemo(() => {
    // Row 0 of an image is its top; the chart's first row is at the bottom, so flip.
    const z = image.slice().reverse()
    return {
      z,
      x: Array.from({ length: z[0]?.length ?? 0 }, (_, j) => j),
      y: Array.from({ length: z.length }, (_, i) => i),
    }
  }, [image])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([heatmap(grid.z, { x: grid.x, y: grid.y, ramp: 'greys', colourBar: false, label: 'intensity' })], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: 'column', limits: [-0.5, grid.x.length - 0.5] },
        y: { label: 'row (from the bottom)', limits: [-0.5, grid.y.length - 0.5] },
      }),
    [grid],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Test images"
      purpose="Greyscale test images for the image operators: curved and straight edges and corners in one picture, a checkerboard, a gradient, and noisy 5 × 7 digit glyphs."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <Select
            label="image"
            value={which}
            options={(['shapes', 'checkerboard', 'gradient', 'digits'] as const).map((v) => ({ value: v, label: v }))}
            onChange={(v) => set({ which: v })}
          />
          {noisy && (
            <NumberField
              label="noise sd"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.5}
              step={0.01}
            />
          )}
        </div>
      }
      caption="omai shapes (three shapes in a 64-pixel image) and digitFont (ten glyphs, 3% of pixels flipped, plus noise); the checkerboard (8-pixel tiles) and the 30° gradient are drawn directly. Row 0 of an image is its top."
    >
      <ResponsiveChart aspect={which === 'digits' ? 60 / 7 : 1} build={build} />
    </FigureFrame>
  )
}
