/**
 * Exceptional model mining: the same refinement search, but a subgroup scores by how much a model fitted on its rows
 * differs from the model fitted on the rest. The reader picks the model class (correlation, regression slope, logistic
 * classifier, association) and its measure, plays the search, pins a subgroup, sees its fitted model against the
 * complement's, and refines it by hand. The fits are composed from omai-engine (./measures); the 2-sd ellipses are
 * omai-engine's `covarianceEllipse`; the figure draws with omai-render.
 */
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { add, mul, sigmoid, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, type Curve, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  Player,
  ResponsiveChart,
  Select,
  Tex,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { useCallback, useMemo, useState } from 'react'
import { formatDescription, selectorLanguage, type Description } from './language'
import type { BivariateFit, LogisticFit } from './measures'
import {
  CATEGORY_AXIS,
  categoryBars,
  Empty,
  LanguageControls,
  plantedItems,
  ProgressPlot,
  ReadoutGroups,
  RefinePanel,
  ResultsTable,
  SearchControls,
  SearchTreePlot,
  usePins,
} from './panels'
import {
  EMM_MEASURES,
  EMM_MODELS,
  EMM_TARGETS,
  emmData,
  emmMeasure,
  LANGUAGE_DEFAULTS,
  SEARCH_DEFAULTS,
  type AnyModel,
  type AssociationMeasure,
  type ClassificationMeasure,
  type CorrelationMeasure,
  type EmmModelKey,
  type RegressionMeasure,
} from './problems'
import { f3, useRun, type Strategy } from './run'

const TEX: Record<EmmModelKey, string> = {
  correlation: String.raw`\varphi = \frac{|\operatorname{atanh}\rho_G - \operatorname{atanh}\rho_{\bar G}|}{\sqrt{1/(n-3) + 1/(N-n-3)}}`,
  regression: String.raw`\varphi = \frac{|b_G - b_{\bar G}|}{\sqrt{s_G^2/S_{xx,G} + s_{\bar G}^2/S_{xx,\bar G}}}`,
  classification: String.raw`\varphi = \frac{|b_G - b_{\bar G}|}{\sqrt{\operatorname{var} b_G + \operatorname{var} b_{\bar G}}}`,
  association: String.raw`\varphi = H(n/N)\,|Q_G - Q_{\bar G}|,\ \ Q = \frac{n_{11}n_{00} - n_{10}n_{01}}{n_{11}n_{00} + n_{10}n_{01}}`,
}

/** Points of the 2-sd ellipse of a bivariate fit (omai-engine's `covarianceEllipse`), closed. */
function ellipse(f: BivariateFit): { x: number[]; y: number[] } {
  if (!(f.n >= 2 && f.varX > 0 && f.varY > 0)) return { x: [], y: [] }
  const xy = toFlat(
    covarianceEllipse(
      [f.meanX, f.meanY],
      [
        [f.varX, f.cov],
        [f.cov, f.varY],
      ],
      { nStd: 2, points: 64 },
    ).points,
  )
  const x = xy.filter((_, i) => i % 2 === 0)
  const y = xy.filter((_, i) => i % 2 === 1)
  return { x: [...x, x[0] ?? 0], y: [...y, y[0] ?? 0] }
}

/** A data extent with a margin, held while subgroups change. */
const extent = (v: readonly number[]): [number, number] => {
  const lo = Math.min(...v)
  const hi = Math.max(...v)
  const pad = 0.06 * (hi - lo || 1)
  return [lo - pad, hi + pad]
}

function ModelPanel({ measure, description }: { measure: AnyModel; description: Description }) {
  const t = useTokens()
  const data = emmData()
  const lang = useMemo(() => selectorLanguage(data.table, { exclude: data.targets }), [data])
  const build = useCallback(
    (fig: Figure) => {
      const model = measure.model
      const cover = lang.cover(description)
      const [tx, ty] = EMM_TARGETS[model]
      const xs = (data.table[tx] ?? []).map(Number)
      const ys = (data.table[ty] ?? []).map(Number)
      if (measure.model === 'association') {
        const f = measure.fit(cover)
        return cartesian(
          [
            categoryBars([
              { name: 'subgroup', value: f.inside.q, colour: t.tab0 },
              { name: 'complement', value: f.outside.q, colour: t.muted },
              { name: 'all', value: f.all.q, colour: t.fg },
            ]),
          ],
          { figure: fig, legend: false, x: CATEGORY_AXIS, y: { label: 'Yule’s Q', limits: [-1, 1] } },
        )
      }
      const jitter = model === 'classification' ? 0.04 : 0
      const split = (inside: boolean) => {
        const idx = xs.map((_, i) => i).filter((i) => (cover[i] === 1) === inside)
        return {
          x: idx.map((i) => (xs[i] ?? 0) + (jitter ? jitter * ((((i * 0.754877666) % 1) - 0.5) * 2) : 0)),
          y: idx.map((i) => (ys[i] ?? 0) + (jitter ? jitter * ((((i * 0.569840291) % 1) - 0.5) * 2) : 0)),
        }
      }
      const outside = split(false)
      const inside = split(true)
      const scatter: Layer[] = [
        ...(outside.x.length
          ? [points([{ ...outside, name: 'complement', colour: t.muted, opacity: 0.5, size: 4 }])]
          : []),
        ...(inside.x.length ? [points([{ ...inside, name: 'subgroup', colour: t.tab0, size: 6 }])] : []),
      ]
      const [lo, hi] = extent(xs)
      const grid = Array.from({ length: 61 }, (_, i) => lo + ((hi - lo) * i) / 60)
      let curves: Curve[]
      if (measure.model === 'classification') {
        const f = measure.fit(cover)
        const curve = (g: LogisticFit) =>
          Number.isFinite(g.slope) ? toFlat(sigmoid(add(mul(grid, g.slope), g.intercept))) : grid.map(() => Number.NaN)
        curves = [
          { x: grid, y: curve(f.inside), name: 'P(label = 1 | x), subgroup', colour: t.tab0, width: 2 },
          {
            x: grid,
            y: curve(f.outside),
            name: 'P(label = 1 | x), complement',
            colour: t.fg,
            dash: 'dashed',
            width: 2,
          },
        ]
      } else {
        const f = measure.fit(cover)
        const line = (g: BivariateFit) => grid.map((v) => g.intercept + g.slope * v)
        curves =
          measure.model === 'correlation'
            ? [
                { ...ellipse(f.inside), name: '2-sd ellipse, subgroup', colour: t.tab0, width: 2 },
                { ...ellipse(f.outside), name: '2-sd ellipse, complement', colour: t.fg, dash: 'dashed', width: 2 },
              ]
            : [
                { x: grid, y: line(f.inside), name: 'fit, subgroup', colour: t.tab0, width: 2 },
                { x: grid, y: line(f.outside), name: 'fit, complement', colour: t.fg, dash: 'dashed', width: 2 },
                { x: grid, y: line(f.all), name: 'fit, all rows', colour: t.muted, width: 1.5 },
              ]
      }
      return cartesian([...scatter, lines(curves.filter((c) => (c.x as number[]).length))], {
        figure: fig,
        x: { label: tx, limits: [lo, hi] },
        y: { label: ty, limits: model === 'classification' ? [-0.1, 1.1] : extent(ys) },
      })
    },
    [measure, lang, description, data, t],
  )
  return <ResponsiveChart className="min-w-0" aspect={1.6} build={build} label="Fits inside and outside" />
}

function modelItems(measure: AnyModel, description: Description, cover: (d: Description) => Uint8Array): ReadoutItem[] {
  const c = cover(description)
  if (measure.model === 'association') {
    const f = measure.fit(c)
    return [
      { label: 'Q subgroup', value: f3(f.inside.q) },
      { label: 'Q complement', value: f3(f.outside.q) },
    ]
  }
  if (measure.model === 'classification') {
    const f = measure.fit(c)
    return [
      { label: 'slope subgroup', value: f3(f.inside.slope) },
      { label: 'slope complement', value: f3(f.outside.slope) },
    ]
  }
  const f = measure.fit(c)
  return [
    { label: 'ρ subgroup', value: f3(f.inside.rho) },
    { label: 'ρ complement', value: f3(f.outside.rho) },
    { label: 'slope subgroup', value: f3(f.inside.slope) },
    { label: 'slope complement', value: f3(f.outside.slope) },
  ]
}

export function ExceptionalModelFigure() {
  const { values, set } = useParams({
    model: 'correlation' as EmmModelKey,
    correlation: 'fisher-z' as CorrelationMeasure,
    regression: 'slope-difference' as RegressionMeasure,
    classification: 'wald' as ClassificationMeasure,
    association: 'entropy' as AssociationMeasure,
    ...LANGUAGE_DEFAULTS,
    bins: 2,
    ...SEARCH_DEFAULTS,
    strategy: 'beam' as Strategy,
    beamWidth: 6,
    depth: 2,
  })
  const { model, discretisation, bins, negations, minSupport, strategy, beamWidth, depth, k, prune, redundancy } =
    values
  const data = emmData()
  const planted = data.planted.filter((p) => EMM_TARGETS[model].every((x) => p.targets.includes(x)))
  const lang = useMemo(
    () => selectorLanguage(data.table, { exclude: data.targets, discretisation, bins, negations }),
    [data, discretisation, bins, negations],
  )
  const { correlation, regression, classification, association } = values
  const measure = useMemo(
    () => emmMeasure(model, { correlation, regression, classification, association }),
    [model, correlation, regression, classification, association],
  )
  const run = useRun(lang, measure, { strategy, beamWidth, maxDepth: depth, k, minSupport, prune, redundancy })
  const playback = usePlayback(run.steps.length, { fps: 60 })
  const last = run.steps.length - 1
  const t = Math.min(playback.frame, last)
  const state = run.steps[t] ?? run.steps[0]
  const v = run.visits
  const pins = usePins((id) => id < v.length)
  const pinnedDescription = pins.pinned !== null ? (v[pins.pinned]?.node ?? null) : null
  const [edits, setEdits] = useState<{ base: string; d: Description } | null>(null)
  const baseKey = pinnedDescription ? JSON.stringify(pinnedDescription) : ''
  const edited = edits && edits.base === baseKey ? edits.d : pinnedDescription
  const shown =
    edited ??
    (pins.focus !== null ? (v[pins.focus]?.node ?? null) : (state?.results[0]?.node ?? planted[0]?.description ?? null))
  const expanded = state?.expanded ?? []
  const band =
    t === 0
      ? 'step 0: every row is one group; no model class here has an optimistic estimate, so the beam (or the depth limit) bounds the search.'
      : `step ${t}: refined ${expanded.length === 1 && expanded[0] ? formatDescription(expanded[0].node) : `${expanded.length} descriptions`}; best ${f3(state?.best ?? Number.NaN)}.`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exceptional model mining"
      purpose="The same search, but a subgroup is interesting when a model fitted on its rows differs from the model fitted on the rest: a flipped correlation, a different slope, a reversed classifier."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model class and measure" columns={2}>
            <Select label="model class" value={model} options={EMM_MODELS} onChange={(m) => set({ model: m })} />
            {model === 'correlation' && (
              <Select
                label="measure"
                value={correlation}
                options={EMM_MEASURES.correlation}
                onChange={(m) => set({ correlation: m })}
              />
            )}
            {model === 'regression' && (
              <Select
                label="measure"
                value={regression}
                options={EMM_MEASURES.regression}
                onChange={(m) => set({ regression: m })}
              />
            )}
            {model === 'classification' && (
              <Select
                label="measure"
                value={classification}
                options={EMM_MEASURES.classification}
                onChange={(m) => set({ classification: m })}
              />
            )}
            {model === 'association' && (
              <Select
                label="measure"
                value={association}
                options={EMM_MEASURES.association}
                onChange={(m) => set({ association: m })}
              />
            )}
          </ControlPanel>
          <LanguageControls value={values} onChange={set} />
          <SearchControls value={values} onChange={set} />
          <Player controller={playback} stamp={(f) => String(f)} />
        </div>
      }
      caption={
        <>
          The table has four attributes and planted flips: x and y correlate at +0.7 except inside group = b ∧ level ≥ 5
          (−0.7), and the label&apos;s dependence on x and the association of a and b reverse inside flag = yes ∧ region
          = east. Play the search from step 0; the right-hand panel shows the shown subgroup&apos;s fitted model
          (coloured) against its complement&apos;s (dashed ink), with the subgroup&apos;s rows coloured and the rest
          faint. Click a ranked row to pin it (again or Escape to unpin), then add or remove selectors and watch the two
          fits and the quality move. Cook&apos;s distance grows with the rows deleted, so it favours large subgroups.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="font-prose text-[15px] leading-snug">
          <Tex>{TEX[model]}</Tex> · {band}
        </div>
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[1.3fr_0.8fr_1.2fr]">
          <SearchTreePlot
            run={run}
            k={t}
            pinned={pins.pinned}
            onPin={(id) => (id === null ? pins.clear() : pins.toggle(id))}
            aspect={1.6}
          />
          <ProgressPlot run={run} k={t} aspect={1.0} />
          {shown ? <ModelPanel measure={measure} description={shown} /> : <Empty>Pin a subgroup.</Empty>}
        </div>
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[1.3fr_1fr]">
          <ResultsTable
            lang={lang}
            results={state?.results ?? []}
            planted={planted}
            focus={pins.focus}
            pinned={pins.pinned}
            onHover={pins.hover}
            onPin={pins.toggle}
            quality={measure.name}
          />
          {pinnedDescription && edited ? (
            <RefinePanel
              lang={lang}
              measure={measure}
              base={pinnedDescription}
              table={data.table}
              results={run.steps[last]?.results ?? []}
              edited={edited}
              onChange={(d) => setEdits({ base: baseKey, d })}
            />
          ) : (
            <Empty>Pin a subgroup from the ranked list to refine it by hand.</Empty>
          )}
        </div>
        <ReadoutGroups
          groups={[
            {
              title: 'search',
              items: [
                { label: 'evaluated', value: state?.evaluated ?? 0 },
                { label: 'best', value: f3(state?.best ?? Number.NaN) },
                { label: 'k-th best', value: f3(state?.threshold ?? Number.NaN) },
              ],
            },
            {
              title: pinnedDescription ? 'pinned' : 'shown',
              items: shown ? modelItems(measure, shown, lang.cover) : [],
            },
            { title: 'planted', items: plantedItems(lang, measure, planted, state?.results ?? []) },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
