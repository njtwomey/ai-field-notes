/**
 * Subgroup discovery, steered by the reader: pick the table and target, the quality measure, the description language
 * and the search; play the search from step 0 (the frontier, quality against optimistic estimate, what was pruned);
 * pin a subgroup from the ranked list or the tree and see its cover and target distribution; then add or remove
 * selectors by hand and read the quality live. The search is omai-engine's refinement search (./run), the measures
 * omai-engine's subgroup quality functions (./measures); the figure draws with omai-render.
 */
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, points, type AxisSpec, type Layer } from 'omai-render/charts'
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
} from 'omai-render/react'
import { useCallback, useMemo, useState } from 'react'
import { formatDescription, selectorLanguage, type Description, type LanguageAttribute } from './language'
import type { Direction } from './measures'
import {
  BoundPlot,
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
  BINARY_MEASURES,
  DIRECTIONS,
  LANGUAGE_DEFAULTS,
  MEASURE_TEX,
  SD_PROBLEMS,
  SEARCH_DEFAULTS,
  sdMeasure,
  sdProblem,
  type MeasureKey,
  type SdProblem,
  type SdProblemKey,
} from './problems'
import { f3, useRun } from './run'

/** A column as plot coordinates: numeric as is, nominal as level index with a fixed jitter. */
function coordinates(values: readonly (string | number)[], levels: readonly (string | number)[] | null) {
  if (!levels) return values as number[]
  return values.map((v, i) => levels.indexOf(v) + 0.7 * (((i * 0.6180339887) % 1) - 0.5))
}

/** A nominal attribute's axis: one tick per level, labelled by the level. */
function attributeAxis(a: LanguageAttribute): AxisSpec {
  if (a.kind !== 'nominal') return { label: a.name }
  return {
    label: a.name,
    limits: [-0.5, a.levels.length - 0.5],
    ticks: { interval: 1 },
    format: (v) => (Number.isInteger(v) ? String(a.levels[v] ?? '') : ''),
  }
}

/** The pinned subgroup's rows on two attributes: inside drawn in the target's colours, outside faint. */
function CoverScatter({ problem, description }: { problem: SdProblem; description: Description }) {
  const t = useTokens()
  const lang = useMemo(() => selectorLanguage(problem.data.table, { exclude: problem.data.targets }), [problem])
  const build = useCallback(
    (fig: Figure) => {
      const numeric = lang.attributes.filter((a) => a.kind === 'numeric')
      const [ax, ay] = numeric.length >= 2 ? numeric : lang.attributes.slice(0, 2)
      if (!ax || !ay) return cartesian([], { figure: fig })
      const levels = (a: LanguageAttribute) => (a.kind === 'nominal' ? a.levels : null)
      const xs = coordinates(problem.data.table[ax.name] ?? [], levels(ax))
      const ys = coordinates(problem.data.table[ay.name] ?? [], levels(ay))
      const cover = lang.cover(description)
      const rows = (inside: boolean, cls?: number) =>
        xs
          .map((_, i) => i)
          .filter((i) => (cover[i] === 1) === inside && (cls === undefined || (problem.values[i] ? 1 : 0) === cls))
      const set = (idx: number[], style: { name?: string; colour: string; opacity?: number; size: number }) =>
        idx.length ? [points([{ x: idx.map((i) => xs[i] ?? 0), y: idx.map((i) => ys[i] ?? 0), ...style }])] : []
      const layers: Layer[] =
        problem.kind === 'binary'
          ? [
              ...set(rows(false, 0), { colour: t.tab0, opacity: 0.25, size: 4 }),
              ...set(rows(false, 1), { colour: t.tab1, opacity: 0.25, size: 4 }),
              ...set(rows(true, 0), { name: `${problem.target} = 0`, colour: t.tab0, size: 6 }),
              ...set(rows(true, 1), { name: `${problem.target} = 1`, colour: t.tab1, size: 6 }),
            ]
          : [
              ...set(rows(false), { name: 'outside', colour: t.muted, opacity: 0.5, size: 4 }),
              ...set(rows(true), { name: 'inside', colour: t.tab0, size: 6 }),
            ]
      return cartesian(layers, { figure: fig, x: attributeAxis(ax), y: attributeAxis(ay) })
    },
    [lang, problem, description, t],
  )
  return <ResponsiveChart className="min-w-0" aspect={1.55} build={build} label="The pinned subgroup's cover" />
}

/** The target inside the subgroup against the population (binary: rates; numeric: histograms). */
function TargetPanel({ problem, description }: { problem: SdProblem; description: Description }) {
  const t = useTokens()
  const lang = useMemo(() => selectorLanguage(problem.data.table, { exclude: problem.data.targets }), [problem])
  const build = useCallback(
    (fig: Figure) => {
      const cover = lang.cover(description)
      const inside = problem.values.filter((_, i) => cover[i] === 1)
      const outside = problem.values.filter((_, i) => cover[i] !== 1)
      const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
      if (problem.kind === 'binary')
        return cartesian(
          [
            categoryBars([
              { name: 'subgroup', value: mean(inside), colour: t.tab1 },
              { name: 'complement', value: mean(outside), colour: t.muted },
              { name: 'population', value: mean(problem.values), colour: t.fg },
            ]),
          ],
          { figure: fig, legend: false, x: CATEGORY_AXIS, y: { label: `${problem.target} rate`, limits: [0, 1] } },
        )
      const edges = toFlat(linspace(Math.min(...problem.values), Math.max(...problem.values), 31))
      return cartesian(
        [
          histogram(problem.values, { bins: edges, density: true, name: 'population', colour: t.muted, opacity: 0.6 }),
          ...(inside.length
            ? [histogram(inside, { bins: edges, density: true, name: 'subgroup', colour: t.tab0, opacity: 0.7 })]
            : []),
        ],
        { figure: fig, x: { label: problem.target }, y: { label: 'density' } },
      )
    },
    [lang, problem, description, t],
  )
  return <ResponsiveChart className="min-w-0" aspect={1.08} build={build} label="Target inside and outside" />
}

export function SubgroupDiscoveryFigure() {
  const { values, set } = useParams({
    problem: 'planted-outcome' as SdProblemKey,
    measure: 'wracc' as MeasureKey,
    direction: 'higher' as Direction,
    ...LANGUAGE_DEFAULTS,
    ...SEARCH_DEFAULTS,
  })
  const { discretisation, bins, negations, minSupport, strategy, beamWidth, depth, k, prune, redundancy } = values
  const problem = useMemo(() => sdProblem(values.problem), [values.problem])
  const lang = useMemo(
    () => selectorLanguage(problem.data.table, { exclude: problem.data.targets, discretisation, bins, negations }),
    [problem, discretisation, bins, negations],
  )
  const measureKey: MeasureKey = problem.kind === 'numeric' ? 'meanShift' : values.measure
  const measure = useMemo(
    () => sdMeasure(problem, measureKey, values.direction, minSupport),
    [problem, measureKey, values.direction, minSupport],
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
  const shown = edited ?? (pins.focus !== null ? (v[pins.focus]?.node ?? null) : (state?.results[0]?.node ?? null))
  const levelwise = strategy === 'beam' || strategy === 'breadth-first'
  const expanded = state?.expanded ?? []
  const discarded = state?.discarded ?? []
  const generated = state?.generated ?? []
  const first = discarded[0]
  const band =
    t === 0
      ? `step 0: the root (every row) is open. Each step ${levelwise ? `refines the whole ${strategy === 'beam' ? 'beam' : 'level'} by one selector` : 'expands one open description'}; ${prune ? 'a description whose optimistic estimate is no better than the k-th best quality is pruned.' : 'nothing is pruned.'}`
      : first && !expanded.length
        ? `step ${t}: ${formatDescription(first.node)}${discarded.length > 1 ? ` and ${discarded.length - 1} more` : ''} discarded: estimate ${f3(first.bound)} ≤ the k-th best ${f3(state?.threshold ?? Number.NaN)}.`
        : `step ${t}: refined ${expanded.length === 1 && expanded[0] ? formatDescription(expanded[0].node) : `${expanded.length} descriptions`}; ${generated.length} refinements, ${discarded.length} pruned${strategy === 'beam' ? `, ${generated.filter((g) => g.born === 'dropped').length} dropped from the beam` : ''}; best ${f3(state?.best ?? Number.NaN)}, k-th best ${f3(state?.threshold ?? Number.NaN)}.`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Subgroup discovery: finding where the target is unusual"
      purpose="A refinement search over conjunctions of selectors finds the descriptions whose rows are large and unusual in the target; an optimistic estimate prunes branches that cannot enter the top k."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · table and quality" columns={3}>
            <Select
              label="table · target"
              value={values.problem}
              options={SD_PROBLEMS}
              onChange={(p) => set({ problem: p })}
            />
            {values.problem !== 'planted-cost' && (
              <Select
                label="quality"
                value={values.measure}
                options={BINARY_MEASURES}
                onChange={(m) => set({ measure: m })}
              />
            )}
            <Select
              label="target is"
              value={values.direction}
              options={DIRECTIONS}
              onChange={(d) => set({ direction: d })}
            />
          </ControlPanel>
          <LanguageControls value={values} onChange={set} />
          <SearchControls value={values} onChange={set} />
          <Player controller={playback} stamp={(f) => String(f)} />
        </div>
      }
      caption={
        <>
          Play the search from step 0. Left: every description evaluated so far, by depth and quality (open, expanded,
          pruned; faint ones were dropped from the beam or are at the depth limit); diamonds are the current top k and
          the dashed line is the k-th best quality. Middle: quality against optimistic estimate; a description below the
          dashed line cannot have a refinement better than the k-th best, so branch and bound prunes it. Click a row of
          the ranked list (or a node of the tree) to pin it, again or Escape to unpin; the scatter shows its rows in the
          target&apos;s colours (others faint) and the bars its target against the population. Then add or remove
          selectors below and read the quality and rank change live. The planted readout gives each planted
          subgroup&apos;s own quality and the rank of the result that covers it.
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <div className="font-prose text-[15px] leading-snug">
          <Tex>{MEASURE_TEX[measureKey]}</Tex> · {band}
        </div>
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[1.3fr_1fr_0.8fr]">
          <SearchTreePlot
            run={run}
            k={t}
            pinned={pins.pinned}
            onPin={(id) => (id === null ? pins.clear() : pins.toggle(id))}
            aspect={1.85}
          />
          <BoundPlot run={run} k={t} aspect={1.42} />
          <ProgressPlot run={run} k={t} aspect={1.13} />
        </div>
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[1.4fr_1fr_0.7fr]">
          <ResultsTable
            lang={lang}
            results={state?.results ?? []}
            planted={problem.planted}
            focus={pins.focus}
            pinned={pins.pinned}
            onHover={pins.hover}
            onPin={pins.toggle}
            quality={measure.name}
          />
          {shown ? <CoverScatter problem={problem} description={shown} /> : <Empty>Pin a subgroup.</Empty>}
          {shown ? <TargetPanel problem={problem} description={shown} /> : <Empty>Pin a subgroup.</Empty>}
        </div>
        {pinnedDescription && edited ? (
          <RefinePanel
            lang={lang}
            measure={measure}
            base={pinnedDescription}
            table={problem.data.table}
            results={run.steps[last]?.results ?? []}
            edited={edited}
            onChange={(d) => setEdits({ base: baseKey, d })}
          />
        ) : (
          <Empty>Pin a subgroup from the ranked list to refine it by hand.</Empty>
        )}
        <ReadoutGroups
          groups={[
            {
              title: 'search',
              items: [
                { label: 'evaluated', value: state?.evaluated ?? 0 },
                { label: 'expanded', value: state?.expansions ?? 0 },
                { label: 'pruned', value: state?.pruned ?? 0 },
                { label: 'best', value: f3(state?.best ?? Number.NaN) },
                { label: 'k-th best', value: f3(state?.threshold ?? Number.NaN) },
                { label: 'steps', value: last },
              ],
            },
            {
              title: 'planted',
              items: problem.planted.length
                ? plantedItems(lang, measure, problem.planted, state?.results ?? [])
                : [{ label: 'planted', value: 'none (real data)' }],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
