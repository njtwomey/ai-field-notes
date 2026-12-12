/**
 * A dataset recipe on omai-engine's data module: a registered generator (`datasetRegistry`) and its knobs, then
 * modifiers in order (`builtinModifiers`), made by `makeFromRecipe`; the controls come from the generator's and the
 * modifiers' knob spaces (`SpaceControls`), and the truth's posterior and Bayes error come with the data.
 */
import { useCallback, useMemo, useState } from 'react'
import {
  builtinModifiers,
  describeRecipe,
  makeFromRecipe,
  type ClassificationData,
  type Dataset,
  type GeneratorKnobs,
  type Recipe,
} from 'omai-engine/data'
import { datasetRegistry, findDataset, whereDatasets } from 'omai-engine/datasets'
import { defaults, type SpaceValue } from 'omai-engine/space'
import { isTensor, tensor, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, points, type PointSet } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import type { Tokens } from 'omai-render/theme'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  Select,
  SpaceControls,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'

/** The registry's generated, tabular classification datasets: the bases a recipe can start from. */
const BASES = whereDatasets(datasetRegistry, {
  form: 'generator',
  real: false,
  kind: 'classification',
  modality: 'tabular',
})
  .map((e) => e.name)
  // Bag, rule-list and prediction generators are not point sets with one label per point.
  .filter(
    (n) =>
      ![
        'labelProportionBags',
        'multipleInstanceBags',
        'labellingFunctions',
        'miscalibratedPredictions',
        'positiveUnlabelled',
      ].includes(n),
  )
const BASE_OPTIONS = BASES.map((value) => ({ value, label: value }))

/** The modifiers the figure offers, in the order they are applied. */
const OPS = ['labelNoise', 'classImbalance', 'outliers', 'nuisanceFeatures', 'missing'] as const
type Op = (typeof OPS)[number]

const pct = (v: number) => `${Math.round(100 * v)}%`
const MARKERS = ['circle', 'rect', 'triangle', 'diamond', 'pin', 'arrow', 'roundRect', 'circle']

const generatorOf = (name: string) => {
  const entry = findDataset(datasetRegistry, name)
  if (entry?.form !== 'generator') throw new Error(`recipe: ${name} is not a generator`)
  return entry.generator
}
const knobDefaults = (name: string): GeneratorKnobs => defaults(generatorOf(name).knobs) as GeneratorKnobs

/** One point set per class (aifn `Points group groupNames`): class g in palette slot g; empty classes skipped. */
function groupSets(
  t: Tokens,
  names: readonly string[],
  labels: readonly number[],
  xs: readonly number[],
  ys: readonly number[],
  keep: readonly number[],
): PointSet[] {
  const classes = Math.max(names.length, 1 + Math.max(...labels))
  return Array.from({ length: classes }, (_, g): PointSet => {
    const idx = keep.filter((i) => labels[i] === g)
    return {
      name: names[g] ?? `class ${g}`,
      x: idx.map((i) => xs[i]),
      y: idx.map((i) => ys[i]),
      colour: slot(t, g % 10),
      symbol: MARKERS[g % MARKERS.length],
      size: 6,
    }
  }).filter((s) => (s.x as number[]).length > 0)
}

/** The fit of an axis held until `key` changes (aifn `hold: 'initial'`). */
function useHeldInitial(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  if (held.key !== key) {
    setHeld({ key, range: fit })
    return fit
  }
  return held.range
}

/** The classification data a recipe makes (the lab's generators are all classifiers). */
function classificationOf(d: Dataset): ClassificationData {
  if (d.kind !== 'classification') throw new Error(`the recipe made ${d.kind} data, not classification`)
  return d
}

/** A latent of the truth as a tensor, if it is one. */
const tensorOf = (v: unknown): Tensor | undefined => (isTensor(v) ? v : undefined)

export function RecipeSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    base: 'moons',
    seed: 0,
    truth: true as boolean,
  })
  const [knobs, setKnobs] = useState<Record<string, GeneratorKnobs>>({})
  const [mods, setMods] = useState<Record<Op, boolean>>({
    labelNoise: true,
    classImbalance: false,
    outliers: false,
    nuisanceFeatures: false,
    missing: false,
  })
  const [modKnobs, setModKnobs] = useState<Record<Op, GeneratorKnobs>>(
    () =>
      Object.fromEntries(OPS.map((op) => [op, defaults(builtinModifiers[op].knobs) as GeneratorKnobs])) as Record<
        Op,
        GeneratorKnobs
      >,
  )
  const base = values.base
  const baseKnobs = knobs[base] ?? knobDefaults(base)
  const recipe: Recipe = useMemo(
    () => ({
      generator: base,
      knobs: baseKnobs,
      seed: values.seed,
      modifiers: OPS.filter((op) => mods[op]).map((op) => ({ name: op, knobs: modKnobs[op] })),
    }),
    [base, baseKnobs, values.seed, mods, modKnobs],
  )
  const recipeKey = JSON.stringify(recipe)
  // oxlint-disable-next-line react/preserve-manual-memoization -- keyed by a string; the compiler cannot see that
  const made = useMemo(() => {
    const r = JSON.parse(recipeKey) as Recipe
    return makeFromRecipe(r, { generators: { [r.generator]: generatorOf(r.generator) } })
  }, [recipeKey])
  const { truth } = made
  const data = classificationOf(made.data)
  const [rows, d] = data.x.shape as [number, number]
  const names = useMemo(() => (data.classes ?? []).map(String), [data])
  const classes = Math.max(names.length, 1 + Math.max(...toFlat(data.y)))
  const posteriorOf = classes === 2 ? truth.posterior : undefined

  // Points at their complete positions (before missing values), split into the groups the chart marks.
  const view = useMemo(() => {
    const latents = truth.latents ?? {}
    const completeT = tensorOf(latents['complete'])
    const full = toArray(completeT !== undefined && completeT.shape[0] === rows ? completeT : data.x) as number[][]
    const missingT = tensorOf(latents['missing'])
    const mask =
      missingT !== undefined && missingT.shape[0] === rows ? (toArray(missingT) as (number | boolean)[][]) : undefined
    const flippedT = tensorOf(latents['flipped'])
    const flipped = flippedT !== undefined && flippedT.shape[0] === rows ? toFlat(flippedT) : undefined
    const y = toFlat(data.y)
    const px = full.map((r) => r[0])
    const py = full.map((r) => r[1] ?? 0)
    const gappy = (i: number) => mask !== undefined && (Boolean(mask[i][0]) || Boolean(mask[i][1]))
    const idx = px.map((_, i) => i)
    const at = (keep: number[]) => ({ x: keep.map((i) => px[i]), y: keep.map((i) => py[i]) })
    const pad = (v: number[]): Range => {
      const lo = Math.min(...v),
        hi = Math.max(...v)
      const m = 0.08 * (hi - lo || 1)
      return [lo - m, hi + m]
    }
    return {
      full,
      px,
      y,
      shown: idx.filter((i) => !gappy(i)),
      flips: at(idx.filter((i) => flipped?.[i] === 1)),
      holes: at(idx.filter(gappy)),
      xr: pad(px),
      yr: pad(py),
      mask,
    }
  }, [data, truth, rows])

  const nuisance = mods.nuisanceFeatures ? Number(modKnobs.nuisanceFeatures['count'] ?? 0) : 0
  const outliers = mods.outliers
  const axisKey = `${base}:${rows}:${values.seed}:${outliers}`
  const xr = useHeldInitial(view.xr, axisKey)
  const yr = useHeldInitial(view.yr, axisKey)
  const pairValues = useMemo(() => (nuisance === 0 ? undefined : view.full.map((r) => r[d - 1])), [nuisance, view, d])
  const pairFit = useMemo((): Range => {
    const v = pairValues ?? [0, 1]
    const lo = Math.min(...v),
      hi = Math.max(...v)
    return [lo - 0.08 * (hi - lo || 1), hi + 0.08 * (hi - lo || 1)]
  }, [pairValues])
  const pairRange = useHeldInitial(pairFit, `${axisKey}:${nuisance}`)

  const G = 70
  const grid = useMemo(() => {
    const gx = Array.from({ length: G }, (_, j) => xr[0] + ((xr[1] - xr[0]) * j) / (G - 1))
    const gy = Array.from({ length: G }, (_, i) => yr[0] + ((yr[1] - yr[0]) * i) / (G - 1))
    return { gx, gy }
  }, [xr, yr])
  const posterior = useMemo(() => {
    if (!posteriorOf || !values.truth) return undefined
    // The grid in the first two features, zero in the rest; P(y = 1 | x) is the truth's posterior column 1.
    const probes = grid.gy.flatMap((y) => grid.gx.map((x) => [x, y, ...new Array<number>(Math.max(0, d - 2)).fill(0)]))
    const p = toArray(posteriorOf(tensor(probes))) as number[][]
    return Array.from({ length: G }, (_, i) => Array.from({ length: G }, (_, j) => p[i * G + j][1]))
  }, [posteriorOf, values.truth, grid, d])

  const counts = Array.from({ length: classes }, (_, j) => view.y.filter((v) => v === j).length)
  const pyAll = useMemo(() => view.full.map((r) => r[1] ?? 0), [view])
  const surface = useMemo(
    () =>
      posterior
        ? heatmap(posterior, {
            x: grid.gx,
            y: grid.gy,
            ramp: 'rdbu',
            centre: 0.5,
            range: [0, 1],
            opacity: 0.85,
            label: 'P(y = 1 | x)',
          })
        : undefined,
    [posterior, grid],
  )
  const featureNames = useMemo((): readonly string[] => data.featureNames ?? [], [data])
  const buildMain = useCallback(
    (fig: Figure) => {
      const sets = groupSets(t, names, view.y, view.px, pyAll, view.shown)
      if (view.flips.x.length)
        sets.push({ name: 'label flipped', ...view.flips, colour: t.fg, symbol: 'diamond', size: 10 })
      if (view.holes.x.length) sets.push({ name: 'x₁ or x₂ missing', ...view.holes, colour: slot(t, 4), size: 6 })
      return cartesian(
        [
          ...(surface && posterior
            ? [surface, contours(posterior, { x: grid.gx, y: grid.gy, levels: [0.5], colour: t.fg, labels: false })]
            : []),
          points(sets),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: featureNames[0] ?? 'x₁', limits: xr },
          y: { label: featureNames[1] ?? 'x₂', limits: yr },
        },
      )
    },
    [view, pyAll, surface, posterior, grid, xr, yr, featureNames, names, t],
  )
  const buildPair = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            groupSets(
              t,
              names,
              view.y,
              view.px,
              pairValues ?? [],
              view.px.map((_, i) => i),
            ),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: featureNames[0] ?? 'x₁', limits: xr },
          y: { label: featureNames[d - 1] ?? `x${d}`, limits: pairRange },
        },
      ),
    [view, pairValues, xr, pairRange, featureNames, d, names, t],
  )
  const maskLayer = useMemo(
    () =>
      view.mask
        ? heatmap(
            view.mask.map((r) => r.map((v) => (v ? 1 : 0))),
            {
              x: Array.from({ length: d }, (_, j) => j + 1),
              y: Array.from({ length: rows }, (_, i) => i),
              smooth: 'cells',
              ramp: [t.bg, t.fg],
              range: [0, 1],
              colourBar: false,
              label: 'missing',
            },
          )
        : undefined,
    [view, d, rows, t],
  )
  const buildMask = useCallback(
    (fig: Figure) =>
      cartesian(maskLayer ? [maskLayer] : [], {
        figure: fig,
        legend: false,
        x: { label: 'feature', limits: [0.5, d + 0.5], ticks: { interval: 1 } },
        y: { label: 'row', limits: [-0.5, rows - 0.5] },
      }),
    [maskLayer, d, rows],
  )
  const panels = 1 + (pairValues ? 1 : 0) + (view.mask ? 1 : 0)
  const entry = findDataset(datasetRegistry, base)
  const bayes = truth.bayesError
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dataset recipe"
      purpose="A dataset is plain data: a registered generator and its knobs, then modifiers in order; where the process has a closed form the Bayes boundary and Bayes error come with it."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · base" columns={4}>
            <Select label="generator" value={base} options={BASE_OPTIONS} onChange={(b) => set({ base: b })} />
            <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
            <SpaceControls
              space={generatorOf(base).knobs}
              value={baseKnobs as Record<string, SpaceValue>}
              onChange={(k) => setKnobs((all) => ({ ...all, [base]: k as GeneratorKnobs }))}
            />
          </ControlPanel>
          <ControlPanel title="2 · modifiers" columns={3}>
            {OPS.map((op) => (
              <Toggle key={op} label={op} value={mods[op]} onChange={(v) => setMods((m) => ({ ...m, [op]: v }))} />
            ))}
          </ControlPanel>
          {OPS.filter((op) => mods[op]).map((op) => (
            <ControlPanel key={op} title={`2 · ${op}`} columns={4}>
              <SpaceControls
                space={builtinModifiers[op].knobs}
                value={modKnobs[op] as Record<string, SpaceValue>}
                onChange={(k) => setModKnobs((all) => ({ ...all, [op]: k as GeneratorKnobs }))}
              />
            </ControlPanel>
          ))}
          <ControlPanel title="3 · reveal">
            <Toggle label="Bayes posterior and boundary" value={values.truth} onChange={(v) => set({ truth: v })} />
          </ControlPanel>
        </div>
      }
      caption={`${describeRecipe(recipe)}. ${entry?.description ?? ''} Every control comes from the generator's and the modifiers' knob spaces. ${posterior ? 'The field is the Bayes posterior P(y = 1 | x) (pale at ½); the ink line is its 0.5 contour, the Bayes-optimal boundary. ' : ''}Ink diamonds mark flipped labels.${nuisance ? ' The second panel shows x₁ against the last nuisance feature, which carries no information about y.' : ''}${view.mask ? ' The mask shows missing entries (rows × features).' : ''}`}
    >
      <div className="flex flex-col gap-3">
        <div
          className="grid grid-cols-1 gap-2"
          style={{
            gridTemplateColumns: panels > 1 ? `2fr ${new Array<string>(panels - 1).fill('1fr').join(' ')}` : undefined,
          }}
        >
          <ResponsiveChart square build={buildMain} />
          {pairValues && <ResponsiveChart aspect={0.7} build={buildPair} />}
          {view.mask && <ResponsiveChart aspect={0.7} build={buildMask} />}
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div>
            <div className="mb-1 text-xs font-medium text-muted-foreground">classes</div>
            <Readouts
              items={counts.map((c, j) => ({ label: names[j] ?? `class ${j}`, value: `${c} (${pct(c / rows)})` }))}
            />
          </div>
          <div>
            <div className="mb-1 text-xs font-medium text-muted-foreground">recipe</div>
            <Readouts
              items={[
                { label: 'flipped', value: String(view.flips.x.length) },
                { label: 'features', value: String(d) },
                { label: 'Bayes error', value: bayes === undefined ? '—' : bayes.toFixed(3) },
              ]}
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
