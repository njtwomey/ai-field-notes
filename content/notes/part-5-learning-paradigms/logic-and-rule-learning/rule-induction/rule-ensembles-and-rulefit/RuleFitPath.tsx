import { type ReactNode, useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Readouts,
  type ReadoutItem,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import { gradientBoostingRegressor } from 'omai-engine/ensembles'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { ruleText } from '../_shared/rule-conditions'
import { ensembleRules, ruleFitPath, ruleFitPredict, ruleImportances } from '../_shared/rulefit'

const N_TRAIN = 400
const N_TEST = 1000

const mse = (p: readonly number[], y: readonly number[]) => p.reduce((a, v, i) => a + (v - y[i]) ** 2, 0) / y.length

/** Readouts in titled groups, drawn under the charts. */
function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex w-full flex-col gap-3">
      {groups.map((g, k) => (
        <div key={k} className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** A y range that only grows (aifn's `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Palette slot k of the site's tokens (aifn `slot: k`). */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/**
 * RuleFit on Friedman's first benchmark: rules from every node of a boosted ensemble, a lasso path over them and the
 * linear terms, held-out error against the number of terms kept, and the coefficient paths.
 */
export function RuleFitPath() {
  const tokens = useTokens()
  const { values, set } = useParams({ trees: 50, leaves: 4, rate: 0.1, linear: true as boolean, seed: 1 })
  const { trees, leaves, rate, linear, seed } = values

  const data = useMemo(() => {
    const draw = (part: string, n: number) =>
      generate(friedman1, { knobs: { n, nFeatures: 10, noise: 1 }, key: keyFromPath(0, 'rulefit', part, seed) }).data
    const tr = draw('train', N_TRAIN)
    const te = draw('test', N_TEST)
    return {
      xtr: toArray(tr.x) as number[][],
      ytr: Array.from(toFlat(tr.y)),
      xte: toArray(te.x) as number[][],
      yte: Array.from(toFlat(te.y)),
    }
  }, [seed])

  const linearOnly = useMemo(() => {
    const fit = ruleFitPath(data.xtr, data.ytr, [], { count: 30, span: 2.5, tolerance: 1e-5, maxSteps: 500 })
    return Math.min(...fit.alphas.map((_, t) => mse(ruleFitPredict(fit, t, data.xte), data.yte)))
  }, [data])

  const result = useMemo(() => {
    // Best-first trees of at most `leaves` leaves; a depth limit of `leaves` never binds.
    const model = gradientBoostingRegressor({
      nEstimators: trees,
      learningRate: rate,
      maxLeafNodes: leaves,
      maxDepth: leaves,
      subsample: 0.5,
    }).fit({ x: data.xtr, y: data.ytr }, { key: keyFromPath(0, 'rulefit-boost', seed) })
    const ensembleTest = mse(Array.from(toFlat(model.predict(data.xte))), data.yte)
    const rules = ensembleRules(model.params.stages.map((s) => s[0]))
    const fit = ruleFitPath(data.xtr, data.ytr, rules, {
      linear,
      count: 30,
      span: 2.5,
      tolerance: 1e-5,
      maxSteps: 500,
    })
    const test = fit.alphas.map((_, t) => mse(ruleFitPredict(fit, t, data.xte), data.yte))
    const train = fit.alphas.map((_, t) => mse(ruleFitPredict(fit, t, data.xtr), data.ytr))
    const best = test.indexOf(Math.min(...test))
    return { fit, test, train, best, ensembleTest, candidates: rules.length }
  }, [data, trees, leaves, rate, linear, seed])
  const { fit, test, train, best, ensembleTest, candidates } = result

  const settings = `${trees}/${leaves}/${rate}/${linear}/${seed}`
  const [pick, setPick] = useState({ settings, t: -1 })
  const t = pick.settings === settings && pick.t >= 0 ? Math.min(pick.t, fit.alphas.length - 1) : best
  const nearest = (count: number) => {
    let arg = 0
    fit.nonzero.forEach((v, k) => {
      if (Math.abs(v - count) < Math.abs(fit.nonzero[arg] - count)) arg = k
    })
    return arg
  }

  const terms = useMemo(() => ruleImportances(fit, t), [fit, t])
  const top = terms.slice(0, 3).map((r) => r.index)
  const describe = (r: (typeof terms)[number]) =>
    r.kind === 'rule' ? ruleText(r.conditions) : `linear term in x${r.feature + 1}`

  const topKey = top.join(',')
  const paths = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    const K = fit.coef[0].length
    for (let k = 0; k < K; k++) {
      if (top.includes(k) || fit.coef.every((c) => c[k] === 0)) continue
      for (let s = 0; s < fit.alphas.length; s++) {
        x.push(fit.alphas[s])
        y.push(fit.coef[s][k])
      }
      x.push(Number.NaN)
      y.push(Number.NaN)
    }
    return { x, y }
  }, [fit, topKey]) // eslint-disable-line react-hooks/exhaustive-deps

  const maxTerms = Math.max(...fit.nonzero, 1)
  const coefRange = useMemo(() => {
    const all = fit.coef.flat()
    return [Math.min(0, ...all), Math.max(0, ...all)]
  }, [fit])
  const errorMax = useMemo(
    () => Math.max(...test, ...train, ensembleTest, linearOnly),
    [test, train, ensembleTest, linearOnly],
  )
  const coefHeld = useHeldRange(niceRange(padRange((extentOf(coefRange) ?? [0, 1]) as Range, 0.04)))
  const alphaRange = useMemo((): Range => {
    const pos = fit.alphas.filter((v) => v > 0)
    return [Math.min(...pos), Math.max(...pos)]
  }, [fit])

  const ruleCount = terms.filter((r) => r.kind === 'rule').length

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'held-out error', x: fit.nonzero, y: test, colour: tokens.tab0 },
            { name: 'training error', x: fit.nonzero, y: train, colour: tokens.tab1 },
            {
              name: 'boosted ensemble',
              x: [0, maxTerms],
              y: [ensembleTest, ensembleTest],
              colour: tokens.fg,
              dash: 'dashed',
            },
            {
              name: 'linear terms alone',
              x: [0, maxTerms],
              y: [linearOnly, linearOnly],
              colour: tokens.muted,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'terms with nonzero coefficient', limits: [0, maxTerms] },
          y: { label: 'mean squared error', limits: [0, niceRange([0, errorMax])[1]] },
        },
      ),
    [fit, test, train, maxTerms, ensembleTest, linearOnly, errorMax, tokens],
  )
  const buildPaths = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        ...(paths.x.length > 0 ? [{ name: 'other terms', ...paths, colour: tokens.muted, width: 0.6 }] : []),
        ...top.map((k, j) => ({
          name: describe(terms[j]),
          x: fit.alphas,
          y: fit.coef.map((c) => c[k]),
          colour: slotColour(tokens, j),
        })),
        { x: [fit.alphas[t], fit.alphas[t]], y: coefRange, colour: tokens.fg, dash: 'dashed' as const },
      ]
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'lasso penalty α', scale: 'log', inverse: true, limits: alphaRange },
        y: { label: 'coefficient (scaled design)', limits: coefHeld },
      })
    },
    [paths, top, terms, fit, t, coefRange, alphaRange, coefHeld, tokens], // eslint-disable-line react-hooks/exhaustive-deps
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RuleFit: a lasso path over rules from a boosted ensemble"
      caption={`Friedman's first benchmark: ${N_TRAIN} training rows of ten uniform inputs, y = 10 sin(πx₁x₂) + 20(x₃ − ½)² + 10x₄ + 5x₅ + noise of variance 1, and ${N_TEST} held-out rows; x₆ to x₁₀ are noise. Gradient boosting grows the trees (half of the rows per tree); every node except a root becomes a 0/1 rule, rules with identical coverage are merged, and the winsorised inputs, scaled to standard deviation 0.4, join as linear terms when switched on. Left: training and held-out error along the lasso path against the number of terms kept, with the held-out error of the boosted ensemble that supplied the rules (dashed ink) and of the best lasso on the linear terms alone (dashed grey). Right: the coefficient paths as the penalty falls; the three most important terms at the chosen penalty are coloured. Drag the vertical line to choose a penalty; it opens at the smallest held-out error.`}
      controls={
        <>
          <NumberField
            label="trees in the ensemble"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={5}
            max={150}
            integer
            ladder={[20, 50, 100]}
          />
          <NumberField
            label="leaves per tree"
            value={leaves}
            onChange={(v) => set({ leaves: v })}
            min={2}
            max={8}
            integer
            ladder={[2, 4, 6]}
          />
          <NumberField
            label="boosting learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3]}
          />
          <Toggle label="add the linear terms" value={linear} onChange={(v) => set({ linear: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 280}
            narrowAspect={350 / 280}
            build={buildError}
            overlay={
              <DraggableLine
                axis="x"
                value={fit.nonzero[t]}
                onChange={(x) => setPick({ settings, t: nearest(x) })}
                min={0}
                max={maxTerms}
                label="penalty"
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildPaths} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `at α = ${formatNumber(fit.alphas[t])}`,
              items: [
                { label: 'terms kept', value: `${fit.nonzero[t]} (${ruleCount} rules)` },
                { label: 'held-out MSE, training MSE', value: `${formatNumber(test[t])}, ${formatNumber(train[t])}` },
                {
                  label: 'smallest held-out MSE on the path',
                  value: `${formatNumber(test[best])} with ${fit.nonzero[best]} terms`,
                },
                { label: 'boosted ensemble, held-out MSE', value: formatNumber(ensembleTest) },
                { label: 'lasso on the linear terms alone', value: formatNumber(linearOnly) },
                {
                  label: 'candidate rules',
                  value: `${candidates} from the trees, ${fit.rules.length} after merging equal coverage`,
                },
              ],
            },
            {
              title: 'most important terms',
              items: terms.slice(0, 6).map((r, k) => ({
                label: `${k + 1}. ${describe(r)}`,
                value: `${r.kind === 'rule' ? `s = ${r.support.toFixed(2)}, ` : ''}coef ${formatNumber(r.coefficient)}, importance ${formatNumber(r.importance)}`,
              })),
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
