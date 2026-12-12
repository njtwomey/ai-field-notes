/**
 * Explaining a model (omai-engine/explain): a random forest, a single tree or a small MLP trained on an attribution
 * task (main effects on x₁ and x₂, an interaction x₃x₄, two irrelevant features). Drag the ink point to a row to
 * explain it by TreeSHAP, KernelSHAP, LIME, integrated gradients and SmoothGrad; then KernelSHAP's sampled estimate
 * against exact Shapley values as the coalitions grow, and the global view of permutation importance and partial
 * dependence with ICE curves. Trees fit and the studies run in `showcase.worker.ts`; the MLP trains in the explanation
 * pages' worker (`useTrainedMlp`); the five local attributions are cheap and run on the page.
 */
import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { FitRow } from './fit-row'
import { fmt, useTrainedMlp } from './mlp'
import type { MlpSetup } from './network'
import {
  attributionData,
  BACKGROUND,
  BUDGETS,
  D,
  localAttributions,
  quantityOf,
  type Convergence,
  type ConvergenceInput,
  type ExplainedModel,
  type FitInput,
  type GlobalInput,
  type GlobalView,
  type MethodKey,
  type ModelKind,
} from './showcase-study'
import { TrainRow } from './training'
import { useWorkerJob } from './use-worker-job'
import type { TreeModel } from 'omai-engine/trees'

const createWorker = () => new Worker(new URL('./showcase.worker.ts', import.meta.url), { type: 'module' })

const FEATURES = ['x₁', 'x₂', 'x₃', 'x₄', 'x₅', 'x₆']
const BOX: [number, number] = [-3.5, 3.5]

type Setup = {
  model: ModelKind
  n: number
  noise: number
  seed: number
  trees: number
  depth: number
  width: number
  steps: number
}

const METHODS: { key: MethodKey; label: string; slot: number }[] = [
  { key: 'tree', label: 'TreeSHAP (path-dependent)', slot: 2 },
  { key: 'kernel', label: 'KernelSHAP (exact, interventional)', slot: 3 },
  { key: 'lime', label: 'LIME slope × (x − x̄)', slot: 4 },
  { key: 'ig', label: 'integrated gradients', slot: 5 },
  { key: 'smooth', label: 'SmoothGrad × (x − x̄)', slot: 6 },
]
const MODELS: { value: ModelKind; label: string }[] = [
  { value: 'forest', label: 'random forest' },
  { value: 'tree', label: 'decision tree' },
  { value: 'mlp', label: 'MLP (6 → h → 1, tanh)' },
]

export function ExplainShowcase() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    n: 400,
    noise: 0.5,
    seed: 0,
    model: 'forest' as ModelKind,
    trees: 30,
    depth: 5,
    width: 16,
    steps: 400,
    focus: 0,
  })
  const current: Setup = {
    model: v.model,
    n: Math.max(50, Math.round(v.n)),
    noise: v.noise,
    seed: Math.round(v.seed),
    trees: Math.max(1, Math.round(v.trees)),
    depth: Math.max(1, Math.round(v.depth)),
    width: Math.max(2, Math.round(v.width)),
    steps: Math.max(1, Math.round(v.steps)),
  }
  const [trained, setTrained] = useState<Setup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const data = useMemo(
    () => attributionData(shown.seed, shown.n, shown.noise, 'train'),
    [shown.seed, shown.n, shown.noise],
  )
  const n = data.y.length
  const focus = Math.min(Math.max(0, Math.round(v.focus)), n - 1)

  // The trees fit in the worker; the MLP trains in the explanation pages' worker, its checkpoints on a player.
  const treeSetup = trained && trained.model !== 'mlp' ? { ...trained, model: trained.model } : null
  const fit = useWorkerJob<FitInput, TreeModel[] | null>(
    createWorker,
    'fitting',
    treeSetup ? { kind: 'fit', ...treeSetup } : null,
    [trained],
    null,
  )
  const mlpSetup = useMemo((): MlpSetup | null => {
    if (!trained || trained.model !== 'mlp') return null
    return {
      data: attributionData(trained.seed, trained.n, trained.noise, 'train'),
      inputs: D,
      width: trained.width,
      depth: 1,
      activation: 'tanh',
      steps: trained.steps,
      rate: 0.02,
      l2: 1e-3,
      seed: trained.seed,
      batch: 64,
    }
  }, [trained])
  const mlp = useTrainedMlp(mlpSetup)
  const model = useMemo((): ExplainedModel | null => {
    if (!trained) return null
    if (trained.model === 'mlp') return mlp.net ? { kind: 'mlp', net: mlp.net } : null
    return fit.value ? { kind: 'trees', trees: fit.value } : null
  }, [trained, mlp.net, fit.value])

  const x = useMemo(() => data.x[focus] ?? new Array<number>(D).fill(0), [data, focus])
  const at = useMemo(() => (model ? localAttributions(model, x, data.x, focus) : null), [model, x, data, focus])
  const methods = METHODS.filter((m) => at?.out[m.key])
  const top = Math.max(0.1, ...methods.flatMap((m) => (at?.out[m.key] ?? []).map(Math.abs))) * 1.1
  const attrRange = useHeldRange([-top, top], `${focus}-${JSON.stringify(trained)}-${mlp.cpIndex}`)
  const quantity = quantityOf(model)

  const buildRows = useCallback(
    (fig: Figure) => {
      const where = (label: number) => {
        const idx = data.y.map((_, i) => i).filter((i) => data.y[i] === label)
        return { x: idx.map((i) => data.x[i]?.[0] ?? 0), y: idx.map((i) => data.x[i]?.[1] ?? 0) }
      }
      return cartesian(
        [
          points([
            { name: 'y = 0', ...where(0), colour: slot(tk, 0), size: 5, opacity: 0.7 },
            { name: 'y = 1', ...where(1), colour: slot(tk, 1), size: 5, opacity: 0.7 },
          ]),
        ],
        { figure: fig, x: { label: 'x₁', limits: BOX }, y: { label: 'x₂', limits: BOX }, aspect: 'equal' },
      )
    },
    [data, tk],
  )
  // Drag the explained row's point: it snaps to the nearest row on (x₁, x₂).
  const handle = (
    <DraggablePoints
      points={[[x[0] ?? 0, x[1] ?? 0]]}
      constrain={inBox(BOX, BOX)}
      colour={tk.fg}
      radius={8}
      labels={[`row ${focus}`]}
      onChange={(pts) => {
        const p = pts[0]
        if (!p) return
        let best = 0
        let bd = Number.POSITIVE_INFINITY
        data.x.forEach((r, i) => {
          const dd = ((r[0] ?? 0) - p[0]) ** 2 + ((r[1] ?? 0) - p[1]) ** 2
          if (dd < bd) {
            bd = dd
            best = i
          }
        })
        if (best !== focus) set({ focus: best })
      }}
    />
  )
  const buildAttributions = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            FEATURES,
            methods.map((m) => ({ name: m.label, values: at?.out[m.key] ?? [], colour: slot(tk, m.slot) })),
          ),
          referenceLines({ y: [0] }, { dash: 'solid' }),
        ],
        { figure: fig, x: { label: 'feature' }, y: { label: `attribution to ${quantity}`, limits: attrRange } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- methods is made of at
    [at, attrRange, quantity, tk],
  )
  const status = !trained
    ? ''
    : fit.running
      ? 'fitting…'
      : `fitted ${shown.model === 'forest' ? `${shown.trees} trees` : 'one tree'} of depth ≤ ${shown.depth}`
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Explain one prediction five ways"
        purpose="Shapley values split a prediction minus the average prediction among the features fairly (TreeSHAP and KernelSHAP compute them for two value functions); LIME fits a local line; integrated gradients and SmoothGrad read the network's gradients. On this task they agree on the main effects, split the interaction between x₃ and x₄, and give the irrelevant features nothing."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data" columns={3}>
              <NumberField
                label="rows n"
                value={current.n}
                onChange={(u) => set({ n: u })}
                min={50}
                max={5000}
                step={50}
                integer
              />
              <NumberField
                label="label noise sd"
                value={v.noise}
                onChange={(u) => set({ noise: u })}
                min={0}
                max={2}
                step={0.05}
              />
              <NumberField
                label="seed"
                value={current.seed}
                onChange={(u) => set({ seed: u })}
                min={0}
                max={20}
                step={1}
                integer
              />
            </ControlPanel>
            <ControlPanel title="2 · model" columns={3}>
              <Select label="model" value={v.model} options={MODELS} onChange={(u: ModelKind) => set({ model: u })} />
              {current.model === 'forest' && (
                <NumberField
                  label="trees"
                  value={current.trees}
                  onChange={(u) => set({ trees: u })}
                  min={1}
                  max={300}
                  step={10}
                  integer
                />
              )}
              {current.model !== 'mlp' && (
                <NumberField
                  label="max depth"
                  value={current.depth}
                  onChange={(u) => set({ depth: u })}
                  min={1}
                  max={12}
                  step={1}
                  integer
                />
              )}
              {current.model === 'mlp' && (
                <NumberField
                  label="hidden units h"
                  value={current.width}
                  onChange={(u) => set({ width: u })}
                  min={2}
                  max={64}
                  step={2}
                  integer
                />
              )}
              {current.model === 'mlp' && (
                <NumberField
                  label="Adam steps"
                  value={current.steps}
                  onChange={(u) => set({ steps: u })}
                  min={1}
                  max={5000}
                  step={50}
                  integer
                />
              )}
            </ControlPanel>
            {current.model === 'mlp' ? (
              <TrainRow
                label="3 · train"
                trained={trained?.model === 'mlp'}
                stale={stale}
                mlp={mlp}
                onTrain={() => setTrained({ ...current })}
              />
            ) : (
              <FitRow
                label="3 · train"
                fitted={trained !== null && trained.model !== 'mlp'}
                stale={stale}
                running={fit.running}
                progress={fit.progress}
                error={fit.error}
                again="Retrain"
                waiting="Not trained yet: choose a model, then press Train."
                changed="Settings changed since this model was trained: press Retrain."
                onFit={() => setTrained({ ...current })}
                status={status}
              />
            )}
          </div>
        }
        readouts={[
          { label: 'row explained', value: `${focus} (label y = ${data.y[focus] ?? '—'})` },
          { label: `model ${quantity}`, value: at ? fmt(at.output) : '—' },
          { label: 'average over the background', value: at ? fmt(at.base) : '—' },
          { label: 'LIME weighted R²', value: at ? fmt(at.limeScore) : '—' },
          ...(at && Number.isFinite(at.delta) ? [{ label: 'IG completeness gap', value: fmt(at.delta, 2) }] : []),
          { label: `features of row ${focus}`, value: x.map((u) => fmt(u, 2)).join(', ') },
        ]}
        caption={`Data (seeded, composed from omai-engine's normal draws): ${n} rows of six standard normal features with y = 1 when 2x₁ − 1.5x₂ + 1.5x₃x₄ + noise > 0. Press Train to fit the chosen model (omai's random forest or decision tree in a worker; the MLP by Adam in the explanation pages' worker, its player stepping through checkpoints from the untrained network). Left: the rows on (x₁, x₂), coloured by label; drag the ink point and it snaps to the nearest row, the row explained. Right: each method's attribution per feature. TreeSHAP (trees only) uses the trees' own covers to average out unknown features; KernelSHAP uses the first ${BACKGROUND} rows as background and enumerates all 62 coalitions, so it is exact; both sum to the output minus the average. LIME fits a ridge line to 1000 Gaussian perturbations weighted by distance; its bar is the slope per standard deviation times the row's offset from the training mean in standard deviations, so it compares with the others. Integrated gradients and SmoothGrad × (x − x̄) (MLP only) start from the background mean; integrated gradients also sum to f(x) − f(x̄).`}
      >
        <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[40fr_60fr]">
          <ResponsiveChart className="min-w-0" square build={buildRows} overlay={handle} />
          <ResponsiveChart className="min-w-0" aspect={1.3} build={buildAttributions} />
        </div>
      </FigureFrame>
      <ConvergenceSpecimen
        model={model}
        focus={focus}
        x={x}
        background={data.x.slice(0, BACKGROUND)}
        seed={shown.seed}
        noise={shown.noise}
      />
    </>
  )
}

// ── KernelSHAP against exact Shapley values; permutation importance and partial dependence ───────────────────────────

function ConvergenceSpecimen({
  model,
  focus,
  x,
  background,
  seed,
  noise,
}: {
  model: ExplainedModel | null
  focus: number
  x: number[]
  background: number[][]
  seed: number
  noise: number
}) {
  const tk = useTokens()
  const { values: v, set } = useParams({ repeats: 10, feature: 0 })
  const repeats = Math.max(2, Math.round(v.repeats))
  const feature = Math.min(D - 1, Math.max(0, Math.round(v.feature)))
  const conv = useWorkerJob<ConvergenceInput, Convergence | null>(
    createWorker,
    'sampling coalitions',
    model ? { kind: 'convergence', model, x, background, repeats, focus } : null,
    [model, focus, repeats],
    null,
  )
  const global = useWorkerJob<GlobalInput, GlobalView | null>(
    createWorker,
    'permuting and sweeping',
    model ? { kind: 'global', model, seed, noise, feature } : null,
    [model, seed, noise, feature],
    null,
  )
  const c = conv.value
  const gl = global.value
  const quantity = quantityOf(model)
  const errRange = useHeldRange(c ? [0, Math.max(1e-6, ...c.hi.filter(Number.isFinite)) * 1.1] : [0, 1], String(focus))
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            c
              ? [
                  {
                    name: 'median error',
                    x: BUDGETS,
                    y: c.median,
                    colour: slot(tk, 3),
                    markers: true,
                    opacity: conv.stale ? 0.4 : 1,
                  },
                  {
                    name: '90th percentile',
                    x: BUDGETS,
                    y: c.hi,
                    colour: slot(tk, 3),
                    dash: 'dashed',
                    opacity: conv.stale ? 0.4 : 1,
                  },
                ]
              : [],
          ),
          referenceLines({ x: [{ value: 62, label: 'exact' }] }, { dash: 'dashed' }),
        ],
        {
          figure: fig,
          x: { label: 'coalitions sampled (exact at 62)', limits: [0, 65] },
          y: { label: 'largest |φ̂ᵢ − φᵢ|', limits: errRange },
        },
      ),
    [c, conv.stale, errRange, tk],
  )
  const impRange = useHeldRange(
    gl
      ? [
          Math.min(0, ...gl.importance.mean),
          Math.max(0.01, ...gl.importance.mean.map((m, j) => m + (gl.importance.std[j] ?? 0))) * 1.1,
        ]
      : [0, 0.3],
    'importance',
  )
  const buildImportance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(FEATURES, [
            {
              name: 'accuracy drop',
              values: gl?.importance.mean ?? FEATURES.map(() => 0),
              errors: gl?.importance.std ?? FEATURES.map(() => 0),
              colour: slot(tk, 2),
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'feature' },
          y: { label: 'accuracy drop when shuffled', limits: impRange },
          legend: false,
        },
      ),
    [gl, impRange, tk],
  )
  const pdRange = useHeldRange(
    gl ? [Math.min(...gl.ice.flat(), ...gl.average), Math.max(...gl.ice.flat(), ...gl.average)] : [0, 1],
    `${feature}-${model?.kind ?? ''}`,
  )
  const buildPd = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            gl
              ? [
                  {
                    name: 'ICE',
                    x: gl.ice.flatMap(() => [...gl.grid, Number.NaN]),
                    y: gl.ice.flatMap((r) => [...r, Number.NaN]),
                    colour: tk.muted,
                    width: 0.75,
                    opacity: 0.6,
                  },
                  {
                    name: 'partial dependence',
                    x: gl.grid,
                    y: gl.average,
                    colour: tk.fg,
                    width: 2.5,
                    opacity: global.stale ? 0.4 : 1,
                  },
                ]
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: FEATURES[feature] ?? 'feature', limits: gl ? [gl.grid[0] ?? -2, gl.grid.at(-1) ?? 2] : [-2, 2] },
          y: { label: quantity, limits: pdRange },
        },
      ),
    [gl, global.stale, feature, quantity, pdRange, tk],
  )
  const failed = c ? c.failed.reduce((a, b) => a + b, 0) : 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="KernelSHAP converges to the exact Shapley values; the global view"
      purpose="KernelSHAP estimates Shapley values by a kernel-weighted regression over sampled coalitions, so its error falls as the coalitions grow and vanishes when all 62 are enumerated; summed over the data, permutation importance and partial dependence show which features matter overall and how."
      controls={
        <ControlPanel title="1 · sampling and global view" columns={2}>
          <NumberField
            label="repeats per budget"
            value={repeats}
            onChange={(u) => set({ repeats: u })}
            min={2}
            max={200}
            step={5}
            integer
          />
          <Select
            label="partial dependence on"
            value={feature}
            options={FEATURES.map((f, j) => ({ value: j, label: f }))}
            onChange={(u: number) => set({ feature: u })}
          />
        </ControlPanel>
      }
      readouts={[
        { label: `row ${focus}: largest |exact Shapley value|`, value: c ? fmt(c.scale) : '—' },
        { label: `median error at ${BUDGETS[0]} coalitions`, value: c ? fmt(c.median[0] ?? Number.NaN) : '—' },
        { label: 'median error at 30 coalitions', value: c ? fmt(c.median[BUDGETS.indexOf(30)] ?? Number.NaN) : '—' },
        ...(failed > 0 ? [{ label: 'singular draws skipped', value: String(failed) }] : []),
        ...FEATURES.map((name, j) => ({
          label: `importance ${name}`,
          value: gl
            ? `${fmt(gl.importance.mean[j] ?? Number.NaN, 2)} ± ${fmt(gl.importance.std[j] ?? Number.NaN, 1)}`
            : '—',
        })),
      ]}
      caption={`Uses the model trained above and the row chosen there; both studies run in a worker. Left: KernelSHAP's largest error against the exact Shapley values (omai's shapleyValues of the interventional game, all 2⁶ coalitions), median (line) and 90th percentile (dashed) over ${repeats} seeded repeats per budget; a draw whose coalitions leave the weighted regression singular is skipped (counted in the readouts). Middle: permutation importance, the drop in accuracy on 1000 fresh rows when one feature's column is shuffled (mean and sd of five shuffles); the irrelevant x₅ and x₆ stay near zero, and the interaction pair shows up although neither has a main effect. Right: forty ICE curves (thin), each one row's prediction as the chosen feature sweeps its 5–95% range, and their mean, the partial dependence (ink). The interaction features have a flat partial dependence but fanning ICE curves: their effect depends on the other feature's sign.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildError} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildImportance} />
        <ResponsiveChart className="min-w-0" aspect={1.1} build={buildPd} />
      </div>
    </FigureFrame>
  )
}
