/**
 * Attributions compared and evaluated (omai-engine/explain): an MLP trained on noise images (or sequences) in which
 * class 1 carries a planted motif. A test example is explained by seven methods beside the motif's true cells; deletion
 * and insertion curves rank them by faithfulness; cascading model randomisation and a model trained on random labels
 * check whether each explanation depends on the model at all (Adebayo et al.'s sanity checks). The MLPs train in the
 * explanation pages' worker; the averaged curves and the sanity checks run in `attributions.worker.ts`.
 */
import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import {
  attribute,
  deletion,
  motifMask,
  motifShare,
  plantedData,
  randomLabels,
  shapeOf,
  type DeletionInput,
  type DeletionResult,
  type Kind,
  type Maps,
  type MethodKey,
  type SanityInput,
  type SanityResult,
} from './attributions-study'
import { fmt, imageRows, useTrainedMlp } from './mlp'
import type { Mlp, MlpSetup } from './network'
import { TrainRow } from './training'
import { useWorkerJob } from './use-worker-job'

const createWorker = () => new Worker(new URL('./attributions.worker.ts', import.meta.url), { type: 'module' })

type Baseline = 'zero' | 'mean' | 'noise'
type Setup = { kind: Kind; n: number; noise: number; seed: number; width: number; steps: number }

const METHODS: { key: MethodKey; label: string; slot: number }[] = [
  { key: 'gradient', label: 'gradient', slot: 0 },
  { key: 'gxi', label: 'gradient × (x − x′)', slot: 1 },
  { key: 'ig', label: 'integrated gradients', slot: 2 },
  { key: 'smooth', label: 'SmoothGrad', slot: 3 },
  { key: 'deeplift', label: 'DeepLIFT', slot: 4 },
  { key: 'expected', label: 'expected gradients', slot: 5 },
  { key: 'occlusion', label: 'occlusion', slot: 6 },
  { key: 'random', label: 'random', slot: 7 },
]
const KINDS = [
  { value: 'image' as Kind, label: '8 × 8 images, planted plus' },
  { value: 'sequence' as Kind, label: 'length-32 sequences, planted bump' },
]
const BASELINES = [
  { value: 'zero' as Baseline, label: 'zero (the noise mean)' },
  { value: 'mean' as Baseline, label: 'mean training input' },
  { value: 'noise' as Baseline, label: 'a class-0 test example' },
]

/** One attribution map as a heatmap panel: signed maps on a diverging scale about 0, each scaled to its own largest value. */
function MapPanel({
  title,
  map,
  kind,
  signed,
  stale,
}: {
  title: string
  map: readonly number[] | null
  kind: Kind
  signed: boolean
  stale: boolean
}) {
  const [h, w] = shapeOf(kind)
  const build = useCallback(
    (fig: Figure) => {
      const top = map ? Math.max(1e-9, ...map.map(Math.abs)) : 1
      return cartesian(
        map
          ? [
              heatmap(imageRows(map, h, w), {
                x: Array.from({ length: w }, (_, c) => c),
                y: Array.from({ length: h }, (_, r) => r),
                smooth: 'cells',
                ramp: signed ? 'rdbu' : 'blues',
                range: signed ? [-top, top] : [Math.min(0, ...map), top],
                colourBar: false,
                opacity: stale ? 0.5 : 1,
              }),
            ]
          : [],
        {
          figure: fig,
          title,
          x: { show: false, limits: [-0.5, w - 0.5] },
          y: { show: false, limits: [-0.5, h - 0.5] },
          legend: false,
          ...(kind === 'image' ? { aspect: 'equal' as const } : {}),
        },
      )
    },
    [map, h, w, signed, stale, title, kind],
  )
  return <ResponsiveChart className="min-w-0" aspect={kind === 'image' ? 1 : 2.2} build={build} />
}

export function AttributionsShowcase() {
  const { values: v, set } = useParams({
    kind: 'image' as Kind,
    n: 1200,
    noise: 0.35,
    seed: 0,
    width: 32,
    steps: 800,
    example: 0,
    baseline: 'zero' as Baseline,
  })
  const current: Setup = {
    kind: v.kind,
    n: Math.max(100, Math.round(v.n)),
    noise: v.noise,
    seed: Math.round(v.seed),
    width: Math.max(4, Math.round(v.width)),
    steps: Math.max(1, Math.round(v.steps)),
  }
  const [trained, setTrained] = useState<Setup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const kind = shown.kind
  const [h, w] = shapeOf(kind)
  const d = h * w
  const setup = useMemo((): MlpSetup | null => {
    if (!trained) return null
    const data = plantedData(trained.kind, trained.n, trained.noise, trained.seed, 'train')
    const [th, tw] = shapeOf(trained.kind)
    return {
      data: { x: data.x, y: data.y },
      inputs: th * tw,
      width: trained.width,
      depth: 2,
      activation: 'relu',
      steps: trained.steps,
      rate: 0.01,
      l2: 1e-3,
      seed: trained.seed,
    }
  }, [trained])
  // The same network trained on labels flipped at random with probability ½ (labels independent of the inputs).
  const randomSetup = useMemo(
    (): MlpSetup | null => (setup && trained ? { ...setup, data: randomLabels(setup.data, trained.seed) } : null),
    [setup, trained],
  )
  const mlp = useTrainedMlp(setup)
  const randomMlp = useTrainedMlp(randomSetup, { latest: true })
  const train = useMemo(
    () => plantedData(kind, shown.n, shown.noise, shown.seed, 'train'),
    [kind, shown.n, shown.noise, shown.seed],
  )
  const test = useMemo(() => plantedData(kind, 200, shown.noise, shown.seed, 'test'), [kind, shown.noise, shown.seed])
  const positives = useMemo(() => test.y.map((_, i) => i).filter((i) => test.y[i] === 1), [test])
  const negative = useMemo(() => test.y.indexOf(0), [test])
  const example = Math.min(Math.max(0, Math.round(v.example)), positives.length - 1)
  const index = positives[example] ?? 0
  const x = useMemo(() => test.x[index] ?? new Array<number>(d).fill(0), [test, index, d])
  const mask = useMemo(() => motifMask(kind, test.anchor[index] ?? 0), [kind, test, index])
  const background = useMemo(() => train.x.slice(0, 100), [train])
  const baseline = useMemo(() => {
    if (v.baseline === 'mean')
      return Array.from({ length: d }, (_, j) => train.x.reduce((a, r) => a + (r[j] ?? 0), 0) / train.x.length)
    if (v.baseline === 'noise') return test.x[negative] ?? new Array<number>(d).fill(0)
    return new Array<number>(d).fill(0)
  }, [v.baseline, train, test, negative, d])

  const others = useMemo(() => positives.slice(0, 20).map((i) => test.x[i] ?? []), [positives, test])

  const net = mlp.net
  // Eight maps of one input take tens of milliseconds: computed on the page.
  const maps = useMemo(
    () => (net ? attribute(net, x, baseline, background, kind, String(index)) : null),
    [net, x, baseline, background, kind, index],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="Seven attributions of a planted motif"
        purpose="Each method assigns the network's logit to the input cells; on this task the right answer is known (the motif's cells), so the maps can be compared with it and with each other."
        controls={
          <div className="flex w-full flex-col gap-3">
            <ControlPanel title="1 · data and model" columns={3}>
              <Select label="inputs" value={v.kind} options={KINDS} onChange={(u: Kind) => set({ kind: u })} />
              <NumberField
                label="training rows"
                value={current.n}
                onChange={(u) => set({ n: u })}
                min={100}
                max={10000}
                step={100}
                integer
              />
              <NumberField
                label="noise sd"
                value={v.noise}
                onChange={(u) => set({ noise: u })}
                min={0.1}
                max={1}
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
              <NumberField
                label="hidden units"
                value={current.width}
                onChange={(u) => set({ width: u })}
                min={4}
                max={128}
                step={4}
                integer
              />
              <NumberField
                label="Adam steps"
                value={current.steps}
                onChange={(u) => set({ steps: u })}
                min={1}
                max={10000}
                step={100}
                integer
              />
            </ControlPanel>
            <ControlPanel title="2 · explain" columns={2}>
              <NumberField
                label="test example (class 1)"
                value={example}
                onChange={(u) => set({ example: u })}
                min={0}
                max={Math.max(0, positives.length - 1)}
                step={1}
                integer
              />
              <Select
                label="baseline"
                value={v.baseline}
                options={BASELINES}
                onChange={(u: Baseline) => set({ baseline: u })}
              />
            </ControlPanel>
            <TrainRow
              label="3 · train"
              trained={trained !== null}
              stale={stale}
              mlp={mlp}
              onTrain={() => setTrained({ ...current })}
              note={randomMlp.run.running ? 'random-label model training…' : undefined}
            />
          </div>
        }
        readouts={[
          ...METHODS.map((m) => ({
            label: `${m.label}: share of |attribution| on the motif`,
            value: maps ? fmt(motifShare(maps[m.key], mask), 2) : '—',
          })),
          { label: "motif's share of cells", value: fmt(mask.filter(Boolean).length / d, 2) },
        ]}
        caption={`Data (seeded, composed from omai-engine's normal and randint draws): ${shown.n} ${kind === 'image' ? '8 × 8 images' : 'length-32 sequences'} of Gaussian noise (sd ${shown.noise}); every other one (class 1) carries a motif of height 1.2 at a random place (${kind === 'image' ? 'a 3 × 3 plus' : 'a five-step bump'}). Press Train to fit a ${d} → ${shown.width} → ${shown.width} → 1 ReLU MLP by Adam in the worker (a second copy is trained at the same time on labels flipped with probability ½ by omai's withLabelNoise, for the sanity check below). The panels show the chosen class-1 test example (test row ${index}), the motif's true cells and each attribution of the logit (red positive, blue negative, each scaled to its own largest value). Gradients and SmoothGrad (32 noisy copies, sd 0.3) are local slopes; gradient × (x − baseline x′), integrated gradients (32 steps), DeepLIFT (rescale rule) and occlusion (${kind === 'image' ? '2 × 2' : 'width-3'} windows set to the baseline) measure change from the baseline; expected gradients averages integrated gradients over the first 100 training inputs as baselines. Change the baseline to see the baseline-dependent methods move: from the mean input, cells that are typical carry nothing. The readout is each map's share of absolute mass on the motif (omai's localisation of |attribution|).`}
      >
        <div className="grid w-full grid-cols-2 gap-2 sm:grid-cols-5">
          <MapPanel title="input" map={x} kind={kind} signed stale={false} />
          <MapPanel title="motif (truth)" map={mask.map((m) => (m ? 1 : 0))} kind={kind} signed={false} stale={false} />
          {METHODS.map((m) => (
            <MapPanel key={m.key} title={m.label} map={maps ? maps[m.key] : null} kind={kind} signed stale={false} />
          ))}
        </div>
      </FigureFrame>
      <DeletionFigure
        net={net}
        x={x}
        baseline={baseline}
        maps={maps}
        others={others}
        background={background}
        kind={kind}
        index={index}
        d={d}
      />
      <SanityFigure
        net={net}
        randomNet={randomMlp.net}
        x={x}
        baseline={baseline}
        background={background}
        kind={kind}
        index={index}
      />
    </>
  )
}

// ── Deletion and insertion ───────────────────────────────────────────────────────────────────────────────────────────

type Mode = 'deletion' | 'insertion'
const MODES = [
  { value: 'deletion' as Mode, label: 'deletion (most important first)' },
  { value: 'insertion' as Mode, label: 'insertion (from the baseline)' },
]

function DeletionFigure({
  net,
  x,
  baseline,
  maps,
  others,
  background,
  kind,
  index,
  d,
}: {
  net: Mlp | null
  x: number[]
  baseline: number[]
  maps: Maps | null
  others: number[][]
  background: number[][]
  kind: Kind
  index: number
  d: number
}) {
  const tk = useTokens()
  const { values: v, set } = useParams({ mode: 'deletion' as Mode, average: false as boolean })
  const mode = v.mode
  // One input's curves are cheap (the page); the average over 20 inputs reruns every attribution (the worker).
  const one = useMemo(
    (): DeletionResult | null =>
      net && maps
        ? deletion({ job: 'deletion', net, x, baseline, background, kind, index, mode, maps, others: [] })
        : null,
    [net, maps, x, baseline, background, kind, index, mode],
  )
  const averaged = useWorkerJob<DeletionInput, DeletionResult | null>(
    createWorker,
    'averaging over 20 inputs',
    net && maps && v.average
      ? { job: 'deletion', net, x, baseline, background, kind, index, mode, maps, others }
      : null,
    [net, maps, x, baseline, background, kind, index, mode, others, v.average],
    null,
  )
  const areas = v.average ? averaged.value?.areas : one?.areas
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            one
              ? METHODS.map((m) => ({
                  name: m.label,
                  x: one.fractions,
                  y: one.curves[m.key],
                  colour: slot(tk, m.slot),
                  ...(m.key === 'random' ? { dash: 'dashed' as const } : {}),
                }))
              : [],
          ),
        ],
        {
          figure: fig,
          x: {
            label: mode === 'deletion' ? 'fraction of cells removed' : 'fraction of cells restored',
            limits: [0, 1],
          },
          y: { label: 'P(class 1)', limits: [0, 1] },
        },
      ),
    [one, mode, tk],
  )
  const buildAreas = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            METHODS.map((m) => m.label.split(' ')[0] ?? m.label),
            [{ name: 'area', values: METHODS.map((m) => areas?.[m.key] ?? 0), colour: slot(tk, 2) }],
          ),
        ],
        {
          figure: fig,
          x: { label: 'method', ticks: { rotate: 30, interval: 0 } },
          y: { label: `area under the ${mode} curve`, limits: [0, 1] },
          legend: false,
        },
      ),
    [areas, mode, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Deletion and insertion curves"
      purpose="A faithful attribution names the cells the output depends on: removing them in its order should drop the class probability fastest (a small area under the deletion curve), and restoring them from the baseline should raise it fastest (a large area under the insertion curve); a random order is the reference."
      controls={
        <ControlPanel title="1 · curve" columns={2}>
          <Choice label="curve" value={mode} options={MODES} onChange={(u) => set({ mode: u })} />
          <Toggle label="average area over 20 test examples" value={v.average} onChange={(u) => set({ average: u })} />
        </ControlPanel>
      }
      readouts={METHODS.map((m) => ({
        label: `${m.label}: area (${v.average ? 'mean over 20 examples' : 'this example'})`,
        value: areas
          ? fmt(areas[m.key])
          : v.average && averaged.running
            ? `computing… ${Math.round(100 * averaged.progress)}%`
            : '—',
      }))}
      caption={`Uses the network, test example and baseline chosen above. Left: the network's P(class 1) as cells are set to the baseline in each method's order (or, for insertion, as they are restored from it), at 33 points from none to all ${d} cells (omai's deletionCurve). Right: the area under each curve, for this example or averaged over 20 class-1 test examples (toggle; computed in a worker). For deletion lower is better, for insertion higher. The random order (dashed) is the reference every method should beat.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[60fr_40fr]">
        <ResponsiveChart className="min-w-0" aspect={1.35} build={buildCurves} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildAreas} />
      </div>
    </FigureFrame>
  )
}

// ── Sanity checks ────────────────────────────────────────────────────────────────────────────────────────────────────

function SanityFigure({
  net,
  randomNet,
  x,
  baseline,
  background,
  kind,
  index,
}: {
  net: Mlp | null
  randomNet: Mlp | null
  x: number[]
  baseline: number[]
  background: number[][]
  kind: Kind
  index: number
}) {
  const tk = useTokens()
  const { values: v, set } = useParams({ seed: 0 })
  const seed = Math.round(v.seed)
  const result = useWorkerJob<SanityInput, SanityResult | null>(
    createWorker,
    'randomising',
    net ? { job: 'sanity', net, randomNet, x, baseline, background, kind, index, seed } : null,
    [net, randomNet, x, baseline, background, kind, index, seed],
    null,
  )
  const r = result.value
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            r
              ? METHODS.map((m) => ({
                  name: m.label,
                  x: (r.cascade[m.key] ?? []).map((_, s) => s),
                  y: r.cascade[m.key] ?? [],
                  colour: slot(tk, m.slot),
                  markers: true,
                  opacity: result.stale ? 0.4 : 1,
                  ...(m.key === 'random' ? { dash: 'dashed' as const } : {}),
                }))
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'layers re-initialised from the top', limits: [-0.2, (r?.layers ?? 3) + 0.2] },
          y: { label: 'rank correlation of |attribution| with the original', limits: [-0.4, 1.05] },
        },
      ),
    [r, result.stale, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sanity checks: randomise the model, then the labels"
      purpose="An explanation of a model should change when the model does: re-initialising the network's layers from the top down, or training it on random labels, should destroy the attribution's agreement with the original; a method whose map survives is showing the input, not the model."
      controls={
        <ControlPanel title="1 · check">
          <NumberField
            label="randomisation seed"
            value={seed}
            onChange={(u) => set({ seed: u })}
            min={0}
            max={20}
            step={1}
            integer
          />
        </ControlPanel>
      }
      readouts={METHODS.map((m) => ({
        label: `random-label model: ${m.label}`,
        value: r?.data ? fmt(r.data[m.key], 2) : result.running ? 'computing…' : '—',
      }))}
      caption="Uses the network, example and baseline above; computed in a worker. Cascading randomisation (Adebayo et al., 2018; omai's modelRandomisationTest): step k replaces the weights and biases of the top k layers with random draws, and every method explains the same example again; the curves are Spearman's rank correlation of the absolute attributions with the original's. A method that passes falls towards 0; one that stays high is reading the input rather than the model. The random map (dashed) never depends on the model, so it stays at 1: the failing reference. The readouts compare each method with the same network trained on random labels (trained beside the first when you press Train)."
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
