/**
 * A tiny transformer trained on a toy prompt–answer task in the page's worker, then taken apart: the loss and
 * accuracy at each checkpoint, generations on test prompts with omai-engine's decoders, and one forward pass module by
 * module (the model is the functional GPT of `gpt.ts`, composed from omai-engine layers, which taps every module).
 */
import { useCallback, useDeferredValue, useEffect, useMemo, useState, type ReactNode } from 'react'
import { beamSearchAlgorithm, decodingAlgorithm } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { structure, type Paint, type StructureEdge, type StructureGroup, type StructureNode } from 'omai-engine/scene'
import { tensor, toArray } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'
import { bars, cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  StructureView,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { AttentionView } from '../../_shared/attention-view'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import {
  gptForward,
  gptLanguageModel,
  paramsOf,
  type GptConfig,
  type GptParams,
  type NormKind,
  type PositionScheme,
  type TransformerRun,
  type TransformerRunInput,
} from './gpt'
import {
  answerOf,
  decode,
  encode,
  END,
  minLengthOf,
  scoreOf,
  taskData,
  VOCAB,
  type TaskData,
  type TaskName,
} from './tasks'

const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const pct = (v: number) => `${Math.round(100 * v)}%`
const SAMPLES = 8
const createWorker = () => new Worker(new URL('./transformer.worker.ts', import.meta.url), { type: 'module' })

const TASKS: { value: TaskName; label: string }[] = [
  { value: 'reverse', label: 'reverse' },
  { value: 'copy', label: 'copy' },
  { value: 'sort', label: 'sort' },
  { value: 'induction', label: 'associative recall (induction)' },
  { value: 'dyck2', label: 'close brackets (Dyck-2)' },
  { value: 'addition', label: 'addition' },
]
const POSITIONS: { value: PositionScheme; label: string }[] = [
  { value: 'learned', label: 'learned' },
  { value: 'sinusoidal', label: 'sinusoidal' },
  { value: 'rope', label: 'rotary (RoPE)' },
  { value: 'alibi', label: 'ALiBi' },
  { value: 'none', label: 'none (NoPE)' },
]
const NORMS: { value: NormKind; label: string }[] = [
  { value: 'layer', label: 'LayerNorm' },
  { value: 'rms', label: 'RMSNorm' },
]
type Strategy = 'greedy' | 'sampling' | 'beam'
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'greedy', label: 'greedy' },
  { value: 'sampling', label: 'sampling' },
  { value: 'beam', label: 'beam search' },
]

/** A prompt to start from, per task (the box accepts any prompt the task's answer accepts). */
const EXAMPLE: Record<TaskName, string> = {
  copy: 'bfcad',
  reverse: 'bfcad',
  sort: 'dbfca',
  dyck2: '([(',
  addition: '47+85',
  induction: 'cfadbd',
}

const glyph = (c: string) => (c === '_' ? '·' : c)

// ── The architecture diagram ─────────────────────────────────────────────────────────────────────────────────────────

const UNIT = 40
const BLOCK_WIDTH = 9.6
const tab = (k: number): Paint =>
  (['tab0', 'tab1', 'tab2', 'tab3', 'tab4', 'tab5', 'tab6', 'tab7'] as const)[k % 8] ?? 'fg'

/** The model as a structure: the residual stream left to right, each block's two branches off it, clickable modules. */
function architecture(layers: number, heads: number, position: PositionScheme, norm: NormKind, selected: string) {
  const normName = norm === 'rms' ? 'RMSNorm' : 'LayerNorm'
  const nodes: StructureNode[] = []
  const edges: StructureEdge[] = []
  const groups: StructureGroup[] = []
  const absolute = position === 'learned' || position === 'sinusoidal'
  const at = (x: number, y: number): [number, number] => [x * UNIT, y * UNIT]
  const ring = (id: string) => (id === selected ? { stroke: 'accent' as Paint, strokeWidth: 3 } : {})
  const box = (
    id: string,
    x: number,
    y: number,
    label: string,
    tone: number | null,
    group?: string,
  ): StructureNode => ({
    id,
    label,
    role: 'operation',
    position: at(x, y),
    ...(group === undefined ? {} : { group }),
    look: {
      shape: 'rect',
      fill: tone === null ? 'bg' : tab(tone),
      fillOpacity: tone === null ? 1 : 0.22,
      stroke: tone === null ? 'fg' : tab(tone),
      strokeWidth: 1.2,
      fontSize: 11,
      ...ring(id),
    },
  })
  const plus = (id: string, x: number, group?: string): StructureNode => ({
    id,
    label: '+',
    role: 'operation',
    position: at(x, 3),
    ...(group === undefined ? {} : { group }),
    look: { shape: 'circle', fill: 'bg', stroke: 'fg', strokeWidth: 1.2, ...ring(id) },
  })
  const link = (from: string, to: string, extra: Partial<StructureEdge> = {}): StructureEdge => ({
    from,
    to,
    directed: true,
    ...extra,
  })
  nodes.push({
    id: 'tokens',
    label: 'tokens',
    role: 'input',
    position: at(0, 3),
    look: { shape: 'pill', fill: 'bg', stroke: 'muted', fontSize: 11, ...ring('tokens') },
  })
  nodes.push(box('tok', 2.2, 3, 'token embedding E', 0))
  const pos = box(
    'pos',
    2.2,
    1.4,
    position === 'none' ? 'no positions' : absolute ? `${position} positions` : `${position} (in attention)`,
    0,
  )
  nodes.push(absolute ? pos : { ...pos, look: { ...pos.look, dash: [5, 4] } })
  nodes.push(plus('embed', 4))
  edges.push(link('tokens', 'tok'), link('tok', 'embed'))
  if (absolute) edges.push(link('pos', 'embed', { fromSide: 'right', toSide: 'top', via: [at(4, 1.4)] }))
  let x = 4
  for (let i = 0; i < layers; i++) {
    const b = `b${i}`
    const g = `${b}.group`
    const x0 = x
    nodes.push(box(`${b}.norm1`, x0 + 1.7, 1.4, normName, null, g))
    nodes.push(box(`${b}.attn`, x0 + 4, 1.4, `attention ×${heads}`, 1, g))
    nodes.push(plus(`${b}.add1`, x0 + 5.6, g))
    nodes.push(box(`${b}.norm2`, x0 + 7, 4.6, normName, null, g))
    nodes.push(box(`${b}.mlp`, x0 + 8.6, 4.6, 'MLP', 2, g))
    nodes.push(plus(`${b}.add2`, x0 + BLOCK_WIDTH, g))
    const prev = i === 0 ? 'embed' : `b${i - 1}.add2`
    edges.push(
      link(prev, `${b}.add1`),
      link(`${b}.add1`, `${b}.add2`),
      link(prev, `${b}.norm1`, { fromSide: 'right', toSide: 'left', via: [at(x0 + 0.45, 3), at(x0 + 0.45, 1.4)] }),
      link(`${b}.norm1`, `${b}.attn`),
      link(`${b}.attn`, `${b}.add1`, { fromSide: 'right', toSide: 'top', via: [at(x0 + 5.6, 1.4)] }),
      link(`${b}.add1`, `${b}.norm2`, {
        fromSide: 'right',
        toSide: 'left',
        via: [at(x0 + 5.95, 3), at(x0 + 5.95, 4.6)],
      }),
      link(`${b}.norm2`, `${b}.mlp`),
      link(`${b}.mlp`, `${b}.add2`, { fromSide: 'right', toSide: 'bottom', via: [at(x0 + BLOCK_WIDTH, 4.6)] }),
    )
    groups.push({ id: g, label: `block ${i + 1}`, kind: 'block', look: { dash: [6, 4], fill: 'none' } })
    x += BLOCK_WIDTH
  }
  const last = layers > 0 ? `b${layers - 1}.add2` : 'embed'
  nodes.push(box('final', x + 1.6, 3, `final ${normName}`, null))
  nodes.push(box('unembed', x + 4.1, 3, 'unembed Eᵀ', 0))
  nodes.push(box('softmax', x + 6.3, 3, 'softmax', 3))
  edges.push(link(last, 'final'), link('final', 'unembed'), link('unembed', 'softmax'))
  return structure('architecture', nodes, edges, { groups, direction: 'right' })
}

/** The tapped tensors a module shows, with a title each (see `gptForward`). */
function tensorsOf(id: string): { path: string; title: string }[] {
  const block = /^b(\d+)\.(\w+)$/.exec(id)
  if (block) {
    const p = `blocks.${block[1]}`
    switch (block[2]) {
      case 'norm1':
        return [{ path: `${p}.attentionNorm`, title: 'normalised stream into attention' }]
      case 'attn':
        return [{ path: `${p}.attention`, title: 'attention output (added to the stream)' }]
      case 'add1':
        return [{ path: `${p}.residual`, title: 'residual stream after attention' }]
      case 'norm2':
        return [{ path: `${p}.feedForwardNorm`, title: 'normalised stream into the MLP' }]
      case 'mlp':
        return [
          { path: `${p}.feedForward.hidden`, title: 'MLP hidden units (after GELU)' },
          { path: `${p}.feedForward`, title: 'MLP output (added to the stream)' },
        ]
      case 'add2':
        return [{ path: p, title: `residual stream after block ${Number(block[1]) + 1}` }]
    }
  }
  switch (id) {
    case 'tok':
      return [{ path: 'embedding.tokens', title: 'token embeddings' }]
    case 'pos':
      return [{ path: 'embedding.positions', title: 'position vectors' }]
    case 'embed':
      return [{ path: 'embedding', title: 'residual stream into block 1' }]
    case 'final':
      return [{ path: 'final', title: 'final normalisation' }]
    case 'unembed':
      return [{ path: 'logits', title: 'logits' }]
  }
  return []
}

// ── Small views ──────────────────────────────────────────────────────────────────────────────────────────────────────

/** A tokens × features heatmap of one activation [T][k], tokens down (the first at the top). */
function TokenHeatmap({
  rows,
  tokens,
  title,
  feature,
  sequential = false,
}: {
  rows: readonly (readonly number[])[]
  tokens: readonly string[]
  title: string
  feature: string
  sequential?: boolean
}) {
  const T = rows.length
  const k = rows[0]?.length ?? 0
  const build = useCallback(
    (fig: Figure) => {
      const z = rows.map((r) => [...r]).reverse()
      const bound = Math.max(1e-9, ...z.flat().map(Math.abs))
      return cartesian(
        [
          heatmap(z, {
            x: Array.from({ length: k }, (_, j) => j),
            y: Array.from({ length: T }, (_, i) => i),
            smooth: 'cells',
            ...(sequential
              ? { ramp: 'blues' as const, range: [0, 1] as [number, number] }
              : { ramp: 'rdbu' as const, centre: 0, range: [-bound, bound] as [number, number] }),
            label: title,
          }),
        ],
        {
          figure: fig,
          title,
          x: { label: feature, limits: [-0.5, k - 0.5] },
          y: {
            label: 'token',
            limits: [-0.5, T - 0.5],
            ticks: { interval: 1 },
            format: (y) => {
              const i = T - 1 - Math.round(y)
              return tokens[i] === undefined ? '' : `${i} ${glyph(tokens[i] ?? '')}`
            },
          },
        },
      )
    },
    [rows, tokens, title, feature, sequential, T, k],
  )
  return <ResponsiveChart aspect={1.25} build={build} />
}

/** The answer of a sample with each character marked right or wrong against the target. */
function Marked({ output, target }: { output: string; target: string }) {
  return (
    <span className="font-mono">
      {[...output].map((c, i) => (
        <span key={i} className={c === target[i] ? 'text-success' : 'rounded-sm bg-destructive/15 text-destructive'}>
          {c}
        </span>
      ))}
      {output.length < target.length && (
        <span className="text-destructive">{'_'.repeat(target.length - output.length)}</span>
      )}
    </span>
  )
}

/** The ids a decoder generates after a prompt (prompt excluded), ending at the full stop or the context. */
function generate(
  c: GptConfig,
  p: GptParams,
  ids: number[],
  how: { strategy: Strategy; temperature: number; topK: number; topP: number; beams: number; sample: number },
): number[] {
  const lm = gptLanguageModel(c, p)
  const maxNewTokens = Math.max(1, c.context - ids.length)
  if (how.strategy === 'beam') {
    let best: number[] = ids
    for (const s of iterate(beamSearchAlgorithm(lm, ids, { beamWidth: how.beams, maxNewTokens, eosId: END }), {
      seed: 0,
      maxSteps: maxNewTokens,
    }))
      best = s.state.best ? [...s.state.best.tokens] : best
    return best.slice(ids.length)
  }
  let tokens: number[] = ids
  for (const s of iterate(
    decodingAlgorithm(lm, ids, {
      maxNewTokens,
      eosId: END,
      ...(how.strategy === 'sampling'
        ? {
            sample: true,
            temperature: how.temperature,
            ...(how.topK > 0 ? { topK: how.topK } : {}),
            ...(how.topP < 1 ? { topP: how.topP } : {}),
            key: keyFromPath(how.sample, 'lab/transformer-sample'),
          }
        : {}),
    }),
    { seed: 0, maxSteps: maxNewTokens },
  ))
    tokens = [...s.state.tokens]
  return tokens.slice(ids.length)
}

// ── The page ─────────────────────────────────────────────────────────────────────────────────────────────────────────

export function TransformerShowcase() {
  const t = useTokens()
  const { values: v, set } = useParams({
    task: 'reverse' as TaskName,
    maxLength: 6,
    testLength: 6,
    layers: 2,
    heads: 2,
    width: 32,
    position: 'learned' as PositionScheme,
    norm: 'layer' as NormKind,
    steps: 300,
    stepSize: 0.003,
    seed: 0,
    strategy: 'greedy' as Strategy,
    temperature: 1,
    topK: 0,
    topP: 1,
    beams: 3,
  })
  const settings: TransformerRunInput = {
    spec: {
      task: v.task,
      n: 2000,
      testN: 200,
      minLength: minLengthOf(v.task),
      maxLength: v.maxLength,
      testLength: Math.max(v.testLength, v.maxLength),
      seed: v.seed,
    },
    config: { width: v.width, layers: v.layers, heads: v.heads, position: v.position, norm: v.norm },
    steps: v.steps,
    stepSize: v.stepSize,
    seed: v.seed,
  }
  const trained = useWorkerRun<TransformerRunInput, TransformerRun>(settings, (s) => s, createWorker)
  const run = trained.shown?.result ?? null
  const shown = trained.shown?.settings ?? settings
  // The data are drawn again only when what draws them changes (a plain-data key).
  const specKey = JSON.stringify(shown.spec)
  const data = useMemo(() => taskData(JSON.parse(specKey) as TransformerRunInput['spec']), [specKey])
  const shots = useMemo(() => run?.checkpoints ?? [], [run])

  // A new run opens at its first checkpoint (step 0).
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }
  const params = useMemo(() => (run && shot ? paramsOf(run.config, shot.theta) : null), [run, shot])
  // Decoding follows the checkpoint a little behind a drag or playback.
  const deferred = useDeferredValue(params)

  const { strategy, temperature, topK, topP, beams } = v
  const samples = useMemo(() => {
    if (!deferred || !run) return null
    return data.test.prompts.slice(0, SAMPLES).map((prompt, i) => {
      const ids = encode(`^${prompt}=`)
      const output = decode(
        generate(run.config, deferred, ids, { strategy, temperature, topK, topP, beams, sample: i }),
      )
      return { prompt, target: `${data.test.answers[i] ?? ''}.`, output, score: scoreOf(data.task, prompt, output) }
    })
  }, [deferred, run, data, strategy, temperature, topK, topP, beams])

  // Curves: the loss of every step (thinned), and accuracies at the checkpoints.
  const curves = useMemo(() => {
    if (!run) return null
    const n = run.losses.length
    const stride = Math.max(1, Math.floor(n / 400))
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < n; i += stride) {
      x.push(i + 1)
      y.push(run.losses[i] ?? Number.NaN)
    }
    const cs = run.checkpoints
    return {
      x,
      y,
      cx: cs.map((c) => c.step),
      trainExact: cs.map((c) => c.train.exact),
      testExact: cs.map((c) => c.test.exact),
      testToken: cs.map((c) => c.test.token),
      testLoss: cs.map((c) => c.test.loss),
    }
  }, [run])
  const stepsShown = run?.steps ?? shown.steps
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        curves
          ? [
              lines([
                { name: 'minibatch loss', x: curves.x, y: curves.y, colour: t.muted, width: 1 },
                { name: 'test loss', x: curves.cx, y: curves.testLoss, colour: slot(t, 1), width: 2, markers: true },
              ]),
            ]
          : [lines([{ x: [0, stepsShown], y: [1, 1], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: run ? 'loss' : trained.running ? 'training…' : 'press Train to start',
          legend: curves !== null,
          x: { label: 'step', limits: [0, stepsShown] },
          y: { label: 'loss (nats per answer token)' },
        },
      ),
    [curves, stepsShown, run, trained.running, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        curves
          ? [
              lines([
                {
                  name: 'train exact',
                  x: curves.cx,
                  y: curves.trainExact,
                  colour: slot(t, 0),
                  width: 2,
                  markers: true,
                },
                { name: 'test exact', x: curves.cx, y: curves.testExact, colour: slot(t, 1), width: 2, markers: true },
                {
                  name: 'test per token',
                  x: curves.cx,
                  y: curves.testToken,
                  colour: slot(t, 1),
                  width: 1.5,
                  dash: 'dashed',
                },
              ]),
            ]
          : [lines([{ x: [0, stepsShown], y: [0, 0], colour: t.grid, width: 0.5 }])],
        {
          figure: fig,
          title: 'accuracy',
          legend: curves !== null,
          x: { label: 'step', limits: [0, stepsShown] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [curves, stepsShown, t],
  )
  const marker = shot ? (
    <DraggableLine
      axis="x"
      value={shot.step}
      onChange={pickStep}
      min={0}
      max={stepsShown}
      label={`step ${shot.step}`}
    />
  ) : undefined
  const player =
    shots.length > 0 ? (
      <Player
        controller={playback}
        stamp={(k) => `checkpoint: step ${shots[Math.min(k, shots.length - 1)]?.step ?? 0}`}
      />
    ) : null
  const status = trained.running
    ? `${Math.round(trained.progress * shown.steps)} / ${shown.steps} steps`
    : run
      ? `${run.steps} steps trained`
      : ''
  const field = (label: string, key: 'maxLength' | 'testLength', min: number, max: number) => (
    <NumberField
      label={label}
      value={v[key]}
      onChange={(x) => set({ [key]: x })}
      min={min}
      max={max}
      step={1}
      integer
    />
  )

  const trainingFigure = (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training a tiny transformer on a toy task"
      purpose="A two-layer decoder-only transformer learns an algorithmic task from examples in under a minute: the loss falls, exact-match accuracy jumps, and the generations go from noise to the answer."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · task" columns={3}>
            <Select label="task" value={v.task} options={TASKS} onChange={(task) => set({ task })} />
            {field('longest training prompt', 'maxLength', 3, 7)}
            {field('longest test prompt', 'testLength', 3, 9)}
          </ControlPanel>
          <ControlPanel title="2 · model" columns={3}>
            <Choice
              label="layers"
              value={v.layers}
              options={[1, 2].map((n) => ({ value: n, label: String(n) }))}
              onChange={(layers) => set({ layers })}
            />
            <Choice
              label="heads"
              value={v.heads}
              options={[1, 2, 4].map((n) => ({ value: n, label: String(n) }))}
              onChange={(heads) => set({ heads })}
            />
            <Choice
              label="width d"
              value={v.width}
              options={[16, 32, 48].map((n) => ({ value: n, label: String(n) }))}
              onChange={(width) => set({ width })}
            />
            <Select
              label="positions"
              value={v.position}
              options={POSITIONS}
              onChange={(position) => set({ position })}
            />
            <Select label="normalisation" value={v.norm} options={NORMS} onChange={(norm) => set({ norm })} />
          </ControlPanel>
          <ControlPanel title="3 · training run" columns={3}>
            <NumberField
              label="Adam steps (batch 32)"
              value={v.steps}
              onChange={(steps) => set({ steps })}
              min={1}
              max={5000}
              step={1}
              integer
              ladder={[150, 300, 450, 600]}
            />
            <NumberField
              label="step size"
              value={v.stepSize}
              onChange={(stepSize) => set({ stepSize })}
              min={1e-4}
              max={0.1}
              step={1e-4}
              log
              ladder={[0.001, 0.003, 0.01]}
            />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(seed) => set({ seed })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="4 · decoding" columns={4}>
            <Select label="strategy" value={strategy} options={STRATEGIES} onChange={(s) => set({ strategy: s })} />
            {strategy === 'sampling' && (
              <>
                <NumberField
                  label="temperature"
                  value={temperature}
                  onChange={(x) => set({ temperature: x })}
                  min={0.1}
                  max={2}
                  step={0.05}
                />
                <NumberField
                  label="top-k (0: off)"
                  value={topK}
                  onChange={(x) => set({ topK: x })}
                  min={0}
                  max={10}
                  step={1}
                  integer
                />
                <NumberField
                  label="top-p"
                  value={topP}
                  onChange={(x) => set({ topP: x })}
                  min={0.05}
                  max={1}
                  step={0.01}
                />
              </>
            )}
            {strategy === 'beam' && (
              <NumberField
                label="beams"
                value={beams}
                onChange={(x) => set({ beams: x })}
                min={2}
                max={6}
                step={1}
                integer
              />
            )}
          </ControlPanel>
          <TrainBar run={trained} status={status} />
          {player}
        </div>
      }
      readouts={[
        { label: 'step', value: shot ? String(shot.step) : '—' },
        { label: 'train exact', value: shot ? pct(shot.train.exact) : '—' },
        { label: 'test exact', value: shot ? pct(shot.test.exact) : '—' },
        { label: 'test token accuracy', value: shot ? pct(shot.test.token) : '—' },
        { label: 'test loss', value: shot ? f3(shot.test.loss) : '—' },
        { label: 'task', value: shown.spec.task },
        { label: 'train / test', value: `${data.train.prompts.length} / ${data.test.prompts.length}` },
        { label: 'row length (context)', value: String(data.width) },
        { label: 'parameters', value: shot ? shot.theta.length.toLocaleString() : '—' },
      ]}
      caption="The rows are `^ prompt = answer .` over a fixed 27-token vocabulary, 2000 for training and 200 for test, drawn from omai-engine's seeded uniform stream (the task generator is composed here). The model is a GPT composed from omai-engine layers (pre-norm blocks of causal multi-head attention and a GELU MLP, the unembedding tied to the embedding), trained in the page's worker by Adam with gradients clipped to norm 1 on the cross-entropy of the answer tokens only, batch 32. Accuracy is teacher-forced on 200 rows: exact means every answer token is the most probable one, which is when greedy decoding reproduces the answer. A longest test prompt above the longest training prompt tests length generalisation; learned positions do not extend past the training lengths. Drag the step marker on either chart, or play the checkpoints; the generations below and the forward pass in the next figure follow the checkpoint. On the default settings, reverse reaches about 99% test exact match in 300 steps (about half a minute)."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} build={buildLoss} overlay={marker} />
        <ResponsiveChart aspect={1.3} build={buildAccuracy} overlay={marker} />
      </div>
      <div className="mt-2 overflow-x-auto">
        {samples ? (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted-foreground">
                <th className="py-1 pr-3 font-medium">test prompt</th>
                <th className="py-1 pr-3 font-medium">answer</th>
                <th className="py-1 pr-3 font-medium">
                  {strategy === 'beam' ? `beam search (${beams})` : strategy} at step {shot?.step}
                </th>
                <th className="py-1 font-medium">score</th>
              </tr>
            </thead>
            <tbody>
              {samples.map((s, i) => (
                <tr key={i} className="border-t border-border">
                  <td className="py-0.5 pr-3 font-mono">{s.prompt}</td>
                  <td className="py-0.5 pr-3 font-mono text-muted-foreground">{s.target}</td>
                  <td className="py-0.5 pr-3">
                    <Marked output={s.output} target={s.target} />
                  </td>
                  <td className={`py-0.5 text-xs ${s.score.exact ? 'text-success' : 'text-muted-foreground'}`}>
                    {s.score.exact ? 'exact' : `${pct(s.score.tokenAccuracy)} of tokens`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="py-4 text-center text-sm text-muted-foreground">
            Press Train: generations on test prompts appear here at each checkpoint.
          </div>
        )}
      </div>
    </FigureFrame>
  )

  return (
    <>
      {trainingFigure}
      <ForwardPass
        task={shown.spec.task}
        data={data}
        config={run?.config ?? null}
        params={params}
        step={shot?.step ?? null}
        player={player}
        layers={run?.config.layers ?? shown.config.layers}
        heads={run?.config.heads ?? shown.config.heads}
        position={run?.config.position ?? shown.config.position}
        norm={run?.config.norm ?? shown.config.norm}
      />
    </>
  )
}

/** Clean a typed prompt: the characters of the vocabulary that may appear in a prompt. */
const cleanPrompt = (text: string) =>
  [...text.toLowerCase()].filter((c) => (VOCAB as readonly string[]).includes(c) && !'^=._'.includes(c)).join('')

/** The forward pass of a prompt and its greedy completion: every tapped module's output for the one sequence. */
interface Pass {
  readonly tokens: string[]
  readonly ids: number[]
  readonly promptLength: number
  readonly output: string
  readonly activations: Record<string, number[][]>
  readonly attention: Record<string, number[][][]>
  readonly probs: number[][]
}

function forwardPass(c: GptConfig, p: GptParams, prompt: string): Pass {
  const ids = encode(`^${prompt}=`).slice(0, c.context - 1)
  const generated = [
    ...ids,
    ...generate(c, p, ids, { strategy: 'greedy', temperature: 1, topK: 0, topP: 1, beams: 1, sample: 0 }),
  ]
  // Feed everything but the last generated token: the last position then predicts it.
  const fed = generated.length > ids.length ? generated.slice(0, -1) : generated
  const activations: Record<string, number[][]> = {}
  const attention: Record<string, number[][][]> = {}
  const logits = gptForward(c, p, tensor([fed], { dtype: 'int32' }), (path, value) => {
    const first = (toArray(value) as unknown[])[0]
    if (path.endsWith('.weights')) attention[path] = first as number[][][]
    else activations[path] = first as number[][]
  })
  const probs = ((toArray(logits) as number[][][])[0] ?? []).map((row) => {
    const m = Math.max(...row)
    const e = row.map((x) => Math.exp(x - m))
    const s = e.reduce((a, b) => a + b, 0)
    return e.map((x) => x / s)
  })
  return {
    tokens: fed.map((k) => VOCAB[k] ?? '?'),
    ids: fed,
    promptLength: ids.length,
    output: decode(generated.slice(ids.length)),
    activations,
    attention,
    probs,
  }
}

function ForwardPass({
  task,
  data,
  config,
  params,
  step,
  player,
  layers,
  heads,
  position,
  norm,
}: {
  task: TaskName
  data: TaskData
  config: GptConfig | null
  params: GptParams | null
  step: number | null
  player: ReactNode
  layers: number
  heads: number
  position: PositionScheme
  norm: NormKind
}) {
  const t = useTokens()
  const [typed, setTyped] = useState<string | null>(null)
  const [selected, setSelected] = useState('b0.attn')
  const [at, setAt] = useState<number | null>(null)
  const text = typed ?? EXAMPLE[task]
  // A prompt the task cannot answer (unbalanced brackets, say) falls back to the example.
  const prompt = useMemo(() => {
    const p = cleanPrompt(text).slice(0, data.width - 3)
    try {
      answerOf(task, p)
      return { text: p, valid: p.length > 0 }
    } catch {
      return { text: EXAMPLE[task], valid: false }
    }
  }, [text, data, task])
  const pass = useMemo(
    () => (config && params ? forwardPass(config, params, prompt.text) : null),
    [config, params, prompt.text],
  )
  const T = pass?.tokens.length ?? 0
  // The position whose next-token distribution is shown: the separator (it predicts the first answer token) by default.
  const where = Math.min(at ?? (pass ? pass.promptLength - 1 : 0), Math.max(0, T - 1))
  const diagram = useMemo(
    () => architecture(layers, heads, position, norm, selected),
    [layers, heads, position, norm, selected],
  )
  const answer = (() => {
    try {
      return answerOf(task, prompt.text)
    } catch {
      return ''
    }
  })()
  const block = /^b(\d+)\.attn$/.exec(selected)
  const views = tensorsOf(selected)
  const weights = pass && block ? pass.attention[`blocks.${block[1]}.attention.weights`] : undefined
  const causal = useMemo(() => Array.from({ length: T }, (_, i) => Array.from({ length: T }, (_, j) => j <= i)), [T])
  const missing = selected === 'pos' && pass !== null && pass.activations['embedding.positions'] === undefined
  const buildNext = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(VOCAB.map(glyph), [
            { name: 'probability', values: pass?.probs[where] ?? VOCAB.map(() => 0), colour: slot(t, 3) },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          title: pass ? `after “${glyph(pass.tokens[where] ?? '')}” (position ${where})` : '',
          x: { label: 'next token' },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [pass, where, t],
  )

  let body: ReactNode
  if (!pass) {
    body = (
      <div className="py-8 text-center text-sm text-muted-foreground">
        Train the model above: the forward pass of the checkpoint shown appears here.
      </div>
    )
  } else if (selected === 'tokens') {
    body = (
      <div className="flex flex-wrap gap-1 py-4 font-mono text-sm">
        {pass.tokens.map((tok, i) => (
          <span key={i} className="rounded border border-border px-1.5 py-0.5">
            {glyph(tok)} <span className="text-xs text-muted-foreground">#{pass.ids[i]}</span>
          </span>
        ))}
      </div>
    )
  } else if (selected === 'softmax') {
    body = (
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <TokenHeatmap
          rows={pass.probs}
          tokens={pass.tokens}
          title="next-token probabilities"
          feature="vocabulary index"
          sequential
        />
        <ResponsiveChart aspect={1.25} build={buildNext} />
      </div>
    )
  } else if (missing) {
    body = (
      <div className="py-8 text-center text-sm text-muted-foreground">
        With {position} positions nothing is added to the embeddings: position enters inside attention (RoPE rotates
        queries and keys; ALiBi biases the scores by distance), or nowhere (NoPE: only the causal mask tells positions
        apart).
      </div>
    )
  } else {
    body = (
      <div className="flex flex-col gap-2">
        {weights && (
          <AttentionView
            tokens={pass.tokens.map(glyph)}
            weights={weights}
            allowed={causal}
            focus={where}
            onFocus={setAt}
            mutedFrom={pass.promptLength}
          />
        )}
        <div className={`grid grid-cols-1 gap-2 ${views.length > 1 ? 'md:grid-cols-2' : ''}`}>
          {views.map((view) => {
            const rows = pass.activations[view.path]
            return rows ? (
              <TokenHeatmap
                key={view.path}
                rows={rows}
                tokens={pass.tokens}
                title={view.title}
                feature={
                  view.path === 'logits'
                    ? 'vocabulary index'
                    : view.path.endsWith('hidden')
                      ? 'hidden unit'
                      : 'dimension'
                }
              />
            ) : null
          })}
        </div>
      </div>
    )
  }

  const readouts: ReadoutItem[] | undefined = pass
    ? [
        { label: 'step', value: step === null ? '—' : String(step) },
        { label: 'completion', value: pass.output },
        { label: 'right', value: scoreOf(task, prompt.text, pass.output).exact ? 'yes' : 'no' },
        {
          label: `most probable after position ${where}`,
          value: (() => {
            const p = pass.probs[where] ?? []
            const k = p.indexOf(Math.max(...p))
            return `“${glyph(VOCAB[k] ?? '')}” (${f3(p[k])})`
          })(),
        },
        { label: 'module', value: selected },
      ]
    : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One forward pass, module by module"
      purpose="Every module of the transformer on one input you type: click a module in the diagram to see the tensor it produces, tokens down and features across, at the checkpoint chosen above."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-muted-foreground">input</span>
            <input
              value={text}
              onChange={(e) => setTyped(e.target.value)}
              className="h-8 w-48 rounded-md border border-input bg-background px-2 font-mono text-sm text-foreground"
              aria-label="prompt"
            />
            <span className="text-muted-foreground">
              {prompt.valid
                ? `reads ^${prompt.text}= and completes greedily; answer ${answer}.`
                : `not a ${task} prompt: showing ${EXAMPLE[task]}`}
            </span>
            <button
              type="button"
              className="rounded-md border border-border px-2 py-1 hover:bg-muted"
              onClick={() => setTyped(data.test.prompts[0] ?? EXAMPLE[task])}
            >
              a test prompt
            </button>
          </div>
          {pass && (
            <div className="flex flex-wrap items-center gap-1 text-xs">
              <span className="mr-1 text-muted-foreground">position (next-token distribution)</span>
              {pass.tokens.map((tok, i) => (
                <button
                  key={i}
                  type="button"
                  aria-label={`position ${i}`}
                  aria-pressed={i === where}
                  onClick={() => setAt(i)}
                  className={`rounded border px-1.5 py-0.5 font-mono ${
                    i === where ? 'border-foreground bg-muted' : 'border-border'
                  } ${i >= pass.promptLength ? 'text-muted-foreground' : ''}`}
                >
                  {glyph(tok)}
                </button>
              ))}
            </div>
          )}
          {player}
        </div>
      }
      {...(readouts === undefined ? {} : { readouts })}
      caption={`The diagram is the model trained above: token embedding (and absolute positions), then per block a ${
        norm === 'rms' ? 'RMSNorm' : 'LayerNorm'
      } and multi-head causal attention added to the residual stream, then a normalisation and a GELU MLP added to it, then the final normalisation, the unembedding (the embedding matrix transposed, tied) and the softmax. Click a module: its tensor for this input is handed over by the tap of the composed forward pass (gpt.ts). Heatmaps put tokens down (the first at the top) and features across, signed values on a diverging scale. Attention shows each head's weights (queries down, keys across; hover a query in the strip). Pick a position to see its next-token distribution under softmax. The input is the prompt, the separator and the model's own greedy answer, so a trained reverse model attends from each answer token back to its mirror image in the prompt; play the checkpoints to watch that pattern form.`}
    >
      <div className="flex flex-col gap-2">
        <div role="img" aria-label="The transformer's modules; click one to see its tensor" className="w-full">
          <StructureView
            structure={diagram}
            layout="manual"
            frame={false}
            details={false}
            zoomControls={false}
            onNodeClick={(node) => setSelected(node.id)}
          />
        </div>
        {body}
      </div>
    </FigureFrame>
  )
}
