import { useCallback, useMemo } from 'react'
import { cartesian, polygons, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  Readouts,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slotColour } from '../../../_shared/axis-helpers'
import {
  adapterParameters,
  fineTuningCompute,
  fineTuningMemory,
  LLAMA_3_1_70B,
  LLAMA_3_1_8B,
  type AdapterTarget,
  type FineTuningMemory,
  type FineTuningSetup,
} from '../_shared/fine-tuning-cost'

const GB = 1e9
const MODELS = { '8b': LLAMA_3_1_8B, '70b': LLAMA_3_1_70B }
const TARGETS: Record<string, readonly AdapterTarget[]> = {
  all: ['q', 'k', 'v', 'o', 'gate', 'up', 'down'],
  attention: ['q', 'k', 'v', 'o'],
  qv: ['q', 'v'],
}
/** Accelerators: memory in GB and peak dense bf16 throughput in FLOP/s, from the makers' datasheets. */
const GPUS = {
  h100: { name: 'H100', memoryGb: 80, peakFlops: 990e12 },
  a100: { name: 'A100 80 GB', memoryGb: 80, peakFlops: 312e12 },
}
const METHODS = [
  { method: 'full', label: 'full fine-tuning', short: 'full' },
  { method: 'lora', label: 'LoRA, bf16 base', short: 'LoRA' },
  { method: 'qlora', label: 'QLoRA, NF4 base', short: 'QLoRA' },
] as const
/** The parts of the memory, bottom of each bar first; each keeps its slot across the three bars. */
const PARTS = [
  { key: 'weights', label: 'base weights' },
  { key: 'adapterState', label: 'adapter weights' },
  { key: 'optimiserState', label: 'optimiser state' },
  { key: 'gradients', label: 'gradients' },
  { key: 'activations', label: 'activations' },
  { key: 'logits', label: 'logits' },
] as const satisfies readonly { key: keyof FineTuningMemory; label: string }[]
/** Common accelerator memory sizes, drawn as guides. */
const GUIDES = [24, 48, 80]
/** An 8-GPU node of 80 GB devices, drawn when the largest bar passes half of it. */
const NODE = 640

const gb = (bytes: number) => `${formatNumber(bytes / GB)} GB`

function duration(seconds: number) {
  if (seconds < 3600) return `${formatNumber(seconds / 60)} min`
  if (seconds < 48 * 3600) return `${formatNumber(seconds / 3600)} h`
  return `${formatNumber(seconds / 86400)} days`
}

type ModelKey = keyof typeof MODELS
type TargetKey = 'all' | 'attention' | 'qv'
type GpuKey = keyof typeof GPUS
const MODEL_OPTIONS: { value: ModelKey; label: string }[] = [
  { value: '8b', label: 'Llama 3.1 8B' },
  { value: '70b', label: 'Llama 3.1 70B' },
]
const TARGET_OPTIONS: { value: TargetKey; label: string }[] = [
  { value: 'all', label: 'all seven linear layers' },
  { value: 'attention', label: 'attention only (q, k, v, o)' },
  { value: 'qv', label: 'query and value only' },
]
const LOGIT_OPTIONS: { value: FineTuningSetup['logits']; label: string }[] = [
  { value: 'chunked', label: 'chunked loss' },
  { value: 'full', label: 'materialised in 32 bits' },
]
const OPTIMISER_OPTIONS: { value: NonNullable<FineTuningSetup['optimiser']>; label: string }[] = [
  { value: 'adam32', label: 'Adam, 32-bit moments' },
  { value: 'adam8', label: 'Adam, 8-bit moments' },
  { value: 'paged', label: 'paged Adam, 32-bit' },
]
const GPU_OPTIONS: { value: GpuKey; label: string }[] = [
  { value: 'h100', label: 'H100: 80 GB, 990 TFLOP/s' },
  { value: 'a100', label: 'A100: 80 GB, 312 TFLOP/s' },
]
const ATTENTION_OPTIONS: { value: NonNullable<FineTuningSetup['attention']>; label: string }[] = [
  { value: 'fused', label: 'fused kernel, recomputed' },
  { value: 'stored', label: 'stored, 5as/h term' },
]

/** Readouts in titled groups, drawn under the chart. */
function ReadoutGroups({ groups }: { groups: readonly { title: string; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-col gap-2">
      {groups.map((g) => (
        <div key={g.title}>
          <div className="mb-1 text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

export function MemoryBudget() {
  const t = useTokens()
  const { values: state, set } = useParams({
    model: '8b' as ModelKey,
    rank: 16,
    targets: 'all' as TargetKey,
    microBatch: 8,
    sequence: 1024,
    checkpointing: true as boolean,
    logits: 'chunked' as FineTuningSetup['logits'],
    optimiser: 'adam32' as NonNullable<FineTuningSetup['optimiser']>,
    doubleQuant: true as boolean,
    tokens: 2.52e6,
    epochs: 3,
    mfu: 0.3,
    gpu: 'h100' as GpuKey,
    price: 3,
    attention: 'fused' as NonNullable<FineTuningSetup['attention']>,
  })
  const { model, rank, targets, microBatch, sequence, checkpointing, logits, optimiser, doubleQuant } = state
  const { tokens, epochs, mfu, gpu, price, attention } = state
  const shape = MODELS[model]
  const device = GPUS[gpu]

  const result = useMemo(() => {
    const setup = (method: FineTuningSetup['method']): FineTuningSetup => ({
      method,
      rank,
      targets: TARGETS[targets],
      microBatch,
      sequence,
      checkpointing,
      logits,
      optimiser,
      doubleQuant,
      attention,
    })
    const run = { tokens, epochs, mfu, peakFlops: device.peakFlops, pricePerHour: price }
    return METHODS.map(({ method, label }) => ({
      method,
      label,
      memory: fineTuningMemory(shape, setup(method), { memoryGb: device.memoryGb }),
      compute: fineTuningCompute(shape, setup(method), run),
    }))
  }, [
    shape,
    rank,
    targets,
    microBatch,
    sequence,
    checkpointing,
    logits,
    optimiser,
    doubleQuant,
    attention,
    tokens,
    epochs,
    mfu,
    device,
    price,
  ])

  const adapters = adapterParameters(shape, rank, TARGETS[targets])
  const largest = Math.max(...result.map((r) => r.memory.total)) / GB

  // One horizontal bar per method, stacked part by part: a rectangle per (part, method), one legend entry per part.
  const build = useCallback(
    (fig: Figure) => {
      const rects = result.flatMap((r, k) => {
        let base = 0
        return PARTS.map((part, slot) => {
          const top = base + r.memory[part.key] / GB
          const rect = {
            name: part.label,
            colour: slotColour(t, slot),
            opacity: 1,
            edges: false,
            points: [
              [base, k - 0.3],
              [top, k - 0.3],
              [top, k + 0.3],
              [base, k + 0.3],
            ] as [number, number][],
          }
          base = top
          return rect
        })
      })
      return cartesian(
        [
          polygons(rects),
          referenceLines(
            {
              x: [
                ...GUIDES.map((g) => ({ value: g, label: `${g} GB` })),
                ...(largest > NODE / 2 ? [{ value: NODE, label: '8 × 80 GB' }] : []),
              ],
            },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'accelerator memory (GB, 10⁹ bytes)', limits: { kind: 'auto', includeZero: true } },
          y: {
            label: 'method',
            limits: [-0.5, METHODS.length - 0.5],
            inverse: true,
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (METHODS[v]?.short ?? '') : ''),
          },
        },
      )
    },
    [result, largest, t],
  )

  const [full, lora, qlora] = result
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fine-tuning memory budget"
      caption={`The memory one accelerator holds for a fine-tuning run of Llama 3.1, by part: the base weights (bf16, or NF4 linear layers with bf16 embeddings for QLoRA), the adapters' 32-bit weights, the optimiser state (Adam's two moments, plus the 32-bit master copy for full fine-tuning), the gradients (bf16 for full fine-tuning, 32-bit for adapters), the activations of one micro-batch and its 32-bit logits. Dashed lines mark 24, 48 and 80 GB devices. The defaults are the run of the bootstrapping note: micro-batch 8 × 1,024 tokens, rank 16 on all seven linear layers, checkpointing and a chunked loss, for 132.1 GB, 20.3 GB and 10.0 GB. The optimiser state dominates full fine-tuning and the bf16 base dominates LoRA. QLoRA's 4-bit base is small enough that the activations of one micro-batch are over a third of its total. Turn checkpointing off or materialise the logits to watch the activation terms overtake the model state; raise the rank to see how little the adapters weigh. Paged Adam still counts its state, but a run fits if the rest does, since the state can spill to host memory. Compute counts 6Ψ FLOPs per token for full fine-tuning (8Ψ with checkpointing) and 4Ψ + 2Ψₐ for LoRA and QLoRA (6Ψ + 2Ψₐ with checkpointing), for Ψ parameters and Ψₐ adapter parameters; QLoRA's dequantisation adds time but no matrix FLOPs, so its real runs are slower than this count. Time and cost are GPU-hours at the stated utilisation, whether or not the run fits one device.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="model and adapters" columns={3} collapsible={false}>
            <Select label="model" value={model} options={MODEL_OPTIONS} onChange={(v) => set({ model: v })} />
            <NumberField
              label="adapter rank r"
              value={rank}
              onChange={(v) => set({ rank: v })}
              min={1}
              max={1024}
              integer
              ladder={[8, 16, 64, 256]}
              slider={false}
            />
            <Select
              label="adapted layers"
              value={targets}
              options={TARGET_OPTIONS}
              onChange={(v) => set({ targets: v })}
            />
          </ControlPanel>
          <ControlPanel title="memory" columns={3} collapsible={false}>
            <NumberField
              label="micro-batch b (sequences)"
              value={microBatch}
              onChange={(v) => set({ microBatch: v })}
              min={1}
              max={256}
              integer
              ladder={[1, 4, 8, 16, 32]}
              slider={false}
            />
            <NumberField
              label="sequence length s (tokens)"
              value={sequence}
              onChange={(v) => set({ sequence: v })}
              min={64}
              max={131072}
              integer
              ladder={[512, 1024, 2048, 4096, 8192, 32768]}
              slider={false}
            />
            <Toggle label="gradient checkpointing" value={checkpointing} onChange={(v) => set({ checkpointing: v })} />
            <Choice label="logits" value={logits} options={LOGIT_OPTIONS} onChange={(v) => set({ logits: v })} />
            <Select
              label="optimiser"
              value={optimiser}
              options={OPTIMISER_OPTIONS}
              onChange={(v) => set({ optimiser: v })}
            />
            <Toggle label="double quantisation (QLoRA)" value={doubleQuant} onChange={(v) => set({ doubleQuant: v })} />
            {!checkpointing && (
              <Choice
                label="attention matrix"
                value={attention}
                options={ATTENTION_OPTIONS}
                onChange={(v) => set({ attention: v })}
              />
            )}
          </ControlPanel>
          <ControlPanel title="compute" columns={3} collapsible={false}>
            <NumberField
              label="tokens per epoch"
              value={tokens}
              onChange={(v) => set({ tokens: v })}
              min={1}
              max={1e12}
              log
              ladder={[1e6, 2.52e6, 1e7, 1e8, 1e9]}
              slider={false}
            />
            <NumberField
              label="epochs"
              value={epochs}
              onChange={(v) => set({ epochs: v })}
              min={1}
              max={100}
              integer
              ladder={[1, 2, 3, 5]}
              slider={false}
            />
            <NumberField
              label="model FLOP utilisation"
              value={mfu}
              onChange={(v) => set({ mfu: v })}
              min={0.01}
              max={1}
              ladder={[0.2, 0.3, 0.4, 0.5]}
              slider={false}
            />
            <Select
              label="accelerator (dense bf16)"
              value={gpu}
              options={GPU_OPTIONS}
              onChange={(v) => set({ gpu: v })}
            />
            <NumberField
              label="price per GPU-hour ($)"
              value={price}
              onChange={(v) => set({ price: v })}
              min={0.01}
              max={100}
              ladder={[1, 2, 3, 4]}
              slider={false}
            />
          </ControlPanel>
        </div>
      }
    >
      <div className="flex flex-col gap-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
        <ReadoutGroups
          groups={[
            {
              title: 'memory per device',
              items: result.map((r) => ({
                label: r.label,
                value: `${gb(r.memory.total)}${r.memory.fits ? `, fits one ${device.name}` : ''}`,
              })),
            },
            {
              title: 'adapters',
              items: [
                { label: 'adapter parameters Ψₐ', value: formatNumber(adapters) },
                { label: 'share of the model', value: `${formatNumber((100 * adapters) / shape.parameters)}%` },
              ],
            },
            {
              title: `compute, ${formatNumber(tokens * epochs)} tokens on ${device.name}`,
              items: [
                { label: 'FLOPs per token, full', value: formatNumber(full.compute.flopsPerToken) },
                { label: 'FLOPs per token, LoRA and QLoRA', value: formatNumber(lora.compute.flopsPerToken) },
                {
                  label: 'full: GPU time, cost',
                  value: `${duration(full.compute.seconds)}, $${formatNumber(full.compute.cost)}`,
                },
                {
                  label: 'LoRA and QLoRA: GPU time, cost',
                  value: `${duration(qlora.compute.seconds)}, $${formatNumber(qlora.compute.cost)}`,
                },
              ],
            },
          ]}
        />
      </div>
    </FigureFrame>
  )
}
