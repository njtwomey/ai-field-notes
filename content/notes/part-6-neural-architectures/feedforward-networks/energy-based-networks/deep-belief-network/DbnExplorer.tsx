import { type ReactNode, useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { fitRange, slotColour, useHeldRange } from '../../../_shared/axis-helpers'
import type { DbnInput, DbnRun } from './dbn.stage'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')

/** Images of h × w pixels laid out in cols columns with a 1-pixel gap. */
function tiles(images: ArrayLike<number>, count: number, h: number, w: number, cols: number, map = (v: number) => v) {
  const r = Math.ceil(count / cols)
  const H = r * (h + 1) - 1
  const W = cols * (w + 1) - 1
  const out = Array.from({ length: H }, () => new Array<number>(W).fill(NaN))
  for (let k = 0; k < count; k++) {
    const R = Math.floor(k / cols)
    const C = k % cols
    for (let i = 0; i < h; i++) {
      for (let j = 0; j < w; j++) {
        out[H - 1 - (R * (h + 1) + i)][C * (w + 1) + j] = map(images[k * h * w + i * w + j])
      }
    }
  }
  return { z: out, x: Array.from({ length: W }, (_, j) => j), y: Array.from({ length: H }, (_, i) => i) }
}

const ARCHITECTURES = [
  { value: '24-12', label: '24 → 12', layers: [24, 12] },
  { value: '32-16', label: '32 → 16', layers: [32, 16] },
  { value: '24', label: '24 (single RBM)', layers: [24] },
]

function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** An image panel: a bare heatmap with square pixels. */
function imageChart(fig: Figure, layer: ReturnType<typeof heatmap>, width: number, height: number) {
  return cartesian([layer], {
    figure: fig,
    aspect: 'equal',
    legend: false,
    x: { show: false, splitLine: false, limits: [-0.5, width - 0.5] },
    y: { show: false, splitLine: false, limits: [-0.5, height - 0.5] },
  })
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-xs text-muted-foreground">{title}</span>
      {children}
    </div>
  )
}

export function DbnExplorer() {
  const tk = useTokens()
  const { values: p, set } = useParams({ arch: '24-12', epochs: 30, flip: 0.1, labelsPerClass: 2 })
  const { arch, epochs, flip, labelsPerClass } = p
  const selectedArch = ARCHITECTURES.find((a) => a.value === arch) ?? ARCHITECTURES[0]

  const latest = useMemo<DbnInput>(
    () => ({ layers: selectedArch.layers, epochs, flip, labelsPerClass }),
    [selectedArch, epochs, flip, labelsPerClass],
  )
  const settled = useSettled(latest)
  const stages = useMemo(
    () => [
      contentStage<undefined, DbnRun>({
        name: 'training',
        module: 'deep-belief-network/dbn',
        fn: 'dbnRun',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<DbnRun>({ stages, inputs: [settled] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const shots = run?.checkpoints ?? []

  const pb = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(pb.frame, Math.max(0, shots.length - 1))
  const shot = shots[index]
  const sizes = run?.sizes ?? selectedArch.layers
  const H1 = sizes[0]

  const fields = useMemo(() => {
    if (!shot) return null
    const img = new Float64Array(H1 * 35)
    for (let j = 0; j < H1; j++) {
      for (let i = 0; i < 35; i++) {
        img[j * 35 + i] = shot.weights[i * H1 + j]
      }
    }
    return tiles(img, H1, 7, 5, Math.min(8, H1))
  }, [shot, H1])
  const wMax = useMemo(() => (shot ? Math.max(...shot.weights.map(Math.abs)) || 1 : 1), [shot])
  const samples = useMemo(() => (shot ? tiles(shot.samples, shot.samples.length / 35, 7, 5, 8) : null), [shot])

  const fieldLayer = useMemo(() => {
    if (!fields) return null
    const ramp = [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive]
    return heatmap(fields.z, {
      x: fields.x,
      y: fields.y,
      smooth: 'cells',
      ramp,
      centre: 0,
      range: [-wMax, wMax],
      label: 'weight',
      colourBar: false,
    })
  }, [fields, wMax, tk.mode])
  const sampleLayer = useMemo(
    () =>
      samples
        ? heatmap(samples.z, {
            x: samples.x,
            y: samples.y,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 1],
            label: 'pixel',
            colourBar: false,
          })
        : null,
    [samples],
  )

  // The error axis only grows while the stack and the epochs stay the same.
  const errRange = useHeldRange(fitRange((run?.reconstructionError ?? []).flat(), [0, 1]), arch + '/' + epochs)
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            (run?.reconstructionError ?? []).map((e, l) => ({
              name: 'layer ' + (l + 1),
              x: e.map((_, i) => i).slice(1),
              y: e.slice(1),
              colour: slotColour(tk, l),
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'CD epoch of layer', limits: [0, epochs] },
          y: { label: 'squared reconstruction error', limits: errRange },
        },
      ),
    [run, epochs, errRange, tk],
  )
  const buildFields = useCallback(
    (fig: Figure) =>
      fieldLayer && fields ? imageChart(fig, fieldLayer, fields.x.length, fields.y.length) : cartesian([], { figure: fig }),
    [fieldLayer, fields],
  )
  const buildSamples = useCallback(
    (fig: Figure) =>
      sampleLayer && samples
        ? imageChart(fig, sampleLayer, samples.x.length, samples.y.length)
        : cartesian([], { figure: fig }),
    [sampleLayer, samples],
  )
  const ft = run?.fineTune ?? null
  const buildTune = useCallback(
    (fig: Figure) =>
      cartesian(
        ft
          ? [
              lines([
                {
                  name: 'DBN pre-trained weights',
                  x: ft.pretrained.map((_, i) => i),
                  y: ft.pretrained,
                  colour: tk.tab0,
                },
                { name: 'Random initialization', x: ft.random.map((_, i) => i), y: ft.random, colour: tk.tab1 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'fine-tune epoch', limits: [0, 30] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      ),
    [ft, tk],
  )

  const training = job.phase === 'running' ? 'training… ' + Math.round(100 * job.progress) + '%' : null
  const fieldsAspect = fields ? fields.x.length / fields.y.length : 2
  const samplesAspect = samples ? samples.x.length / samples.y.length : 3

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A deep belief network, stacked one RBM at a time"
      purpose="Greedy layer-wise training fits an RBM to the data, then another RBM to the hidden activities of the first. The stack generates by Gibbs sampling in the top layer and one ancestral pass down, providing pre-trained feature weights that allow a classifier to learn from few labels."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Architecture & data" columns={3} collapsible={false}>
            <Select
              label="Stack shape"
              value={arch}
              onChange={(v) => set({ arch: v })}
              options={ARCHITECTURES.map((a) => ({ value: a.value, label: a.label }))}
            />
            <NumberField
              label="CD epochs per layer"
              value={epochs}
              onChange={(v) => set({ epochs: v })}
              min={10}
              max={60}
              step={10}
              integer
              ladder={[20, 30, 50]}
              slider={false}
            />
            <NumberField
              label="Pixel flip noise"
              value={flip}
              onChange={(v) => set({ flip: v })}
              min={0}
              max={0.25}
              step={0.05}
              ladder={[0, 0.1, 0.2]}
              slider={false}
            />
          </ControlPanel>
          <ControlPanel title="Fine-tune & inspection" columns={2} collapsible={false}>
            <NumberField
              label="Labels per digit"
              value={labelsPerClass}
              onChange={(v) => set({ labelsPerClass: v })}
              min={1}
              max={5}
              step={1}
              integer
              ladder={[1, 2, 5]}
              slider={false}
            />
            <Player
              controller={pb}
              stamp={(i) =>
                training ?? (shots[i] ? 'L' + (shots[i].layer + 1) + ' ep ' + shots[i].epoch : 'L1 ep 0')
              }
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        {
          label: 'Checkpoint',
          value: training ?? (shot ? 'Layer ' + (shot.layer + 1) + ' of ' + sizes.length + ', epoch ' + shot.epoch : '—'),
        },
        {
          label: 'Test accuracy (DBN init · Random init)',
          value: ft ? fmt(ft.pretrained.at(-1) ?? NaN) + ' · ' + fmt(ft.random.at(-1) ?? NaN) : '—',
        },
        { label: 'Labelled · test images', value: ft ? ft.labelled + ' · ' + ft.test : '—' },
      ]}
      caption="Synthetic 5 × 7 digit glyphs with noise train each layer greedily with contrastive divergence (CD-1) on the hidden representation of the layer below. Top left: reconstruction error per layer. Top right: layer 1 receptive fields. Bottom left: ancestral samples from top-level Gibbs sampling down the stack. Bottom right: supervised fine-tuning comparing pre-trained DBN weights against random initialization."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <Panel title="Layer reconstruction error">
          <ResponsiveChart className="min-w-0" aspect={1.5} build={buildError} />
        </Panel>
        <Panel title="Layer 1 receptive fields">
          <div role="img" aria-label="Weights of each layer-1 hidden unit as 5 by 7 images" className="flex min-h-0 flex-1 items-center">
            <ResponsiveChart className="w-full min-w-0" aspect={fieldsAspect} build={buildFields} />
          </div>
        </Panel>
        <Panel title="Samples (ancestral top-down)">
          <div role="img" aria-label="Samples drawn from the stack, as 5 by 7 images">
            <ResponsiveChart className="min-w-0" aspect={samplesAspect} build={buildSamples} />
          </div>
        </Panel>
        <Panel title="Fine-tune from few labels">
          <ResponsiveChart className="min-w-0" aspect={1.5} build={buildTune} />
        </Panel>
      </div>
    </FigureFrame>
  )
}
