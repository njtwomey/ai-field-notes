import { useCallback, useMemo, useState } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import {
  encodePoint,
  RAYS,
  type SparseAutoencoderInput,
  type SparseAutoencoderResult,
} from '../_shared/sparse-autoencoder'

type Mode = 'l1' | 'topk'
const MODES: { value: Mode; label: string }[] = [
  { value: 'l1', label: '$L_1$ penalty' },
  { value: 'topk', label: 'top-$k$' },
]
const BOX: [number, number] = [-2.2, 2.2]
const SPARSITY = 0.75
const NOISE = 0.03
const N = 400

/**
 * An overcomplete sparse autoencoder on 2-d points drawn along four planted directions, trained in the stage worker.
 * Left: the points, the planted directions (dashed) and the learned decoder directions; a draggable input and its
 * reconstruction. Right: the code of the dragged input, one bar per unit.
 */
export function SparseCodes() {
  const t = useTokens()
  const { values, set } = useParams({
    mode: 'l1' as Mode,
    l1: 0.3,
    k: 1,
    latents: 8,
    steps: 800,
    learningRate: 0.02,
    seed: 0,
  })
  const { mode, l1, k, latents, steps, learningRate, seed } = values
  const [probe, setProbe] = useState<[number, number]>([0.94, 0.34])

  const input: SparseAutoencoderInput = useMemo(
    () => ({ n: N, sparsity: SPARSITY, noise: NOISE, latents, mode, l1, k, steps, learningRate, seed }),
    [latents, mode, l1, k, steps, learningRate, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SparseAutoencoderResult>({
        name: 'training the sparse autoencoder',
        module: 'autoencoders/_shared/sparse-autoencoder',
        fn: 'train',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SparseAutoencoderResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const opacity = stale ? 0.4 : 1

  const probed = useMemo(() => (result ? encodePoint(result, probe) : undefined), [result, probe])

  const buildPlane = useCallback(
    (fig: Figure) => {
      const planted = RAYS.flatMap((d) => [
        [0, 0],
        [1.9 * (d[0] ?? 0), 1.9 * (d[1] ?? 0)],
        [NaN, NaN],
      ])
      const live: number[][] = []
      const dead: number[][] = []
      if (result) {
        const [bx = 0, by = 0] = result.decoderBias
        result.decoder.forEach((d, j) => {
          const seg = [
            [bx, by],
            [bx + 1.6 * (d[0] ?? 0), by + 1.6 * (d[1] ?? 0)],
            [NaN, NaN],
          ]
          if ((result.firing[j] ?? 0) > 0) live.push(...seg)
          else dead.push(...seg)
        })
      }
      const tips = result
        ? result.decoder.map((d) => [
            (result.decoderBias[0] ?? 0) + 1.75 * (d[0] ?? 0),
            (result.decoderBias[1] ?? 0) + 1.75 * (d[1] ?? 0),
          ])
        : []
      const layers = [
        points([
          {
            name: 'training points',
            x: result ? result.x.map((r) => r[0] ?? 0) : [],
            y: result ? result.x.map((r) => r[1] ?? 0) : [],
            colour: t.muted,
            size: 3,
            opacity: 0.5,
          },
        ]),
        lines([
          {
            name: 'planted directions',
            x: planted.map((p) => p[0] ?? 0),
            y: planted.map((p) => p[1] ?? 0),
            colour: t.fg,
            dash: 'dashed',
            width: 1,
          },
          {
            name: 'learned decoder directions',
            x: live.map((p) => p[0] ?? 0),
            y: live.map((p) => p[1] ?? 0),
            colour: t.tab0,
            width: 2,
            opacity,
          },
          ...(dead.length > 0
            ? [
                {
                  name: 'dead units',
                  x: dead.map((p) => p[0] ?? 0),
                  y: dead.map((p) => p[1] ?? 0),
                  colour: t.tab3,
                  width: 1,
                  opacity,
                },
              ]
            : []),
          ...(probed
            ? [
                {
                  name: 'input to reconstruction',
                  x: [probe[0], probed.reconstruction[0] ?? 0],
                  y: [probe[1], probed.reconstruction[1] ?? 0],
                  colour: t.tab1,
                  width: 1,
                },
              ]
            : []),
        ]),
      ]
      if (tips.length > 0)
        layers.push(
          points([
            {
              name: 'unit numbers',
              x: tips.map((p) => p[0] ?? 0),
              y: tips.map((p) => p[1] ?? 0),
              labels: tips.map((_, j) => String(j + 1)),
              labelPosition: 'inside',
              symbol: 'none',
              colour: t.tab0,
            },
          ]),
        )
      if (probed)
        layers.push(
          points([
            {
              name: 'reconstruction',
              x: [probed.reconstruction[0] ?? 0],
              y: [probed.reconstruction[1] ?? 0],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        )
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: '$x_1$', limits: BOX },
        y: { label: '$x_2$', limits: BOX },
      })
    },
    [result, probed, probe, opacity, t],
  )

  const units = useMemo(
    () => Array.from({ length: result?.decoder.length ?? latents }, (_, j) => String(j + 1)),
    [result, latents],
  )
  const buildCode = useCallback(
    (fig: Figure) =>
      cartesian(
        probed
          ? [
              bars(units, [
                { name: 'code of the dragged input', values: probed.code, colour: t.tab1 },
                {
                  name: 'share of training points that activate the unit',
                  values: result?.firing ?? [],
                  colour: t.tab0,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'code unit' },
          y: { label: 'activation or share', limits: [0, 2] },
        },
      ),
    [probed, result, units, t],
  )

  const active = probed ? probed.code.filter((c) => c > 0).length : undefined
  const recovered = result ? result.similarity.filter((s) => s > 0.95).length : undefined
  const trueL0 = RAYS.length * (1 - SPARSITY)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A sparse code over learned directions"
      caption={`Four hundred points are drawn as $x = \\sum c_j d_j$ + noise along four planted unit directions $d_j$ (dashed), each weight $c_j$ zero with probability ${formatNumber(SPARSITY)} and otherwise uniform on $[0.5, 1.5]$, so a point uses ${formatNumber(trueL0)} directions on average. A sparse autoencoder with ReLU units, $f(x) = \\mathrm{ReLU}(W_{\\mathrm{enc}} (x - b_{\\mathrm{dec}}) + b_{\\mathrm{enc}})$ and $\\hat{x} = b_{\\mathrm{dec}} + \\sum f_j w_j$, is trained on them with Adam in batches of 100, its decoder directions $w_j$ kept at unit length (blue rays, numbered, drawn from $b_{\\mathrm{dec}}$). Drag the green input point: the orange segment joins it to its reconstruction (diamond), and the right panel shows its code (orange) next to how often each unit fires on the training points (blue). With $\\lambda = 0$ the code is dense and the rays need not follow the data. A moderate $\\lambda$ turns each ray onto a planted direction, often two units per direction, and shrinks the code, so reconstructions fall short of the input. Top-$k$ keeps exactly $k$ units per input and can leave units dead (amber).${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice label="sparsity by" value={mode} options={MODES} onChange={(v) => set({ mode: v })} width="auto" />
          {mode === 'l1' ? (
            <NumberField
              label="$L_1$ weight $\lambda$"
              value={l1}
              onChange={(v) => set({ l1: Math.max(0, v) })}
              min={0}
              max={2}
              step={0.01}
              ladder={[0, 0.1, 0.3, 1]}
            />
          ) : (
            <NumberField
              label="active units $k$"
              value={k}
              onChange={(v) => set({ k: Math.max(1, Math.round(v)) })}
              min={1}
              max={4}
              step={1}
              integer
            />
          )}
          <NumberField
            label="code units"
            value={latents}
            onChange={(v) => set({ latents: Math.max(2, Math.round(v)) })}
            min={2}
            max={16}
            step={1}
            integer
            ladder={[4, 8, 12]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: Math.max(50, Math.round(v)) })}
            min={50}
            max={4000}
            step={50}
            integer
            ladder={[200, 800, 2000]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            step={0.001}
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'active units per point (planted)',
          value: result ? `${formatNumber(result.l0, { digits: 2 })} (${formatNumber(trueL0)})` : '…',
        },
        {
          label: 'unexplained share of $\\|x\\|^2$',
          value: result ? formatNumber(result.reconstruction / Math.max(1e-12, result.power), { digits: 2 }) : '…',
        },
        {
          label: 'planted directions matched (|cos| > 0.95)',
          value: recovered === undefined ? '…' : `${recovered} of 4`,
        },
        { label: 'dead units', value: result ? String(result.dead) : '…' },
        { label: 'units active on the dragged input', value: active === undefined ? '…' : String(active) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPlane}
          overlay={
            <DraggablePoints
              points={[probe]}
              constrain={inBox(BOX, BOX)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setProbe([p[0], p[1]])
              }}
              colour={t.tab2}
              labels={['input point']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildCode} />
      </div>
    </FigureFrame>
  )
}
