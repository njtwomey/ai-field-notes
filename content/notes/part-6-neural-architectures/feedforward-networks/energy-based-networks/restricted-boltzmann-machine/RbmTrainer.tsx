import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { keyFromPath } from 'omai-engine/random'
import { slotColour } from '../../../_shared/axis-helpers'
import { PixelImage } from '../_shared/PixelImage'
import { mosaic } from '../_shared/spins'
import { barsAndStripes, gibbsChains, reconstruct, trainRbm, type Method, type Rbm } from './rbm'

const SIDE = 4
const EPOCHS = 400
const CHAINS = 10
/** Images per row in every mosaic. */
const COLS = 5
const EXTENT = COLS * SIDE + COLS - 1
const DATA = barsAndStripes(SIDE)
const OPTIMUM = -Math.log(DATA.length)
/** Ten of the 30 patterns, spread over the set, for the reconstructions. */
const SHOWN = [1, 4, 7, 10, 13, 16, 19, 22, 25, 28].map((i) => DATA[i % DATA.length])

const METHODS: { value: Method; label: string; slot: number }[] = [
  { value: 'cd1', label: 'CD-1', slot: 0 },
  { value: 'cd10', label: 'CD-10', slot: 1 },
  { value: 'pcd', label: 'PCD', slot: 2 },
]
const HIDDEN = [4, 8, 10].map((v) => ({ value: v, label: String(v) }))

const UNIT_RANGE: [number, number] = [0, 1]

/**
 * An RBM with 16 visible units learns the 30 bars-and-stripes patterns on a 4 × 4 grid, trained three ways at once.
 * The exact log-likelihood is computed by summing over the hidden states.
 */
export function RbmTrainer() {
  const tk = useTokens()
  const { values: p, set } = useParams({
    H: 8,
    rate: 0.2,
    seed: 1,
    method: 'cd10' as Method,
    steps: 20,
    temperature: 1,
  })
  const { H, rate, seed, method, steps, temperature } = p

  const runs = useMemo(
    () =>
      Object.fromEntries(
        METHODS.map(({ value }) => [
          value,
          trainRbm(DATA, H, { epochs: EPOCHS, rate, method: value, batch: 5, seed, every: 5 }),
        ]),
      ) as Record<Method, ReturnType<typeof trainRbm>>,
    [H, rate, seed],
  )
  // The walk through the epochs restarts at 0 for new training runs.
  const pb = usePlayback(EPOCHS + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [runs, pause, seek])
  const epoch = Math.min(pb.frame, EPOCHS)
  const go = (v: number) => seek(Math.max(0, Math.min(EPOCHS, Math.round(v))))
  const snap = runs[method][epoch]
  const model: Rbm = useMemo(() => ({ V: SIDE * SIDE, H, W: snap.W, b: snap.b, c: snap.c }), [snap, H])

  // Filters: column j of W, the weights from hidden unit j to the 16 pixels, on a symmetric scale.
  const filters = useMemo(() => {
    const images = Array.from({ length: H }, (_, j) =>
      Array.from({ length: SIDE * SIDE }, (__, i) => snap.W[i * H + j]),
    )
    const bound = Math.max(0.5, ...Array.from(snap.W, Math.abs))
    return { ...mosaic(images, SIDE, SIDE, COLS, 1, 0), range: [-bound, bound] as [number, number] }
  }, [snap, H])

  // Gibbs chains from random visible states, `steps` block-Gibbs steps at temperature T, drawn from a fixed seed.
  const chains = useMemo(
    () => mosaic(gibbsChains(model, CHAINS, steps, temperature, keyFromPath(0, seed, 77)), SIDE, SIDE, COLS, 1, 0.5),
    [model, steps, temperature, seed],
  )

  // Reconstructions: data (top row) and p(v | h) with h drawn from p(h | v) (bottom row).
  const reconstructions = useMemo(() => {
    const recon = reconstruct(model, SHOWN, keyFromPath(0, seed, 99))
    // Rows alternate: five data patterns, their reconstructions, the next five, theirs.
    const rows = [...SHOWN.slice(0, COLS), ...recon.slice(0, COLS), ...SHOWN.slice(COLS), ...recon.slice(COLS)]
    return mosaic(rows, SIDE, SIDE, COLS, 1, 0.5)
  }, [model, seed])

  const epochs = useMemo(() => runs.cd1.map((s) => s.epoch), [runs])
  // The y axis only grows while the number of hidden units stays the same.
  const yRange = useHeldRange(
    fitRange([OPTIMUM, ...METHODS.flatMap(({ value }) => runs[value].map((s) => s.logLik))]),
    String(H),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...METHODS.map(({ value, label, slot }) => ({
              name: label,
              x: epochs,
              y: runs[value].map((s) => s.logLik),
              colour: slotColour(tk, slot),
            })),
            {
              name: 'optimum $-\\log 30$',
              x: [0, EPOCHS],
              y: [OPTIMUM, OPTIMUM],
              colour: tk.tab3,
              dash: 'dashed' as const,
            },
          ]),
          points([{ name: 'shown', x: [epoch], y: [runs[method][epoch].logLik], colour: tk.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'epoch', limits: [0, EPOCHS] },
          y: { label: 'mean $\\log p(\\mathbf{v})$', limits: yRange },
        },
      ),
    [epochs, runs, epoch, method, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training an RBM on bars and stripes"
      playback={pb}
      caption={
        <>
          The data are the 30 bars-and-stripes patterns on a 4 × 4 grid: any set of full rows, or any set of full
          columns. The same RBM is trained from the same start with CD-1, CD-10 and persistent CD (PCD), in mini-batches
          of 5; the chart shows the exact mean log-likelihood of each, against the best possible value −log 30. Pick a
          method and step through its epochs to see its filters (the weights of each hidden unit over the 16 pixels),
          ten Gibbs chains started from random pixels, and one-step reconstructions of data patterns. Raising the
          sampling temperature flattens every conditional and the chains lose the patterns; lowering it freezes them.
          Drag the pink epoch line on the chart.
        </>
      }
      controls={
        <>
          <Select label="hidden units" value={H} options={HIDDEN} onChange={(v) => set({ H: v })} />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.5}
            log
            ladder={[0.05, 0.1, 0.2, 0.5]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
          <Select
            label="shown method"
            value={method}
            options={METHODS.map(({ value, label }) => ({ value, label }))}
            onChange={(v) => set({ method: v })}
          />
          <NumberField
            label="Gibbs steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={0}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="sampling temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.2}
            max={3}
            step={0.05}
          />
          <Player controller={pb} stamp={(k) => `epoch ${k}`} />
        </>
      }
      readouts={[
        { label: 'epoch', value: String(epoch) },
        ...METHODS.map(({ value, label }) => ({
          label: label + ' log-likelihood',
          value: formatNumber(runs[value][epoch].logLik),
        })),
        { label: 'optimum', value: formatNumber(OPTIMUM) },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-[1fr_1fr]">
        <div
          role="img"
          aria-label="Exact log-likelihood of the RBM during training by three methods"
          className="min-w-0"
        >
          <ResponsiveChart
            className="min-w-0"
            aspect={1.4}
            build={build}
            overlay={
              <DraggableLine
                colour={tk.tab4}
                axis="x"
                value={epoch}
                onChange={go}
                min={0}
                max={EPOCHS}
                step={1}
                label="epoch"
              />
            }
          />
        </div>
        <div className="grid grid-cols-3 content-start gap-3">
          <div className="flex min-w-0 flex-col gap-1">
            <span className="text-xs text-muted-foreground">filters: weights of each hidden unit (red +, blue −)</span>
            <PixelImage
              {...filters}
              extent={EXTENT}
              scale="diverging"
              ariaLabel="Weights of each hidden unit drawn as 4 by 4 images"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-1">
            <span className="text-xs text-muted-foreground">
              Gibbs chains after {steps} steps at T = {formatNumber(temperature)}
            </span>
            <PixelImage
              {...chains}
              scale="sequential"
              range={UNIT_RANGE}
              ariaLabel="Visible states of ten Gibbs chains"
            />
          </div>
          <div className="flex min-w-0 flex-col gap-1">
            <span className="text-xs text-muted-foreground">
              data (rows 1, 3) and reconstructions {'p(v\u00a0|\u00a0h)'} (rows 2, 4)
            </span>
            <PixelImage
              {...reconstructions}
              scale="sequential"
              range={UNIT_RANGE}
              ariaLabel="Data patterns and their reconstructions"
            />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
