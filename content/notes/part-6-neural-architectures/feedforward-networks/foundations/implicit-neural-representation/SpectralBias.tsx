import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { COMPONENTS, type CoordinateInput, type CoordinateRun, type FieldKind, KINDS } from './coordinate.stage'

/** The value once it has stopped changing for ms milliseconds, so training follows a field when it settles. */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** The last finished result, kept on screen while the next run trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const NAMES: Record<FieldKind, string> = {
  relu: 'ReLU perceptron',
  fourier: 'Fourier features + ReLU',
  siren: 'SIREN',
}

/**
 * Three coordinate networks fitting the same samples of a signal with three frequencies: a ReLU perceptron on the raw
 * coordinate, the same perceptron on random Fourier features, and a SIREN, with the amplitude each gives each frequency.
 */
export function SpectralBias() {
  const tk = useTokens()
  const colour = useMemo<Record<FieldKind, string>>(() => ({ relu: tk.tab0, fourier: tk.tab1, siren: tk.tab2 }), [tk])
  const { values, set } = useParams({ sigma: 5, omega0: 30, samples: 128, steps: 500, rate: 0.005, seed: 0 })
  const { values: show, set: setShow } = useParams({ relu: true, fourier: true, siren: true })
  const latest = useMemo<CoordinateInput>(() => ({ ...values }), [values])
  const settled = useSettled(latest)
  const stages = useMemo(
    () => [
      contentStage<undefined, CoordinateRun>({
        name: 'training',
        module: 'implicit-neural-representation/coordinate',
        fn: 'coordinateRun',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<CoordinateRun>({ stages, inputs: [settled] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || JSON.stringify(run.input) !== JSON.stringify(latest)
  const fade = stale ? 0.4 : 1
  const checkpoints = run?.checkpoints ?? []

  const pb = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const shot = checkpoints[Math.min(pb.frame, checkpoints.length - 1)]

  const buildSignal = useCallback(
    (fig: Figure) => {
      const layers = []
      if (run) {
        layers.push(
          lines([
            { name: 'signal', x: run.grid, y: run.truth, colour: tk.muted, width: 1.5, dash: 'dashed' as const },
            ...(shot
              ? KINDS.filter((k) => show[k]).map((k) => ({
                  name: NAMES[k],
                  x: run.grid,
                  y: shot.fits[k],
                  colour: colour[k],
                  width: 2,
                  opacity: fade,
                }))
              : []),
          ]),
          points([{ name: 'training samples', x: run.samples.x, y: run.samples.y, colour: tk.fg, size: 3 }]),
        )
      } else layers.push(lines([{ name: 'training', x: [], y: [], colour: tk.muted }]))
      return cartesian(layers, {
        figure: fig,
        x: { label: 'coordinate x', limits: [-1, 1] },
        y: { label: 'value', limits: [-2.2, 2.2] },
      })
    },
    [run, shot, show, fade, tk, colour],
  )

  const buildAmplitudes = useCallback(
    (fig: Figure) => {
      const layers = []
      if (shot) {
        KINDS.forEach((k, m) => {
          if (!show[k]) return
          const xs = COMPONENTS.map((_, c) => c + (m - 1) * 0.25)
          layers.push(
            histogram(xs, {
              bins: xs.flatMap((x) => [x - 0.1, x + 0.1]),
              weights: shot.amplitudes[k].map((a) => Math.max(0, a)),
              name: NAMES[k],
              colour: colour[k],
              opacity: 0.8 * fade,
            }),
          )
        })
      }
      layers.push(
        points([
          {
            name: 'true amplitude',
            x: COMPONENTS.map((_, c) => c),
            y: COMPONENTS.map((c) => c.amplitude),
            colour: tk.fg,
            symbol: 'diamond' as const,
            size: 9,
          },
        ]),
      )
      return cartesian(layers, {
        figure: fig,
        x: {
          label: 'component (cycles per unit length)',
          limits: [-0.6, 2.6],
          ticks: { interval: 1 },
          format: (v: number) => (Number.isInteger(v) ? String(COMPONENTS[v]?.cycles ?? '') : ''),
        },
        y: { label: 'amplitude in the fit', limits: [0, 1.15] },
      })
    },
    [shot, show, fade, tk, colour],
  )

  const training = job.phase === 'running' ? 'training… ' + Math.round(100 * job.progress) + '%' : null
  const rmse = (k: FieldKind) => {
    if (!run || !shot) return '…'
    const f = shot.fits[k]
    return formatNumber(Math.sqrt(f.reduce((a, v, i) => a + (v - run.truth[i]) ** 2, 0) / f.length))
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral bias: what a coordinate network fits first"
      playback={pb}
      caption="Left: the signal sin(πx) + 0.5 sin(6πx) + 0.25 sin(20πx) (dashed), the evenly spaced samples the networks are trained on (dots), and three fits by networks with two hidden layers of 32 units. Right: the amplitude each fit gives to each of the three components (bars) against the true amplitudes (diamonds). Play the run to watch the ReLU perceptron take the slow component first and the fast one hardly at all. Fourier features of a moderate scale σ, or a SIREN, fit all three. A scale far above the sampling rate fits the samples exactly and oscillates between them."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="Fourier feature scale σ"
              value={values.sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.5}
              max={100}
              step={0.5}
              ladder={[1, 5, 10, 50]}
              slider={false}
            />
            <NumberField
              label="SIREN frequency ω₀"
              value={values.omega0}
              onChange={(v) => set({ omega0: v })}
              min={1}
              max={100}
              step={1}
              ladder={[10, 30, 60]}
              slider={false}
            />
            <NumberField
              label="samples"
              value={values.samples}
              onChange={(v) => set({ samples: v })}
              min={16}
              max={256}
              step={1}
              integer
              ladder={[32, 64, 128, 256]}
              slider={false}
            />
            <NumberField
              label="training steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={50}
              max={2000}
              step={10}
              integer
              ladder={[250, 500, 1000]}
              slider={false}
            />
            <NumberField
              label="learning rate (Adam)"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={0.0005}
              max={0.05}
              step={0.0005}
              ladder={[0.001, 0.005, 0.02]}
              slider={false}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={99}
              step={1}
              integer
            />
          </div>
          <div className="flex flex-wrap gap-4">
            {KINDS.map((k) => (
              <Toggle key={k} label={NAMES[k]} value={show[k]} onChange={(v) => setShow({ [k]: v })} />
            ))}
          </div>
          <Player
            controller={pb}
            stamp={(k) =>
              training ?? 'step ' + (checkpoints[k]?.step ?? 0) + ' of ' + (run?.input.steps ?? values.steps)
            }
          />
        </div>
      }
      readouts={KINDS.map((k) => ({
        label: NAMES[k] + ': RMSE on the dense grid',
        value: rmse(k) + (run ? ' (' + run.parameters[k] + ' parameters)' : ''),
      }))}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[1.6fr_1fr]">
        <ResponsiveChart className="min-w-0" aspect={480 / 300} build={buildSignal} />
        <ResponsiveChart className="min-w-0" aspect={300 / 300} build={buildAmplitudes} />
      </div>
    </FigureFrame>
  )
}
