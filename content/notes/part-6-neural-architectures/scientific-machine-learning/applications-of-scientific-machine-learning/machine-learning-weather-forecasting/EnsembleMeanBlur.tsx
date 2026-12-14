import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lorenzEnsemble } from '../_shared/lorenz-ensemble'

const HORIZON = 8

/** The members as one curve with breaks, so the legend has one entry for them. */
function joined(times: number[], series: number[][]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  series.forEach((s, k) => {
    if (k > 0) {
      x.push(NaN)
      y.push(NaN)
    }
    x.push(...times)
    y.push(...s)
  })
  return { x, y }
}

/** An ensemble of Lorenz forecasts: the ensemble mean minimises squared error and loses the structure of a real state. */
export function EnsembleMeanBlur() {
  const t = useTokens()
  const { values: p, set } = useParams({ members: 24, spread: 0.1, seed: 0 })
  const run = useMemo(
    () => lorenzEnsemble({ members: p.members, spread: p.spread, seed: p.seed, horizon: HORIZON }),
    [p.members, p.spread, p.seed],
  )
  // One frame per output time; a new ensemble restarts at lead time 0. Every curve is drawn up to the frame's time.
  const playback = usePlayback(run.times.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const i = Math.min(playback.frame, run.times.length - 1)
  const lead = run.times[i] ?? 0
  const upTo = useMemo(() => {
    const times = run.times.slice(0, i + 1)
    return {
      times,
      members: joined(
        times,
        run.x.slice(1).map((s) => s.slice(0, i + 1)),
      ),
      truth: (run.x[0] ?? []).slice(0, i + 1),
      mean: run.meanX.slice(0, i + 1),
      memberError: run.memberError.slice(0, i + 1),
      meanError: run.meanError.slice(0, i + 1),
    }
  }, [run, i])

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'other members', ...upTo.members, colour: t.tab0, width: 1, opacity: 0.35 },
            { name: 'one member (the truth)', x: upTo.times, y: upTo.truth, colour: t.fg, width: 2 },
            { name: 'ensemble mean', x: upTo.times, y: upTo.mean, colour: t.tab1, width: 2.5 },
          ]),
        ],
        { figure: fig, x: { label: 'lead time', limits: [0, HORIZON] }, y: { label: '$x(t)$', limits: [-22, 22] } },
      ),
    [upTo, t],
  )

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'error of one member', x: upTo.times, y: upTo.memberError, colour: t.tab0 },
            { name: 'error of the ensemble mean', x: upTo.times, y: upTo.meanError, colour: t.tab1, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'lead time', limits: [0, HORIZON] },
          y: { label: 'RMSE over $x$, $y$, $z$', limits: [0, 18] },
        },
      ),
    [upTo, t],
  )

  const memberAmplitude = run.x.reduce((s, xs) => s + Math.abs(xs[i] ?? 0), 0) / run.x.length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why a squared-error forecast blurs"
      caption="Each member integrates the Lorenz equations ($\sigma = 10$, $\rho = 28$, $\beta = 8/3$) from the same analysis state plus Gaussian errors of the chosen size; one member plays the truth and the others are forecasts. Every member stays on the attractor and swings between $x \approx \pm 15$. Their mean is the forecast with the smallest expected squared error, and a network trained with a squared-error loss learns to output it. Once the members have spread out (lead time about 3 with the default error), the mean has less error than any single member, by a factor near $\sqrt{2}$, but it collapses towards $x = 0$, a state the system never visits. The error curves average over every choice of truth. Play to watch the members spread and the mean flatten as the lead time grows, or drag the vertical line to a lead time."
      controls={
        <>
          <NumberField
            label="members"
            value={p.members}
            onChange={(members) => set({ members })}
            min={4}
            max={48}
            step={1}
            integer
            ladder={[8, 24, 48]}
          />
          <NumberField
            label="initial error sd"
            value={p.spread}
            onChange={(spread) => set({ spread })}
            min={0.001}
            max={2}
            log
            ladder={[0.001, 0.01, 0.1, 1]}
          />
          <NumberField
            label="seed"
            value={p.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={99}
            step={1}
            integer
          />
          <Player controller={playback} stamp={(k) => `lead time ${formatNumber(run.times[k] ?? 0)}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: 'error of the ensemble mean', value: (run.meanError[i] ?? 0).toFixed(2) },
        { label: 'error of one member', value: (run.memberError[i] ?? 0).toFixed(2) },
        { label: 'mean $|x|$ of the members', value: memberAmplitude.toFixed(1) },
        { label: '$|x|$ of the ensemble mean', value: Math.abs(run.meanX[i] ?? 0).toFixed(1) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.3}
        build={buildPaths}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={lead}
            onChange={(v) => seek(Math.min(run.times.length - 1, Math.max(0, Math.round(v / 0.05))))}
            min={0}
            max={HORIZON}
            step={0.05}
            label="lead"
          />
        }
      />
      <ResponsiveChart
        aspect={720 / 200}
        narrowAspect={1.5}
        build={buildErrors}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={lead}
            onChange={(v) => seek(Math.min(run.times.length - 1, Math.max(0, Math.round(v / 0.05))))}
            min={0}
            max={HORIZON}
            step={0.05}
            label="lead"
          />
        }
      />
    </FigureFrame>
  )
}
