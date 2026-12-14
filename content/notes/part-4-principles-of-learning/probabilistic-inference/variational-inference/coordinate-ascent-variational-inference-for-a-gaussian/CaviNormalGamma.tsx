import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { zeroRange } from '../../_shared/figure'
import {
  contour,
  elbo,
  exactPosterior,
  logEvidence,
  logExact,
  logQ,
  statistics,
  updateMu,
  updateTau,
  type Factors,
  type Prior,
} from './cavi'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** Half-steps of coordinate ascent computed ahead of time; the player walks through them a sweep at a time. */
const MAX_SWEEPS = 25

/**
 * CAVI for a Gaussian with unknown mean and precision. Each sweep updates q(τ) and then q(μ); the ELBO rises
 * monotonically towards log p(x), and the factorised q ends up narrower in μ than the exact Normal-Gamma posterior.
 */
export function CaviNormalGamma() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 10, trueMu: 1, trueTau: 2, lambda0: 1, init: 0.1, seed: 1 })

  const run = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const x = Array.from({ length: state.n }, () => state.trueMu + item(g.normal([])) / Math.sqrt(state.trueTau))
    const s = statistics(x)
    const prior: Prior = { mu0: 0, lambda0: state.lambda0, a0: 1, b0: 1 }
    // Start q(τ) with mean equal to the initial guess, then set q(μ) from it.
    const a = prior.a0 + (s.n + 1) / 2
    let q: Factors = updateMu({ mu: 0, lambda: 1, a, b: a / state.init }, s, prior)
    const states: Factors[] = [q]
    for (let i = 0; i < MAX_SWEEPS; i++) {
      q = updateTau(q, s, prior)
      states.push(q)
      q = updateMu(q, s, prior)
      states.push(q)
    }
    const elbos = states.map((st) => elbo(st, s, prior))
    // First half-step after which the ELBO no longer moves: the end of Run.
    const converged = elbos.findIndex((e, i) => i > 0 && Math.abs(e - elbos[i - 1]) < 1e-9)
    return {
      states,
      elbos,
      converged: converged < 0 ? states.length - 1 : converged,
      exact: exactPosterior(s, prior),
      evidence: logEvidence(s, prior),
    }
  }, [state.n, state.trueMu, state.trueTau, state.lambda0, state.init, state.seed])

  // The visible half-step, reset to the first sweep whenever the problem changes.
  const key = `${state.n}|${state.trueMu}|${state.trueTau}|${state.lambda0}|${state.init}|${state.seed}`
  const sweeps = Math.ceil(run.converged / 2) + 1
  const pb = usePlayback(sweeps, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [key, pause, seek])
  const sweep = Math.min(pb.frame, sweeps - 1)
  const at = Math.min(2 * sweep, run.converged)
  const q = run.states[at]

  const contours = useMemo(() => {
    const e = run.exact
    const exactMode: [number, number] = [e.mu, (e.a - 0.5) / e.b]
    const exactScale: [number, number] = [1 / Math.sqrt(e.lambda * exactMode[1]), Math.sqrt(e.a) / e.b]
    const qMode: [number, number] = [q.mu, (q.a - 1) / q.b]
    const qScale: [number, number] = [1 / Math.sqrt(q.lambda), Math.sqrt(q.a) / q.b]
    return [
      ...[1, 2].map((k): Curve => ({
        name: 'exact posterior',
        ...contour(logExact(e), exactMode, exactScale, k),
        colour: tk.tab0,
        dash: k === 2 ? 'dashed' : 'solid',
      })),
      ...[1, 2].map((k): Curve => ({
        name: 'mean-field q',
        ...contour(logQ(q), qMode, qScale, k),
        colour: tk.tab1,
        dash: k === 2 ? 'dashed' : 'solid',
      })),
    ]
  }, [run.exact, q, tk])

  const trace = useMemo(() => {
    const steps = run.elbos.slice(0, at + 1)
    return { xs: steps.map((_, i) => i / 2), ys: steps }
  }, [run.elbos, at])

  const xs = contours.flatMap((c) => c.x as number[])
  const ys = contours.flatMap((c) => c.y as number[])
  const muRange = useHeldRange(fitRange([...xs, state.trueMu], [0, 1], 0.04))
  const tauRange = useHeldRange(fitRange([...ys, state.trueTau], [0, 1], 0.04))
  const sweepRange = useHeldRange(zeroRange([0, Math.max(at / 2, 1)]))
  const elboRange = useHeldRange(fitRange([...trace.ys, run.evidence], [0, 1], 0.04))

  const buildContours = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(contours),
          points([
            {
              name: 'true (μ, τ)',
              x: [state.trueMu],
              y: [state.trueTau],
              colour: tk.fg,
              symbol: 'diamond',
              size: 14,
            },
          ]),
        ],
        { figure: fig, x: { label: 'mean μ', limits: muRange }, y: { label: 'precision τ', limits: tauRange } },
      ),
    [contours, state.trueMu, state.trueTau, muRange, tauRange, tk],
  )

  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'ELBO', x: trace.xs, y: trace.ys, colour: tk.tab1, markers: true },
            {
              name: 'log p(x)',
              x: [0, Math.max(at / 2, 1)],
              y: [run.evidence, run.evidence],
              colour: tk.tab0,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 'sweeps', limits: sweepRange }, y: { label: 'ELBO', limits: elboRange } },
      ),
    [trace, at, run.evidence, sweepRange, elboRange, tk],
  )

  const e = run.exact
  const exactSdMu = Math.sqrt(e.b / ((e.a - 1) * e.lambda))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Coordinate ascent for a Gaussian's mean and precision"
      caption="Left: contours of the exact Normal-Gamma posterior (blue) and of the factorised approximation $q(\mu)q(\tau)$ (orange) over the mean $\mu$ and precision $\tau$; solid and dashed are one and two 'standard deviations' from each mode, and the ink diamond is the true $(\mu, \tau)$. Right: the ELBO after each half-update (orange), rising to just below $\log p(x)$ (blue dashed). Each step of the player is one sweep, updating $q(\tau)$ and then $q(\mu)$. The initial guess for $\expect[\tau]$ starts far off so the first sweeps are visible. At convergence $q$ cannot tilt with the posterior, so it is narrower in $\mu$."
      playback={pb}
      controls={
        <>
          <NumberField
            label="observations N"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="true mean μ"
            value={state.trueMu}
            onChange={(v) => set({ trueMu: v })}
            min={-2}
            max={2}
            step={0.1}
          />
          <NumberField
            label="true precision τ"
            value={state.trueTau}
            onChange={(v) => set({ trueTau: v })}
            min={0.25}
            max={4}
            step={0.25}
          />
          <NumberField
            label="prior strength λ₀"
            value={state.lambda0}
            onChange={(v) => set({ lambda0: v })}
            min={0.1}
            max={10}
            step={0.1}
          />
          <NumberField
            label="initial guess E[τ]"
            value={state.init}
            onChange={(v) => set({ init: v })}
            min={0.05}
            max={5}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={20}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `sweep ${f} of ${sweeps - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'sweeps', value: formatNumber(at / 2) },
        { label: 'ELBO', value: formatNumber(run.elbos[at]) },
        { label: 'log p(x)', value: formatNumber(run.evidence) },
        { label: 'gap KL(q ‖ posterior)', value: formatNumber(run.evidence - run.elbos[at]) },
        { label: 'E[τ]: q vs exact', value: `${formatNumber(q.a / q.b)} vs ${formatNumber(e.a / e.b)}` },
        {
          label: 'sd of μ: q vs exact',
          value: `${formatNumber(1 / Math.sqrt(q.lambda))} vs ${formatNumber(exactSdMu)}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 340} build={buildContours} />
        <ResponsiveChart className="min-w-0" aspect={360 / 340} build={buildTrace} />
      </div>
    </FigureFrame>
  )
}
