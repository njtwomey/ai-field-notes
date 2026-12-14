import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { fitRange } from 'omai-render/figure'
import { fastIca, pca } from 'omai-engine/decomposition'
import { keyFromPath } from 'omai-engine/random'
import { pearson, zscore } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { slotColour } from '../../_shared/charts'
import { cocktailParty } from '../_shared/synthetic'

const column = (v: ArrayLike<number>, n: number, d: number, c: number) =>
  Array.from({ length: n }, (_, i) => v[i * d + c])

const standardise = (a: number[]) => toFlat(zscore(a))

const correlation = (a: number[], b: number[]) => pearson(a, b).statistic

function align(estimates: number[][], truth: number[][]) {
  const used = new Set<number>()
  const out: { source: number; y: number[]; r: number }[] = []
  const order = estimates.map((e, k) => ({
    k,
    best: Math.max(...truth.map((t) => Math.abs(correlation(e, t)))),
  }))
  order.sort((a, b) => b.best - a.best)
  for (const { k } of order) {
    let best = -1
    let r = 0
    truth.forEach((t, j) => {
      if (used.has(j)) return
      const c = correlation(estimates[k], t)
      if (best < 0 || Math.abs(c) > Math.abs(r)) {
        best = j
        r = c
      }
    })
    used.add(best)
    out.push({
      source: best,
      y: standardise(estimates[k]).map((u) => (r < 0 ? -u : u)),
      r: Math.abs(r),
    })
  }
  return out.sort((a, b) => a.source - b.source)
}

const SOURCE_NAMES = ['sine wave', 'square wave', 'sawtooth']

export function CocktailPartyExplorer() {
  const [n, setN] = useState(400)
  const [noise, setNoise] = useState(0.0)
  const [seed, setSeed] = useState(0)
  const maxIterations = 30
  const tk = useTokens()

  const run = useMemo(() => {
    const party = cocktailParty(seed, { n, noise })
    const mixed = party.mixed
    const x = { x: mixed }
    const truth = [0, 1, 2].map((c) => party.sources.map((s) => s[c]))

    // One FastICA session of maxIterations fixed-point steps (tol 0, so it never stops early), read at every step.
    const ica = fastIca
      .with({ nComponents: 3, tol: 0, maxIter: maxIterations })
      .session(x, { key: keyFromPath(0, 'ica', seed), mode: 'eager', steps: maxIterations })
    const steps = Array.from({ length: maxIterations + 1 }, (_, t) => {
      const s = toFlat(ica.fittedAt(t).transform(mixed))
      return {
        aligned: align(
          [0, 1, 2].map((c) => column(s, n, 3, c)),
          truth,
        ),
      }
    })

    const p = toFlat(pca.with({ nComponents: 3 }).fit(x).transform(mixed))
    const principal = align(
      [0, 1, 2].map((c) => column(p, n, 3, c)),
      truth,
    )

    return {
      t: party.t,
      mixed: [0, 1, 2].map((c) => mixed.map((r) => r[c])),
      truth: truth.map(standardise),
      steps,
      principal,
    }
  }, [n, noise, seed])

  // The walk-through opens at iteration 25, as before: the unmixing has converged there.
  const walk = usePlayback(run.steps.length, { fps: 60 })
  const { seek } = walk
  const opened = useRef(false)
  useEffect(() => {
    if (opened.current) return
    opened.current = true
    seek(25)
  }, [seek])
  const currentStep = Math.min(walk.frame, run.steps.length - 1)
  const now = run.steps[currentStep]

  const micRange = useHeldRange(fitRange(run.mixed.flat()), `${n}-${noise}-${seed}`)

  const buildMics = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run.mixed.map((m, k) => ({
              name: `microphone ${k + 1}`,
              x: run.t,
              y: m,
              colour: slotColour(tk, k + 3),
              width: 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'Microphone recordings',
          x: { label: 'time $t$', limits: [0, 8] },
          y: { label: 'microphones $x(t)$', limits: micRange },
        },
      ),
    [run, micRange, tk],
  )
  const buildIca = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...run.truth.map((s, k) => ({
              name: SOURCE_NAMES[k],
              x: run.t,
              y: s,
              colour: slotColour(tk, k),
              dash: 'dashed' as const,
              width: 1,
            })),
            ...now.aligned.map((a) => ({
              name: `FastICA ${SOURCE_NAMES[a.source]}`,
              x: run.t,
              y: a.y,
              colour: slotColour(tk, a.source),
              width: 1.5,
            })),
          ]),
        ],
        {
          figure: fig,
          title: 'FastICA recovered sources (dashed: ground truth)',
          x: { label: 'time $t$', limits: [0, 8] },
          y: { label: 'FastICA $y(t)$', limits: [-2.6, 2.6] },
        },
      ),
    [run, now, tk],
  )
  const buildPca = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            run.principal.map((a) => ({
              name: `PC ${a.source + 1}`,
              x: run.t,
              y: a.y,
              colour: slotColour(tk, a.source),
              width: 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'PCA principal components',
          x: { label: 'time $t$', limits: [0, 8] },
          y: { label: 'PCA $z(t)$', limits: [-2.6, 2.6] },
        },
      ),
    [run, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="FastICA unmixing a cocktail party: independent components vs PCA"
      purpose="Linear mixtures of independent non-Gaussian signals are more Gaussian than the sources by the central limit theorem; FastICA rotates whitened signals until non-Gaussianity is maximised, recovering the true sources, whereas PCA only decorrelates."
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · Signal and noise setup" columns={3}>
            <NumberField
              label="sample count $n$"
              value={n}
              onChange={setN}
              min={100}
              max={1500}
              step={50}
              integer
              ladder={[200, 400, 800, 1200]}
            />
            <NumberField
              label="sensor noise sd"
              value={noise}
              onChange={setNoise}
              min={0}
              max={0.4}
              step={0.02}
              ladder={[0, 0.05, 0.1, 0.2]}
            />
            <NumberField
              label="mixing seed"
              value={seed}
              onChange={setSeed}
              min={0}
              max={20}
              step={1}
              integer
              ladder={[0, 1, 2, 3, 5]}
            />
          </ControlPanel>
          <ControlPanel title="2 · FastICA fixed-point iteration">
            <Player controller={walk} stamp={(k) => `iteration ${k} of ${maxIterations}`} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'FastICA iteration', value: `${currentStep} of ${maxIterations}` },
        ...now.aligned.map((a) => ({ label: `FastICA |corr| with ${SOURCE_NAMES[a.source]}`, value: a.r.toFixed(3) })),
        ...run.principal.map((a) => ({ label: `PCA |corr| with ${SOURCE_NAMES[a.source]}`, value: a.r.toFixed(3) })),
      ]}
      caption="Top: three microphone signals $x_1(t)$, $x_2(t)$, $x_3(t)$ (yellow, pink, dark green), each a random linear combination of three independent sources (a sine, a square wave and a sawtooth) with optional sensor noise. Middle: the FastICA outputs $y(t)$ (solid) over the true sources (dashed), each in its source's colour (sine blue, square orange, sawtooth green). Play or scrub the iterations to watch the unmixing matrix turn from a random start until each output isolates one voice; the figure opens at iteration 25, where it has converged. Bottom: the PCA outputs $z(t)$, which remain mixtures of the sources, because uncorrelated directions of maximum variance do not unmix non-Gaussian sources."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildMics} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildIca} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildPca} />
      </div>
    </FigureFrame>
  )
}
