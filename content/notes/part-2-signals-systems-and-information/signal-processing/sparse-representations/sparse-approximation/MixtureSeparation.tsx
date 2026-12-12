import { useCallback, useMemo } from 'react'
import { orthogonalMatchingPursuitAlgorithm, type PursuitState } from 'omai-engine/optim'
import { iterate } from 'omai-engine/trace'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rowBaselines } from '../_shared/rows'
import { cosineSignal, COS, dictionary, I, M, makeTruth, split, SPK, type DictId } from './mixture'

const MAX_STEPS = 40
const MAX_ROWS = 12
const DICTS: { id: DictId; label: string }[] = [
  { id: 'spikes', label: 'spikes only' },
  { id: 'cosines', label: 'cosines only' },
  { id: 'both', label: 'spikes and cosines' },
]

/** Orthogonal matching pursuit's state after every step, held flat after it stops. */
function pursuitPath(D: number[][], y: number[]): PursuitState[] {
  // The atoms have unit norm; the pursuit stops once ‖r‖ ≤ 10⁻¹⁰ ‖y‖ (a squared tolerance) or after MAX_STEPS atoms.
  const tol = (1e-10 * Math.hypot(...y)) ** 2
  const states = Array.from(
    iterate(orthogonalMatchingPursuitAlgorithm(D, y, { tol }), { maxSteps: MAX_STEPS }),
    (s) => s.state,
  )
  while (states.length <= MAX_STEPS) states.push(states[states.length - 1])
  return states
}

export function MixtureSeparation() {
  const tk = useTokens()
  const { values, set } = useParams({ cosines: 4, spikes: 5, seed: 1, s: 9 })
  const { cosines, spikes, seed, s } = values
  const truth = useMemo(() => makeTruth(cosines, spikes, seed), [cosines, spikes, seed])
  const norm = Math.hypot(...truth.clean) || 1

  const paths = useMemo(
    () =>
      DICTS.map((d) => {
        const { D, offset } = dictionary(d.id)
        const states = pursuitPath(D, truth.clean)
        return { ...d, offset, states, error: states.map((st) => Math.max(st.residualNorm / norm, 1e-6)) }
      }),
    [truth, norm],
  )

  const union = paths[2]
  const view = useMemo(() => {
    const st = union.states[s]
    const { cos, spk } = split(Array.from(st.x), union.offset)
    const smooth = cosineSignal(cos)
    // The atoms in the order the pursuit picked them, each with its coefficient times its shape.
    const rows = st.support.slice(0, MAX_ROWS).map((j, r) => {
      const isCos = j < M
      const c = isCos ? cos[j] : spk[j - M]
      const shape = I.map((i) => c * (isCos ? COS[i][j] : SPK[i][j - M]))
      const peak = Math.max(...shape.map(Math.abs), 1e-12)
      return {
        j,
        isCos,
        offset: -r,
        y: shape.map((v) => -r + (0.4 * v) / peak),
        label: `${r + 1}. ${isCos ? `cosine k = ${j}` : `spike at i = ${j - M}`}, coefficient ${formatNumber(c)}`,
      }
    })
    const found = new Set(st.support)
    const wanted = [...I.filter((k) => truth.cos[k] !== 0), ...I.filter((i) => truth.spk[i] !== 0).map((i) => i + M)]
    const exact = wanted.length === found.size && wanted.every((j) => found.has(j))
    return { smooth, spk, approx: I.map((i) => smooth[i] + spk[i]), rows, exact }
  }, [union, s, truth])

  const steps = useMemo(() => Array.from({ length: MAX_STEPS + 1 }, (_, s) => s), [])
  const total = cosines + spikes

  const signalRange = useMemo(
    () =>
      niceRange(padRange(extentOf([0, ...truth.clean, ...view.smooth, ...view.spk, ...view.approx]) ?? [-1, 1], 0.04)),
    [truth, view],
  )
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'signal', x: I, y: truth.clean, colour: tk.muted, size: 4 }]),
          lines([{ name: 'cosine part', x: I, y: view.smooth, colour: tk.tab1, width: 2.5 }]),
          histogram(I, {
            bins: I.flatMap((i) => [i - 0.2, i + 0.2]),
            weights: view.spk,
            name: 'spike part',
            colour: tk.tab0,
            opacity: 0.85,
          }),
          lines([{ name: 'approximation', x: I, y: view.approx, colour: tk.fg, width: 1, dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'sample i', limits: [-0.5, M - 0.5] }, y: { label: 'value', limits: signalRange } },
      ),
    [truth, view, signalRange, tk],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'spikes only', x: steps, y: paths[0].error, colour: tk.tab0 },
            { name: 'cosines only', x: steps, y: paths[1].error, colour: tk.tab1 },
            { name: 'spikes and cosines', x: steps, y: paths[2].error, colour: tk.fg, width: 2.5 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'atoms used s', limits: [0, MAX_STEPS] },
          y: { label: 'relative error', scale: 'log', limits: [1e-6, 1] },
        },
      ),
    [steps, paths, tk],
  )
  const buildAtoms = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...rowBaselines(
            view.rows.map((r) => r.offset),
            view.rows.map((r) => r.label),
            [0, M - 1],
            tk.muted,
          ),
          lines(
            view.rows.map((r) => ({ name: r.label, x: I, y: r.y, colour: r.isCos ? tk.tab1 : tk.tab0, width: 1.5 })),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'sample i', limits: [0, M - 1] },
          y: { label: 'atoms picked, in order', limits: [-(view.rows.length - 1) - 0.6, 0.9] },
        },
      ),
    [view, tk],
  )
  const rowsHeight = 60 + 40 * view.rows.length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An overcomplete dictionary separates a mixture"
      caption="A signal of 64 samples (grey dots) made of a few cosines and a few spikes, coded by orthogonal matching pursuit with s atoms. Top right: the relative error after s atoms over the 64 spikes (blue), the 64 cosines (orange), and their union of 128 atoms (black). Drag the vertical line to change s. Over one basis the error falls slowly, because each spike needs many cosines and the smooth part needs many spikes. Over the union it drops to zero once s reaches the number of atoms in the signal. Top left: the union's approximation (dashed) split into its cosine part (orange line) and its spike part (blue stems). Bottom: the atoms the union's pursuit has picked, in order, each multiplied by its coefficient and scaled to fit its row."
      controls={
        <>
          <NumberField
            label="cosines in the signal"
            value={cosines}
            onChange={(v) => set({ cosines: v })}
            min={0}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="spikes in the signal"
            value={spikes}
            onChange={(v) => set({ spikes: v })}
            min={0}
            max={12}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <NumberField
            label="atoms used s"
            value={s}
            onChange={(v) => set({ s: v })}
            min={0}
            max={MAX_STEPS}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'atoms in the signal', value: `${total} (${cosines} cosines, ${spikes} spikes)` },
        ...paths.map((p) => ({
          label: `error with ${s} atoms, ${p.label}`,
          value: formatNumber(p.states[s].residualNorm / norm),
        })),
        { label: 'union found exactly the true atoms', value: view.exact ? 'yes' : 'no' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildSignal} />
        <ResponsiveChart
          aspect={1.4}
          build={buildError}
          overlay={
            <DraggableLine
              axis="x"
              value={s}
              onChange={(v) => set({ s: v })}
              min={0}
              max={MAX_STEPS}
              step={1}
              label="atoms used"
            />
          }
        />
      </div>
      {view.rows.length > 0 && (
        <ResponsiveChart aspect={720 / rowsHeight} narrowAspect={400 / rowsHeight} build={buildAtoms} />
      )}
    </FigureFrame>
  )
}
