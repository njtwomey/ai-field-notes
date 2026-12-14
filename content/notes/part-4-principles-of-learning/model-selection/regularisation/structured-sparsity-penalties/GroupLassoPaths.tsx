import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { asGenerated, withCorrelatedFeatures, xy } from 'omai-engine/data'
import { enetPath, groupLasso } from 'omai-engine/linear'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import { add, matmul, tensor, zeros } from 'omai-engine/tensor'

// Three groups: a three-column factor with signal, a two-column group of noise, and a two-column group with weak signal.
const GROUPS = [0, 0, 0, 1, 1, 2, 2]
// Short, so the legend takes one row above the plot (the caption gives the groups' sizes and coefficients).
const GROUP_NAMES = ['A (signal)', 'B (noise)', 'C (weak)']
const TRUE_W = [1, -0.8, 0.4, 0, 0, 0.5, 0.2]
const LOG_ALPHAS = Array.from({ length: 71 }, (_, i) => -3 + i * 0.05)
const ALPHAS = LOG_ALPHAS.map((l) => 10 ** l)
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/**
 * n rows of d standard-normal features, AR(1)-correlated along the feature index (corr(x_j, x_k) = ρ^|j − k|, by
 * `withCorrelatedFeatures`), and targets y = Xw + σε with ε ~ N(0, 1).
 */
function linearRegressionData(key: Key, n: number, weights: readonly number[], noise: number, correlation: number) {
  const g = new Generator(key)
  const raw = g.normal([n, weights.length])
  const x = withCorrelatedFeatures(asGenerated(xy(raw, zeros([n]))), { rho: correlation }).data.x
  const y = add(matmul(x, tensor(weights)), g.normal([n], 0, noise))
  return { x, y }
}

const slotOf = (t: Tokens, g: number) => [t.tab0, t.tab1, t.tab2][g] ?? t.fg

/** The group-lasso and lasso paths of the same data, coefficients coloured by group (`groupLasso`, `enetPath`). */
export function GroupLassoPaths() {
  const { values: state, set } = useParams({ n: 60, correlation: 0.5, noise: 1, seed: 1, logAlpha: -1 })
  const { n, correlation, noise, seed } = state
  const data = useMemo(
    () => linearRegressionData(keyFromPath(0, 'group-lasso', seed), n, TRUE_W, noise, correlation),
    [n, correlation, noise, seed],
  )
  // The 71 fits rerun once the data controls come to rest.
  const settled = useSettled(data)
  const v = useMemo(() => {
    // The group lasso, ‖y − Xw‖² / 2n + α Σ √p_g ‖w_g‖₂ with the intercept by centring, fitted at each α.
    const group = ALPHAS.map((alpha) => groupLasso({ groups: GROUPS, alpha }).fit(settled).params)
    // The lasso path is fitted from the largest penalty down; reverse it to the increasing order of ALPHAS. The
    // tolerance 1e-10 keeps the path's exact zeros.
    const lasso = [...enetPath(settled, { alphas: [...ALPHAS].reverse(), tol: 1e-10, maxIter: 10000 }).coefs].reverse()
    // One row per coefficient, one column per α.
    const byCoefficient = (fits: readonly (readonly number[])[]) => TRUE_W.map((_, c) => fits.map((w) => w[c]))
    return {
      group: byCoefficient(group.map((p) => p.coef)),
      lasso: byCoefficient(lasso),
      active: group.map((p) => p.activeGroups.length),
      nonzero: lasso.map((w) => w.filter((x) => x !== 0).length),
    }
  }, [settled])
  const stale = settled !== data
  const j = Math.max(0, Math.min(ALPHAS.length - 1, Math.round((state.logAlpha + 3) / 0.05)))
  const zeroInside = (coef: number[][]) =>
    [0, 1, 2].filter((g) => {
      const members = GROUPS.map((h, c) => (h === g ? coef[c][j] : null)).filter((x) => x !== null) as number[]
      return members.some((x) => x === 0) && members.some((x) => x !== 0)
    }).length

  const yRange = useHeldRange(fitRange([...v.group.flat(), ...v.lasso.flat()]), `${n}/${correlation}/${noise}/${seed}`)
  const t = useTokens()
  const panel = useCallback(
    (coef: number[][], title: string) => (fig: Figure) =>
      cartesian(
        [
          lines(
            coef.map((row, c) => ({
              name: GROUP_NAMES[GROUPS[c]],
              x: LOG_ALPHAS,
              y: row,
              colour: slotOf(t, GROUPS[c]),
              width: 2,
              opacity: stale ? 0.4 : 1,
            })),
          ),
        ],
        {
          figure: fig,
          title,
          x: { label: '$\\log_{10}$ penalty $\\alpha$', limits: [-3, 0.5] },
          y: { label: 'coefficient', limits: yRange },
        },
      ),
    [stale, yRange, t],
  )
  const buildGroup = useMemo(() => panel(v.group, 'group lasso'), [panel, v])
  const buildLasso = useMemo(() => panel(v.lasso, 'lasso'), [panel, v])
  const setAlpha = (x: number) => set({ logAlpha: Math.max(-3, Math.min(0.5, Math.round(x * 20) / 20)) })
  const handle = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={LOG_ALPHAS[j]}
      onChange={setAlpha}
      min={-3}
      max={0.5}
      step={0.05}
      label="$\alpha$"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Group lasso against lasso"
      caption="Seven standard normal features in three groups, with true coefficients $(1, -0.8, 0.4)$ on group A, zero on group B and $(0.5, 0.2)$ on group C, and correlation $\rho$ between neighbouring features. Left: the group-lasso path, $\|y - Xw\|^2 / 2n + \alpha \sum_g \sqrt{p_g} \|w_g\|_2$; right: the lasso path, $\|y - Xw\|^2 / 2n + \alpha \|w\|_1$, of the same data, both from the engine. Colours mark the groups. In the group lasso every coefficient of a group leaves zero at the same penalty, and a group is either wholly in or wholly out; in the lasso the members of a group enter one at a time, so a factor can be half in the model. Drag the vertical line in either panel to move $\alpha$."
      controls={
        <>
          <NumberField
            label="data points $n$"
            value={state.n}
            onChange={(x) => set({ n: x })}
            min={20}
            max={500}
            integer
            ladder={[30, 60, 200]}
          />
          <NumberField
            label="neighbouring-feature correlation $\rho$"
            value={state.correlation}
            onChange={(x) => set({ correlation: x })}
            min={-0.9}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.noise}
            onChange={(x) => set({ noise: x })}
            min={0.2}
            max={3}
            step={0.1}
          />
          <NumberField
            label="dataset"
            value={state.seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
          />
          <NumberField
            label="$\log_{10}$ penalty $\alpha$"
            value={state.logAlpha}
            onChange={(x) => set({ logAlpha: x })}
            min={-3}
            max={0.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$\\alpha$', value: fmt(ALPHAS[j]) },
        { label: 'group lasso: groups in the model', value: `${v.active[j]} of 3` },
        { label: 'lasso: non-zero coefficients', value: `${v.nonzero[j]} of 7` },
        { label: 'groups partly zero (group lasso / lasso)', value: `${zeroInside(v.group)} / ${zeroInside(v.lasso)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildGroup} overlay={handle} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLasso} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
