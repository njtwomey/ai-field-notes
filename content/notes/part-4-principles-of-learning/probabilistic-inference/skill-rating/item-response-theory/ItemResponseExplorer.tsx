import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { newton } from 'omai-engine/numerics/roots'
import { linspace, toFlat } from 'omai-engine/tensor'

type Form = '1PL' | '2PL' | '3PL' | '4PL'
type Item = { a: number; b: number; c: number; d: number }
type Answer = 'right' | 'wrong' | 'none'

const FORMS: Form[] = ['1PL', '2PL', '3PL', '4PL']
const START: Item[] = [
  { a: 1.0, b: -1.0, c: 0.2, d: 0.95 },
  { a: 1.5, b: 0.0, c: 0.2, d: 0.95 },
  { a: 2.0, b: 1.0, c: 0.2, d: 0.95 },
]
const ANSWERS = [
  { value: 'right' as const, label: 'right' },
  { value: 'wrong' as const, label: 'wrong' },
  { value: 'none' as const, label: 'skip' },
]
const FORM_OPTIONS = FORMS.map((f) => ({ value: f, label: f }))
type Sel = '0' | '1' | '2'
const ITEM_OPTIONS: { value: Sel; label: string }[] = [
  { value: '0', label: 'item 1' },
  { value: '1', label: 'item 2' },
  { value: '2', label: 'item 3' },
]
type Key = `${'a' | 'b' | 'c' | 'd'}${1 | 2 | 3}`

const THETA = toFlat(linspace(-4, 4, 321))
const X_RANGE: [number, number] = [-4, 4]
const PRIOR_SD = 1

/** The parameters a form uses; the others take their defaults a = 1, c = 0, d = 1. */
function effective(item: Item, form: Form): Item {
  const k = FORMS.indexOf(form)
  return { a: k >= 1 ? item.a : 1, b: item.b, c: k >= 2 ? item.c : 0, d: k >= 3 ? item.d : 1 }
}

const logistic = (z: number) => 1 / (1 + Math.exp(-z))
const prob = ({ a, b, c, d }: Item, t: number) => c + (d - c) * logistic(a * (t - b))
/** Fisher information of one response: P'(θ)² / (P (1 − P)). */
function info({ a, b, c, d }: Item, t: number): number {
  const s = logistic(a * (t - b))
  const p = c + (d - c) * s
  const dp = a * (d - c) * s * (1 - s)
  return (dp * dp) / (p * (1 - p))
}

/** Posterior of θ on the grid under a N(0, 1) prior, with EAP, posterior sd, and the MLE with its standard error. */
function posterior(items: Item[], answers: Answer[]) {
  const logLik = THETA.map((t) =>
    items.reduce((acc, it, i) => {
      if (answers[i] === 'none') return acc
      const p = prob(it, t)
      return acc + Math.log(answers[i] === 'right' ? p : 1 - p)
    }, 0),
  )
  const logPost = logLik.map((l, k) => l - (THETA[k] * THETA[k]) / (2 * PRIOR_SD * PRIOR_SD))
  const top = Math.max(...logPost)
  const w = logPost.map((l) => Math.exp(l - top))
  const step = THETA[1] - THETA[0]
  const z = w.reduce((a, b) => a + b, 0) * step
  const dens = w.map((v) => v / z)
  const eap = dens.reduce((acc, v, k) => acc + v * THETA[k] * step, 0)
  const psd = Math.sqrt(dens.reduce((acc, v, k) => acc + v * (THETA[k] - eap) ** 2 * step, 0))
  // The MLE is interior only when the answers are mixed; at the grid edge it is reported as unbounded.
  let best = 0
  logLik.forEach((l, k) => {
    if (l > logLik[best]) best = k
  })
  const answered = answers.filter((x) => x !== 'none')
  const mixed = answered.includes('right') && answered.includes('wrong')
  let mle = mixed && best > 0 && best < THETA.length - 1 ? THETA[best] : null
  const testInfoAt = (t: number) => items.reduce((acc, it, i) => (answers[i] === 'none' ? acc : acc + info(it, t)), 0)
  if (mle !== null) {
    // Polish the grid maximum with Fisher scoring, Newton's method on the score with the test information as the slope.
    const score = (t: number) =>
      items.reduce((acc, it, i) => {
        if (answers[i] === 'none') return acc
        const s = logistic(it.a * (t - it.b))
        const pr = it.c + (it.d - it.c) * s
        const dp = it.a * (it.d - it.c) * s * (1 - s)
        return acc + (((answers[i] === 'right' ? 1 : 0) - pr) * dp) / (pr * (1 - pr))
      }, 0)
    mle = newton(score, mle, { fprime: (t) => -testInfoAt(t), maxIterations: 20 }).root
  }
  const testInfo = mle === null ? 0 : testInfoAt(mle)
  return { dens, eap, psd, mle, se: mle === null ? null : 1 / Math.sqrt(testInfo) }
}

export function ItemResponseExplorer() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    form: '3PL' as Form,
    sel: '1' as Sel,
    a1: START[0].a,
    b1: START[0].b,
    c1: START[0].c,
    d1: START[0].d,
    a2: START[1].a,
    b2: START[1].b,
    c2: START[1].c,
    d2: START[1].d,
    a3: START[2].a,
    b3: START[2].b,
    c3: START[2].c,
    d3: START[2].d,
    ans1: 'right' as Answer,
    ans2: 'right' as Answer,
    ans3: 'wrong' as Answer,
  })
  const items = useMemo(
    (): Item[] => [
      { a: v.a1, b: v.b1, c: v.c1, d: v.d1 },
      { a: v.a2, b: v.b2, c: v.c2, d: v.d2 },
      { a: v.a3, b: v.b3, c: v.c3, d: v.d3 },
    ],
    [v.a1, v.b1, v.c1, v.d1, v.a2, v.b2, v.c2, v.d2, v.a3, v.b3, v.c3, v.d3],
  )
  const { ans1, ans2, ans3 } = v
  const answers = useMemo((): Answer[] => [ans1, ans2, ans3], [ans1, ans2, ans3])
  const i = Number(v.sel)
  const k = FORMS.indexOf(v.form)

  const keyOf = (p: keyof Item): Key => `${p}${(i + 1) as 1 | 2 | 3}`
  const setParam = (p: keyof Item, value: number) => {
    const key = keyOf(p)
    set({ [key]: value } as Partial<Record<Key, number>>)
  }
  const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x))

  const eff = useMemo(() => items.map((it) => effective(it, v.form)), [items, v.form])
  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2], [tk])

  const iccCurves = useMemo(
    () =>
      eff.map((it, j): Curve => ({
        name: `item ${j + 1}`,
        x: THETA,
        y: THETA.map((t) => prob(it, t)),
        colour: slots[j],
      })),
    [eff, slots],
  )
  const infoCurves = useMemo(() => {
    const per = eff.map((it) => THETA.map((t) => info(it, t)))
    return [
      ...per.map((y, j): Curve => ({ name: `item ${j + 1}`, x: THETA, y, colour: slots[j] })),
      {
        name: 'test',
        x: THETA,
        y: THETA.map((_, q) => per.reduce((a, p) => a + p[q], 0)),
        colour: tk.fg,
        width: 2,
      },
    ]
  }, [eff, slots, tk])

  const posts = useMemo(
    () =>
      FORMS.map((f) =>
        posterior(
          items.map((it) => effective(it, f)),
          answers,
        ),
      ),
    [items, answers],
  )
  const postCurves = useMemo(
    () =>
      FORMS.map((f, q): Curve =>
        f === v.form
          ? { name: `${f} (shown)`, x: THETA, y: posts[q].dens, colour: tk.fg, width: 2 }
          : { name: f, x: THETA, y: posts[q].dens, colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' },
      ),
    [posts, v.form, tk],
  )

  const infoRange = useHeldRange(zeroRange(infoCurves.flatMap((c) => c.y as number[])))
  const postRange = useHeldRange(zeroRange(postCurves.flatMap((c) => c.y as number[])))

  const buildIcc = useCallback(
    (fig: Figure) =>
      cartesian([lines(iccCurves)], {
        figure: fig,
        x: { label: 'ability $\\theta$', limits: X_RANGE },
        y: { label: '$P$(correct)', limits: [0, 1] },
      }),
    [iccCurves],
  )
  const buildInfo = useCallback(
    (fig: Figure) =>
      cartesian([lines(infoCurves)], {
        figure: fig,
        x: { label: 'ability $\\theta$', limits: X_RANGE },
        y: { label: 'information', limits: infoRange },
      }),
    [infoCurves, infoRange],
  )
  const buildPost = useCallback(
    (fig: Figure) =>
      cartesian([lines(postCurves)], {
        figure: fig,
        x: { label: 'ability $\\theta$', limits: X_RANGE },
        y: { label: 'posterior density', limits: postRange },
      }),
    [postCurves, postRange],
  )

  const cur = items[i]
  const p = posts[k]
  const est = (x: number | null, s: number | null) =>
    x === null ? 'unbounded' : `${formatNumber(x)} ± ${formatNumber(s ?? 0)}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Item characteristic curves, information and a three-item test"
      caption="Pick a form and an item. On the top chart (items 1, 2 and 3 in blue, orange and green), drag the vertical line to move the item's difficulty $b$; in 3PL drag the horizontal line to set the guessing floor $c$, and in 4PL also the one for the ceiling $d$; the discrimination $a$ is a field. Forms that drop a parameter set it back to its default ($a = 1$, $c = 0$, $d = 1$). The middle chart shows each item's information and the test information (ink): guessing and slipping lower the peak, and the 3PL peak moves above $b$. The bottom chart is the posterior of ability for the answers chosen, with a standard normal prior, under the chosen form (ink, solid) and the other forms (grey, dashed). The default items and answers are those of the worked 2PL example in the note on ability estimation: in 2PL the EAP is 0.312."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Choice label="form" value={v.form} options={FORM_OPTIONS} onChange={(x) => set({ form: x })} />
            <Choice label="item to edit" value={v.sel} options={ITEM_OPTIONS} onChange={(x) => set({ sel: x })} />
            <NumberField
              label="difficulty $b$"
              value={cur.b}
              onChange={(x) => setParam('b', x)}
              min={-3}
              max={3}
              step={0.05}
            />
            {k >= 1 && (
              <NumberField
                label="discrimination $a$"
                value={cur.a}
                onChange={(x) => setParam('a', x)}
                min={0.2}
                max={3}
                step={0.05}
              />
            )}
            {k >= 2 && (
              <NumberField
                label="guessing floor $c$"
                value={cur.c}
                onChange={(x) => setParam('c', x)}
                min={0}
                max={0.4}
                step={0.01}
              />
            )}
            {k >= 3 && (
              <NumberField
                label="ceiling $d$"
                value={cur.d}
                onChange={(x) => setParam('d', x)}
                min={0.6}
                max={1}
                step={0.01}
              />
            )}
          </div>
          <ControlPanel title="answers to items 1, 2, 3" columns={3} collapsible={false}>
            <Choice label="item 1" value={v.ans1} options={ANSWERS} onChange={(x) => set({ ans1: x })} />
            <Choice label="item 2" value={v.ans2} options={ANSWERS} onChange={(x) => set({ ans2: x })} />
            <Choice label="item 3" value={v.ans3} options={ANSWERS} onChange={(x) => set({ ans3: x })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: `${v.form} MLE ± SE`, value: est(p.mle, p.se) },
        { label: `${v.form} EAP ± posterior sd`, value: est(p.eap, p.psd) },
        ...FORMS.filter((f) => f !== v.form).map((f) => ({
          label: `${f} EAP`,
          value: formatNumber(posts[FORMS.indexOf(f)].eap),
        })),
      ]}
    >
      <div className="space-y-2">
        <ResponsiveChart
          aspect={720 / 260}
          build={buildIcc}
          overlay={
            <>
              <DraggableLine
                colour={tk.tab3}
                axis="x"
                value={cur.b}
                min={-3}
                max={3}
                step={0.05}
                label="b"
                onChange={(x) => setParam('b', Math.round(clamp(x, -3, 3) * 20) / 20)}
              />
              {k >= 2 && (
                <DraggableLine
                  colour={tk.tab3}
                  axis="y"
                  value={cur.c}
                  min={0}
                  max={0.4}
                  step={0.01}
                  label="c"
                  onChange={(y) => setParam('c', Math.round(clamp(y, 0, 0.4) * 100) / 100)}
                />
              )}
              {k >= 3 && (
                <DraggableLine
                  colour={tk.tab3}
                  axis="y"
                  value={cur.d}
                  min={0.6}
                  max={1}
                  step={0.01}
                  label="d"
                  onChange={(y) => setParam('d', Math.round(clamp(y, 0.6, 1) * 100) / 100)}
                />
              )}
            </>
          }
        />
        <ResponsiveChart aspect={720 / 200} build={buildInfo} />
        <ResponsiveChart aspect={720 / 200} build={buildPost} />
      </div>
    </FigureFrame>
  )
}
