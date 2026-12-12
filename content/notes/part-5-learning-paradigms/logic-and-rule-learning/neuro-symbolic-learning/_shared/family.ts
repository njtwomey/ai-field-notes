/**
 * The family database of the inductive logic programming notes, copied here so the neuro-symbolic notes stay
 * self-contained: seven people over four generations. Ann is the parent of Bob and Cid; Bob of Dee and Eve; Cid of Fay;
 * Eve of Gus. Ann, Cid, Dee, Eve and Fay are female. Also the two induction tasks of the differentiable ILP note, as
 * omai-engine `DilpTask`s with every ordered pair of people labelled under the closed-world assumption.
 */
import type { DilpExtensional, DilpTask } from 'omai-engine/logic'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const PARENT: readonly (readonly [string, string])[] = [
  ['ann', 'bob'],
  ['ann', 'cid'],
  ['bob', 'dee'],
  ['bob', 'eve'],
  ['cid', 'fay'],
  ['eve', 'gus'],
]
export const FEMALE: readonly string[] = ['ann', 'cid', 'dee', 'eve', 'fay']
export const PEOPLE: readonly string[] = ['ann', 'bob', 'cid', 'dee', 'eve', 'fay', 'gus']

/** The two learning tasks: grandparent from parent and female, and the recursive ancestor from parent. */
export type FamilyTask = 'grandparent' | 'ancestor'

const children = (p: string) => PARENT.filter(([a]) => a === p).map(([, b]) => b)

/** The pairs (x, y) for which the target relation holds. */
export function targetPairs(task: FamilyTask): Set<string> {
  const out = new Set<string>()
  for (const x of PEOPLE) {
    if (task === 'grandparent') {
      for (const z of children(x)) for (const y of children(z)) out.add(`${x},${y}`)
    } else {
      const stack = [...children(x)]
      while (stack.length) {
        const y = stack.pop() as string
        if (out.has(`${x},${y}`)) continue
        out.add(`${x},${y}`)
        stack.push(...children(y))
      }
    }
  }
  return out
}

/**
 * The task with every ordered pair of people labelled (49 examples), a given fraction of the labels flipped at random.
 * Returns the task, the clean labels and the indices of the flipped examples, in the order x-major over PEOPLE.
 */
export function familyTask(
  task: FamilyTask,
  noise: number,
  seed: number,
): { task: DilpTask; clean: number[]; flipped: number[] } {
  const truth = targetPairs(task)
  const pairs = PEOPLE.flatMap((x) => PEOPLE.map((y) => [x, y] as const))
  const clean = pairs.map(([x, y]) => (truth.has(`${x},${y}`) ? 1 : 0))
  const count = Math.round(Math.min(Math.max(noise, 0), 1) * pairs.length)
  const order = Array.from(toFlat(new Generator(keyFromPath(seed, 1)).permutation(pairs.length)))
  const flipped = order.slice(0, count).sort((a, b) => a - b)
  const flip = new Set(flipped)
  const parent: DilpExtensional = { name: 'parent', arity: 2, facts: PARENT.map(([a, b]) => [a, b]) }
  const female: DilpExtensional = { name: 'female', arity: 1, facts: FEMALE.map((a) => [a]) }
  const examples = pairs.map(([x, y], i) => ({
    predicate: task,
    args: [x, y],
    label: flip.has(i) ? 1 - (clean[i] ?? 0) : (clean[i] ?? 0),
  }))
  const spec: DilpTask =
    task === 'grandparent'
      ? {
          constants: PEOPLE,
          extensional: [parent, female],
          intensional: [{ name: 'grandparent', arity: 2, templates: [{ existential: 1, maxBody: 2 }] }],
          examples,
          steps: 1,
        }
      : {
          constants: PEOPLE,
          extensional: [parent],
          intensional: [
            {
              name: 'ancestor',
              arity: 2,
              templates: [
                { existential: 0, maxBody: 1 },
                { existential: 1, maxBody: 2, intensional: true },
              ],
            },
          ],
          examples,
          steps: 4,
        }
  return { task: spec, clean, flipped }
}
