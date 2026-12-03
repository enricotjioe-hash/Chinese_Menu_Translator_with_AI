# UI/UX redesign plan: Menu Vision (design-pipeline, product register)

Written 3 Dec 2026. Presentation + demo video due Mon 7 Dec; final report Sun 20 Dec.

## Register and engine
Product register (the design serves a task: read a menu and order). Engine: impeccable
(product register) for shape/craft/critique/harden/adapt, emil-design-eng for feel.
taste-skill-v2 is not used as a meter (it is for brand pages).

## Who and when
An international or exchange student at CUHK-Shenzhen, standing at a canteen counter or
sitting in a restaurant, on a phone, with a queue behind them. Secondary: the graders and
classmates at the presentation (desktop / projector).

## Scope (every screen and state)
1. Start: no menu chosen (with key / without key)
2. Menu picker: photo, saved menus, samples
3. Reading in progress (about 1 to 2 minutes)
4. Result header: restaurant, menu rule, fact-check badge
5. Meal plan: plan, code checklist, AI review (keep / change / rejected / error), other options, ask
6. All dishes: dish card, fact-check lines, Show staff, details and questions, search
7. Price table, How it was read
8. Errors: no dishes found, AI failure

## Current-state findings (user experience test, phone 390 px)
| Finding | Effect |
|---|---|
| Results start about two screens down (menu photo + repeated steps) | The answer is hidden while a queue waits |
| Three metric tiles for three numbers | A full phone screen for "4 dishes · ¥27 · ¥13.5 each" |
| Show staff is per dish only | No way to show the waiter the whole order |
| Many grey captions (fact check, reasons) | Clutter; important warnings look like small print |
| Tabs below the photo | Not visible on a phone without scrolling |

## Gates
- Gate A (references, by eye): 3 to 5 real app screens + Dribbble element list. He keeps or drops each.
- Gate B (directions): 3 layouts of the result + meal plan screen, rendered in the real app with real
  data, at 390 and 1440, next to the current one. He picks (mixing allowed). Then DESIGN.md.
- Build, then meters (axe, width sweep, click-everything), two isolated critics, emil table.
- Gate C: the real app, clicked through, before the demo video is recorded.

## Exit condition
- Reference bar: chosen at Gate A.
- Dimensions: phone first-screen answer, order card, clutter, hierarchy, accessibility, credibility.
- Cap: 3 rounds per gate. Stop when two critic rounds sit inside noise.
- Done: Gate C approved, axe 0 at 390 and 1440, every control clicked, demo-ready by Sun 6 Dec.

## Conflicts to resolve
- Look: the team app's identity (cream paper, brick red, serif; set by Eduardo) vs Enrico's
  personal taste note (mid-tone dark, navy accent). Product register says inherit the world.
- Streamlit limits: theme tokens + scoped CSS only; no custom components planned.

## Decisions that are his
1. Keep the team's warm look and redesign layout only, or open a new look.
2. The reference bar (Gate A).
3. The direction (Gate B).

## What you did not ask but should know
- A redesign changes the app the evaluation screenshots show; re-shoot report screenshots after.
- Eduardo's deploy/ copy must be re-synced after the redesign (scripts/sync_deploy.sh).

## Capabilities we are not using yet
- impeccable `live` (in-browser element variants) could replace some Gate B renders.
- A per-order "show staff" card is a new UX element, not yet built.
