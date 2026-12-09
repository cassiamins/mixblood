# Image to Three.js miner

One module per prompt. The plan is `ACTIVE_PLAN` in `miner404/versions.py`.

The generation path is the round-7 winner loop, with the public Round 8 ideas that can run on the same
budget turned on together. Each call is `gpt-6-sol` or `gpt-6.1-sol` at `low`, `medium`, or `high`,
chosen from that call's difficulty. There is no Astra call, no `max` effort, and no `xhigh` effort.

- A part checklist is read from the photo once, before any draft.
- Four Sol drafts alternate a plain start and a proportions start. One lineage is kept and merged once.
  The critique is also asked with the candidates reversed, and the merge base is the draft whose
  proportions and construction match the photo.
- A soft prompt (fabric, fur, foliage, fruit) skips the round-history note.
- Eight judge-gated rewrites follow, one child each. The first two steps still focus materials and shape.
  The first five rewrites lead with missing and misplaced parts; later rewrites spend the step on
  materials and detail.
- The gate keeps a child only when both view-asks answer. A pixel photo-match can save a close call. A child
  that loses contrast, edge detail, or most of the object's area is dropped without asking the judge.
- Steps 3 and 5 get the measured scoring playbook. From the detail rewrite, Sol rewrites also see enlarged
  crops of the photo's busiest areas. A kept change that erased fine detail is shown back as a blue/red sheet.
- A noise-texture library is prepended to every module. A low object is tilted 15 degrees toward the
  cameras. When the photo is from above and a 45 degree stand matches the photo better, that stand is
  shipped and the 15 degree tilt remains only if the object is still low.
- Flat objects are built standing on an edge, and a long thin diagonal stays diagonal. Near-white surfaces
  keep a light gray and a soft grain. Bare metal has to read as metal.
- A non-uniform scale of the whole object is rewritten out with `gpt-6.1-sol` at low effort. A unary exponent is
  parenthesized so it does not cost a repair. The plan stops after the eight steps.

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`.
