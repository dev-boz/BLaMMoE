# BLaMMoE

*Bridged by Latent Attention Model Mixture of Experts*

Make the experts inside two different MoE models talk to each other, without retraining either model.

Warning: this is not a product, not a new model or harness. It's a mad scientist experiment about tinkering with LLM/MoE ideas.

![Live bidirectional chat visualiser showing routed experts and latent bridges between frozen Qwen3-30B-A3B and Nemotron-3-Nano-30B-A3B](docs/live-visualiser.jpg)

*Live 47-layer bidirectional run: frozen Qwen3-30B-A3B (left, 48x128 routed experts) and Nemotron-3-Nano-30B-A3B (right, 23x128 routed experts) exchanging expert activations through the latent translator in real time.*

## The idea

A mixture-of-experts (MoE) language model is built from lots of small expert networks. In every layer a router picks a few of them for each token, and the rest sit idle. So a 30B MoE is really thousands of small specialists plus the machinery that decides who gets used.

There are now plenty of good MoE models from different labs, and they are all islands. If I want what two of them know, my options are to pick one, or to pass text between them like two people emailing each other. Merging only works when the models share an architecture, and these don't. They have different layers, different widths and different tokenizers.

What I wanted to know was whether the experts themselves could share information. Take two off-the-shelf MoEs that work fine on their own, and put a small trained translator between them. It reads the routed experts' activations in one model and feeds a signal into the other, both ways, one token at a time. If it works, each model can draw on the other's experts where its own are weak, and two existing checkpoints become a different model without retraining either one.

The original picture I had in mind was treating two off-the-shelf MoEs like one big shared pool of experts (say 128 from one model and 64 from another, 192 in all), bridged by a learned Latent Attention Model (the "LaM") over a shared latent bus. The early idea doc, with the prior art and technical risks as I saw them then, is [here](docs/idea-and-prior-art.md).

What I wanted:

- Both models off-the-shelf, and each still works fine alone.
- Transfer comes from the routed MoE experts inside the models, never a shared expert and never an output-level text relay.
- The goal is proving that frozen cross-lab MoEs can genuinely mix and share knowledge internally, even when the combined model is simply different rather than "better" on standard perplexity.

After some early review I narrowed it down to a simpler first question: can MoE experts from independent models even be aligned into a shared latent space without wrecking both models? Rather than jump straight into huge weights, I started on small toy-sized MoEs (starting with different tokenizers, later adding a same-tokenizer pair as a control, and testing code-heavy vs prose-heavy specialists) to work out the mechanics. Once the toy runs showed that expert outputs really can cross between frozen models without breaking either side, I scaled it up toward the original goal on real 30B cross-lab models.

## The core concepts

Frozen models - both models stay completely untouched in their original weights (quantised to 4-bit for the 30B runs). Neither model is retrained for the ordinary text runs. For the knowledge test I had to teach each model its half of the private facts first, then froze them both before training the translator.

Routed experts only - the bridge reads only from the routed MoE experts inside the donor model, and writes into the receiver's main stream at its MoE layers. When a model has an always-on shared expert (like Nemotron or Qwen1.5-MoE), that shared expert is explicitly subtracted out so nothing sneaks across through the shared path.

The latent translator (LaM) - a small learned model (anywhere from ~29k parameters up to a few million, depending on the experiment) that maps routed expert activations from one model's hidden space into the other's. Depending on the mode, it runs one way, both ways, or mediates both models simultaneously in a single forward pass.

Wrong donor - the main sanity check. Everything runs the same, except the partner is reading a completely different document. If the gain is still there, it isn't real content crossing.

No peeking ahead - different tokenizers split text in different places, which makes it easy to accidentally leak future characters across a token boundary. An early toy fusion result looked great until an outside review caught a tokenizer leak, so I withdrew those numbers and built strict byte-boundary prefix alignment and leak audits for everything after.

Different, not better - the aim. The test for it is on the tokens where the partner is *wrong*. If the receiver gets pulled towards its partner's wrong answer, something really crossed, whether or not the score went up.

## What I've found so far

The main pair is Qwen3-30B-A3B-Base (Alibaba, standard transformer MoE) and Nemotron-3-Nano-30B-A3B-Base (NVIDIA, Mamba2 + attention + MoE hybrid with its shared expert subtracted), both frozen in 4-bit. I also ran a second pair, Qwen1.5-MoE-A2.7B (Alibaba, gated shared expert subtracted) and OLMoE-1B-7B (AllenAI), to check it wasn't just a quirk of one pair.

All the numbers, confidence intervals and controls are in [`docs/results-30b.md`](docs/results-30b.md). The short version:

| Question | Answer |
|---|---|
| Does one frozen 30B read the other's experts on ordinary text? | Yes, both ways. Qwen to Nemotron is the stronger direction, about 0.02 bits per token. Nemotron to Qwen is smaller, about 0.004 to 0.009. With a wrong donor the gain goes away |
| Does it hold on fresh text? | Yes. I ran it once on 750 new documents that none of my experiments had touched, and the numbers held |
| Is it mixing, or just a nudge? | Mixing. On tokens where Qwen disagrees with Nemotron and is wrong, Nemotron takes on Qwen's wrong answer 6.9% of the time, against 1.9% with a wrong donor |
| Can knowledge cross that neither model can use alone? | Yes. About 21% correct against 3.85% chance, across 5 separate versions of the task. Mixing the two models' outputs stays near chance |
| Is it really the experts carrying it? | Yes. In a separate, harder version of the test where only 4 experts hold the knowledge, switching those 4 off drops transfer to chance (11.5% down to 1.6%; chance is 3.85%). Switching off 4 other busy ones leaves transfer intact |
| Does it work on another pair? | One way. Qwen1.5-MoE to OLMoE repeats the pattern; the reverse comes out null |
| Does it beat mixing the two models' outputs on ordinary text? | No. A small learned mix of the two outputs still does better on perplexity, though this experiment is about proving internal sharing works, not beating an ensemble |
| Can I call one model's experts without running that model at all? | Not yet |


A few of these in more detail.

The translator doesn't need to be big. A 29 thousand parameter translator does as well as one 40 times its size. But it can't be nothing either. A plain per-layer gate with a couple of hundred parameters gets no gain at all.

The knowledge test is the one I think matters most. Qwen memorises one half of a made-up fact (private codenames), Nemotron memorises the other half (a private random lookup table), and the question needs both halves. Neither model can answer alone, and because the table is random, no amount of mixing their outputs can either. The models still read the input question, but no text is ever relayed between them; the translator only receives activations, and never sees the lookup table. It gets about 21% right where chance is under 4%. For the expert-only version of the same test, Qwen's half is stored strictly inside 4 of the 128 experts in one layer with no residual adapters (lower accuracy, about 11.5%, still roughly 3x chance), which is what makes the switch-off test possible. I repeated that on Qwen1.5-MoE and OLMoE and it held (about 8.9%).

The translator looks almost entirely at one place. Given every depth of Qwen to read from, it puts over 90% of its attention on the layers just before Qwen starts turning its thoughts into words. My read is that the early layers of both models already know the same early things, so there's nothing new to pass across. What's new is what the other model is about to say.

Running both directions at once works, and they don't get in each other's way. When I forced a switchboard to choose one direction at a time, it starved the weaker direction and came out worse than leaving both always on. A single shared translator mediating both 30B models inside one forward pass also stays stable and passes partner-specific signal both ways (one seed so far, tying the uncoupled version).

There is also a live chat where both 30B models run together and you can watch which experts fire and what crosses between them.

Caveat: the gains on ordinary text are small. 0.02 bits per token is under 1% of what the model already scores, and a small learned mix of the two models' outputs still does better on that measure. I'm fine with that, because the aim was to prove the experts can share, not to beat a benchmark. But nobody should read this as "two models glued together are better than one".

Things that didn't work, or that I can't call yet:

- Calling one model's experts with that model's backbone removed. On the toys, random experts did *better* than the real ones, which means the receiver was just using them as random features. On the 30B pair the training didn't work at all, so that one is inconclusive.
- Training the translator with reinforcement learning on maths problems. It never improved on where it started. Inconclusive, not a no.
- Chaining three hops (Qwen to Nemotron and back to Qwen). Two hops work at about 17% (against 0.7% chance). On the third hop, the routed-only runs fall back to near chance (confidence intervals still cross chance).
- The "conductor" that was meant to learn its own schedule for which model goes when. The pattern it produced looked learned, but an untrained one produces the same pattern most of the time, so I'm not claiming it.
- Several of the newer experiments are one seed only. They're marked as such in the results doc.

## Related work

The closest recent work on the activation side is [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau and Ré, Hazy Research / Stanford, 25 November 2026). Across 12 base LLMs from 8 families (1.5B–27B), they fit a closed-form orthogonal Procrustes rotation plus one global scale on under 5,000 shared facts and swap a single donor hidden state (the subject "key") into a frozen recipient. That single-vector swap hits 41% median factual transfer accuracy (retaining 73% of the 55% self-swap ceiling, controls ≤ 2.2%), chains across three models (`A → B → C`) at 99% of direct accuracy, keeps 74% in 256 principal components, and unlocks 18% of "dark memories" (facts stored in the recipient's weights that it fails to recall on its own). Like BLaMMoE, they also find that geometric similarity (mKNN) picks the wrong layers for functional transfer, and in BLaMMoE's own 30B knowledge test a pure Procrustes rotation plus one scalar (`ResProcrustes_L47`) already reaches 9.43% (2.45× chance) on routed expert outputs alone before ridge or nonlinear translators lift it to ~17–21%. The main difference is that Plato's Key swaps a single dense residual-stream key to trigger facts already in the recipient's weights, whereas BLaMMoE streams routed-only expert outputs continuously across mismatched tokenizers and tests facts the recipient does not have in its weights at all.

On the weight-space side, two recent works go after the same broader problem from the opposite direction:

- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2 November 2026), where a frontier LLM reads a network's raw weights as text and writes new ones. One of their future directions is the problem BLaMMoE goes after:

  > True architectural and model merging: Today, merging models relies on averaging weights, which only works for models with identical architectures. An LLM that understands the weight space could instead graft a circuit, such as a reasoning module, from one model into a completely different one, without retraining.

  They also found that "editing weights could remove an obstacle that hid an ability, but it could not add an ability the model lacked". That's the gap the knowledge test above is aimed at.
- [Theta: A Foundation Model of Neural Networks](https://weightspacelabs.ai/theta/) (Knyazev et al., Weight Space Labs & University of St. Gallen, 8 December 2026), which tackles Weight-Space Programming's text-token bottleneck by treating weights directly as a data modality. Theta is a 3B transformer variational autoencoder pretrained on 170B weight tokens (256-weight neuron slices with name/shape positional embeddings) from 50,000 curated Hugging Face models. It embeds arbitrary networks into a smooth, differentiable latent space (94% same-domain nearest neighbour), compresses 2× and reconstructs unseen models (ImageNet ResNet-50 reaching 67.4% top-1 after 10 latent refinement steps), and trains small networks via gradient descent in latent space in 2.8× fewer steps than Adam on raw weights.

BLaMMoE comes at this from the live-activation side instead of touching weights:

| | Plato's Key | Weight-space programming | Theta | BLaMMoE |
|---|---|---|---|---|
| What gets read | One dense hidden state (subject key) | Raw weights, as text | Raw weights, as 256-weight tokens | Routed expert activations, live, a token at a time |
| Who reads / maps | Closed-form Procrustes rotation + 1 scale | A frontier LLM, prompted | A 3B transformer cVAE on weights | A small latent translator, trained |
| The models | Two frozen, single-token swap | One, edited | Many embedded; one reconstructed/refined | Two frozen MoEs, run together |
| How a skill moves | Swap a key to recall stored facts / dark memories | Graft it in (future work) | Latent-space edit / optimization | Each model draws on the other's experts as they run |

Earlier prior art (Mixture of Thoughts, Symphony-MoE, GraphMoE, vec2vec, model stitching like [Bansal et al., 2021](https://arxiv.org/abs/2106.07682), and others) and sceptical review checks from Reddit — swapping in an untrained random translator at matched scale to make sure gates/routers aren't just ignoring foreign experts, and logging how often a router actually picks the other model's experts after training — are in [`docs/idea-and-prior-art.md`](docs/idea-and-prior-art.md). Mixture of Thoughts is the closest at whole-model level, and Symphony-MoE is the closest at expert level. Mixture of Thoughts shares whole hidden states between models; BLaMMoE shares only what the routed experts put out.

## Try it

The tests, the leak audits and a mock version of the chat all run on CPU. The real 30B runs need two 65 GB GPUs, or one with `--allow-same-gpu`.

```bash
# Environment setup (Python 3.11+)
uv venv .venv && uv pip install --python .venv -e ".[dev]"

# CPU tests
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python -m pytest -q

# Chat UI with no models loaded (fake full-size expert activity, to see the visualiser)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python scripts/nemoqwen_chat.py --mock --direction bi

# Live two-way chat, Qwen3 on GPU 0 and Nemotron on GPU 1 (needs trained checkpoints in results/)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HOME=/path/to/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \
  scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction bi --arm L_geom --arm-qn M_geom \
  --gpu-q 0 --gpu-n 1 --port 8765
```

The commands for every experiment, and the other chat modes, are at the end of [`docs/results-30b.md`](docs/results-30b.md).

## Where things are

```
blammoe/     the package: model loading, alignment, metrics, translators, the 30B pilot, chat, toys
configs/     one YAML per experiment
scripts/     training, evaluation and chat scripts
tests/       CPU test suite
docs/        results, write-ups and design docs
papers/      source papers, local only (see below)
data/  results/    not in the repo: activations, checkpoints, outputs
```

- [`docs/results-30b.md`](docs/results-30b.md) - the 30B results in full, with a scorecard of the original spec against what actually happened. Start here.
- [`docs/HANDOFF.md`](docs/HANDOFF.md) - the full log, written for whoever picks this up next, human or agent.
- [`docs/audit-2026-12-04.md`](docs/audit-2026-12-04.md) - the 13-reviewer audit.
- [`blammoe-spec-and-bibliography-v4.md`](blammoe-spec-and-bibliography-v4.md), [`verification_report.md`](verification_report.md), [`docs/papers-index.md`](docs/papers-index.md) - the experimental spec, bibliography check, and which paper backs which task.
- [`docs/architecture.md`](docs/architecture.md), [`docs/glossary.md`](docs/glossary.md), [`docs/model-selection.md`](docs/model-selection.md), [`docs/workplan.md`](docs/workplan.md) - design, the spec's jargon mapped to code, model choices, work breakdown.

The toy write-ups, in the order they happened:

- [One-way transfer](docs/toy-poc-results.md) between two different toy MoEs
- [Two-way fusion](docs/toy-fusion-results.md), and the withdrawn tokenizer-leak result
- [Seed sweep](docs/toy-sweep-results.md), and which experts carry it
- [Complementary models](docs/toy-complement-results.md), one code-heavy and one prose-heavy
- The allow/force dial, [part 1](docs/toy-dial-results.md) and [part 2](docs/toy-dial2-results.md)
- ["Different, not better"](docs/toy-different-results.md)
- [Character-level pair](docs/toy-char-pair-results.md), its [controls](docs/toy-char-ctrl-results.md) and [channel](docs/toy-char-channel-results.md), and an [outside review](docs/review-2026-10-31.md)
- Opening the gates, parts [1](docs/toy-char-gate-results.md), [2](docs/toy-char-gate2-results.md), [3](docs/toy-char-gate3-results.md) and [4](docs/toy-char-gate4-results.md)

`papers/` holds markdown copies of the 30 arXiv papers and 3 GitHub repos behind the spec. It isn't in the repo, because most of them don't allow redistribution. `scripts/download_papers.py` fetches them again. The toy models use those papers as their prose text, so a re-fetch that converts a PDF slightly differently gives slightly different text, and toy numbers won't match the write-ups exactly.

## Contributing

If you find this interesting I would love sceptical review more than anything. Tell me where a control is missing or where a result could be something other than what I think it is. Prior art I've missed is just as welcome. And if you have a pair of MoE models I haven't tried and the hardware to run them, I'd like to know whether it holds there too.

## Licence and contact

MIT, see [`LICENSE`](LICENSE). This covers the code and docs in this repo, not the third-party papers.

Contact: GitHub issues on this repository.
