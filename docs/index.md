---
title: "Does a one-layer transformer trained on modular exponentiation learn Fermat’s Little Theorem and the Chinese Remainder Theorem?"
layout: default
---

<script>
  window.MathJax = { tex: { inlineMath: [['\\(', '\\)']], displayMath: [['$$', '$$']] } };
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>

# Does a one-layer transformer trained on modular exponentiation learn Fermat’s Little Theorem and the Chinese Remainder Theorem?

*Martin Thuriaux, December 2026*

## Introduction

We trained small transformers to compute aᵏ mod p, the remainder of aᵏ divided by a prime p, with the exponent k written as four decimal digits: the exponent 2026 is fed in as the tokens 2, 0, 2 and 6. We then attempted to reverse-engineer the trained models to find out how they answer these tasks.

Small transformers trained on modular arithmetic are among the few neural networks whose algorithms have been worked out in full. A one-layer transformer trained on a + b mod p represents each number by sines and cosines and adds angles ([Nanda et al. 2023](https://arxiv.org/abs/2301.05217)). One trained on a·b mod p places each number on a clock on which multiplying becomes adding positions ([Nguyen 2026a](https://arxiv.org/abs/2606.17399)). In these tasks, each input token stands directly for one of the values the model computes with, so the model can learn what each token does. The same holds for aᵇ mod p when the exponent b is a single token from 1 to p − 1 ([Nguyen 2026b](https://arxiv.org/abs/2612.14046)).

The change in our experiment is that the model now sees ten thousand exponents, from 0 to 9999, as strings of four digits. For example, 3²⁰²⁶ mod 7 is represented through the tokens “3” “2” “0” “2” “6” “=”. The prime p is not one of the tokens, since we train a separate model for each prime.

Fermat’s little theorem states that, for a prime p and any base a from 1 to p − 1,

$$
a^{p-1} \equiv 1 \pmod p,
$$

where x ≡ y (mod p) means that x and y leave the same remainder when divided by p. So aᵏ mod p depends on k only through k mod (p − 1), the remainder (or residue) of k divided by p − 1. At p = 7, for example, 2026 mod 6 = 4, so 3²⁰²⁶ ≡ 3⁴ = 81 ≡ 4 (mod 7). This means that if the model is right on exponents it hasn’t seen yet, it must work out at least k mod (p − 1) from the digits.

Digits also make some residues easier to read than others. k mod 2 depends only on the last digit, while k mod 3 equals the sum of the digits mod 3, so it depends on all four. We asked three questions: does the model use only k mod (p − 1), how does it store it, and do the digits show in when and where each part of it is computed?

**Key findings:** *Note that these refer to a clock defined in the next section: the nonzero residues mod p placed around a circle of p − 1 positions, such that the answer to aᵏ sits at position c = pos(a)·k mod (p − 1), where pos(a) is the position of a.*

1. **The model uses only k mod (p − 1).** Everything the answer needs passes through a few directions in the model’s activations, that is, a few fixed vectors onto which its internal vectors are projected. Keeping only the values along these directions, and taking the rest from another problem, leaves 99–100% of answers right.
2. **It splits k mod (p − 1) into small clocks, which hold residues of the answer’s position.** At p = 7, it holds c mod 2 and c mod 3 in separate directions, and each is a residue of the position c. This is in accordance with the Chinese Remainder Theorem.
3. **The small clocks which depend on fewer digits are learned first.** The bases that need only the last one or two digits (ie mod 2, mod 4 and mod 5) reach 99% accuracy by steps 60–200, and those that need c mod 3, which depends on all four digits, by steps 260–3,300.
4. **The attention layer reads the last digits and the MLP layer computes k mod 3.** Attention, the part of the layer that moves information between tokens, already gathers everything that the small clocks set by the last digits need. The mod-3 small clock, which needs all four digits, only appears after the MLP, the layer of neurons that follows.
5. **The readout adds one vote per small clock.** The readout is the very last step of the model, where the neurons are turned into one score for each possible answer, and the model answers with the highest score. Rather than first combining its small clocks into a single position, the model lets each small clock give a vote to every answer that agrees with it. At p = 7, for example, the mod-2 small clock votes for all the answers at even positions. The right answer is the only one that gets a vote from every small clock, so it ends up with the highest score.

**Why this is a post.** I had planned to write these results up as a paper. But last week, [Nguyen (2026b)](https://arxiv.org/abs/2612.14046) posted a preprint that finds the split into small clocks (finding 2) and the readout that adds one vote per clock (finding 5), in models where the exponent is a single token. Since that mechanism is now public, I am sharing the results here instead, including the parts that come from writing the exponent in digits (findings 1, 3 and 4).

## Setup and the clock

For a prime p, the input is six tokens: the base a (from 1 to p − 1), the four digits of the exponent k (from 0 to 9999), and an equals token. The model outputs aᵏ mod p. We train on 30% of the exponents, each with every base possible, and test on the other 70%.

The model is one transformer layer without LayerNorm, in the setting of [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217): attention with four heads, followed by an MLP of 512 ReLU neurons, with vectors of width 128 in between. For the rest of the post, we call the vector at the equals token after attention the **MLP input**, and the 512 ReLU outputs the **neurons**. We trained three seeds at each of p = 7, 11, 13, 17 and 31. Every model answers more than 99.9% of unseen problems correctly, except at p = 17, where the models reach 82–87% (see section 3).

**The clock.** For every prime p there is a primitive root g: a number whose powers g⁰, g¹, …, g^(p−2) run through every nonzero residue mod p exactly once. At p = 7, g = 3, since 3⁰, …, 3⁵ ≡ 1, 3, 2, 6, 4, 5 (mod 7). Placing the residues on a circle in this order gives a clock with p − 1 positions.

We write pos(a) for the position of a on the clock (its discrete logarithm), so that a ≡ g^pos(a). Multiplying by a moves every residue pos(a) steps around the clock, and every base moves on the same clock (Figure 1).

![One clock for every base at p = 7: the moves of bases 3, 6 and 2](figures/figure1_moves.png)

*Figure 1. One clock for every base, at p = 7. Base 3 moves one step at a time, base 6 three steps (6 ≡ 3³) and base 2 two steps (2 ≡ 3²).*

In this case, computing aᵏ starts at 1 (position 0) and then we make k moves, so the final answer sits at position

$$
c = \mathrm{pos}(a)\, k \bmod (p-1).
$$

For 3²⁰²⁶ at p = 7, pos(3) = 1, so c = 2026 mod 6 = 4. Position 4 holds 4, so 3²⁰²⁶ ≡ 4 (mod 7).

**Small clocks.** By the Chinese remainder theorem (CRT), a position mod p − 1 is fixed by its residues modulo the prime-power factors of p − 1. At p = 7 these are c mod 2 and c mod 3, at p = 31, c mod 2, 3 and 5. We call each of these residues a small clock (Figure 2).

![The clock and its two small clocks at p = 7](figures/figure2_small_clocks.png)

*Figure 2. The clock and its two small clocks at p = 7. (a) c mod 2 says which triangle a residue is on. (b) c mod 3 says which diameter it is on. (c) Each pair of residues c mod 2 and c mod 3 corresponds to a single position on the clock. The thick outline marks 3²⁰²⁶ ≡ 4, at position 4.*

At p = 7, base 6 moves three steps at a time, so it only switches between the two triangles of Figure 2a: its c mod 2 changes, but its c mod 3 is always 0. Bases 2 and 4 move two or four steps, so they stay on one triangle: their c mod 2 is always 0, and only c mod 3 changes. Bases 3 and 5 visit every position and need both, and base 1 never moves. We can therefore say that base 6 ignores the mod-3 small clock, and that bases 2 and 4 ignore the mod-2 small clock.

## 1. The model uses only k mod (p − 1)

A few directions in the model’s activations carry everything the answer needs, and they hold k mod (p − 1).

We found the small clocks’ directions with distributed alignment search (DAS; [Geiger et al.](https://arxiv.org/abs/2303.02536)). A direction is a fixed vector in the space of activations, and a problem’s value along it is the projection of its activations onto that vector. DAS learns a few directions such that copying the values along them from one problem into another changes the answer as a chosen variable would. A small clock with m values takes m − 1 directions: 3 in all at p = 7 (1 + 2), and 7 at p = 31 (1 + 2 + 4).

For each test problem, we kept its values along these directions, at the MLP input and at the neurons, and took everything else from a problem with another base. The model still gave the test problem’s answer on 99–100% of unseen problems at p = 7, 11, 13 and 31, and on at least 98% for every base. To check that this is not something that any few directions would do, we repeated the test while keeping the same number of randomly chosen directions instead of the ones found by DAS. In this case, the model gave the test problem’s answer on only 6–22% of problems, so the answer really is carried by the directions that DAS found.

Linear probes agree with this result. A linear probe is a linear classifier trained to read a quantity from the activations. If it reads the quantity well above chance on unseen exponents, we can say that the activations hold information about this quantity. We probed the neurons of the aᵏ mod 7 model for k mod 6, which its answer depends on, and for k mod 7, which it does not. As a control, we trained the same architecture, with the same inputs, on a·k mod 7, whose answer depends on k mod 7 instead of k mod 6 (Table 1).

| Model | Probe for k mod 6 | Probe for k mod 7 |
| --- | --- | --- |
| aᵏ mod 7 | 79–84% | 14% |
| a·k mod 7 (control) | 19–23% | 75–77% |
| Chance | 17% | 14% |

*Table 1. Accuracy of linear probes on the neurons, on unseen exponents; range over three seeds.*

Here, the accuracy of a probe is the share of unseen problems on which it reads the right residue, for example the right value of k mod 6. A probe that simply guessed would be right on one problem in six for k mod 6, and on one in seven for k mod 7, which is the chance level in the last row. It is therefore normal for a probe to sit at chance when the model has no use for the residue, as for k mod 7 in the aᵏ mod 7 model. On the other hand, we do not necessarily expect 100% for the residue that the model does use, because not every base needs all of it: base 1 gives 1 whatever k is, and bases 2 and 4 never need k mod 2, since they stay on one triangle. The model therefore has no reason to keep all of k mod 6 for every base.

Each model holds the residue that its own answer needs, and the other one at or near chance. Only k mod 2, which the last digit gives directly, is readable in both models (80–85% and 68–79%). Since the two models see the same digits, each holds what its task needs, not whatever the input happens to show.

Thus, from these two tests, we can deduce that the model holds k mod (p − 1), and that this is enough for it to calculate aᵏ mod p.

## 2. The model stores each small clock separately

As we explained in the setup, the model stores k mod (p − 1) as separate small clocks, c mod 2 and c mod 3 at p = 7. Note that each small clock holds a residue of the answer’s position c, and not of the exponent k. For example, the mod-2 small clock tells the model whether the answer sits at an even or an odd position on the clock, that is, on which triangle of Figure 2a it lies, and not whether k itself is even or odd. We call this the clock rule. For base 3 the two carry the same information, since base 3 moves one step at a time and c = k mod 6. For the other bases they do not: base 2, for example, always lands on an even position, so its c mod 2 is 0 whether k is even or odd.

The main test copies one small clock from another problem with the same base, along the directions that DAS found for that clock. If the small clocks are stored apart, the answer should change exactly as if only that residue had changed. Figure 3 shows the two possible swaps for 3²⁰²⁶ at p = 7, with 3⁵ as the donor. The test problem is at position 4, with c mod 2 = 0 and c mod 3 = 1; the donor is at position 5, with c mod 2 = 1 and c mod 3 = 2. Copying the donor’s c mod 2 gives the residues 1 and 1, which only position 1 has, so the model should answer 3. Copying its c mod 3 gives 0 and 2, which only position 2 has, so it should answer 2.

![Copying c mod 2 or c mod 3 from 3 to the fifth into 3 to the 2026th at p = 7](figures/figure3_same_base_swap.png)

*Figure 3. Copying one small clock between two problems with the same base, at p = 7. (a) The test problem 3²⁰²⁶ ≡ 4 is on the triangle 1, 2, 4 (c mod 2 = 0) and on the diameter 3, 4 (c mod 3 = 1). (b) The donor 3⁵ ≡ 5 is on the triangle 3, 6, 5 and on the diameter 2, 5. (c) The donor’s triangle and the test problem’s diameter meet only at 3. (d) The test problem’s triangle and the donor’s diameter meet only at 2.*

The model gives the predicted answer on 100% of unseen pairs, for every small clock and every seed at p = 7, 11, 13 and 31. Each small clock therefore sits in its own directions and can be changed without the others.

Erasing a small clock, by giving each problem the values of a random problem with the same base along its directions, brings the bases that need it down to chance and leaves the bases that ignore it at 100%.

These swaps use donors with the same base, so they cannot tell a residue of c apart from a residue of k. Problems with different bases can. Take k = 4 at p = 7: base 3 moves one step at a time and ends at position 4 (3⁴ ≡ 4), while base 2 moves two steps at a time, 8 steps in all, which is one full turn of the clock plus 2, so it ends at position 2 (2⁴ = 16 ≡ 2). Both problems have the same exponent, and so the same k mod 3 = 1, but their answers sit at positions with different residues mod 3: 4 mod 3 = 1, but 2 mod 3 = 2. If the small clocks held residues of k, copying the mod-3 small clock of 2⁴ into 3⁴ would change nothing. Under the clock rule, it moves the answer of 3⁴ to the position with c mod 2 = 0 and c mod 3 = 2, which is position 2, so the model should answer 2.

We ran this test on 30,000 pairs of problems with different bases, reusing the directions learned on pairs with the same base, so that DAS never saw a pair with different bases. The model gives the clock rule’s answer on 97–100% of pairs for the small clocks set by the last one or two digits (c mod 2, 4 and 5). This also shows that all the bases share one code: the same values along a small clock’s directions stand for the same residue of c, whatever the base. The lower values all come from c mod 3, which gives the clock rule’s answer on 73–97% of pairs, the lowest being one seed at p = 7. We suspect this is because c mod 3 is the small clock computed last, in the MLP and from all four digits (section 4), so its code is not quite the same for every base, and directions learned on pairs with the same base carry over less well to pairs with different bases.

[Nguyen (2026b)](https://arxiv.org/abs/2612.14046) finds the same split in models with a one-token exponent, where each neuron serves one small clock and each small clock holds a residue of the answer’s discrete logarithm, that is, the clock rule.

## 3. Clocks set by fewer digits are learned first

We claim that small clocks that depend on fewer digits of k are learned first. For example, if k = 2026, then k mod 2 depends only on the last digit (6 mod 2 = 0), k mod 4 depends on the last two digits, and k mod 3 is the digit sum mod 3, so it depends on all four ((2 + 0 + 2 + 6) mod 3 = 1).

On every seed at every prime, the bases that need only the last one or two digits reach 99% accuracy on unseen exponents at steps 60–200. The bases that need k mod 3 get there at steps 260–3,300. At p = 31, overall accuracy sits on a plateau at 0.55, close to the 0.56 expected from a model that has every small clock except k mod 3: such a model answers the 10 bases that do not need k mod 3, and has a one-in-three chance on the other 20 (Figure 4a).

At p = 17, the clock has 16 positions, and since 16 = 2⁴ is a power of a single prime, the CRT gives no split: there is only one small clock, the position c mod 16 itself. The digits still matter though, because some bases come back to 1 sooner than others and only need part of k. Base 16 comes back to 1 after two moves, so it only needs k mod 2, which the last digit decides. Bases 4 and 13 come back after four moves and need k mod 4, which the last two digits decide, since 100 is a multiple of 4. Bases 2, 8, 9 and 15 come back after eight moves and need k mod 8, which the last three digits decide, since 1,000 is a multiple of 8. The remaining eight bases visit every position and need all of k mod 16, which depends on all four digits. The first three groups reach 99% accuracy at steps 100, 200 and 1,450–2,950 across seeds (Figure 4b shows seed 0), while the bases that need all four digits had not all reached it by the end of training.

[Charton (2024)](https://arxiv.org/abs/2308.15594) found a similar order in transformers trained to compute the greatest common divisor (GCD) of two integers written in some base B. Whether a number is divisible by a divisor of the base can be read from its last digits (in base 10, divisibility by 2, 5 or 10 only depends on the last digit), and the models learn the GCDs made of these divisors early in training. Other small primes, such as 3 in base 1000, are only learned much later, one at a time, after long periods in which the loss barely moves. This is close to what we see here: k mod 2, 4 and 5 can be read from the last digits and are learned first, while k mod 3 needs all four digits and is learned last, after a plateau.

![Learning order at p = 31 and p = 17](figures/figure4_learning_order.png)

*Figure 4. Small clocks that depend on fewer digits are learned first (seed 0). (a) At p = 31, the share of the bases in each group that have reached 99% accuracy, by training step; the shaded area is the plateau. (b) At p = 17, each residue of k that some bases need, the digits of k it depends on (shaded dark), the bases that need it, and the first training step at which these bases reach 99% accuracy.*

## 4. Attention reads the last digits and the MLP computes k mod 3

Before the MLP, attention has already gathered what the small clocks set by the last digits need, while k mod 3 appears only after the MLP.

We repeated the swap across bases from section 2 at two sites: the MLP input and the neurons (Figure 5). We claim that since only attention comes before the MLP input, a swap that works there means attention has already placed everything the clock needs in its m − 1 directions. If the swap works only at the neurons, the MLP computes the clock.

![The model at the equals token and the two swap sites](figures/figure5_two_sites.png)

*Figure 5. Swapping a small clock at two sites. The skip connection sends the MLP input straight to the readout.*

The swaps of the small clocks set by the last one or two digits (c mod 2, 4 and 5) work at the MLP input on every seed at p = 7, 11, 13 and 31, with a single exception (c mod 5 at p = 31, seed 2, which only works at the neurons). Here we say that a swap works when it gives the clock rule’s answer on at least 95% of pairs. The swap of c mod 3, on the other hand, only works at the neurons: at the MLP input it gives the clock rule’s answer on only 41–79% of pairs, against 100% at the neurons. In other words, the residues that the last digits decide are already available before the MLP, while c mod 3, which needs all four digits, is only formed in the MLP.

For the small clocks set by the last digits, we also tried to find out whether attention already forms c mod m itself, or only puts the base’s residue and the exponent’s residue side by side for the MLP to multiply. The answer seems to vary between primes and seeds, so we leave it for the full write-up.

## 5. The readout adds one vote per small clock

So far, we have seen that the model holds the answer’s position as separate small clocks: c mod 2 and c mod 3 at p = 7. The model still has to turn these into one answer, and this happens in the readout. The readout is the very last step of the model: a fixed linear map that takes the neurons (and the MLP input, through the skip connection of Figure 5) and gives each possible answer a score. The model then answers with the highest score.

There are two ways the readout could use the small clocks. The first is to combine them into the position c before answering. This needs neurons that depend on both small clocks at once, such as a neuron that only fires when c mod 2 = 1 and c mod 3 = 1, that is, at position 1, and that raises the score of the answer sitting there. The second way is to never combine them. In this case, each small clock raises the score of every answer that agrees with it, and the readout simply adds these raises up. We call each of these raises a vote. Since only the right answer agrees with every small clock, it is the only answer that gets a vote from all of them.

Figure 6 shows the second way for 3²⁰²⁶ at p = 7, whose answer sits at position 4, so that c mod 2 = 0 and c mod 3 = 1. The mod-2 small clock votes for the three answers at even positions (1, 2 and 4, the triangle of Figure 2a), and the mod-3 small clock votes for the two answers at positions 1 and 4 (3 and 4, one of the diameters of Figure 2b). Once the votes are added up, 4 is the only answer with two votes, so the model answers 4. In other words, the readout finds the place where the triangle and the diameter meet, simply by adding votes.

![How the votes of the two small clocks pick the answer to 3 to the 2026th at p = 7](figures/figure6_votes.png)

*Figure 6. How votes give the answer to 3²⁰²⁶ at p = 7, which sits at position 4 (grey numbers: positions). (a) Since c mod 2 = 0, the mod-2 small clock gives one vote to each answer at an even position. (b) Since c mod 3 = 1, the mod-3 small clock gives one vote to each answer at position 1 or 4. (c) Once the votes are added up, only 4 has a vote from both small clocks. The votes are drawn as equal to 1 for illustration.*

We claim that the model uses the second way. If this is the case, two things must be true. First, no neuron should mix two small clocks, since mixing neurons are exactly what the first way needs. Second, when a single small clock changes, the scores should change in the simple pattern that votes predict, which we describe below. We test both, and then check that the votes alone are enough to give the model’s answers.

**No neuron mixes two small clocks.** For each neuron, we averaged its activation over the unseen problems whose answer sits at each position c, which gives the neuron’s curve. A neuron that only reads c mod 2 has a curve that repeats every 2 positions, one that only reads c mod 3 has a curve that repeats every 3 positions, and one that mixes the two, like a neuron that only fires at position 1, does neither (Figure 7a). We therefore fitted each curve with a sum of curves that each depend on a single small clock. The part that this sum misses is the part that mixes small clocks, and in our models it holds only 0.1–2.4% of the neurons’ variation, against 40–76% for random curves (Figure 7b).

![Three kinds of neuron, and the share of the neurons' variation that mixes small clocks in our models, in random curves and in a one-token a·b mod 61 model](figures/figure7_mixing_test.png)

*Figure 7. Testing whether neurons mix the small clocks. (a) Three kinds of neuron at p = 7 (illustrations): each curve is the neuron’s average activation at each position of the answer. (b) Share of the neurons’ variation that mixes small clocks, in our models (range over three seeds) and in random curves. A one-token model of a·b mod 61, which does not split its clock, shows what the test gives when a model does mix (range over four seeds).*

**Changing one small clock moves its votes.** If we change the mod-3 small clock of 3²⁰²⁶ from 1 to 2, by moving the neurons along that clock’s directions, its votes should move from the answers at positions 1 and 4 (3 and 4) to those at positions 2 and 5 (2 and 5), and answers 1 and 6 should not change (Figure 8a). In other words, the change in each answer’s score should only depend on its residue, ie its position mod 3. Since everything after the neurons is linear, we computed this change exactly from the weights for every small clock, and found that the answers’ residues explain 95–100% of it on every seed (85% in one case, c mod 5 at p = 31), against about 40% by chance for the mod-3 small clock at p = 7 (Figure 8b).

**The scores are a sum of votes.** Together, these two results suggest that each answer’s score is a fixed amount plus one vote from each small clock. To check this, we found the votes that best match the model’s scores, threw the rest of the model away, and answered each unseen problem with the answer that gets the most votes: this is right on 100% of problems, on every seed (Figure 8c). If we first shuffle the answers’ positions on the clock, so that their residues no longer match where they really sit, the same fit is right on only 58% of problems at p = 7 and 23% at p = 31, so the votes only work when they follow the real small clocks.

![The change in scores that votes predict, the share of the score change that the answers' residues explain, and how often the votes alone give the right answer against shuffled positions](figures/figure8_votes_tests.png)

*Figure 8. Testing the votes. (a) What votes predict when the mod-3 small clock of 3²⁰²⁶ changes from 1 to 2 (an illustration, with votes of 1). (b) Share of the change in the scores that the answers’ residues explain, for the small clock with the lowest share on each seed (range over seeds), against chance. (c) Share of unseen problems that the votes alone answer correctly, against the same fit with the answers’ positions shuffled (mean over seeds).*

Nguyen (2026b) reports the same readout, which adds one contribution per small clock, in one-token models of exponentiation.

## What is new, and what is not

- **New, as far as we know:** findings 1, 3 and 4, the parts that come from writing the exponent in digits. [Africa et al. (2025)](https://arxiv.org/abs/2506.23679) trained transformers on aᵇ mod c with digit inputs, but did not study how the exponent is reduced.
- **Concurrent:** [Nguyen (2026b)](https://arxiv.org/abs/2612.14046), posted to arXiv on 10 December 2026, studies small transformers trained on aᵇ mod p with the exponent b given as a single token. It finds that the model works with the answer’s position on the clock, pos(a)·b, splits this position into residues following the CRT, computes each residue in its own group of neurons, and reads out the answer by adding one contribution per residue. These are our findings 2 and 5, which we confirm with the exponent written in digits and with a different causal method (DAS).
- **Precedent for finding 3:** [Charton (2024)](https://arxiv.org/abs/2308.15594), from the model’s inputs and outputs only.

## Limitations

The study is quite small, as I only had access to Google Colab’s free GPU: one transformer layer, primes from 7 to 31, and three seeds per prime. Larger primes or deeper models may work differently.

DAS depends on its random starting point. On one rerun, a swap that had worked on 100% of pairs reached only 81%, so a single failed search does not show that a variable is absent.

We did not study individual attention heads, and we did not explicitly test whether the MLP computes k mod 3 as a digit sum.

## Code and full write-up

I wanted to share these results quickly, so the full write-up, with every test, control and seed, is not finished yet; I will link it here when it is. To get the code and trained runs that reproduce the results, email me at <martin.thuriaux@gmail.com>.

Comments and corrections are more than welcome.

**References**

- [Nanda et al. (2023)](https://arxiv.org/abs/2301.05217). Progress measures for grokking via mechanistic interpretability.
- [Nguyen (2026a)](https://arxiv.org/abs/2606.17399). The discrete-log clock: how a transformer learns modular multiplication.
- [Nguyen (2026b)](https://arxiv.org/abs/2612.14046). The factorization was the circuit: Chinese remainder theorem in transformers.
- [Geiger et al. (2024)](https://arxiv.org/abs/2303.02536). Finding alignments between interpretable causal variables and distributed neural representations.
- [Charton (2024)](https://arxiv.org/abs/2308.15594). Learning the greatest common divisor: explaining transformer predictions.
- [Africa et al. (2025)](https://arxiv.org/abs/2506.23679). Learning modular exponentiation with transformers.
