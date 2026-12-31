# Cluster A: the EML operator, single-operator bases, function-set choice, numerical protection

Search date: 2026-12-31. Every entry below was opened with WebFetch unless it is marked otherwise. Some fetches returned the fetch service's stored copies, with retrieval dates from 2026-05 to 2026-12.

---

## A1. The original EML paper
**Odrzywołek, A. (2026). "All elementary functions from a single operator"** (the arXiv HTML/PDF of v2 uses this title; alphaXiv/Wikipedia call it "...from a single binary operator"). arXiv:2603.21852 [cs.SC, cs.LG]. Submitted 2026-03-24; v2 is dated 2026-04-07. Affiliation: Institute of Theoretical Physics, Jagiellonian University, Kraków. Code: https://github.com/VA00/SymbolicRegressionPackage (Zenodo 10.5281/zenodo.19183008).
- URLs: https://arxiv.org/abs/2603.21852 , https://arxiv.org/html/2603.21852v2 , https://arxiv.org/pdf/2603.21852 — opened: yes.
- Title note: one fetch of the abs page showed the title **"The Exp-Log Functions from a Single Binary Operator"**, while the HTML and PDF show "All elementary functions from a single operator". It may have been retitled in a later version to narrow the scope, which would fit the Smith critique (A4). This is *inference*. Check the current abs page before citing.
- What it does: it claims that eml(x,y)=exp(x)−ln(y), **together with the constant 1**, generates the 36-symbol "scientific calculator" repertoire: e, π, i, + − × /, powers, exp/ln, trig/hyperbolic functions and their inverses. The operator was found by ablation and bootstrapped exhaustive search. Verification is partly heuristic, with a proof sketch in the SI.
  - **Requires complex arithmetic** with the principal branch of ln: i and π need ln(−1). The paper uses ln 0 = −∞ and e^(−∞) = 0, and the branch cut on the negative real axis causes sign errors that need patches. The author conjectures that a purely real, continuous Sheffer-type operator is impossible, but this rests only on a failed search.
  - Sizes as RPN length K from the compiler: e=3, 0=7, ln x=7, x·y=41 (17 by direct search), x−y=83, i=131, π=193. Multiplication needs depth up to about 8.
  - The paper includes **gradient-based symbolic regression** (Sec. 4.3). "Master formula" EML trees with softmax-gated leaves (1, x, child) are trained with Adam and then snapped. Blind recovery succeeds in 100% of runs at depth 2, about 25% at depths 3–4, under 1% at depth 5, and 0 of 448 at depth 6.
  - Numerical problems it reports: exp overflow, NaNs in complex arithmetic, and library differences (Lean defines log 0 = 0, plain Python traps special floats).
  - It does not mention RL or control. The only related item is a citation of Deep Symbolic Regression (risk-seeking policy gradients).
- Relevance: **background and the main citation.** Its own data show that EML trees are deep and hard to search, which supports the thesis finding that EML ≤ classical. The thesis implements eml as exp(clamp(x)) − ln(|y|+eps), a *real, protected surrogate*. Per the paper, that surrogate loses the completeness guarantee (no i or π, so no exact sin/cos). Say this explicitly in the thesis.

## A2. Odrzywołek, A. (2026). "Diversity of EML-type operators." arXiv:2609.11210v1 (submitted 2026-09-10).
- URL: https://arxiv.org/pdf/2609.11210 — opened: yes.
- What it does: catalogues EML relatives (EDL = exp(x)/ln(y) with constant e, −EML, LDE, PLI, PLM) and ternary variants that need no distinguished constant. It corrects some misconceptions, for example that a "hash" operator is equivalent to EML. It notes that by Hardy's theorem a *real-valued* exp-log network cannot represent sin x exactly. It states that the goal of SR in an NN-like architecture is "still out of reach" and proposes a "Möbius layer" with a complex activation. It also lists follow-up uses: antiderivative discovery, reduced biological models, causal structure learning, and universal approximation.
- Relevance: **background, and it partly supports the thesis results.** The author of EML says EML-based SR is not yet practical, and the Hardy remark explains why a real-valued EML surrogate is weaker than its name suggests.

## A3. Stachowiak, T. "Algebraic structure behind Odrzywołek's EML operator." arXiv:2604.23893 (date not shown; cites 2603.21852).
- URL: https://arxiv.org/pdf/2604.23893 — opened: yes.
- What it does: generalises EML to S(x,y) = M(f(x), f⁻¹(y)), gives three axioms on M that amount to an abelian group, and rebuilds ln, exp, +, −, × from them. It explores cos/arccos, tanh/artanh and Weierstrass-℘ analogues. It criticises the original as brute-force search that relies on ±∞ arithmetic and branch-cut patches. It mentions an EML-node neural tree only as a motivation and runs no experiments.
- Relevance: background on the theory of single-operator bases. It offers a principled way to define other operators if the thesis wants alternatives to EML.

## A4. Smith, R. (2026-04-14, updated 04-15). "Not all elementary functions can be expressed with exp-minus-log." Blog *stylewarning's screed*.
- URL: https://www.stylewarning.com/posts/not-all-elementary/ — opened: yes.
- What it does: argues from Khovanskii's topological Galois theory that every EML term has a solvable monodromy group. A root of the generic quintic, with monodromy S5, is elementary in the classical (Liouville) sense but is not an EML term. So the theorem holds only for the paper's 36-symbol "calculator" definition.
- Relevance: background and a caveat. Avoid writing "EML generates *all* elementary functions" without that qualification.

## A5. Carney, M. (2026). "Inexpressibility in Exp-Minus-Log." arXiv:2605.01636v1 [math.LO], submitted 2026-05-02.
- URL: https://arxiv.org/html/2605.01636 — opened: yes (the first 100k characters were read).
- What it does: shows that the numbers EML can express equal Chow's EL numbers, so they are all computable, and that Chaitin's Ω is not EML-expressible. It discusses no SR or ML use.
- Relevance: background only, on theoretical limits of expressibility.

## A6. Acosta Rodríguez, R. A., Rosero García, J., Rojas-Villarreal, D. (2027). "One Operator to Compute Them All: A Formal Theory of the EML Calculus." *Algorithms* (MDPI) 20(1):1.
- URL: https://www.mdpi.com/1999-4893/20/1/1 — opened: yes (the first 100k characters were read). The DOI string the page gave, "10.3390/a0004592541", looks malformed. Verify it before citing.
- What it does: formalises "c-assisted B-complete" operators and proves that EML represents each basis primitive except on an exactly computed exceptional set. It shows univariate EML terms are locally exp-log, so they exclude erf, Ei and Γ. It counts EML trees with Catalan numbers. **Sec. 6.1 compares SR search spaces: sampled enumeration suggests that a standard, PySR-style operator set needs fewer candidates than EML on 11 of 13 targets.** It also reports that double precision is sensitive to branch cuts. It explicitly makes no claim that EML beats existing SR systems.
- Relevance: **supports the thesis finding** (classical ≥ EML), with a search-space argument that is independent of the thesis.

## A7. Kazakov, D. (2026). "Evolutionary minimalism: a comparative analysis of the EML (Exp-Minus-Log) operator versus heterogeneous operators in genetic programming." *Genetic Programming and Evolvable Machines* 27(2). DOI 10.1007/s10710-026-09551-y. Published 2026-11-20. Affiliation: Technical University of Varna. Code: https://github.com/swogger/EML-GP , Zenodo 10.5281/zenodo.20366631.
- URLs: https://link.springer.com/article/10.1007/s10710-026-09551-y (the fetch **failed**), so the details come from the indexing page https://globalresearchspace.com/space?star=W7165676589 — opened: yes (abstract and metadata only). Also a Hacker News submission, "One Mathematical Operator to Evolve Them All: EML Meets Genetic Programming", https://news.ycombinator.com/item?id=50783293 — opened, 1 point, no visible discussion.
- What it does: compares **GP over EML alone** with standard GP over {+,−,×,÷,exp,ln,sin} on 12 SR targets, in two regimes (crossover+mutation vs mutation only), over 12,960 runs. EML-GP recovers its native exp (K=3) and ln (K=7) but **fails on most other targets**. The failures are attributed to "phase-space brittleness" (single-node collapse) and to bloat. Semantic-similarity crossover does not fix them. Its conclusion: being able to express a function does not make it searchable by gradient-free methods. It mentions no RL, control or games.
- Relevance: **threatens novelty of the claim "EML vs classical basis in GP".** That comparison has now been published, on SR, with the same direction of result. It also **supports the thesis result** as an independent replication. The thesis should cite it and frame its own contribution as the *policy/control/game* setting and score-based search, not the basis comparison as such.

## A8. Gupta, C. "Why Architecture Choice Matters in Symbolic Regression" (v1). Later shown as "Architecture-Induced Recoverability Bias in Differentiable Symbolic Regression". arXiv:2604.23256. Georgia Tech.
- URL: https://arxiv.org/html/2604.23256v1 — opened: yes. The later title comes from a search result only.
- What it does: trains gradient-based EML trees (Adam, MSE) with three architectures that differ in where variables enter, over more than 12,700 runs. Which targets get recovered depends strongly on architecture (0% vs 100% on the same depth-3 target), and balanced trees were never recovered (0 of 3,776). Swapping in a sinh/arctan operator changes which shapes succeed. Its conclusion: the optimisation landscape, not expressivity, decides what is recovered.
- Relevance: background and support. It is another sign that EML's theoretical completeness does not turn into searchability.

## A9. Germany, J., Abdo, E., Bakarji, J. "EML Trees Are Universal Approximators." arXiv:2606.23179 (cs.LG, about 23 Jun 2026). American University of Beirut.
- URL: https://arxiv.org/pdf/2606.23179 — opened: yes.
- What it does: proves Sobolev-space (W^{k,∞}) approximation rates for EML trees on positive domains with a generalised, parameterised EML atom. Vanilla EML is not covered by the theorem. Its 1-D experiments use a softplus-stabilised log. Fitted trees **do not snap to symbolic form** (at most 7 of 42 parameters snap).
- Relevance: background. It justifies EML trees as approximators, but notes that approximation does not give interpretable formulas. Its softplus-stabilised log is close to the thesis's protected surrogate.

## A10. Ipek, E. (2026-04-16). "Hardware-Efficient Neuro-Symbolic Networks with the Exp-Minus-Log Operator." arXiv:2604.13871. TU Graz.
- URL: https://arxiv.org/pdf/2604.13871 — opened: yes.
- What it does: a position paper proposing an MLP trunk with an EML-tree head, snapped to closed form, and **FPGA or analog EML cells** for low-latency inference. It estimates about 111 FLOPs per EML node versus 1 for ReLU. **It has no experiments.** It lists clamping, overflow and NaN problems and depth collapse. Its only control-adjacent item is future work on EV powertrain surrogates.
- Relevance: **closest to the thesis's microcontroller/deployment motivation**, but it is a proposal with no RL and no results. It mildly supports novelty: nobody has yet shown EML policies deployed. Its FLOP estimate argues *against* EML on MCUs compared with classical formulas.

## A11. Nicolini, C. (2026-04-14). "Kolmogorov-Arnold theorem, KANs, and the eml operator." Blog.
- URL: https://carlonicolini.github.io/sections/science/2026/04/14/Kolmogorov-Arnold-Theorem-And-EML-operator.html — opened: yes.
- What it does: frames an EML gate as a frozen KA layer. A small pilot fits EML trees directly (20%, 5% and 0% success on 3 targets) and with **KAN or MLP teacher-guided pretraining (100%)**. It uses a real surrogate exp(clip(a)) − log(softplus(b)+ε), very close to the thesis implementation.
- Relevance: background and partly related. "Teacher-guided" EML fitting is a loose analogue of oracle distillation; here the teacher helped, whereas in the thesis the oracle adds little. Worth contrasting.

## A12. Kreinovich, V., Valera, L., Atamanyuk, I., Kondratenko, Y. (2026-11-13). "Why Exp-Minus-Log (eml): Towards an Explanation Based on Optimization and Symmetry." *Mathematics* (MDPI). DOI 10.3390/math14224170.
- URL: https://research.draconitic.com/paper/e0n0jp4rfezz2 — opened: yes (abstract only).
- What it does: argues that eml is the cheapest to compute among the operators with the single-generator property, and optimal in a symmetry-based sense.
- Relevance: background.

## A13. Other EML material (minor)
- Wikipedia, "EML (mathematical operator)", https://en.wikipedia.org/wiki/EML_(mathematical_operator) — opened. Covers NAND/Sheffer analogies, Goldstern 2012 as precursor, and Smith's critique. The page carries a deletion-nomination banner, so it is not citable as a source.
- Checinski, G. (presumed author), "EML: One Operator Is All You Need", 2026-04-25, https://nikhedonia.net/articles/eml-operator — opened. Notes tree blow-up (x·y about 41 nodes), that sin/cos work only over ℂ, and that there is no practical application yet.
- awdemos/eml-sr (GitHub), https://github.com/awdemos/eml-sr — opened. A gradient-based (AdamW, softmax-snapped) EML SR tool with toy targets. No GP, no RL.
- oxieml (Rust crate with a symreg module), https://docs.rs/crate/oxieml/latest/source/README.md — search result only, **not opened**.
- SebastienSeg/eml-ablation- (GitHub), https://github.com/SebastienSeg/eml-ablation- — **could not open** (the fetch service's rate limit, twice).
- The search also returned the thesis author's own repo, https://github.com/netfantazii123/eml-research ("Distilling neural network policies into compact analytic EML formulas for microcontrollers"). It is not prior art, but it is already public, so the novelty claim dates from it.
- An unrelated "Minimalist Genetic Programming" paper (Trujillo, arXiv:2606.10237, opened) uses a MERGE operator from linguistics. It is not EML, but it is a recent paper on "minimalism in GP".

---

## Prior work: single-operator bases

## P1. Goldstern, M. (2010 note; published 2012 per Wikipedia). "A Single Binary Function Is Enough."
- URL: https://dmg.tuwien.ac.at/goldstern/www/papers/notes/singlebinary.pdf — opened: yes.
- What it does: for any infinite set X and any countable family of operations, one binary operation generates a clone containing all of them. The construction is purely set-theoretic and not continuous or analytic.
- Relevance: background, the abstract precursor of EML. Odrzywołek (A2) notes such constructions are "not analytic and not practical".

(The Sheffer stroke in fuzzy logic, Baczyński et al. 2022, Fuzzy Sets and Systems, is cited by Wikipedia at https://www.sciencedirect.com/science/article/pii/S0165011421001834 — **not opened**.)

## Prior work: function-set choice in GP/SR

## P2. Nicolau, M., Agapitos, A. (2021). "Choosing function sets with better generalisation performance for symbolic regression models." *GPEM* 22(1):73–100. DOI 10.1007/s10710-020-09391-4.
- URL: https://gpbib.cs.ucl.ac.uk/gp-html/Nicolau_GPEM_funcset.html — opened: yes (abstract).
- What it does: studies on 43 SR problems how the choice of primitives affects generalisation. Koza's protected division and protected exponentiation hurt generalisation. The analytic quotient performs about as well as sin, and combining the two is best. The results hold for tree GP and for Grammatical Evolution.
- Relevance: **background and support.** The function set is a known first-order factor in GP, which is the right frame for the EML-vs-classical experiment.

## P3. Ni, J., Drieberg, R. H., Rockett, P. I. (2013). "The Use of an Analytic Quotient Operator in Genetic Programming." *IEEE TEVC* 17(1):146–152. DOI 10.1109/TEVC.2012.2195319.
- URL: https://gpbib.cs.ucl.ac.uk/gp-html/Ni_2012_ieeeTEC.html — opened: yes (abstract).
- What it does: replaces protected division with AQ(a,b) = a/√(1+b²). This gives lower MSE because it removes discontinuities and singularities and stabilises the variance of intermediate values.
- Relevance: background on protected operators. The thesis's ln(|y|+eps) is a protected log of the same kind, so discontinuity and generalisation effects apply to it.

## P4. Uy, N. Q., Hoai, N. X., O'Neill, M., McKay, R. I., Galván-López, E. (2011). "Semantically-based crossover in genetic programming: application to real-valued symbolic regression." *GPEM* 12(2):91–119. DOI 10.1007/s10710-010-9121-2.
- URL: https://gpbib.cs.ucl.ac.uk/gp-html/Quang_2011_GPEM.html — opened: yes (abstract). The benchmark and function-set details are not on that page.
- What it does: introduces semantic similarity-based crossover (SSC), which beats standard crossover on real-valued SR. This paper is the usual source of the "Uy et al." benchmark functions.
- Relevance: background. Kazakov (A7) tried semantic-similarity crossover for EML-GP, and it did not help.

## P5. La Cava, W., Orzechowski, P., Burlacu, B., de França, F. O., Virgolin, M., Jin, Y., Kommenda, M., Moore, J. H. (2021). "Contemporary Symbolic Regression Methods and their Relative Performance" (SRBench). NeurIPS 2021 Datasets & Benchmarks. arXiv:2107.14351.
- URL: https://arxiv.org/abs/2107.14351v1 — opened: yes (abstract).
- What it does: benchmarks 14 SR methods and 7 ML methods on 252 problems. GP combined with parameter estimation or semantic search is best on real-world data.
- Relevance: background, the standard SR benchmark. Gupta (A8) notes that EML-grammar targets cannot use SRBench directly.

## Prior work: numerical protection

## P6. Keijzer, M. (2003). "Improving Symbolic Regression with Interval Arithmetic and Linear Scaling." In *Genetic Programming, EuroGP 2003*, LNCS 2610, pp. 70–82, Springer. (Editors Ryan, Soule, Keijzer, Tsang, Poli, Costa.) DOI 10.1007/3-540-36599-0_7 (from the unpaywall link in the search results).
- URLs: https://gpbib.cs.ucl.ac.uk/gp-html/keijzer03.html (abstract) and https://researchr.org/publication/Keijzer03 (bibliographic data) — opened: yes.
- What it does: argues that protected operators plus squared error are the norm but flawed. Interval arithmetic, which rejects expressions undefined on the input range, and linear scaling, which fits optimal a + b·f, greatly improve prediction and reliability across 15 SR problems.
- Relevance: **background, directly applicable.** exp/ln nesting in EML is exactly where protected operators hide singularities. Interval checks on observation ranges and linear scaling of the policy output are cheap improvements to try or discuss. Linear scaling of a formula's output is also an obvious fair-comparison control between EML and classical.

---

## What is novel, and what is not
**Not novel:**
1. That EML with 1 is (calculator-)complete (Odrzywołek, A1).
2. That EML trees can be used for symbolic regression, both gradient-based (A1, A8, A9, A11, eml-sr) and **GA/GP-based (Kazakov 2026, GPEM, A7)**.
3. That EML is *harder to search* than a heterogeneous classical function set. This is shown empirically for GP on SR (A7), for gradient SR (A1, A8), and by search-space counting (A6). The thesis's finding "classical ≥ EML on every task" therefore replicates and extends a known result. Present it as confirmation, not as a discovery.
4. That function-set choice and protected operators matter (P2, P3, P6).

**Novel, as far as this search found:** I found no work that uses EML formulas as **RL/control policies**, distils RL oracles (PPO/CNN, GA+MLP) into EML or classical formulas for **games (Tetris, Flappy Bird) and control tasks**, or evolves formulas **directly on episode/game score** (the GAME phase) and compares that with oracle imitation. The closest work is Ipek's hardware proposal (A10), which has no experiments and no RL, and Nicolini's teacher-guided EML fitting (A11), which is SR only. The thesis should therefore frame its contribution as: (a) the first empirical test of EML-based symbolic **policies**, (b) evidence that the negative EML result from SR (A7) carries over to control and games, and (c) the finding that direct search on reward outperforms oracle distillation. Point (c) belongs to the symbolic-policy/RL literature, which is another cluster.
