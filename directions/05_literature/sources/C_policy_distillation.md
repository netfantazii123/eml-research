# Cluster C — Policy distillation, neuro-symbolic distillation, interpretable-RL surveys, tinyML deployment

Rules: every source below was opened with WebFetch (abstract page, HTML full text, or PDF). "opened: yes" = full text/PDF read (or the fetch tool summarized it); "abstract-only" = only the abstract/landing page was read. Venues are given only where the opened page showed them; where I only know a venue from search-result URLs (e.g. proceedings.neurips.cc), that is marked "(venue per search-result URL)". Anything I concluded myself is marked **inference**.

---

## 1. Core imitation / distillation methods (baselines of the thesis)

### 1.1 Ross, Gordon, Bagnell (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011, PMLR 15:627–635.
- URL: https://proceedings.mlr.press/v15/ross11a.html (arXiv: https://arxiv.org/pdf/1011.0686)
- opened: abstract-only
- What: Shows that in sequential prediction (imitation learning), future inputs depend on the learner's own past predictions, which breaks the i.i.d. assumption and hurts performance. Proposes DAgger, an iterative no-regret method that trains a stationary deterministic policy that does well on the state distribution it induces itself.
- Relevance: **background/baseline**. This is the theory behind the thesis's DATA phase failing from distribution shift and behind "DAgger helps somewhat."

### 1.2 Rusu et al. (2015/2016). Policy Distillation. arXiv:1511.06295.
- Authors: A. A. Rusu, S. G. Colmenarejo, C. Gulcehre, G. Desjardins, J. Kirkpatrick, R. Pascanu, V. Mnih, K. Kavukcuoglu, R. Hadsell
- URL: https://arxiv.org/abs/1511.06295v2
- opened: abstract-only
- What: Distills a DQN agent's policy into a much smaller network that still plays at expert level, and merges several task policies into one multi-task network. On Atari, the distilled multi-task agent beats the single-task teachers.
- Relevance: **background/baseline**. This is the origin of the thesis's "small KD-MLP" baseline. It also shows that a student can beat its teacher, which echoes the thesis's "formula beats oracle" result, though here the student is a neural network.

### 1.3 Bastani, Pu, Solar-Lezama (2018). Verifiable Reinforcement Learning via Policy Extraction (VIPER). arXiv:1805.08328; NeurIPS 2018 (venue per search-result URL proceedings.neurips.cc).
- URL: https://arxiv.org/abs/1805.08328v2
- opened: abstract-only
- What: Extracts decision-tree policies from a DNN oracle by combining model compression with imitation learning, guided by the oracle's Q-function (Q-DAgger). Trees are then verified for robustness, correctness and stability on symbolic-state Atari Pong, a toy Pong game, and cart-pole. The trees match the DNN's performance there.
- Relevance: **baseline** (the thesis's VIPER comparison). It covers easy tasks and trees only. **Inference**: it does not show that imitation is enough for harder, long-horizon games like Tetris.

### 1.4 Verma, Murali, Singh, Kohli, Chaudhuri (2018). Programmatically Interpretable Reinforcement Learning (PIRL / NDPS). arXiv:1804.02477; ICML 2018 (PMLR v80, per search-result URL proceedings.mlr.press/v80/verma18a).
- URL: https://arxiv.org/abs/1804.02477
- opened: abstract-only
- What: Represents policies as programs in a DSL. Neurally Directed Program Search (NDPS) trains a DRL oracle and then runs a local search over programs to minimize distance to the oracle, which the authors call a hard non-smooth optimization. On TORCS, the programs are human-readable, give smoother trajectories, and transfer better than the DRL policy.
- Relevance: **background, partly threatens novelty**. It is the closest conceptual ancestor of "oracle-guided symbolic search." The thesis differs in using GP over analytic formulas and in moving to score-driven evolution after imitation.

### 1.5 Verma, Le, Yue, Chaudhuri (2019). Imitation-Projected Programmatic Reinforcement Learning (PROPEL). arXiv:1907.05431; NeurIPS 2019 (venue per search-result URL).
- URL: https://arxiv.org/pdf/1907.05431
- opened: yes (PDF)
- What: Treats programmatic RL as constrained policy optimization, mirror-descent style. Each iteration (1) takes a policy-gradient step in a mixed neural+program space and (2) projects back to program space by DAgger-style imitation (program synthesis). It beats NDPS (PROPELPROG) and VIPER (PROPELTREE) on TORCS, with MountainCar and Pendulum in the appendix. DDPG is sometimes faster per lap but crashes far more often.
- Relevance: **threatens novelty somewhat** (it alternates imitation with RL improvement), but it is also a **strong related-work anchor**. The thesis's DATA→GAME pipeline is a cruder, sequential analogue. The thesis can say it does the "improve" step by direct black-box score evolution with no gradient. **Inference**: PROPEL was not tested on discrete games like Tetris or Flappy Bird.

### 1.6 Kohler, Delfosse, Akrour, Kersting, Preux (2024). Interpretable and Editable Programmatic Tree Policies for Reinforcement Learning (INTERPRETER). arXiv:2405.14956.
- URL: https://arxiv.org/html/2405.14956v1
- opened: yes (HTML, first ~100k chars)
- What: Distills DQN, PPO or SAC oracles into oblique decision trees and emits them as editable Python if-else programs. Trees with 16 nodes beat the oracle on some classic-control tasks and on Asterix, Pong and SpaceInvaders. With 64 nodes they match or beat the oracle on 6 of 8 Atari tasks. They fail on Walker2d and Hopper. The paper reports Q-DAgger ≈ DAgger on Pong, which contradicts Bastani et al. Training is pure imitation, so when the oracle fails, the tree fails too.
- Relevance: **threatens novelty** of "distilled student beats oracle" (shown here for trees). It **supports** the thesis's point that imitation is bounded by the oracle, since the trees fail when the oracle does. The thesis's GAME phase is not limited this way.

### 1.7 Kohler, Delfosse, Radji, Akrour, Preux (2025). Evaluating Interpretable Reinforcement Learning by Distilling Policies into Programs. arXiv:2503.08322.
- URL: https://arxiv.org/html/2503.08322v1
- opened: yes (HTML)
- What: Large benchmark that distills SB3-Zoo experts into linear, CART, oblique-tree and small ReLU-MLP students via BC, DAgger and Q-DAgger. Tasks span 8 classic-control, 4 MuJoCo and 4 OCAtari environments. Findings: BC is clearly worse than DAgger. Students nearly always match the expert on simple classic control, but on MuJoCo and OCAtari the best imitation variants "on average" do not match the expert. No single policy class wins across tasks. Symbolic regression is **not** among the student classes.
- Relevance: **strong baseline/support**. Its baseline set (linear, CART, MLP, DAgger/Q-DAgger) is almost the same as the thesis's, and it independently confirms that imitation-only students fall short on medium and hard tasks. **Gap**: it has no SR/GP students and no score-driven fine-tuning.

### 1.8 Acero, Li (2024). Distilling Reinforcement Learning Policies for Interpretable Robot Locomotion: Gradient Boosting Machines and Symbolic Regression. arXiv:2403.14328.
- URL: https://arxiv.org/html/2403.14328v1
- opened: yes (HTML)
- What: Distills Unitree A1 gait experts (walk, trot, pace, bound) into GBMs, EBMs and PySR symbolic policies, using a modified DAgger (curriculum alternation of expert and student actions) against distribution shift. In IsaacGym, GBM and EBM students sustain gaits and beat the expert by about 2–10%. The **symbolic policies could not sustain more than a couple of gait cycles** (R² ≈ 0.66–0.73 vs 0.95–0.99 for GBM and EBM).
- Relevance: **strongly supports the thesis's motivation**. This is direct, recent evidence that symbolic regression + DAgger imitation alone fails in closed loop. It **does not threaten novelty**, because there is no score-driven phase.

---

## 2. Direct symbolic / programmatic policy search (imitation vs search)

### 2.1 Landajuela et al. (2021). Discovering Symbolic Policies with Deep Reinforcement Learning (DSP). ICML 2021, PMLR 139:5979–5989.
- Authors: M. Landajuela, B. K. Petersen, S. Kim, C. P. Santiago, R. Glatt, N. Mundhenk, J. F. Pettit, D. Faissol
- URL: https://proceedings.mlr.press/v139/landajuela21a.html ; PDF http://proceedings.mlr.press/v139/landajuela21a/landajuela21a.pdf
- opened: yes (PDF)
- What: An RNN generates expression trees as policies and is trained with risk-seeking policy gradient on episode reward. For multi-dimensional actions, an "anchoring" step distills pre-trained neural policies one dimension at a time. **Key for the thesis**: a "Regression" baseline that fits deep symbolic regression to observation-action data from the best Zoo policy is "catastrophic" everywhere except MountainCar. Examples: CartPole 211.82 vs DSP 999.59; LunarLander 56.08 vs 251.66; Hopper 47.35 vs 2090.2. The authors blame an objective mismatch: "small errors in regression do not necessarily correspond to small decreases in performance."
- Relevance: **supports the thesis's main finding** (imitation-SR fails; direct score search works) and is the **closest prior claim**, so it partly **threatens novelty**. The thesis adds GP rather than an RNN generator, discrete games (Tetris, Flappy Bird), a DAgger-augmented imitation stage, a systematic comparison with CART, VIPER, linear and KD-MLP, and the DATA→GAME warm-start.

### 2.2 Hein, Udluft, Runkler (2018). Interpretable Policies for Reinforcement Learning by Genetic Programming (GPRL). arXiv:1712.04170 (journal version listed in the GP bibliography as HEIN2018158, i.e. Elsevier 2018; **not verified**).
- URL: https://arxiv.org/abs/1712.04170
- opened: abstract-only
- What: Uses GP to evolve short algebraic policy equations against a learned world model (model-based batch RL), scored by the model's predicted return. It is compared with a baseline that uses **symbolic regression to imitate** a strong opaque policy. GPRL wins on mountain car, cart-pole and the industrial benchmark.
- Relevance: **threatens novelty most directly** for "GP score-search beats SR-imitation." This is essentially the same comparison on classic control. The thesis should cite it as the precedent and set itself apart with real game simulators (not a learned model), discrete games, the DATA→GAME warm start, and the wider baseline set.

### 2.3 Guo et al. (2023). Efficient Symbolic Policy Learning with Differentiable Symbolic Expression (ESPL). NeurIPS 36, pp. 36278–36304. doi:10.52202/075280-1574.
- URL: https://proceedings.neurips.cc/paper_files/paper/2023/hash/7207ffb9888068c0ee13ae3be023cada-Abstract.html
- opened: abstract-only
- What: Learns compact symbolic policies end to end with gradients through a "symbolic network" and a path selector, with no pre-trained neural policy. It is off-policy and data-efficient, and it extends to meta-RL.
- Relevance: **background / competing approach** (a gradient-based alternative to GP). **Inference**: possibly a stronger baseline on continuous control; not shown for discrete games.

### 2.4 Marton, Grams, Vogt, Lüdtke, Bartelt, Stuckenschmidt (2024/25). Mitigating Information Loss in Tree-Based RL via Direct Optimization (SYMPOL). arXiv:2408.08761.
- URL: https://arxiv.org/html/2408.08761v5
- opened: yes (HTML)
- What: Trains hard axis-aligned trees directly inside PPO. It argues that post-hoc distillation (SA-DT) and discretization (D-SDT) create "a mismatch between the optimized and interpreted policy." In its Table 1, the effect size between training and applied reward is about 3.4 for SA-DT and about 3.1 for D-SDT, versus about −0.02 for SYMPOL.
- Relevance: **supports** the thesis's thesis-level claim (direct score optimization beats distillation) for trees. It is a **related competing line**, but not for formulas.

### 2.5 de Vries, Keemink, van Gerven (2024). Discovering Continuous-Time Memory-Based Symbolic Policies using Genetic Programming. arXiv:2406.02765.
- URL: https://arxiv.org/pdf/2406.02765
- opened: yes (PDF)
- What: Uses GP to evolve symbolic policies with latent ODE memory directly on reward. They are comparable to neural-ODE policies trained with CMA-ES and better than memory-less symbolic policies under partial observability. There is no imitation or distillation comparison.
- Relevance: **background**. It shows GP-on-reward works for control. **Gap**: no oracle, no distillation.

### 2.6 Wilson, Cussat-Blanc, Luga, Miller (2018). Evolving Simple Programs for Playing Atari Games. arXiv:1806.05695.
- URL: https://arxiv.org/abs/1806.05695
- opened: abstract-only
- What: Uses Cartesian GP over matrix and image operations to evolve small Atari-playing programs. Many are competitive with the state of the art with less training time, and they show simple readable strategies.
- Relevance: **background**. It shows score-driven GP on games works without any neural oracle.

### 2.7 Trivedi, Zhang, Sun, Lim (2021). Learning to Synthesize Programs as Interpretable and Generalizable Policies (LEAPS). arXiv:2108.13643; NeurIPS 2021 (venue per search-result URL).
- URL: https://arxiv.org/abs/2108.13643v4
- opened: abstract-only
- What: Learns a program-embedding space without supervision, then searches it for return-maximizing Karel programs from reward alone.
- Relevance: **background** (programmatic RL from reward).

### 2.8 Carvalho, Tjhia, Lelis (2024). Reclaiming the Source of Programmatic Policies: Programmatic versus Latent Spaces. arXiv:2410.12166.
- URL: https://arxiv.org/html/2410.12166v1
- opened: abstract-only (HTML front)
- What: Local search directly in the programmatic DSL space clearly beats the latent-space methods LEAPS and HPRL, which get stuck in local maxima more often.
- Relevance: **supports** using simple direct search, like GP, over the program/formula space.

### 2.9 Liu, Yu, Lee, Hung, Chen, Sun (2024/25). Synthesizing Programmatic RL Policies with LLM Guided Search (LLM-GS). arXiv:2405.16450.
- URL: https://arxiv.org/abs/2405.16450v3
- opened: abstract-only
- What: An LLM writes Python, which is converted to DSL, and then Scheduled Hill Climbing refines it. It improves sample efficiency on Karel.
- Relevance: **background**. It is a 2024–25 trend (LLM priors for program search) that the thesis could mention as future work.

### 2.10 Paleja et al. (2023). Interpretable Reinforcement Learning for Robotics and Continuous Control (ICCT). arXiv:2311.10041.
- URL: https://arxiv.org/pdf/2311.10041
- opened: yes (PDF, first ~100k chars)
- What: Differentiable crisp trees with sparse linear leaves, trained directly with RL. They match or beat baselines on six domains, by up to 33% in a hard driving scenario, with 300–600× fewer parameters than deep networks. They can be verified in linear time, and a user study supports their interpretability. The only physical demo is on the Robotarium; there is no embedded deployment.
- Relevance: **background/support** (compact, directly optimized policies). The parameter-count argument parallels the thesis's MCU argument.

---

## 3. Neuro-symbolic distillation

### 3.1 Cranmer, Sanchez-Gonzalez, Battaglia, Xu, Cranmer, Spergel, Ho (2020). Discovering Symbolic Models from Deep Learning with Inductive Biases. arXiv:2006.11287; NeurIPS 2020 (venue per search-result URL).
- URL: https://arxiv.org/abs/2006.11287
- opened: abstract-only
- What: Trains a GNN with sparse latents, then applies symbolic regression to its parts. This recovers known force laws and Hamiltonians and finds a new dark-matter formula. The symbolic expressions generalize OOD **better** than the GNN.
- Relevance: **background**. This is the canonical "NN → SR" distillation template that the DATA phase instantiates. Note the setting is supervised and open-loop; there is no closed-loop distribution shift. **Inference**: that difference is exactly why the template breaks for policies.

### 3.2 Delfosse, Shindo, Dhami, Kersting (2023). Interpretable and Explainable Logical Policies via Neurally Guided Symbolic Abstraction (NUDGE). arXiv:2306.01439; NeurIPS 2023 (venue per search-result URL).
- URL: https://arxiv.org/abs/2306.01439v2
- opened: abstract-only
- What: A trained neural agent guides the search for weighted candidate logic rules. The logic policy is then **trained further with differentiable logic on the RL objective**. It is interpretable and explainable, beats purely neural agents, and generalizes across initial states and problem sizes.
- Relevance: **threatens novelty somewhat**. It is the same "oracle-guided candidate search → reward-driven refinement" two-stage pattern, but with first-order logic rules instead of analytic formulas and gradients instead of GP.

### 3.3 Liu et al. (2024). KAN: Kolmogorov–Arnold Networks. arXiv:2404.19756.
- URL: https://arxiv.org/html/2404.19756v5
- opened: abstract-only (front)
- What: Puts learnable spline activations on edges instead of weights. The KAN literature uses it to make networks symbolifiable.
- Relevance: **background** (an alternative route to formulas).

### 3.4 KAN-RL repo "kanrl" (author handle riiswa; no paper).
- URL: https://github.com/riiswa/kanrl
- opened: yes
- What: A KAN-based Double DQN on CartPole, reported as unstable across seeds and more than 10× slower. Also trains a KAN to imitate a pre-trained policy and then symbolifies it into a formula.
- Relevance: **background, non-peer-reviewed**. It shows KAN-imitation→formula is being tried informally.

### 3.5 Singh, Marouani, Al Sheikh, Pham, Habrard (2025). Interpretable Reinforcement Learning for Load Balancing using Kolmogorov-Arnold Networks. arXiv:2505.14459.
- URL: https://arxiv.org/html/2505.14459v1
- opened: yes (HTML)
- What: A PPO agent with a one-layer KAN actor. Symbolic regression on the KAN activations gives closed-form controllers. A second route (PPO-DS) fits symbolic equations to PPO trajectory data.
- Relevance: **background**. A recent example of formula extraction from RL policies, in networking.

### 3.6 Bagrow, Bongard (2025). Softly Symbolifying Kolmogorov-Arnold Networks (S2KAN). arXiv:2512.07875.
- URL: https://www.arxiv.org/abs/2512.07875
- opened: abstract-only
- What: Puts gated symbolic building blocks into KAN training with an MDL objective, improving "symbolic fidelity." It is supervised only, not RL.
- Relevance: **background** (state of the art for KAN→formula).

---

## 4. Surveys

### 4.1 Glanois, Weng, Zimmer, Li, Yang, Hao, Liu (2021/2024). A Survey on Interpretable Reinforcement Learning. arXiv:2112.13112; Machine Learning (Springer) 2024 (venue per search-result URL link.springer.com/…/s10994-023-06479-7 and mlanthology "mlj/2024").
- URL: https://arxiv.org/abs/2112.13112v2
- opened: abstract-only
- What: Separates interpretability (a property of the model) from explainability (post-hoc, via a proxy). Proposes three facets: interpretable inputs, interpretable transition/reward models, and interpretable decision-making.
- Relevance: **background**, for framing "formula policy = intrinsically interpretable decision-making."

### 4.2 Milani, Topin, Veloso, Fang (2024). Explainable Reinforcement Learning: A Survey and Comparative Review. ACM Computing Surveys 56(7). doi:10.1145/3616864.
- URL: https://api.crossref.org/works/10.1145%2F3616864
- opened: abstract-only (Crossref metadata and abstract)
- What: A taxonomy of feature importance, learning process/MDP, and policy-level explanations.
- Relevance: **background**. The thesis belongs to the policy-level category.

### 4.3 Puiutta, Veith (2020). Explainable Reinforcement Learning: A Survey. arXiv:2005.06247 (CD-MAKE 2020 per search-result URL dl.ifip.org).
- URL: https://arxiv.org/abs/2005.06247v1
- opened: abstract-only
- What: An early XRL survey. A key finding is that **most XRL methods mimic and simplify a complex model rather than build an inherently simple one**.
- Relevance: **supports** the thesis's critique of mimicry-only distillation.

### 4.4 Saulières (2025). A Survey of Explainable Reinforcement Learning: Targets, Methods and Needs. arXiv:2507.12599.
- URL: https://arxiv.org/html/2507.12599v1
- opened: yes (HTML, first ~100k chars)
- What: Reviews over 250 papers. Taxonomy by target (policy, sequence, action) and method. Under policy-level "Interpretable Policy" it separates **Surrogate Model** (decision tree, graph, program, rules, equation; e.g. VIPER) from **Inherently Understandable** (program- and equation-based; e.g. DSP).
- Relevance: **background**. The thesis's DATA phase is "surrogate," its GAME phase produces an "inherently understandable" equation policy, and the pipeline bridges the two categories (**inference**).

---

## 5. Symbolic-regression tools / benchmarks

### 5.1 La Cava, Orzechowski, Burlacu, de França, Virgolin, Jin, Kommenda, Moore (2021). Contemporary Symbolic Regression Methods and their Relative Performance (SRBench). arXiv:2107.14351; NeurIPS 2021 Datasets & Benchmarks (per arXiv comment).
- URL: https://arxiv.org/abs/2107.14351v1
- opened: abstract-only
- What: Compares 14 SR methods and 7 ML methods on 252 problems. GP combined with parameter estimation and/or semantic search is best on real-world data, and deep-learning and GP approaches are similar at exact recovery under noise.
- Relevance: **background**. It justifies choosing GP and constant-optimizing methods (PySR-style) for the DATA phase.

### 5.2 Cranmer (2023). Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl. arXiv:2305.01582.
- URL: https://arxiv.org/abs/2305.01582
- opened: abstract-only
- What: A multi-population evolutionary SR with an evolve–simplify–optimize loop and a Julia backend; also introduces EmpiricalBench.
- Relevance: **tool/baseline** for the DATA phase. Acero & Li (1.8) used it for policy distillation and it failed in closed loop.

### 5.3 gplearn (Trevor Stephens, 2016–). Genetic Programming in Python with a scikit-learn-inspired API.
- URL: https://gplearn.readthedocs.io/
- opened: yes
- What: Provides SymbolicRegressor, SymbolicClassifier and SymbolicTransformer, restricted to SR.
- Relevance: **baseline** (the thesis's gplearn comparison).

---

## 6. Deployment on constrained hardware

### 6.1 Tsoi, Pol, Loncar, Govorkova, Cranmer, Dasu, Elmer, Harris, Ojalvo, Pierini (2023). Symbolic Regression on FPGAs for Fast Machine Learning Inference. arXiv:2305.04099 (EPJ Web of Conferences per DOI prefix and search results; CHEP 2023).
- URL: https://arxiv.org/abs/2305.04099v1
- opened: abstract-only
- What: Uses PySR and extends hls4ml to deploy symbolic expressions on FPGAs. Approximating a 3-layer NN for jet tagging, it achieves up to a 13× lower latency, down to 5 ns, while keeping more than 90% of the approximation accuracy. The Pareto front lets one pick the accuracy/resource trade-off directly.
- Relevance: **supports** the deployment argument (formula ≫ NN for latency and resources). It is not RL, and not MCU (FPGA).

### 6.2 Eschmann, Albani, Loianno (2023/24). RLtools: A Fast, Portable Deep RL Library for Continuous Control. arXiv:2306.03530.
- URL: https://arxiv.org/abs/2306.03530v3
- opened: abstract-only
- What: A header-only C++ DRL library. It benchmarks NN-policy inference on several microcontrollers and claims the first DRL training on an MCU ("TinyRL").
- Relevance: **baseline for the deployment comparison** (the state of the art for NN policies on MCUs). The thesis can compare formula vs. NN cost on the same class of MCU.

### 6.3 Liu, Viswanadha, Li, Lojo, Pister (2025). Control of Microrobots with Reinforcement Learning under On-Device Compute Constraints. arXiv:2512.24740.
- URL: https://arxiv.org/html/2512.24740v1
- opened: yes (HTML)
- What: Targets an ARM Cortex-M0 at 5 MHz with 64 kB SRAM (SCμM-3C SoC). The MLP policy is 24→128→64→8 (~12k parameters), about 204.5 kB FP32 and about 51.1 kB Int8. Int8 quantization is needed to raise the update rate, and the gait is chosen by power budget. There is no real-world zero-shot transfer claim.
- Relevance: **supports novelty/motivation**. It shows that even small MLPs press against MCU limits and need quantization. **Inference**: a formula policy of tens of operations would fit trivially, and the thesis can quantify this.

---

## What is established
1. **Imitation alone is fragile in closed loop.** DAgger theory (Ross et al. 2011). SR on oracle data is "catastrophic" on 7 of 8 control tasks (DSP, Landajuela et al. 2021). PySR + modified DAgger symbolic students can't sustain gaits while trees and GBMs can (Acero & Li 2024). Imitation students of all classes fall short of the expert on MuJoCo and Atari (Kohler et al. 2025). Post-hoc tree distillation causes a large gap between optimized and applied policy (SYMPOL 2024).
2. **Direct reward-driven search for symbolic or programmatic policies works.** DSP, GPRL (GP beats SR-imitation on classic control), ESPL, CGP on Atari, programmatic local search (Carvalho et al.), and SYMPOL/ICCT for trees.
3. **Hybrid "oracle-guided → reward-refined" schemes exist.** NDPS, PROPEL (imitation projection inside policy gradient), NUDGE (logic rules), and DSP's anchoring.
4. **Students can beat oracles.** Policy Distillation (multi-task NN), INTERPRETER (oblique trees beat the oracle on some Atari and classic-control tasks), and Acero & Li (GBM beats expert by 2–10%).
5. **Formulas are much cheaper to run than NNs on hardware** (SR on FPGAs: 13×, 5 ns), while NN policies on MCUs need careful engineering and quantization (RLtools; Cortex-M0 microrobot).

## Gaps the thesis could claim (to be phrased carefully)
- **G1. A systematic, same-protocol comparison of imitation-based distillers vs score-driven GP for formula policies on games.** Kohler et al. 2025 has the right baseline set but no SR/GP and no score phase. DSP and GPRL have the score-vs-SR-imitation contrast but only on classic control, with few baselines, and no VIPER, CART or KD-MLP. *Not found*: any paper with CART, VIPER, linear, KD-MLP, gplearn and GP-on-score side by side on Tetris or Flappy Bird.
- **G2. The two-phase DATA (SR + DAgger) → GAME (evolve on score) warm-start pipeline for analytic formulas with GP.** PROPEL and NUDGE are related, but they use gradients and programs/logic, not GP over closed-form formulas with a black-box game score. GPRL scores against a learned model, not the real simulator. Novelty claim: moderate. Cite GPRL, DSP, PROPEL and NUDGE explicitly as the closest work.
- **G3. Quantifying the "imitation fidelity ≠ return" gap for formula students in long-horizon discrete games.** This includes the thesis's 0–68% (imitation) vs 75–98% (score search) of oracle. DSP states the objective mismatch only qualitatively for control.
- **G4. Formula policies beating the oracle (about 2× in Tetris).** Students beating teachers exists for NNs and trees. I found **no** source showing an analytic-formula policy beating its neural oracle in Tetris (**inference from search, not proof of absence**).
- **G5. End-to-end evidence that distilled formula policies run on microcontrollers.** Measured flash, RAM, latency and energy vs a quantized NN policy on the same MCU. The sources I found cover SR on FPGAs (not RL) and NN policies on MCUs (not symbolic). I did not find RL formula policies benchmarked on MCUs.
- Threat notes: GPRL (Hein et al. 2018) and DSP (Landajuela et al. 2021) already show score-search > SR-imitation on control tasks. The thesis should frame its contribution as extending this to games, adding the DAgger and classical-distiller baselines, the warm-start pipeline, and MCU deployment, not as discovering it.

## Not verified / not opened
- Full texts of VIPER, PIRL, DAgger, Cranmer 2020, Glanois, Milani, NUDGE, GPRL (abstracts only). The Q-DAgger weighting details and GPRL's numeric results were not read.
- Journal venue of GPRL (search snippet suggests Elsevier 2018, unverified).
